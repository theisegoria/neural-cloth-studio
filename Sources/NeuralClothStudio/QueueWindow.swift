import NeuralClothKit
import SwiftUI

enum StudioWindows {
    static let queue = "queue"
}

/// The training queue: jobs run one at a time through `NeuralClothTrainer`. Waiting jobs can be
/// reordered or cancelled; finished ones are compared against plain skinning and can be opened.
struct QueueWindow: View {
    @Environment(StudioModel.self) private var studio
    @State private var adding = false
    @State private var selection: TrainingJob.ID?

    var body: some View {
        VStack(spacing: 0) {
            if studio.jobs.isEmpty {
                ContentUnavailableView {
                    Label("No Training Jobs", systemImage: "list.number")
                } description: {
                    Text("Add a job to train an open project, with a different fabric, basis size or schedule if you like. Jobs run one after another.")
                } actions: {
                    Button("Add Job…") { adding = true }
                        .glassButton(prominent: true)
                        .disabled(studio.documents.isEmpty)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                QueueHeader()
                List(selection: $selection) {
                    Section("Jobs") {
                        ForEach(studio.jobs) { job in
                            JobRow(job: job).tag(job.id)
                                .moveDisabled(job.state != .waiting)
                                .contextMenu { menu(job) }
                        }
                        .onMove { studio.moveJobs(from: $0, to: $1) }
                    }
                    let finished = studio.jobs.filter { $0.state == .finished }
                    if !finished.isEmpty {
                        Section("Comparison") { ComparisonTable(jobs: finished) }
                    }
                }
                .listStyle(.inset)
            }
        }
        .frame(minWidth: 560, idealWidth: 720, minHeight: 380, idealHeight: 520)
        .navigationTitle("Training Queue")
        .toolbar {
            ToolbarItemGroup(placement: .primaryAction) {
                if studio.queuePaused || studio.jobs.contains(where: { $0.state == .paused }) {
                    Button { studio.resumeQueue() } label: { Label("Resume", systemImage: "play.fill") }
                        .keyboardShortcut("p", modifiers: [.command, .option])
                        .help("Resume the queue from the paused job's checkpoint (⌥⌘P)")
                } else {
                    Button { studio.pauseQueue() } label: { Label("Pause", systemImage: "pause.fill") }
                        .disabled(!studio.isTraining)
                        .keyboardShortcut("p", modifiers: [.command, .option])
                        .help("Pause the queue: the running job saves a checkpoint and nothing else starts (⌥⌘P)")
                }
            }
            ToolbarSpacer(.fixed, placement: .primaryAction)
            ToolbarItemGroup(placement: .primaryAction) {
                Button { adding = true } label: { Label("Add Job", systemImage: "plus") }
                    .disabled(studio.documents.isEmpty)
                    .keyboardShortcut("n", modifiers: [.command, .option])
                    .help("Add a training job (⌥⌘N)")
                if let id = selection, let job = studio.jobs.first(where: { $0.id == id }) {
                    Button { studio.moveJob(id, by: -1) } label: { Label("Move Up", systemImage: "arrow.up") }
                        .disabled(job.state != .waiting)
                        .keyboardShortcut(.upArrow, modifiers: [.command, .option])
                        .help("Run this job earlier (⌥⌘↑)")
                    Button { studio.moveJob(id, by: 1) } label: { Label("Move Down", systemImage: "arrow.down") }
                        .disabled(job.state != .waiting)
                        .keyboardShortcut(.downArrow, modifiers: [.command, .option])
                        .help("Run this job later (⌥⌘↓)")
                    Button { studio.cancel(id) } label: { Label("Cancel Job", systemImage: "xmark.circle") }
                        .disabled(!job.isActive)
                        .keyboardShortcut(.delete, modifiers: [.command])
                        .help("Cancel this job and discard its result (⌘⌫)")
                }
            }
            ToolbarItemGroup(placement: .secondaryAction) {
                Button { studio.clearFinishedJobs() } label: { Label("Clear Finished", systemImage: "trash") }
                    .disabled(!studio.jobs.contains { !$0.isActive })
                    .help("Remove finished, failed and cancelled jobs")
                Button(role: .destructive) { studio.cancelAll() } label: { Label("Cancel All", systemImage: "xmark.circle") }
                    .disabled(!studio.jobs.contains(where: \.isActive))
                    .help("Cancel every job that hasn't finished")
            }
        }
        .sheet(isPresented: $adding) { AddJobSheet() }
    }

    @ViewBuilder private func menu(_ job: TrainingJob) -> some View {
        if job.state == .finished {
            Button("Open Result as Project") { studio.openResult(job.id) }
        }
        if job.failed && job.canResume {
            Button("Resume at Half Learning Rate") { studio.resume(job.id, learningRateScale: 0.5) }
        } else if job.canResume {
            Button("Resume Training") { studio.resume(job.id) }
        }
        if job.state == .waiting {
            Button("Move Up") { studio.moveJob(job.id, by: -1) }
            Button("Move Down") { studio.moveJob(job.id, by: 1) }
        }
        if job.state == .running {
            Button("Pause Queue") { studio.pauseQueue() }
        }
        if job.isActive {
            Button("Cancel Job", role: .destructive) { studio.cancel(job.id) }
        } else {
            Button("Remove", role: .destructive) { studio.removeJob(job.id) }
        }
    }
}

/// Overall progress of the queue and the time left for all of it.
private struct QueueHeader: View {
    @Environment(StudioModel.self) private var studio
    var body: some View {
        let summary = studio.queueSummary
        if summary.active > 0 {
            VStack(alignment: .leading, spacing: Theme.Space.tight) {
                HStack {
                    Text(summary.paused > 0 ? "Queue paused" : "Training ^[\(summary.active) job](inflect: true)").font(.headline)
                    Spacer()
                    Text(verbatim: summary.eta.map { String(localized: "About \(DurationText.short($0)) left") } ?? String(localized: "Measuring speed…"))
                        .font(.callout).foregroundStyle(.secondary).monospacedDigit()
                }
                ProgressView(value: summary.fraction)
                    .tint(summary.paused > 0 ? Color.secondary : Theme.accent)
                Text("\(summary.stepsDone.formatted()) of \(summary.stepsTotal.formatted()) steps").font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
            .padding(.horizontal, Theme.Space.large).padding(.vertical, Theme.Space.medium)
            .accessibilityElement(children: .combine)
        }
    }
}

struct JobRow: View {
    @Environment(StudioModel.self) private var studio
    let job: TrainingJob

    var body: some View {
        HStack(spacing: 12) {
            icon.frame(width: 24)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(verbatim: job.name).font(.headline).lineLimit(1)
                    if job.appliesToDocument {
                        Text("Train").font(.caption2.weight(.semibold)).padding(.horizontal, 5).padding(.vertical, 1)
                            .background(.tint.opacity(0.18), in: .capsule)
                            .help("Started with Train: the result becomes the project's model")
                    }
                }
                Text(verbatim: job.overrides.summary).font(.caption).foregroundStyle(.secondary).lineLimit(1)
                if job.state == .running || job.state == .paused {
                    ProgressView(value: job.fraction).controlSize(.small)
                        .tint(job.state == .paused ? Color.secondary : Theme.accent)
                }
            }
            Spacer(minLength: 8)
            VStack(alignment: .trailing, spacing: 2) {
                Text(verbatim: status).font(.callout).foregroundStyle(.secondary).monospacedDigit()
                if job.state == .finished {
                    HStack(spacing: 6) {
                        if job.canResume {
                            Button("Resume") { studio.resume(job.id) }
                                .glassButton().controlSize(.small)
                                .help("Continue training from the last checkpoint")
                        }
                        Button("Open") { studio.openResult(job.id) }
                            .glassButton().controlSize(.small)
                            .help("Open the result as a new project")
                    }
                }
                if job.failed && job.canResume {
                    Button("Resume at Half Learning Rate") { studio.resume(job.id, learningRateScale: 0.5) }
                        .glassButton().controlSize(.small)
                }
                if job.state == .running {
                    HStack(spacing: Theme.Space.tight) {
                        Button("Pause") { studio.pauseQueue() }
                            .help("Pause and keep the checkpoint; Resume continues exactly")
                        Button("Stop") { studio.stopTraining() }
                            .help("Stop training and keep the model so far")
                    }
                    .glassButton().controlSize(.small)
                }
                if job.state == .paused {
                    Button("Resume") { studio.resumeQueue() }
                        .glassButton(prominent: true).controlSize(.small)
                        .help("Continue from the checkpoint")
                }
            }
        }
        .padding(.vertical, 4)
        .accessibilityElement(children: .combine)
        .accessibilityAction(named: Text("Cancel Job")) { studio.cancel(job.id) }
    }

    @ViewBuilder private var icon: some View {
        switch job.state {
        case .waiting: Image(systemName: "clock").foregroundStyle(.secondary)
        case .running: Image(systemName: "brain").foregroundStyle(.tint).symbolEffect(.pulse)
        case .finished: Image(systemName: "checkmark.seal.fill").foregroundStyle(.green)
        case .paused: Image(systemName: "pause.circle.fill").foregroundStyle(.secondary)
        case .cancelled: Image(systemName: "xmark.circle").foregroundStyle(.secondary)
        case .failed: Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
        }
    }

    private var status: String {
        let steps = job.totalSteps.formatted()
        switch job.state {
        case .waiting:
            if let eta = studio.eta(for: job) { return String(localized: "\(steps) steps · about \(Self.duration(eta))") }
            return String(localized: "\(steps) steps · waiting")
        case .running:
            let done = job.fraction.formatted(.percent.precision(.fractionLength(0)))
            if let eta = studio.eta(for: job) { return String(localized: "\(done) · \(Self.duration(eta)) left") }
            return done
        case .paused:
            let done = job.fraction.formatted(.percent.precision(.fractionLength(0)))
            return String(localized: "Paused at \(done)")
        case .finished:
            if job.stepsDone < job.totalSteps {
                let done = job.fraction.formatted(.percent.precision(.fractionLength(0)))
                return String(localized: "Stopped at \(done)")
            }
            return String(localized: "Done in \(Self.duration(job.elapsed))")
        case .cancelled: return String(localized: "Cancelled")
        case .failed(let message): return message
        }
    }

    static func duration(_ seconds: Double) -> String {
        Duration.seconds(seconds).formatted(.units(allowed: [.hours, .minutes, .seconds], width: .narrow, maximumUnitCount: 2))
    }
}

/// Energy per frame of each finished job against plain skinning (from `ClothEvaluation`).
private struct ComparisonTable: View {
    @Environment(StudioModel.self) private var studio
    let jobs: [TrainingJob]

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 8) {
            GridRow {
                Text("Job")
                Text("Settings")
                Text("Skinned").gridColumnAlignment(.trailing)
                Text("Neural").gridColumnAlignment(.trailing)
                Text("Change").gridColumnAlignment(.trailing)
                Text(verbatim: "")
            }
            .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            Divider().gridCellUnsizedAxes(.horizontal)
            ForEach(jobs) { job in
                GridRow {
                    Text(verbatim: job.name).lineLimit(1)
                    Text(verbatim: job.overrides.summary).foregroundStyle(.secondary).lineLimit(1)
                    if let e = job.evaluation {
                        Text(verbatim: ResultsView.energy(e.skinned.total)).monospacedDigit().foregroundStyle(.secondary)
                        Text(verbatim: ResultsView.energy(e.neural.total)).monospacedDigit()
                        Text(verbatim: ResultsView.change(e.skinned.total, e.neural.total)).monospacedDigit()
                            .foregroundStyle(e.neural.total <= e.skinned.total ? Color.green : Color.orange)
                    } else if job.evaluationFailed {
                        Text("Couldn't measure").foregroundStyle(.secondary).gridCellColumns(3)
                    } else {
                        HStack(spacing: 6) { ProgressView().controlSize(.mini); Text("Measuring…").foregroundStyle(.secondary) }
                            .gridCellColumns(3)
                    }
                    Button("Open") { studio.openResult(job.id) }
                        .buttonStyle(.link)
                        .help("Open the result as a new project")
                }
                .font(.callout)
            }
        }
        .padding(.vertical, 6)
        Text("Mean garment energy per frame. Lower is closer to physical cloth.").font(.caption).foregroundStyle(.secondary)
    }
}

/// Picks a project and optional overrides for a new job.
private struct AddJobSheet: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.dismiss) private var dismiss
    @State private var document: StudioDocument.ID?
    @State private var overrideFabric = false
    @State private var fabric = FabricPreset.cotton
    @State private var overrideBasis = false
    @State private var basis = 64
    @State private var overrideSteps = false
    @State private var staticSteps = 20_000
    @State private var dynamicSteps = 20_000

    var body: some View {
        let doc = studio.documents.first { $0.id == document }
        VStack(alignment: .leading, spacing: 0) {
            Text("Add Training Job").font(.title2.bold()).padding([.horizontal, .top], 24).padding(.bottom, 8)
            Form {
                Section {
                    Picker("Project", selection: $document) {
                        ForEach(studio.documents) { Text(verbatim: $0.project.name).tag(Optional($0.id)) }
                    }
                } footer: {
                    Text("The job trains a copy of the project as it is now; later edits don't change it.")
                }
                Section("Overrides") {
                    Toggle("Fabric", isOn: $overrideFabric)
                    if overrideFabric {
                        Picker("Preset", selection: $fabric) { ForEach(FabricPreset.allCases) { Text(verbatim: $0.title).tag($0) } }
                    }
                    Toggle("Blend shapes (K)", isOn: $overrideBasis)
                    if overrideBasis {
                        Stepper(value: $basis, in: 8...256, step: 8) { Text("K = \(basis)").monospacedDigit() }
                    }
                    Toggle("Steps", isOn: $overrideSteps)
                    if overrideSteps {
                        Stepper(value: $staticSteps, in: 0...200_000, step: 1000) { Text("Pose steps: \(staticSteps.formatted())").monospacedDigit() }
                        Stepper(value: $dynamicSteps, in: 0...200_000, step: 1000) { Text("Dynamics steps: \(dynamicSteps.formatted())").monospacedDigit() }
                    }
                }
            }
            .formStyle(.grouped)
            .scrollContentBackground(.hidden)
            HStack {
                Spacer()
                Button("Cancel", role: .cancel) { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Add to Queue") {
                    guard let document else { return }
                    studio.enqueue(document, overrides: TrainingOverrides(
                        fabric: overrideFabric ? fabric : nil, basisSize: overrideBasis ? basis : nil,
                        staticSteps: overrideSteps ? staticSteps : nil, dynamicSteps: overrideSteps ? dynamicSteps : nil))
                    dismiss()
                }
                .glassButton(prominent: true)
                .keyboardShortcut(.defaultAction)
                .disabled(doc == nil)
            }
            .controlSize(.large)
            .padding(24)
        }
        .frame(minWidth: 420, idealWidth: 480, maxWidth: 600)
        .onAppear {
            document = studio.selection ?? studio.documents.first?.id
            if let t = studio.documents.first(where: { $0.id == document })?.project {
                fabric = FabricPreset.matching(t.material) ?? .cotton
                basis = t.training.basisSize; staticSteps = t.training.staticSteps; dynamicSteps = t.training.dynamicSteps
            }
        }
    }
}
