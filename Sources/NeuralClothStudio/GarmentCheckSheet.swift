import NeuralClothKit
import Observation
import SwiftUI

/// One run of `GarmentCheck` (validation, winding, scale, placement and a CPU dry run) for one revision of a document.
@MainActor @Observable final class GarmentCheckRun {
    enum Phase: Equatable { case running, finished }
    let document: StudioDocument.ID
    let revision: Int
    let projectName: String
    /// Started by Train: training follows on its own when the check is clean.
    let trainAfter: Bool
    var phase = Phase.running
    var result: GarmentCheck?

    init(document: StudioDocument, trainAfter: Bool, onFinish: @escaping @MainActor (GarmentCheckRun) -> Void) {
        self.document = document.id; revision = document.revision; projectName = document.project.name; self.trainAfter = trainAfter
        let project = document.project
        Task { [weak self] in
            let result = await Task.detached(priority: .userInitiated) { GarmentCheck.run(project, batches: 2) }.value
            guard let self else { return }
            self.result = result; self.phase = .finished
            onFinish(self)
        }
    }

    /// No errors and no warnings (notes are fine): Train needs nothing from the user.
    var isClean: Bool { result.map { r in r.canTrain && !r.issues.contains { $0.severity == .warning } } ?? false }
}

extension StudioModel {
    static let checkBeforeTrainingKey = "NCSCheckBeforeTraining"
    var checksBeforeTraining: Bool { (defaults.object(forKey: Self.checkBeforeTrainingKey) as? Bool) ?? true }

    /// The check for the current document's current revision, if one ran or is running.
    var currentGarmentCheck: GarmentCheckRun? {
        guard let run = garmentCheck, let doc = current, run.document == doc.id, run.revision == doc.revision else { return nil }
        return run
    }

    var isCheckingBeforeTraining: Bool {
        guard let run = currentGarmentCheck else { return false }
        return run.trainAfter && run.phase == .running
    }

    /// Train, as the toolbar and the menu do it: check the garment first (unless turned off in Settings), then train
    /// at once when the check is clean, or show what it found.
    func requestTraining() {
        guard let doc = current else { return }
        guard checksBeforeTraining, !isTraining || trainingDocument != doc.id else { startTraining(); return }
        if let run = currentGarmentCheck {
            switch run.phase {
            case .running: return
            case .finished:
                if run.isClean { startTraining() } else { showGarmentCheck = true }
                return
            }
        }
        checkGarment(trainAfter: true)
    }

    /// Runs the garment check on the current document. `trainAfter` trains when it comes back clean.
    func checkGarment(trainAfter: Bool = false) {
        guard let doc = current else { return }
        garmentCheck = GarmentCheckRun(document: doc, trainAfter: trainAfter) { [weak self] run in
            guard let self, run === self.garmentCheck else { return }
            if run.trainAfter, run.isClean, self.current?.id == run.document, self.current?.revision == run.revision {
                self.startTraining()
            } else if run.trainAfter {
                self.showGarmentCheck = true
            }
        }
        if !trainAfter { showGarmentCheck = true }
    }

    /// Applies one of the check's fixes as an undoable edit, then checks again.
    func applyFix(_ fix: GarmentCheck.Fix, undo: UndoManager?) {
        update(undo: undo, action: String(localized: "Fix Winding")) { $0 = $0.applying(fix) }
        checkGarment()
    }
}

/// What the garment check found, each problem with its fix. Opened by Check Garment, or by Train when the check finds
/// something.
struct GarmentCheckSheet: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.dismiss) private var dismiss
    @Environment(\.undoManager) private var undoManager

    var body: some View {
        let run = studio.currentGarmentCheck
        VStack(alignment: .leading, spacing: 0) {
            SheetHeader(symbol: "stethoscope", title: "Check Garment",
                        subtitle: run.map { Text(verbatim: $0.projectName) } ?? Text("Checks the project before training"))
            Form {
                if let run {
                    Section { GarmentCheckStatus(run: run) }
                    if let result = run.result {
                        if !result.issues.isEmpty {
                            Section("Findings") {
                                ForEach(result.issues) { issue in
                                    IssueRow(issue: issue) { fix in studio.applyFix(fix, undo: undoManager) }
                                }
                            }
                        }
                        if let report = result.dryRun { DryRunSection(report: report) }
                    }
                } else {
                    Section {
                        ContentUnavailableView {
                            Label("Not Checked Yet", systemImage: "stethoscope")
                        } description: {
                            Text("The check validates the project, the body's winding, the scale and where the garment sits, then prepares real training batches on the CPU.")
                        }
                    }
                }
            }
            .formStyle(.grouped)
            .scrollContentBackground(.hidden)

            HStack(spacing: Theme.Space.small) {
                Button { studio.checkGarment() } label: { Label("Check Again", systemImage: "arrow.clockwise") }
                    .disabled(run?.phase == .running || studio.current == nil)
                Spacer()
                Button("Close", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button(run?.isClean == false ? "Train Anyway" : "Train") {
                    studio.startTraining(); dismiss()
                }
                .glassButton(prominent: true)
                .keyboardShortcut(.defaultAction)
                .disabled(!(run?.result?.canTrain ?? false) || (studio.isTraining && studio.trainingDocument == studio.selection))
                .help(run?.result?.canTrain == false ? "Fix the errors first" : "Train neural cloth for this garment")
            }
            .controlSize(.large)
            .padding(Theme.Space.large)
        }
        .frame(minWidth: 520, idealWidth: Theme.Size.sheetWidth, maxWidth: 720, minHeight: 420, idealHeight: 600)
        .onAppear { if studio.currentGarmentCheck == nil { studio.checkGarment() } }
    }
}

/// The large status line at the top of the check.
private struct GarmentCheckStatus: View {
    let run: GarmentCheckRun
    var body: some View {
        HStack(spacing: Theme.Space.medium) {
            switch run.phase {
            case .running:
                ProgressView().controlSize(.small)
                VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                    Text("Checking…").font(.headline)
                    Text("Preparing training batches on the CPU, as the trainer will").font(.callout).foregroundStyle(.secondary)
                }
            case .finished:
                let r = run.result
                let errors = r?.issues.filter { $0.severity == .error }.count ?? 0
                let warnings = r?.issues.filter { $0.severity == .warning }.count ?? 0
                Image(systemName: errors > 0 ? "xmark.octagon.fill" : warnings > 0 ? "exclamationmark.triangle.fill" : "checkmark.seal.fill")
                    .font(.title2)
                    .foregroundStyle(errors > 0 ? Theme.bad : warnings > 0 ? Theme.caution : Theme.good)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                    Text(errors > 0 ? "Fix before training" : warnings > 0 ? "Ready, with warnings" : "Ready to train").font(.headline)
                    Group {
                        if errors > 0 { Text("^[\(errors) problem](inflect: true) would spoil training.") }
                        else if warnings > 0 { Text("^[\(warnings) finding](inflect: true) worth reading first.") }
                        else { Text("No problems found.") }
                    }
                    .font(.callout).foregroundStyle(.secondary)
                }
            }
            Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
    }
}

private struct IssueRow: View {
    let issue: GarmentCheck.Issue
    let apply: (GarmentCheck.Fix) -> Void

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: Theme.Space.medium) {
            Image(systemName: symbol).foregroundStyle(color).frame(width: 18).accessibilityLabel(severityLabel)
            VStack(alignment: .leading, spacing: Theme.Space.tight) {
                let text = GarmentCheckText.localized(issue)
                Text(text.title).font(.headline)
                Text(text.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Label { Text(text.remedy) } icon: { Image(systemName: "wrench.and.screwdriver") }
                    .font(.callout).fixedSize(horizontal: false, vertical: true)
                if let fix = issue.fix {
                    Button { apply(fix) } label: { Label("Fix Winding", systemImage: "arrow.triangle.2.circlepath") }
                        .glassButton().controlSize(.small)
                        .padding(.top, Theme.Space.tight)
                        .help("Rewind the triangles as described; Undo puts them back")
                }
            }
        }
        .padding(.vertical, Theme.Space.tight)
    }

    private var symbol: String {
        switch issue.severity {
        case .error: "xmark.octagon.fill"
        case .warning: "exclamationmark.triangle.fill"
        case .info: "info.circle.fill"
        }
    }
    private var color: Color {
        switch issue.severity {
        case .error: Theme.bad
        case .warning: Theme.caution
        case .info: .secondary
        }
    }
    private var severityLabel: String {
        switch issue.severity {
        case .error: String(localized: "Error")
        case .warning: String(localized: "Warning")
        case .info: String(localized: "Note")
        }
    }
}

/// The dry run's numbers, folded away by default.
private struct DryRunSection: View {
    let report: NeuralClothDryRun.Report
    @State private var expanded = false

    var body: some View {
        Section {
            DisclosureGroup("Dry run details", isExpanded: $expanded) {
                LabeledContent("Garment", value: String(localized: "\(report.garmentVertices.formatted()) vertices · \(report.garmentTriangles.formatted()) triangles"))
                LabeledContent("Motion", value: String(localized: "\(report.sequences.formatted()) motions · \(report.frames.formatted()) frames"))
                LabeledContent("Network", value: String(localized: "\(report.trainableParameters.formatted()) parameters · \(report.featureSize) inputs"))
                LabeledContent("Batch preparation") {
                    Text(Duration.seconds(report.batchSeconds.max() ?? 0).formatted(.units(allowed: [.seconds, .milliseconds], width: .narrow)))
                        .monospacedDigit()
                }
                LabeledContent("Fed to the GPU per step") {
                    Text(Measurement(value: Double(report.feedBytesPerStep), unit: UnitInformationStorage.bytes)
                        .formatted(.byteCount(style: .memory))).monospacedDigit()
                }
                if let skinned = report.skinned["total"], let initial = report.initial["total"] {
                    LabeledContent("Energy: skinned, step 0") {
                        Text(verbatim: "\(ResultsView.energy(skinned)) · \(ResultsView.energy(initial))").monospacedDigit()
                    }
                }
            }
        } footer: {
            Text("The dry run builds the training inputs exactly as the trainer does, without the GPU.")
        }
    }
}

/// The header every sheet shares: symbol, title and a line under it.
struct SheetHeader: View {
    let symbol: String
    let title: LocalizedStringKey
    let subtitle: Text

    var body: some View {
        HStack(spacing: Theme.Space.regular) {
            Image(systemName: symbol)
                .font(.system(size: Theme.Size.sheetIcon, weight: .light))
                .symbolRenderingMode(.hierarchical)
                .foregroundStyle(.tint)
                .frame(width: 40)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                Text(title).font(.title2.weight(.semibold))
                subtitle.font(.callout).foregroundStyle(.secondary).lineLimit(2)
            }
            Spacer(minLength: 0)
        }
        .padding([.horizontal, .top], Theme.Space.large)
        .padding(.bottom, Theme.Space.small)
    }
}
