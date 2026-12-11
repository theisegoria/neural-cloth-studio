import Charts
import NeuralClothKit
import SwiftUI

/// The open project: a full-bleed viewport under floating Liquid Glass controls, the
/// inspector on the trailing edge and the training panel in the corner.
struct Workspace: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.openWindow) private var openWindow
    @AppStorage("NCSTrainingPanelExpanded") private var panelExpanded = true
    @State private var viewport = ViewportState()

    var body: some View {
        @Bindable var studio = studio
        let doc = studio.current
        ZStack {
            StudioBackdrop()
            ClothViewport(state: viewport)
                .ignoresSafeArea()
            VStack(spacing: Theme.Space.medium) {
                HStack(alignment: .top) {
                    if !studio.notes.isEmpty { NotesBanner() }
                    Spacer(minLength: 12)
                    ViewportControls(state: viewport)
                }
                Spacer(minLength: 0)
                HStack(alignment: .bottom, spacing: Theme.Space.medium) {
                    TrainingPanel(expanded: $panelExpanded)
                    Spacer(minLength: 0)
                }
                TransportBar()
                EnergyTimelineStrip()
            }
            .padding(Theme.Space.regular)
            .onStage()
            if studio.isImporting { ProgressView("Building project…").padding(24).glassSurface(.rect(cornerRadius: Theme.Radius.card)) }
        }
        .onChange(of: studio.previewShape, initial: true) { _, shape in viewport.shapeIndex = shape }
        .task { await scriptedSnapshot() }
        .navigationTitle(doc?.project.name ?? "")
        .navigationSubtitle(subtitle(doc))
        .sheet(isPresented: $studio.showQualification) { QualificationSheet() }
        .sheet(isPresented: $studio.showGarmentCheck) { GarmentCheckSheet() }
        .inspector(isPresented: $studio.showInspector) {
            InspectorView().inspectorColumnWidth(min: 290, ideal: 320, max: 420)
        }
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker("Garment", selection: $studio.showNeural) {
                    Label("Skinned", systemImage: "figure.stand").tag(false)
                    Label("Neural", systemImage: "sparkles").tag(true)
                }
                .pickerStyle(.segmented)
                .labelStyle(.titleAndIcon)
                .disabled(doc?.model == nil)
                .accessibilityLabel("Garment")
                .help(doc?.model == nil ? "Train the garment to compare plain skinning with neural cloth" : "Compare plain skinning with neural cloth (⌘1, ⌘2)")
            }
            ToolbarItemGroup(placement: .primaryAction) {
                if studio.isTraining && studio.trainingDocument == doc?.id {
                    Button { studio.pauseQueue() } label: { Label("Pause", systemImage: "pause.fill") }
                        .help("Pause training at the next step; Resume continues from the checkpoint")
                    Button { studio.stopTraining() } label: { Label("Stop", systemImage: "stop.fill") }
                        .help("Stop training and keep the model so far (⌘.)")
                } else if studio.isCheckingBeforeTraining {
                    Button {} label: { Label("Checking…", systemImage: "stethoscope") }
                        .disabled(true)
                        .help("Checking the garment before training")
                } else {
                    Button { studio.requestTraining() } label: { Label("Train", systemImage: "brain") }
                        .glassButton(prominent: true)
                        .disabled(doc == nil)
                        .help(studio.isTraining ? "Queue training for this garment (⌘R)" : "Check the garment, then train neural cloth for it (⌘R)")
                }
                Button { openWindow(id: StudioWindows.queue) } label: { Label("Queue", systemImage: "list.number") }
                    .badge(studio.jobs.filter { $0.state == .waiting || $0.state == .running }.count)
                    .help("Show the training queue (⇧⌘T)")
            }
            ToolbarSpacer(.fixed, placement: .primaryAction)
            ToolbarItemGroup(placement: .primaryAction) {
                Menu {
                    Button("Save Project…") { OpenPanels.save(studio) }
                    Divider()
                    Button("Export glTF…") { OpenPanels.exportGLTF(studio) }
                    Button("Export Model…") { OpenPanels.exportModel(studio) }.disabled(doc?.model == nil)
                    Divider()
                    Button("Export Image…") { ViewportExportPanels.image(studio, viewport) }
                    Button("Export Playback Clip…") { ViewportExportPanels.clip(studio, viewport, motion: .playback()) }
                    Button("Export Turntable Clip…") { ViewportExportPanels.clip(studio, viewport, motion: .turntable()) }
                } label: { Label("Export", systemImage: "square.and.arrow.up") }
                .help("Save the project or export the result")
                Menu {
                    Button { studio.checkGarment() } label: { Label("Check Garment…", systemImage: "stethoscope") }
                    Button { studio.showQualification = true } label: { Label("Qualify Inputs…", systemImage: "checkmark.shield") }
                } label: { Label("Check", systemImage: "stethoscope") }
                    .disabled(doc == nil)
                    .help("Check the garment before training (⇧⌘K), or qualify its clearance in every frame (⌥⌘K)")
                Button { studio.showInspector.toggle() } label: { Label("Inspector", systemImage: "sidebar.trailing") }
                    .help("Show or hide the inspector (⌥⌘I)")
            }
        }
        .task(id: studio.selection) { await playLoop() }
    }

    /// Scripted offscreen snapshot for review without bringing the window forward:
    ///   -NCSSnapshot /path/out.png [-NCSSnapshotDelay 4] [-NCSSnapshotCompare ghost|sideBySide]
    ///   [-NCSSnapshotDisplay wireframe|shadedWireframe] [-NCSSnapshotPreset front|back|left|right|threeQuarter|top]
    private func scriptedSnapshot() async {
        let d = UserDefaults.standard
        guard let path = d.string(forKey: "NCSSnapshot") else { return }
        if let c = d.string(forKey: "NCSSnapshotCompare") { viewport.compare = ViewportState.CompareMode(rawValue: c) ?? .off }
        if let m = d.string(forKey: "NCSSnapshotDisplay") { viewport.display = ViewportState.GarmentDisplay(rawValue: m) ?? .shaded }
        if let p = d.string(forKey: "NCSSnapshotPreset"), let preset = ViewportState.CameraPreset(rawValue: p) { viewport.apply(preset) }
        try? await Task.sleep(for: .seconds(max(d.double(forKey: "NCSSnapshotDelay"), 4)))
        do { try await ViewportCapture.savePNG(studio: studio, state: viewport, to: URL(fileURLWithPath: path), width: 1600, height: 1000) }
        catch { studio.errorMessage = "Snapshot failed: \(error)" }
    }

    private func subtitle(_ doc: StudioDocument?) -> String {
        guard let doc else { return "" }
        return doc.isEdited ? String(localized: "\(doc.source) — Edited") : doc.source
    }

    private func playLoop() async {
        while !Task.isCancelled {
            let fps = Double(studio.current?.project.sequences[safe: studio.sequenceIndex]?.framesPerSecond ?? 30)
            try? await Task.sleep(for: .seconds(1 / max(fps, 1)))
            studio.advance()
        }
    }
}

// MARK: Transport

struct TransportBar: View {
    @Environment(StudioModel.self) private var studio
    @Namespace private var glass

    var body: some View {
        @Bindable var studio = studio
        let sequences = studio.current?.project.sequences ?? []
        let frames = sequences[safe: studio.sequenceIndex]?.frameCount ?? 1
        GlassEffectContainer(spacing: 10) {
            HStack(spacing: 10) {
                Button { studio.isPlaying.toggle() } label: {
                    Image(systemName: studio.isPlaying ? "pause.fill" : "play.fill").frame(width: 22, height: 22)
                }
                .glassButton()
                .buttonBorderShape(.circle)
                .keyboardShortcut(.space, modifiers: [])
                .help(studio.isPlaying ? "Pause (Space)" : "Play (Space)")
                .accessibilityLabel(studio.isPlaying ? "Pause" : "Play")

                HStack(spacing: 12) {
                    Menu {
                        ForEach(sequences.indices, id: \.self) { i in
                            Button { studio.selectSequence(i) } label: { Text(verbatim: sequences[i].name) }
                        }
                    } label: {
                        Label { Text(verbatim: sequences[safe: studio.sequenceIndex]?.name ?? String(localized: "Motion")) } icon: { Image(systemName: "figure.walk.motion") }
                            .lineLimit(1)
                    }
                    .menuStyle(.button).buttonStyle(.borderless)
                    .frame(maxWidth: 170)
                    .accessibilityLabel("Motion")
                    .help("Choose the motion (⌘[ and ⌘] step through them)")
                    Slider(value: Binding(get: { Double(studio.frame) }, set: { studio.frame = Int($0) }),
                           in: 0...Double(max(frames - 1, 1)))
                        .frame(minWidth: 100, maxWidth: 320)
                        .layoutPriority(-1)
                        .accessibilityLabel("Frame")
                        .accessibilityValue(Text("\(studio.frame + 1) of \(frames)"))
                        .help("Scrub the motion (⌥⌘← and ⌥⌘→ step one frame)")
                    Text("\(studio.frame + 1) / \(frames)")
                        .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                        .frame(minWidth: 56, idealWidth: 70, maxWidth: 90, alignment: .trailing)
                        .accessibilityHidden(true)
                }
                .padding(.horizontal, 16).padding(.vertical, 9)
                .glassSurface(.capsule)
                .glassEffectID("timeline", in: glass)

                Picker("Overlay", selection: $studio.heatMap) {
                    ForEach(HeatMap.allCases) { heat in Label { Text(verbatim: heat.title) } icon: { Image(systemName: heat.symbol) }.tag(heat) }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .fixedSize()
                .padding(.horizontal, 10).padding(.vertical, 6)
                .glassSurface(.capsule)
                .accessibilityLabel("Overlay")
                .help("Colour the garment by stretch or by contact with the body (⌥⌘1 to ⌥⌘3)")

                Toggle(isOn: $studio.showBody) { Image(systemName: "figure.arms.open").frame(width: 22, height: 22) }
                    .toggleStyle(.button)
                    .glassButton()
                    .buttonBorderShape(.circle)
                    .accessibilityLabel("Show body")
                    .help("Show the body (⌘B)")
            }
        }
        .frame(maxWidth: .infinity)
    }
}

// MARK: Training and results

struct TrainingPanel: View {
    @Environment(StudioModel.self) private var studio
    @Binding var expanded: Bool

    var body: some View {
        let doc = studio.current
        let mine = studio.isTraining && studio.trainingDocument == doc?.id
        let paused = doc.flatMap { d in studio.jobs.first { $0.documentID == d.id && $0.state == .paused } }
        VStack(alignment: .leading, spacing: Theme.Space.regular) {
            HStack(alignment: .center, spacing: Theme.Space.medium) {
                Image(systemName: symbol(doc, mine: mine, paused: paused != nil))
                    .font(.title3)
                    .symbolRenderingMode(.hierarchical)
                    .foregroundStyle(doc?.model != nil && !mine && paused == nil ? AnyShapeStyle(Theme.good) : AnyShapeStyle(.tint))
                    .symbolEffect(.pulse, isActive: mine || studio.isCheckingBeforeTraining)
                    .frame(width: Theme.Size.rowIcon)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                    Text(title(doc, mine: mine, paused: paused)).font(.headline)
                    Text(status(doc, mine: mine, paused: paused)).font(.callout).foregroundStyle(.secondary).lineLimit(1).monospacedDigit()
                }
                Spacer(minLength: Theme.Space.medium)
                Button { withThemeAnimation { expanded.toggle() } } label: {
                    Image(systemName: expanded ? "chevron.down" : "chevron.up").frame(width: 16, height: 16)
                }
                .glassButton().buttonBorderShape(.circle)
                .help(expanded ? "Collapse" : "Expand")
                .accessibilityLabel(expanded ? "Collapse training panel" : "Expand training panel")
            }
            .accessibilityElement(children: .contain)
            if expanded {
                Group {
                    if mine {
                        TrainingProgressView()
                    } else if let paused {
                        PausedView(job: paused)
                    } else if studio.isCheckingBeforeTraining {
                        CheckingView()
                    } else if let doc, doc.model != nil {
                        ResultsView(document: doc)
                    } else if let doc {
                        UntrainedView(project: doc.project)
                    }
                }
                .transition(.opacity)
            }
        }
        .padding(Theme.Space.regular + Theme.Space.tight)
        .frame(minWidth: 300, idealWidth: Theme.Size.trainingPanelWidth, maxWidth: Theme.Size.trainingPanelWidth, alignment: .leading)
        .glassSurface(.rect(cornerRadius: Theme.Radius.panel))
    }

    private func symbol(_ doc: StudioDocument?, mine: Bool, paused: Bool) -> String {
        if paused { return "pause.circle.fill" }
        if studio.isCheckingBeforeTraining { return "stethoscope" }
        return mine || doc?.model == nil ? "brain" : "checkmark.seal.fill"
    }

    private func title(_ doc: StudioDocument?, mine: Bool, paused: TrainingJob?) -> String {
        if mine { return studio.progress?.phase == .dynamics ? String(localized: "Training dynamics") : String(localized: "Training pose response") }
        if paused != nil { return String(localized: "Training paused") }
        if studio.isCheckingBeforeTraining { return String(localized: "Checking the garment") }
        if studio.isTraining { return String(localized: "Training another project") }
        return doc?.model == nil ? String(localized: "Not trained yet") : String(localized: "Neural cloth trained")
    }

    private func status(_ doc: StudioDocument?, mine: Bool, paused: TrainingJob?) -> String {
        if mine, let p = studio.progress {
            let rate = p.stepsPerSecond.formatted(.number.precision(.fractionLength(0)))
            if let eta = studio.etaSeconds { return String(localized: "\(rate) steps/s · \(DurationText.short(eta)) left") }
            return String(localized: "\(rate) steps/s")
        }
        if mine { return String(localized: "Preparing frames…") }
        if let paused {
            return String(localized: "\(paused.stepsDone.formatted()) of \(paused.totalSteps.formatted()) steps · checkpoint saved")
        }
        if studio.isCheckingBeforeTraining { return String(localized: "Preparing training batches on the CPU…") }
        guard let doc else { return "" }
        if let e = doc.evaluation, e.skinned.total > 0 {
            let ratio = e.skinned.total / max(e.neural.total, 1e-12)
            if ratio >= 10 {
                // "99.96% lower" reads as "100%": say how many times lower instead.
                return String(localized: "Garment energy \(ratio.formatted(.number.precision(.fractionLength(0)))) times lower than skinning")
            }
            let lower = (1 - e.neural.total / e.skinned.total).formatted(.percent.precision(.fractionLength(1)))
            return String(localized: "Garment energy \(lower) lower than skinning")
        }
        if doc.model != nil { return studio.isEvaluating ? String(localized: "Measuring against plain skinning…") : String(localized: "Ready to compare") }
        if studio.jobs.contains(where: { $0.documentID == doc.id && $0.state == .waiting }) { return String(localized: "Waiting in the training queue") }
        let t = doc.project.training
        return String(localized: "\((t.staticSteps + t.dynamicSteps).formatted()) steps · no simulation data needed")
    }
}

/// Short durations for status lines: "4 min 10 s", "1 h 5 min".
enum DurationText {
    static func short(_ seconds: Double) -> String {
        Duration.seconds(max(seconds, 0)).formatted(.units(allowed: [.hours, .minutes, .seconds], width: .narrow, maximumUnitCount: 2))
    }
}

struct TrainingProgressView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        let job = studio.jobs.first { $0.id == studio.runningJob }
        let t = job?.project.training ?? studio.current?.project.training
        VStack(alignment: .leading, spacing: Theme.Space.medium) {
            HStack(spacing: Theme.Space.medium) {
                phaseBar("Pose response", phase: .statics, total: t?.staticSteps ?? 1, tint: Theme.Chart.pose)
                phaseBar("Dynamics", phase: .dynamics, total: t?.dynamicSteps ?? 1, tint: Theme.Chart.dynamics)
            }
            LossChart(history: studio.history)
            HStack(spacing: Theme.Space.small) {
                Button { studio.pauseQueue() } label: { Label("Pause", systemImage: "pause.fill") }
                    .help("Pause at the next step and keep the checkpoint; Resume continues exactly")
                Button { studio.stopTraining() } label: { Label("Stop", systemImage: "stop.fill") }
                    .help("Stop now and keep the model trained so far (⌘.)")
                Spacer(minLength: 0)
                QueueSummaryLabel()
            }
            .glassButton()
            .controlSize(.small)
        }
    }

    private func phaseBar(_ title: LocalizedStringKey, phase: TrainingPhase, total: Int, tint: Color) -> some View {
        let p = studio.progress
        let value: Double = p.map { $0.phase == phase ? Double($0.step) : ($0.phase == .dynamics && phase == .statics ? Double(total) : 0) } ?? 0
        return VStack(alignment: .leading, spacing: Theme.Space.tight) {
            ProgressView(value: min(value, Double(max(total, 1))), total: Double(max(total, 1))).tint(tint)
            HStack(spacing: Theme.Space.tight) {
                Text(title)
                Text(verbatim: "· \(Int(min(value, Double(total))).formatted()) / \(total.formatted())").monospacedDigit()
            }
            .font(.caption).foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Text(title))
        .accessibilityValue(Text("\(Int(value).formatted()) of \(total.formatted()) steps"))
    }
}

/// "2 more jobs · 14 min for the queue", when other jobs wait behind this one.
struct QueueSummaryLabel: View {
    @Environment(StudioModel.self) private var studio
    var body: some View {
        let summary = studio.queueSummary
        if summary.active > 1 {
            Label {
                Text(summary.eta.map { String(localized: "\(summary.active - 1) more · \(DurationText.short($0)) in all") }
                     ?? String(localized: "\(summary.active - 1) more in the queue"))
                    .monospacedDigit()
            } icon: { Image(systemName: "list.number") }
            .font(.caption).foregroundStyle(.secondary)
            .help("Jobs waiting in the training queue, and the time left for all of them")
        }
    }
}

/// The energies as the network learns: every term on one log scale, decimated so long runs stay quick to draw.
struct LossChart: View {
    let history: LossHistory
    var height: CGFloat = Theme.Size.chartHeight
    /// Short charts (the paused panel) drop the legend and axis titles and keep three ticks per axis.
    private var compact: Bool { height < 140 }

    var body: some View {
        let points = history.points(maxPerTerm: 160)
        let terms = history.terms
        Chart(points) { point in
            LineMark(x: .value("Step", point.step), y: .value("Energy (J)", point.value))
                .foregroundStyle(by: .value("Term", point.term.title))
                .interpolationMethod(.linear)
                .lineStyle(StrokeStyle(lineWidth: point.term == .total ? 2 : 1.25))
        }
        .chartYScale(type: .symmetricLog)
        .chartYAxis(compact ? .hidden : .automatic)
        .chartXAxis { AxisMarks(values: .automatic(desiredCount: compact ? 3 : 5)) }
        .chartXScale(domain: 0...max(history.lastStep ?? 1, 1))
        .chartForegroundStyleScale(domain: terms.map(\.title), range: terms.map(\.color))
        .chartLegend(compact ? .hidden : .visible)
        .chartLegend(position: .bottom, spacing: Theme.Space.small)
        .chartXAxisLabel(compact ? "" : String(localized: "Step")).chartYAxisLabel(compact ? "" : String(localized: "Energy per frame (J)"))
        .frame(height: height)
        .overlay {
            if history.isEmpty {
                Text("Physics energies appear here as the network learns.").font(.callout).foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Training energies")
        .accessibilityValue(accessibilitySummary)
    }

    private var accessibilitySummary: Text {
        guard let last = history.entries.last else { return Text("No reports yet") }
        let total = Double(last.progress.loss)
        return Text("Step \(last.step.formatted()), total \(ResultsView.energy(total)) per frame")
    }
}

/// A paused job: where it stopped and how to continue.
struct PausedView: View {
    @Environment(StudioModel.self) private var studio
    let job: TrainingJob

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.medium) {
            ProgressView(value: job.fraction)
                .accessibilityLabel("Training progress")
                .accessibilityValue(Text(job.fraction.formatted(.percent.precision(.fractionLength(0)))))
            if !job.history.isEmpty { LossChart(history: job.history, height: 120) }
            HStack(spacing: Theme.Space.small) {
                Button { studio.resumeQueue() } label: { Label("Resume", systemImage: "play.fill") }
                    .glassButton(prominent: true)
                    .help("Continue from the checkpoint, exactly where it stopped")
                Button(role: .destructive) { studio.cancel(job.id) } label: { Label("Cancel", systemImage: "xmark") }
                    .glassButton()
                    .help("Discard this run")
                Spacer(minLength: 0)
                if let eta = studio.eta(for: job) {
                    Text("About \(DurationText.short(eta)) to go").font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            }
            .controlSize(.regular)
        }
    }
}

/// The garment check running before training starts.
struct CheckingView: View {
    @Environment(StudioModel.self) private var studio
    var body: some View {
        HStack(spacing: Theme.Space.medium) {
            ProgressView().controlSize(.small)
            Text("Validating the project and preparing real training batches before the GPU starts.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }
}

struct UntrainedView: View {
    @Environment(StudioModel.self) private var studio
    let project: ClothProject

    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.medium) {
            Text(project.sequences.count == 1
                 ? "The network learns the garment's static drape, then its dynamics, by minimising stretch, bending, gravity, body collision and inertia over every frame of the motion."
                 : "The network learns the garment's static drape, then its dynamics, by minimising stretch, bending, gravity, body collision and inertia over every frame of \(project.sequences.count) motions.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: Theme.Space.medium) {
                Label("\(project.garment.vertices.count.formatted()) vertices", systemImage: "circle.grid.3x3")
                Label("\(project.sequences.reduce(0) { $0 + $1.frameCount }.formatted()) frames", systemImage: "film")
                Label("K = \(project.training.basisSize)", systemImage: "square.stack.3d.up")
            }
            .font(.caption).foregroundStyle(.secondary).labelStyle(.titleAndIcon).monospacedDigit()
            HStack(spacing: Theme.Space.small) {
                Button { studio.requestTraining() } label: { Label("Train Neural Cloth", systemImage: "brain").frame(maxWidth: .infinity) }
                    .glassButton(prominent: true)
                Button { studio.checkGarment() } label: { Label("Check", systemImage: "stethoscope") }
                    .glassButton()
                    .help("Check the garment without training (⇧⌘K)")
            }
            .controlSize(.large)
        }
    }
}

struct ResultsView: View {
    @Environment(StudioModel.self) private var studio
    let document: StudioDocument

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            if let e = document.evaluation {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 7) {
                    GridRow {
                        Text("Mean energy per frame").gridCellColumns(1)
                        Text("Skinned").gridColumnAlignment(.trailing)
                        Text("Neural").gridColumnAlignment(.trailing)
                        Text("").gridColumnAlignment(.trailing)
                    }
                    .font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                    row("Stretch", e.skinned.membrane, e.neural.membrane)
                    row("Bending", e.skinned.bending, e.neural.bending)
                    row("Gravity", e.skinned.gravity, e.neural.gravity)
                    row("Body collision", e.skinned.collision, e.neural.collision)
                    if document.model?.header.hasDynamics == true { row("Inertia", e.skinned.inertia, e.neural.inertia) }
                    if !document.project.pinned.isEmpty { row("Pinning", e.skinned.pinning, e.neural.pinning) }
                    Divider().gridCellUnsizedAxes(.horizontal)
                    row("Total", e.skinned.total, e.neural.total).fontWeight(.semibold)
                    if let validation = e.validation {
                        row("Held-out motions", validation.skinned.total, validation.neural.total)
                    }
                }
                Text("Over \(e.frames.formatted()) frames. Lower is closer to physical cloth.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("Measuring the trained garment against plain skinning…").font(.callout).foregroundStyle(.secondary)
                }
            }
            HStack(spacing: 8) {
                Button { studio.heatMap = .penetration } label: { Label("Show Contact", systemImage: "hand.raised") }
                Button { OpenPanels.exportGLTF(studio) } label: { Label("Export glTF", systemImage: "square.and.arrow.up") }
                Spacer(minLength: 0)
                Button { studio.requestTraining() } label: { Label("Retrain", systemImage: "arrow.clockwise") }
                    .disabled(studio.isTraining && studio.trainingDocument == document.id)
            }
            .glassButton()
            .padding(.top, 4)
        }
    }

    private func row(_ name: LocalizedStringKey, _ skinned: Double, _ neural: Double) -> some View {
        GridRow {
            Text(name)
            Text(verbatim: Self.energy(skinned)).monospacedDigit().foregroundStyle(.secondary)
            Text(verbatim: Self.energy(neural)).monospacedDigit()
            Text(verbatim: Self.change(skinned, neural)).monospacedDigit()
                .foregroundStyle(neural <= skinned ? Color.green : Color.orange)
        }
        .font(.callout)
    }

    static func energy(_ j: Double) -> String {
        guard j.isFinite else { return "—" }
        return switch abs(j) {
        case 0: "0 J"
        case ..<0.01: String(format: "%.1f mJ", j * 1000)
        case ..<100: String(format: "%.2f J", j)
        default: "\(j.formatted(.number.precision(.fractionLength(0)))) J"
        }
    }
    static func change(_ a: Double, _ b: Double) -> String {
        guard a.isFinite, b.isFinite, a > 1e-9 else { return "" }
        let r = b / a - 1
        // Near -100% the digits that matter are the last ones: -99.96%, not -100%.
        let digits = abs(r) < 0.1 ? 1 : (r < -0.99 ? 2 : 0)
        return abs(r) < 0.001 ? "—" : r.formatted(.percent.precision(.fractionLength(digits)).sign(strategy: .always()))
    }
}

struct NotesBanner: View {
    @Environment(StudioModel.self) private var studio
    @State private var showAll = false

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "info.circle.fill").foregroundStyle(.tint)
            Text(verbatim: studio.notes.first ?? "").lineLimit(1)
            if studio.notes.count > 1 {
                Button("\(studio.notes.count - 1) more") { showAll = true }
                    .buttonStyle(.link)
                    .popover(isPresented: $showAll) {
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Notes").font(.headline)
                            ForEach(studio.notes, id: \.self) { note in Label { Text(verbatim: note) } icon: { Image(systemName: "checkmark.circle") }.font(.callout) }
                        }
                        .padding(18).frame(width: 420, alignment: .leading)
                    }
            }
            Button { withAnimation(.smooth) { studio.notes = [] } } label: { Image(systemName: "xmark") }
                .buttonStyle(.borderless)
                .help("Dismiss")
                .accessibilityLabel("Dismiss")
        }
        .font(.callout)
        .padding(.horizontal, 16).padding(.vertical, 10)
        .glassSurface(.capsule)
        .transition(.move(edge: .top).combined(with: .opacity))
    }
}

extension Array { subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil } }
