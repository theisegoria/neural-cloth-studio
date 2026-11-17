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
            VStack(spacing: 14) {
                HStack(alignment: .top) {
                    if !studio.notes.isEmpty { NotesBanner() }
                    Spacer(minLength: 12)
                    ViewportControls(state: viewport)
                }
                Spacer(minLength: 0)
                HStack(alignment: .bottom, spacing: 14) {
                    TrainingPanel(expanded: $panelExpanded)
                    Spacer(minLength: 0)
                }
                TransportBar()
                EnergyTimelineStrip()
            }
            .padding(18)
            if studio.isImporting { ProgressView("Building project…").padding(24).glassEffect(.regular, in: .rect(cornerRadius: 20)) }
        }
        .onChange(of: studio.previewShape, initial: true) { _, shape in viewport.shapeIndex = shape }
        .task { await scriptedSnapshot() }
        .navigationTitle(doc?.project.name ?? "")
        .navigationSubtitle(subtitle(doc))
        .sheet(isPresented: $studio.showQualification) { QualificationSheet() }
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
                    Button { studio.stopTraining() } label: { Label("Stop", systemImage: "stop.fill") }
                        .help("Stop training and keep the model so far (⌘.)")
                } else {
                    Button { studio.startTraining() } label: { Label("Train", systemImage: "brain") }
                        .buttonStyle(.glassProminent)
                        .disabled(doc == nil)
                        .help(studio.isTraining ? "Queue training for this garment (⌘R)" : "Train neural cloth for this garment (⌘R)")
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
                Button { studio.showQualification = true } label: { Label("Qualify", systemImage: "checkmark.shield") }
                    .disabled(doc == nil)
                    .help("Check the garment clears the body in every frame (⌥⌘K)")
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
                .buttonStyle(.glass)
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
                .glassEffect(.regular, in: .capsule)
                .glassEffectID("timeline", in: glass)

                Picker("Overlay", selection: $studio.heatMap) {
                    ForEach(HeatMap.allCases) { heat in Label { Text(verbatim: heat.title) } icon: { Image(systemName: heat.symbol) }.tag(heat) }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .fixedSize()
                .padding(.horizontal, 10).padding(.vertical, 6)
                .glassEffect(.regular, in: .capsule)
                .accessibilityLabel("Overlay")
                .help("Colour the garment by stretch or by contact with the body (⌥⌘1 to ⌥⌘3)")

                Toggle(isOn: $studio.showBody) { Image(systemName: "figure.arms.open").frame(width: 22, height: 22) }
                    .toggleStyle(.button)
                    .buttonStyle(.glass)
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
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .center, spacing: 10) {
                Image(systemName: mine ? "brain" : doc?.model == nil ? "brain" : "checkmark.seal.fill")
                    .font(.title3)
                    .foregroundStyle(doc?.model != nil && !mine ? AnyShapeStyle(.green) : AnyShapeStyle(.tint))
                    .symbolEffect(.pulse, isActive: mine)
                VStack(alignment: .leading, spacing: 1) {
                    Text(title(doc, mine: mine)).font(.headline)
                    Text(status(doc, mine: mine)).font(.callout).foregroundStyle(.secondary).lineLimit(1)
                }
                Spacer(minLength: 12)
                Button { withAnimation(.smooth) { expanded.toggle() } } label: {
                    Image(systemName: expanded ? "chevron.down" : "chevron.up").frame(width: 16, height: 16)
                }
                .buttonStyle(.glass).buttonBorderShape(.circle)
                .help(expanded ? "Collapse" : "Expand")
                .accessibilityLabel(expanded ? "Collapse training panel" : "Expand training panel")
            }
            if expanded {
                if mine || (!studio.history.isEmpty && doc?.model == nil && studio.trainingDocument == nil) {
                    TrainingProgressView()
                } else if let doc, doc.model != nil {
                    ResultsView(document: doc)
                } else if let doc {
                    UntrainedView(project: doc.project)
                }
            }
        }
        .padding(18)
        .frame(minWidth: 300, idealWidth: 470, maxWidth: 470, alignment: .leading)
        .glassEffect(.regular, in: .rect(cornerRadius: 26))
    }

    private func title(_ doc: StudioDocument?, mine: Bool) -> String {
        if mine { return studio.progress?.phase == .dynamics ? String(localized: "Training dynamics") : String(localized: "Training pose response") }
        if studio.isTraining { return String(localized: "Training another project") }
        return doc?.model == nil ? String(localized: "Not trained yet") : String(localized: "Neural cloth trained")
    }

    private func status(_ doc: StudioDocument?, mine: Bool) -> String {
        if mine, let p = studio.progress {
            let rate = p.stepsPerSecond.formatted(.number.precision(.fractionLength(0)))
            if let eta = studio.etaSeconds {
                let left = Duration.seconds(eta).formatted(.units(allowed: [.minutes, .seconds], width: .narrow))
                return String(localized: "\(rate) steps/s · \(left) left")
            }
            return String(localized: "\(rate) steps/s")
        }
        if mine { return String(localized: "Preparing frames…") }
        guard let doc else { return "" }
        if let e = doc.evaluation, e.skinned.total > 0 {
            let lower = (1 - e.neural.total / e.skinned.total).formatted(.percent.precision(.fractionLength(1)))
            return String(localized: "Garment energy \(lower) lower than skinning")
        }
        if doc.model != nil { return studio.isEvaluating ? String(localized: "Measuring against plain skinning…") : String(localized: "Ready to compare") }
        if studio.jobs.contains(where: { $0.documentID == doc.id && $0.state == .waiting }) { return String(localized: "Waiting in the training queue") }
        let t = doc.project.training
        return String(localized: "\((t.staticSteps + t.dynamicSteps).formatted()) steps · no simulation data needed")
    }
}

struct TrainingProgressView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        let t = studio.jobs.first { $0.id == studio.runningJob }?.project.training ?? studio.current?.project.training
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 10) {
                phaseBar("Pose response", phase: .statics, total: t?.staticSteps ?? 1, tint: .teal)
                phaseBar("Dynamics", phase: .dynamics, total: t?.dynamicSteps ?? 1, tint: .orange)
            }
            Chart(studio.history) { sample in
                LineMark(x: .value("Step", sample.step), y: .value("Energy (J)", sample.value))
                    .foregroundStyle(by: .value("Term", sample.term))
                    .interpolationMethod(.monotone)
            }
            .chartYScale(type: .symmetricLog)
            .chartForegroundStyleScale([String(localized: "Total"): Color.primary, String(localized: "Membrane"): .teal, String(localized: "Bending"): .purple,
                                        String(localized: "Collision"): .red, String(localized: "Inertia"): .orange,
                                        String(localized: "Validation"): .green])
            .chartLegend(position: .bottom, spacing: 8)
            .chartXAxisLabel(String(localized: "Step")).chartYAxisLabel(String(localized: "Energy per frame (J)"))
            .frame(height: 170)
            .overlay {
                if studio.history.isEmpty { Text("Physics energies appear here as the network learns.").font(.callout).foregroundStyle(.secondary) }
            }
        }
    }

    private func phaseBar(_ title: LocalizedStringKey, phase: TrainingPhase, total: Int, tint: Color) -> some View {
        let p = studio.progress
        let value: Double = p.map { $0.phase == phase ? Double($0.step) : ($0.phase == .dynamics && phase == .statics ? Double(total) : 0) } ?? 0
        return VStack(alignment: .leading, spacing: 4) {
            ProgressView(value: min(value, Double(max(total, 1))), total: Double(max(total, 1))).tint(tint)
            HStack(spacing: 4) {
                Text(title)
                Text(verbatim: "· \(Int(value).formatted()) / \(total.formatted())").monospacedDigit()
            }
            .font(.caption).foregroundStyle(.secondary)
        }
    }
}

struct UntrainedView: View {
    @Environment(StudioModel.self) private var studio
    let project: ClothProject

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(project.sequences.count == 1
                 ? "The network learns the garment's static drape, then its dynamics, by minimising stretch, bending, gravity, body collision and inertia over every frame of the motion."
                 : "The network learns the garment's static drape, then its dynamics, by minimising stretch, bending, gravity, body collision and inertia over every frame of \(project.sequences.count) motions.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Label("\(project.garment.vertices.count.formatted()) vertices", systemImage: "circle.grid.3x3")
                Label("\(project.sequences.reduce(0) { $0 + $1.frameCount }.formatted()) frames", systemImage: "film")
                Label("K = \(project.training.basisSize)", systemImage: "square.stack.3d.up")
            }
            .font(.caption).foregroundStyle(.secondary).labelStyle(.titleAndIcon)
            Button { studio.startTraining() } label: { Label("Train Neural Cloth", systemImage: "brain").frame(maxWidth: .infinity) }
                .buttonStyle(.glassProminent).controlSize(.large)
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
                    row("Body collision", e.skinned.collision, e.neural.collision)
                    Divider().gridCellUnsizedAxes(.horizontal)
                    row("Total", e.skinned.total, e.neural.total).fontWeight(.semibold)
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
                Button { studio.startTraining() } label: { Label("Retrain", systemImage: "arrow.clockwise") }
                    .disabled(studio.isTraining && studio.trainingDocument == document.id)
            }
            .buttonStyle(.glass)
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
        switch abs(j) {
        case 0: "0 J"
        case ..<0.01: String(format: "%.1f mJ", j * 1000)
        case ..<100: String(format: "%.2f J", j)
        default: "\(Int(j.rounded()).formatted()) J"
        }
    }
    static func change(_ a: Double, _ b: Double) -> String {
        guard a > 1e-9 else { return "" }
        let r = b / a - 1
        return abs(r) < 0.001 ? "—" : r.formatted(.percent.precision(.fractionLength(abs(r) < 0.1 ? 1 : 0)).sign(strategy: .always()))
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
        .glassEffect(.regular, in: .capsule)
        .transition(.move(edge: .top).combined(with: .opacity))
    }
}

extension Array { subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil } }
