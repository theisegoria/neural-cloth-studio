import Charts
import NeuralClothKit
import SwiftUI

struct ContentView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        NavigationSplitView {
            List(selection: $studio.selection) {
                Section("Projects") {
                    ForEach(studio.documents) { doc in
                        ProjectRow(document: doc).tag(doc.id)
                    }
                }
            }
            .navigationSplitViewColumnWidth(min: 220, ideal: 260)
            .safeAreaInset(edge: .bottom) {
                Button { studio.addDemo() } label: { Label("Demo Sleeve", systemImage: "sparkles") }
                    .buttonStyle(.glass)
                    .padding(12)
            }
        } detail: {
            if studio.current != nil {
                Workspace()
            } else {
                ContentUnavailableView("No Project", systemImage: "tshirt", description: Text("Open a .nclothproject or start from the demo sleeve."))
            }
        }
        .alert("Neural Cloth Studio", isPresented: Binding(get: { studio.errorMessage != nil }, set: { if !$0 { studio.errorMessage = nil } })) {
            Button("OK", role: .cancel) {}
        } message: { Text(studio.errorMessage ?? "") }
        .task {
            // Scriptable launch for demos and screenshots:
            //   open "Neural Cloth Studio.app" --args -NCSDemoOnLaunch YES -NCSTrainOnLaunch YES
            let defaults = UserDefaults.standard
            guard studio.documents.isEmpty, defaults.bool(forKey: "NCSDemoOnLaunch") else { return }
            studio.addDemo()
            if defaults.bool(forKey: "NCSTrainOnLaunch") { studio.startTraining() }
        }
    }
}

struct ProjectRow: View {
    let document: StudioDocument
    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: document.model == nil ? "tshirt" : "tshirt.fill")
                .font(.title3).foregroundStyle(.tint).frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                Text(document.project.name).font(.headline)
                Text("\(document.project.garment.vertices.count.formatted()) vertices · \(document.model == nil ? "untrained" : "trained")")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 4)
    }
}

/// Full-bleed viewport with floating Liquid Glass controls.
struct Workspace: View {
    @Environment(StudioModel.self) private var studio
    @Namespace private var glass

    var body: some View {
        ZStack {
            LinearGradient(colors: [Color(white: 0.11), Color(red: 0.06, green: 0.09, blue: 0.13)], startPoint: .top, endPoint: .bottom)
                .ignoresSafeArea()
            ClothViewport().ignoresSafeArea()
            VStack(spacing: 16) {
                PlaybackBar(namespace: glass)
                Spacer()
                HStack(alignment: .bottom, spacing: 16) {
                    TrainingCard()
                    Spacer(minLength: 0)
                }
            }
            .padding(20)
            HStack {
                Spacer()
                InspectorCard().frame(width: 300)
            }
            .padding(.trailing, 20).padding(.top, 84).padding(.bottom, 20)
        }
        .task(id: studio.selection) { await playLoop() }
    }

    private func playLoop() async {
        while !Task.isCancelled {
            let fps = Double(studio.current?.project.sequences[safe: studio.sequenceIndex]?.framesPerSecond ?? 30)
            try? await Task.sleep(for: .seconds(1 / max(fps, 1)))
            studio.advance()
        }
    }
}

struct PlaybackBar: View {
    @Environment(StudioModel.self) private var studio
    let namespace: Namespace.ID

    var body: some View {
        @Bindable var studio = studio
        let sequences = studio.current?.project.sequences ?? []
        let frames = sequences[safe: studio.sequenceIndex]?.frameCount ?? 1
        GlassEffectContainer(spacing: 12) {
            HStack(spacing: 12) {
                Button { studio.isPlaying.toggle() } label: {
                    Image(systemName: studio.isPlaying ? "pause.fill" : "play.fill").frame(width: 20)
                }
                .buttonStyle(.glass)
                .glassEffectUnion(id: "transport", namespace: namespace)

                Menu {
                    ForEach(sequences.indices, id: \.self) { i in
                        Button(sequences[i].name) { studio.sequenceIndex = i; studio.frame = 0 }
                    }
                } label: { Label(sequences[safe: studio.sequenceIndex]?.name ?? "Sequence", systemImage: "figure.walk") }
                .menuStyle(.button).buttonStyle(.glass)
                .glassEffectUnion(id: "transport", namespace: namespace)

                HStack(spacing: 10) {
                    Slider(value: Binding(get: { Double(studio.frame) }, set: { studio.frame = Int($0) }), in: 0...Double(max(frames - 1, 1)))
                        .frame(width: 260)
                    Text("\(studio.frame + 1) / \(frames)").font(.caption.monospacedDigit()).foregroundStyle(.secondary).frame(width: 64)
                }
                .padding(.horizontal, 14).padding(.vertical, 8)
                .glassEffect(.regular, in: .capsule)

                Picker("Garment", selection: $studio.showNeural) {
                    Text("Skinned").tag(false)
                    Text("Neural").tag(true)
                }
                .pickerStyle(.segmented).frame(width: 170)
                .disabled(studio.current?.model == nil)
                .padding(.horizontal, 10).padding(.vertical, 6)
                .glassEffect(.regular, in: .capsule)

                Toggle(isOn: $studio.showBody) { Image(systemName: "figure.stand") }
                    .toggleStyle(.button).buttonStyle(.glass)
            }
        }
    }
}

struct InspectorCard: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        let doc = studio.current
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Text("Garment").font(.title3.bold())
                if let doc {
                    material(doc)
                    Divider().opacity(0.4)
                    network(doc)
                }
            }
            .padding(20)
        }
        .scrollIndicators(.hidden)
        .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 26, style: .continuous))
        .disabled(studio.isTraining)
    }

    private func material(_ doc: StudioDocument) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Material", systemImage: "square.stack.3d.down.forward").font(.headline)
            slider("Areal density", value: doc.project.material.arealDensity, range: 0.05...0.8, unit: "kg/m²") { v in update { $0.material.arealDensity = v } }
            slider("Stretch stiffness", value: doc.project.material.stretchStiffness, range: 200...20_000, unit: "N/m") { v in update { $0.material.stretchStiffness = v } }
            slider("Bending stiffness", value: doc.project.material.bendingStiffness * 1e5, range: 0.1...50, unit: "×10⁻⁵ N·m") { v in update { $0.material.bendingStiffness = v / 1e5 } }
            slider("Collision margin", value: doc.project.material.collisionMargin * 1000, range: 0.5...10, unit: "mm") { v in update { $0.material.collisionMargin = v / 1000 } }
        }
    }

    private func network(_ doc: StudioDocument) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Network", systemImage: "point.3.connected.trianglepath.dotted").font(.headline)
            stepper("Basis size", value: doc.project.training.basisSize, range: 8...256, step: 8) { v in update { $0.training.basisSize = v } }
            stepper("Static steps", value: doc.project.training.staticSteps, range: 0...200_000, step: 1000) { v in update { $0.training.staticSteps = v } }
            stepper("Dynamic steps", value: doc.project.training.dynamicSteps, range: 0...200_000, step: 1000) { v in update { $0.training.dynamicSteps = v } }
            stepper("Window", value: doc.project.training.window, range: 3...32, step: 1) { v in update { $0.training.window = v } }
            Text("Drivers: \(doc.project.training.driverJoints.joined(separator: ", "))").font(.caption).foregroundStyle(.secondary)
        }
    }

    private func update(_ change: (inout ClothProject) -> Void) {
        guard var doc = studio.current else { return }
        change(&doc.project); doc.model = nil; studio.current = doc
    }
    private func slider(_ title: String, value: Float, range: ClosedRange<Float>, unit: String, set: @escaping @MainActor (Float) -> Void) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack { Text(title); Spacer(); Text("\(value, specifier: "%.3g") \(unit)").foregroundStyle(.secondary).monospacedDigit() }.font(.callout)
            Slider(value: Binding(get: { value }, set: { v in MainActor.assumeIsolated { set(v) } }), in: range)
        }
    }
    private func stepper(_ title: String, value: Int, range: ClosedRange<Int>, step: Int, set: @escaping @MainActor (Int) -> Void) -> some View {
        Stepper(value: Binding(get: { value }, set: { v in MainActor.assumeIsolated { set(v) } }), in: range, step: step) {
            HStack { Text(title); Spacer(); Text(value.formatted()).foregroundStyle(.secondary).monospacedDigit() }.font(.callout)
        }
    }
}

struct TrainingCard: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Training").font(.title3.bold())
                    Text(status).font(.callout).foregroundStyle(.secondary)
                }
                Spacer()
                if studio.isTraining {
                    Button(role: .destructive) { studio.stopTraining() } label: { Label("Stop", systemImage: "stop.fill") }
                        .buttonStyle(.glass)
                } else {
                    Button { studio.startTraining() } label: { Label("Train", systemImage: "brain.head.profile") }
                        .buttonStyle(.glassProminent)
                        .disabled(studio.current == nil)
                }
            }
            if let p = studio.progress {
                ProgressView(value: Double(p.step), total: Double(max(p.phaseSteps, 1))) {
                    Text(p.phase == .statics ? "Static pose response" : "Dynamics (inertia)").font(.caption)
                }
                .tint(p.phase == .statics ? .teal : .orange)
            }
            Chart(studio.history) { sample in
                LineMark(x: .value("Step", sample.step), y: .value("Energy (J)", sample.value))
                    .foregroundStyle(by: .value("Term", sample.term))
                    .interpolationMethod(.monotone)
            }
            .chartYScale(type: .symmetricLog)
            .chartLegend(position: .bottom, spacing: 8)
            .frame(height: 170)
            .overlay {
                if studio.history.isEmpty {
                    Text("Physics energies appear here while training.").font(.callout).foregroundStyle(.secondary)
                }
            }
        }
        .padding(20)
        .frame(width: 560)
        .glassEffect(.regular, in: RoundedRectangle(cornerRadius: 26, style: .continuous))
    }

    private var status: String {
        if let p = studio.progress {
            return String(format: "Step %d of %d · %.1f steps/s · loss %.4g J", p.step, p.phaseSteps, p.stepsPerSecond, p.loss)
        }
        return studio.current?.model == nil ? "Unsupervised: physics energies, no simulation data." : "Trained model ready. Compare Skinned and Neural."
    }
}

extension Array { subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil } }
