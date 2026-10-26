import NeuralClothKit
import SwiftUI

/// Garment material, network and schedule settings for the current project.
struct InspectorView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        if let doc = studio.current {
            Form {
                garment(doc)
                fabric(doc)
                network(doc)
                schedule(doc)
                drivers(doc)
                motion(doc)
            }
            .formStyle(.grouped)
            .disabled(studio.isTraining)
        } else {
            ContentUnavailableView("No Project", systemImage: "tshirt")
        }
    }

    // MARK: Sections

    private func garment(_ doc: StudioDocument) -> some View {
        let p = doc.project
        let mass = p.garmentVertexMass().reduce(0, +)
        return Section("Garment") {
            LabeledContent("Vertices", value: p.garment.vertices.count.formatted())
            LabeledContent("Triangles", value: p.garment.triangles.count.formatted())
            LabeledContent("Mass", value: mass.formatted(.number.precision(.fractionLength(mass < 1 ? 3 : 2))) + " kg")
            LabeledContent("Pinned", value: p.pinned.isEmpty ? "None" : "\(p.pinned.count.formatted()) vertices")
            LabeledContent("Body", value: "\(p.body.vertices.count.formatted()) vertices · \(p.skeleton.count) joints")
        }
    }

    private func fabric(_ doc: StudioDocument) -> some View {
        let m = doc.project.material
        return Section {
            Picker("Fabric", selection: Binding(get: { FabricPreset.matching(m) }, set: { preset in
                guard let preset else { return }
                studio.update { project in
                    let margin = project.material.collisionMargin
                    project.material = preset.material
                    project.material.collisionMargin = margin
                }
            })) {
                ForEach(FabricPreset.allCases) { Text($0.title).tag(Optional($0)) }
                if FabricPreset.matching(m) == nil { Text("Custom").tag(FabricPreset?.none) }
            }
            slider("Areal density", value: m.arealDensity, in: 0.05...1.0, format: "%.2f kg/m²") { v in studio.update { $0.material.arealDensity = v } }
            slider("Stretch stiffness", value: m.stretchStiffness, in: 200...20_000, format: "%.0f N/m", logarithmic: true) { v in studio.update { $0.material.stretchStiffness = v } }
            slider("Bending stiffness", value: m.bendingStiffness * 1e5, in: 0.1...50, format: "%.2g ×10⁻⁵ N·m", logarithmic: true) { v in studio.update { $0.material.bendingStiffness = v / 1e5 } }
            slider("Collision margin", value: m.collisionMargin * 1000, in: 0.5...10, format: "%.1f mm") { v in studio.update { $0.material.collisionMargin = v / 1000 } }
        } header: {
            Text("Fabric")
        } footer: {
            Text("Changing the fabric or the network clears the trained model.")
        }
    }

    private func network(_ doc: StudioDocument) -> some View {
        let t = doc.project.training
        return Section("Network") {
            stepper("Blend shapes (K)", value: t.basisSize, in: 8...256, step: 8) { v in studio.update { $0.training.basisSize = v } }
            Picker("Pose MLP", selection: Binding(get: { t.staticHidden }, set: { v in studio.update { $0.training.staticHidden = v } })) {
                ForEach([[128, 128], [256, 256], [512, 512], [256, 256, 256]], id: \.self) { Text($0.map(String.init).joined(separator: " × ")).tag($0) }
                if ![[128, 128], [256, 256], [512, 512], [256, 256, 256]].contains(t.staticHidden) {
                    Text(t.staticHidden.map(String.init).joined(separator: " × ")).tag(t.staticHidden)
                }
            }
            Picker("Dynamics GRU", selection: Binding(get: { t.dynamicHidden }, set: { v in studio.update { $0.training.dynamicHidden = v } })) {
                ForEach(Array(Set([32, 64, 128, 256, t.dynamicHidden])).sorted(), id: \.self) { Text("\($0) units").tag($0) }
            }
            stepper("Window", value: t.window, in: 3...32, step: 1, unit: "frames") { v in studio.update { $0.training.window = v } }
        }
    }

    private func schedule(_ doc: StudioDocument) -> some View {
        let t = doc.project.training
        return Section("Schedule") {
            stepper("Pose steps", value: t.staticSteps, in: 0...200_000, step: 1000) { v in studio.update { $0.training.staticSteps = v } }
            stepper("Dynamics steps", value: t.dynamicSteps, in: 0...200_000, step: 1000) { v in studio.update { $0.training.dynamicSteps = v } }
            stepper("Batch", value: t.batchSize, in: 1...64, step: 1, unit: "windows") { v in studio.update { $0.training.batchSize = v } }
            Picker("Learning rate", selection: Binding(get: { t.learningRate }, set: { v in studio.update { $0.training.learningRate = v } })) {
                ForEach(Array(Set([Float(3e-4), 1e-3, 3e-3, t.learningRate])).sorted(), id: \.self) { Text(String(format: "%g", $0)).tag($0) }
            }
        }
    }

    private func drivers(_ doc: StudioDocument) -> some View {
        let names = doc.project.skeleton.names, chosen = Set(doc.project.training.driverJoints)
        return Section {
            DisclosureGroup("\(chosen.count) of \(names.count) joints") {
                ForEach(names, id: \.self) { name in
                    Toggle(name, isOn: Binding(get: { chosen.contains(name) }, set: { on in
                        studio.update { p in
                            var set = Set(p.training.driverJoints)
                            if on { set.insert(name) } else if set.count > 1 { set.remove(name) }
                            p.training.driverJoints = p.skeleton.names.filter(set.contains)
                        }
                    }))
                    .toggleStyle(.checkbox)
                }
            }
        } header: {
            Text("Driver joints")
        } footer: {
            Text("The network sees these joints' rotations. Pick the ones that move the garment.")
        }
    }

    private func motion(_ doc: StudioDocument) -> some View {
        Section("Motion") {
            ForEach(Array(doc.project.sequences.enumerated()), id: \.offset) { _, s in
                LabeledContent(s.name, value: "\(s.frameCount) frames · \(s.framesPerSecond.formatted()) fps")
            }
        }
    }

    // MARK: Controls

    private func slider(_ title: String, value: Float, in range: ClosedRange<Float>, format: String, logarithmic: Bool = false,
                        set: @escaping @MainActor (Float) -> Void) -> some View {
        let toSlider: (Float) -> Double = { logarithmic ? Double(log(max($0, range.lowerBound))) : Double($0) }
        let fromSlider: (Double) -> Float = { logarithmic ? Float(exp($0)) : Float($0) }
        return VStack(alignment: .leading, spacing: 2) {
            LabeledContent(title, value: String(format: format, value))
            Slider(value: Binding(get: { toSlider(value) }, set: { v in MainActor.assumeIsolated { set(fromSlider(v)) } }),
                   in: toSlider(range.lowerBound)...toSlider(range.upperBound))
                .labelsHidden()
        }
    }

    private func stepper(_ title: String, value: Int, in range: ClosedRange<Int>, step: Int, unit: String = "",
                         set: @escaping @MainActor (Int) -> Void) -> some View {
        LabeledContent(title) {
            HStack(spacing: 8) {
                Text(value.formatted() + (unit.isEmpty ? "" : " \(unit)")).monospacedDigit()
                Stepper(title, value: Binding(get: { value }, set: { v in MainActor.assumeIsolated { set(v) } }), in: range, step: step)
                    .labelsHidden()
            }
        }
    }
}
