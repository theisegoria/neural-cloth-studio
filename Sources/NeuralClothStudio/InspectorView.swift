import NeuralClothKit
import SwiftUI
import simd

/// Garment material, network and schedule settings for the current project. Every edit goes through
/// the window's undo manager; slider drags and held steppers undo as one step.
struct InspectorView: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.undoManager) private var undoManager

    var body: some View {
        if let doc = studio.current {
            Form {
                garment(doc)
                shapes(doc)
                fabric(doc)
                network(doc)
                schedule(doc)
                drivers(doc)
                motion(doc)
            }
            .formStyle(.grouped)
            .disabled(studio.isTraining && studio.trainingDocument == doc.id)
        } else {
            ContentUnavailableView("No Project", systemImage: "tshirt")
        }
    }

    private func edit(_ action: String, coalesce: String? = nil, _ change: (inout ClothProject) -> Void) {
        studio.update(undo: undoManager, action: action, coalesce: coalesce, change)
    }

    // MARK: Sections

    private func garment(_ doc: StudioDocument) -> some View {
        let p = doc.project
        let mass = p.garmentVertexMass().reduce(0, +)
        let massText = mass.formatted(.number.precision(.fractionLength(mass < 1 ? 3 : 2)))
        return Section {
            LabeledContent("Vertices", value: p.garment.vertices.count.formatted())
            LabeledContent("Triangles", value: p.garment.triangles.count.formatted())
            LabeledContent("Mass", value: String(localized: "\(massText) kg"))
            LabeledContent("Pinned", value: p.pinned.isEmpty ? String(localized: "None") : String(localized: "\(p.pinned.count.formatted()) vertices"))
            LabeledContent("Body", value: String(localized: "\(p.body.vertices.count.formatted()) vertices · \(p.skeleton.count) joints"))
        } header: {
            Text("Garment")
        } footer: {
            HStack(spacing: Theme.Space.medium) {
                Button { studio.checkGarment() } label: { Label("Check Garment…", systemImage: "stethoscope") }
                    .help("Check the project before training: winding, scale, placement and a CPU dry run")
                Button { studio.showQualification = true } label: { Label("Qualify Inputs…", systemImage: "checkmark.shield") }
                    .help("Check that the skinned garment clears the body in every frame of every motion and body shape")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(.tint)
        }
    }

    private func shapes(_ doc: StudioDocument) -> some View {
        let p = doc.project
        let header = doc.model?.header
        return Section {
            if p.shapes.isEmpty {
                Text("This project has only its own body. Add body shapes with the command-line tool to train one garment for several bodies.")
                    .font(.callout).foregroundStyle(.secondary)
            } else {
                Picker("Preview", selection: Binding(get: { studio.previewShape }, set: { studio.shapeIndex = $0 })) {
                    ShapeRow(name: String(localized: "Base body"), detail: String(localized: "The project's own body")).tag(Int?.none)
                    ForEach(Array(p.shapes.enumerated()), id: \.offset) { i, shape in
                        ShapeRow(name: shape.name, detail: Self.deltaSummary(shape)).tag(Optional(i))
                    }
                }
                .pickerStyle(.inline)
                .labelsHidden()
                .accessibilityLabel("Preview body shape")
                if let joints = p.training.shapeJoints, !joints.isEmpty {
                    LabeledContent("Measured joints", value: joints.joined(separator: ", "))
                }
            }
            LabeledContent("Trained model") {
                if let header {
                    if header.shapeSize > 0 {
                        Label("Takes body shape (\((header.shapeJoints ?? []).count) joints)", systemImage: "checkmark.circle.fill")
                            .foregroundStyle(.green)
                    } else {
                        Label("No body-shape input", systemImage: "minus.circle").foregroundStyle(.secondary)
                    }
                } else {
                    Text("Not trained").foregroundStyle(.secondary)
                }
            }
        } header: {
            Text("Body shapes")
        } footer: {
            if let header, header.shapeSize == 0, !p.shapes.isEmpty {
                Text("This model was trained without shape input: on every shape it gives the base body's response. Retrain to learn the shapes.")
            }
        }
    }

    /// "max 12.3 mm · rms 4.1 mm" of the body's displacement from the base body.
    static func deltaSummary(_ shape: BodyShape) -> String {
        let lengths = shape.bodyDeltas.map { simd_length($0) }
        let maxMM = (lengths.max() ?? 0) * 1000
        let rmsMM = (lengths.isEmpty ? 0 : (lengths.reduce(0) { $0 + $1 * $1 } / Float(lengths.count)).squareRoot()) * 1000
        let a = maxMM.formatted(.number.precision(.fractionLength(1))), b = rmsMM.formatted(.number.precision(.fractionLength(1)))
        return String(localized: "max \(a) mm · rms \(b) mm")
    }

    private func fabric(_ doc: StudioDocument) -> some View {
        let m = doc.project.material
        return Section {
            Picker("Fabric", selection: Binding(get: { FabricPreset.matching(m) }, set: { preset in
                guard let preset else { return }
                edit(String(localized: "Change Fabric")) { project in
                    let margin = project.material.collisionMargin, gravity = project.material.gravity
                    project.material = preset.material
                    project.material.collisionMargin = margin; project.material.gravity = gravity
                }
            })) {
                ForEach(FabricPreset.allCases) { Text(verbatim: $0.title).tag(Optional($0)) }
                if FabricPreset.matching(m) == nil { Text("Custom").tag(FabricPreset?.none) }
            }
            let d = ClothMaterial()
            slider("Areal density", action: String(localized: "Change Areal Density"), key: "density", value: m.arealDensity, in: 0.05...1.0,
                   default: d.arealDensity, display: { "\($0.formatted(.number.precision(.fractionLength(2)))) kg/m²" }) { $0.material.arealDensity = $1 }
            slider("Stretch stiffness", action: String(localized: "Change Stretch Stiffness"), key: "stretch", value: m.stretchStiffness, in: 200...20_000,
                   default: d.stretchStiffness, display: { "\($0.formatted(.number.precision(.fractionLength(0)))) N/m" }, logarithmic: true) { $0.material.stretchStiffness = $1 }
            slider("Bending stiffness", action: String(localized: "Change Bending Stiffness"), key: "bending", value: m.bendingStiffness * 1e5, in: 0.1...50,
                   default: d.bendingStiffness * 1e5, display: { "\($0.formatted(.number.precision(.significantDigits(2)))) ×10⁻⁵ N·m" }, logarithmic: true) { $0.material.bendingStiffness = $1 / 1e5 }
            slider("Collision margin", action: String(localized: "Change Collision Margin"), key: "margin", value: m.collisionMargin * 1000, in: 0.5...10,
                   default: d.collisionMargin * 1000, display: { "\($0.formatted(.number.precision(.fractionLength(1)))) mm" }) { $0.material.collisionMargin = $1 / 1000 }
        } header: {
            Text("Fabric")
        } footer: {
            Text("Changing the fabric or the network clears the trained model.")
        }
    }

    private func network(_ doc: StudioDocument) -> some View {
        let t = doc.project.training
        let mlps: [[Int]] = [[128, 128], [256, 256], [512, 512], [256, 256, 256]]
        return Section("Network") {
            stepper("Blend shapes (K)", key: "basis", value: t.basisSize, in: 8...256, step: 8) { $0.training.basisSize = $1 }
            Picker("Pose MLP", selection: Binding(get: { t.staticHidden }, set: { v in edit(String(localized: "Change Pose MLP")) { $0.training.staticHidden = v } })) {
                ForEach(mlps, id: \.self) { Text(verbatim: $0.map(String.init).joined(separator: " × ")).tag($0) }
                if !mlps.contains(t.staticHidden) {
                    Text(verbatim: t.staticHidden.map(String.init).joined(separator: " × ")).tag(t.staticHidden)
                }
            }
            Picker("Dynamics GRU", selection: Binding(get: { t.dynamicHidden }, set: { v in edit(String(localized: "Change Dynamics GRU")) { $0.training.dynamicHidden = v } })) {
                ForEach(Array(Set([32, 64, 128, 256, t.dynamicHidden])).sorted(), id: \.self) { Text("\($0) units").tag($0) }
            }
            stepper("Window", key: "window", value: t.window, in: 3...32, step: 1, unit: String(localized: "frames")) { $0.training.window = $1 }
        }
    }

    private func schedule(_ doc: StudioDocument) -> some View {
        let t = doc.project.training
        return Section("Schedule") {
            stepper("Pose steps", key: "static", value: t.staticSteps, in: 0...200_000, step: 1000) { $0.training.staticSteps = $1 }
            stepper("Dynamics steps", key: "dynamic", value: t.dynamicSteps, in: 0...200_000, step: 1000) { $0.training.dynamicSteps = $1 }
            stepper("Batch", key: "batch", value: t.batchSize, in: 1...64, step: 1, unit: String(localized: "windows")) { $0.training.batchSize = $1 }
            Picker("Learning rate", selection: Binding(get: { t.learningRate }, set: { v in edit(String(localized: "Change Learning Rate")) { $0.training.learningRate = v } })) {
                ForEach(Array(Set([Float(3e-4), 1e-3, 3e-3, t.learningRate])).sorted(), id: \.self) { Text(verbatim: String(format: "%g", $0)).tag($0) }
            }
            Toggle("Learning-rate decay", isOn: Binding(
                get: { t.learningRateSchedule?.kind == .cosine },
                set: { enabled in
                    edit(String(localized: "Learning-rate decay")) {
                        $0.training.learningRateSchedule = enabled ? .init(kind: .cosine) : nil
                    }
                }
            ))
            stepper("Burn-in frames", key: "burnIn", value: t.burnInFrames ?? 0, in: 0...32, step: 1) {
                $0.training.burnInFrames = $1 == 0 ? nil : $1
            }
            Toggle("Follow the predicted garment", isOn: Binding(
                get: { (t.contactRefreshInterval ?? 0) > 0 },
                set: { enabled in
                    edit(String(localized: "Follow the predicted garment")) {
                        $0.training.contactRefreshInterval = enabled ? 1000 : nil
                    }
                }
            ))
            .help("Refresh body contacts using a snapshot of the trained static garment.")
            if let interval = t.contactRefreshInterval, interval > 0 {
                stepper("Contact refresh interval", key: "contactRefresh", value: interval, in: 50...max(200_000, interval), step: 50,
                        unit: String(localized: "steps")) { $0.training.contactRefreshInterval = $1 }
            }
        }
    }

    private func drivers(_ doc: StudioDocument) -> some View {
        let names = doc.project.skeleton.names, chosen = Set(doc.project.training.driverJoints)
        return Section {
            Toggle("Ignore the character’s heading", isOn: Binding(
                get: { doc.project.training.rootFeatures == .headingFree },
                set: { enabled in
                    edit(String(localized: "Ignore the character’s heading")) {
                        $0.training.rootFeatures = enabled ? .headingFree : nil
                    }
                }
            ))
            DisclosureGroup("\(chosen.count) of \(names.count) joints") {
                ForEach(names, id: \.self) { name in
                    Toggle(isOn: Binding(get: { chosen.contains(name) }, set: { on in
                        edit(on ? String(localized: "Add Driver Joint") : String(localized: "Remove Driver Joint")) { p in
                            var set = Set(p.training.driverJoints)
                            if on { set.insert(name) } else if set.count > 1 { set.remove(name) }
                            p.training.driverJoints = p.skeleton.names.filter(set.contains)
                        }
                    })) { Text(verbatim: name) }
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
        let g = doc.project.material.gravity
        return Section {
            ForEach(Array(doc.project.sequences.enumerated()), id: \.offset) { i, s in
                GravityRow(index: i, sequence: s, projectGravity: g) { action, coalesce, gravity in
                    edit(action, coalesce: coalesce) { $0.sequences[i].gravity = gravity }
                }
                if doc.project.sequences.count > 1 {
                    let held = doc.project.training.validationSequences?.contains(s.name) ?? false
                    Toggle("Hold out for validation", isOn: Binding(get: { held }, set: { on in
                        edit(String(localized: "Validation Motion"), coalesce: nil) { p in
                            var names = Set(p.training.validationSequences ?? [])
                            if on { names.insert(s.name) } else { names.remove(s.name) }
                            // Keep at least one motion for training.
                            guard names.count < p.sequences.count else { return }
                            p.training.validationSequences = names.isEmpty ? nil : p.sequences.map(\.name).filter(names.contains)
                        }
                    }))
                    .toggleStyle(.checkbox)
                    .help("Leave this motion out of training and report its energy as a validation curve")
                }
            }
        } header: {
            Text("Motion")
        } footer: {
            Text("Each motion falls under the project's gravity unless it has its own. A training corpus can repeat a motion under different gravity. Held-out motions are not trained on; their energy is shown as the Validation curve.")
        }
    }

    // MARK: Controls

    /// A labelled slider with its value (FormatStyle, units) and, when the value differs from the default, a reset.
    private func slider(_ title: LocalizedStringKey, action: String, key: String, value: Float, in range: ClosedRange<Float>,
                        default defaultValue: Float? = nil, display: @escaping (Float) -> String,
                        logarithmic: Bool = false, set: @escaping (inout ClothProject, Float) -> Void) -> some View {
        let toSlider: (Float) -> Double = { logarithmic ? Double(log(max($0, range.lowerBound))) : Double($0) }
        let fromSlider: (Double) -> Float = { logarithmic ? Float(exp($0)) : Float($0) }
        let changed = defaultValue.map { abs($0 - value) > max(abs($0), 1e-9) * 1e-4 } ?? false
        return VStack(alignment: .leading, spacing: Theme.Space.hairline) {
            LabeledContent(title) {
                HStack(spacing: Theme.Space.tight) {
                    Text(verbatim: display(value)).monospacedDigit()
                    if changed, let defaultValue {
                        Button { edit(action) { set(&$0, defaultValue) } } label: { Image(systemName: "arrow.uturn.backward.circle.fill") }
                            .buttonStyle(.borderless)
                            .foregroundStyle(.secondary)
                            .help(Text("Reset to \(display(defaultValue))"))
                            .accessibilityLabel(Text("Reset \(Text(title))"))
                    }
                }
            }
            Slider(value: Binding(get: { toSlider(value) }, set: { v in
                MainActor.assumeIsolated { edit(action, coalesce: key) { set(&$0, fromSlider(v)) } }
            }), in: toSlider(range.lowerBound)...toSlider(range.upperBound))
                .labelsHidden()
                .accessibilityLabel(title)
                .accessibilityValue(Text(verbatim: display(value)))
        }
    }

    private func stepper(_ title: LocalizedStringKey, key: String, value: Int, in range: ClosedRange<Int>, step: Int, unit: String = "",
                         set: @escaping (inout ClothProject, Int) -> Void) -> some View {
        LabeledContent(title) {
            HStack(spacing: 8) {
                Text(verbatim: value.formatted() + (unit.isEmpty ? "" : " \(unit)")).monospacedDigit()
                Stepper(title, value: Binding(get: { value }, set: { v in
                    MainActor.assumeIsolated { edit(String(localized: "Change Training Settings"), coalesce: key) { set(&$0, v) } }
                }), in: range, step: step)
                    .labelsHidden()
                    .accessibilityLabel(title)
            }
        }
    }
}

private struct ShapeRow: View {
    let name: String, detail: String
    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(verbatim: name)
            Text(verbatim: detail).font(.caption).foregroundStyle(.secondary).monospacedDigit()
        }
    }
}

/// One motion's frame count and its gravity: the project default or a vector of its own.
private struct GravityRow: View {
    let index: Int
    let sequence: PoseSequence
    let projectGravity: SIMD3<Float>
    let set: (String, String?, SIMD3<Float>?) -> Void

    var body: some View {
        let custom = sequence.gravity != nil
        VStack(alignment: .leading, spacing: 6) {
            LabeledContent {
                Text("\(sequence.frameCount) frames · \(sequence.framesPerSecond.formatted()) fps").monospacedDigit()
            } label: {
                Text(verbatim: sequence.name)
            }
            Picker("Gravity", selection: Binding(get: { custom }, set: { on in
                set(on ? String(localized: "Set Motion Gravity") : String(localized: "Use Project Gravity"), nil, on ? projectGravity : nil)
            })) {
                Text("Project default (\(Self.describe(projectGravity)))").tag(false)
                Text("Custom").tag(true)
            }
            if let g = sequence.gravity {
                HStack(spacing: 6) {
                    component("x", g, 0); component("y", g, 1); component("z", g, 2)
                    Text(verbatim: "m/s²").font(.caption).foregroundStyle(.secondary)
                }
            }
        }
    }

    private func component(_ axis: String, _ g: SIMD3<Float>, _ i: Int) -> some View {
        TextField(value: Binding(get: { Double(g[i]) }, set: { v in
            guard v.isFinite else { return }
            var next = g; next[i] = Float(v)
            set(String(localized: "Change Motion Gravity"), "gravity-\(index)-\(i)", next)
        }), format: .number.precision(.fractionLength(0...3))) { Text(verbatim: axis) }
        .textFieldStyle(.roundedBorder)
        .multilineTextAlignment(.trailing)
        .frame(minWidth: 44, idealWidth: 60, maxWidth: 80)
        .accessibilityLabel(Text("Gravity \(axis)"))
    }

    static func describe(_ g: SIMD3<Float>) -> String {
        if g.x == 0, g.z == 0 { return String(localized: "\(g.y.formatted()) m/s² in y") }
        return "\(g.x.formatted()), \(g.y.formatted()), \(g.z.formatted())"
    }
}
