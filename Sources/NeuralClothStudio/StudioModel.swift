import Foundation
import NeuralClothKit
import Observation
import simd

/// One open project in the studio.
struct StudioDocument: Identifiable, Hashable {
    let id = UUID()
    var url: URL?
    var project: ClothProject
    var model: NeuralClothModel?
    var evaluation: ClothEvaluation?
    /// Where the project came from, for the sidebar ("Shirt.glb", "Built-in demo").
    var source: String
    var isEdited = false
    static func == (a: StudioDocument, b: StudioDocument) -> Bool { a.id == b.id }
    func hash(into h: inout Hasher) { h.combine(id) }
}

struct LossSample: Identifiable {
    let id = UUID()
    let step: Int, phase: TrainingPhase, term: String, value: Double
}

/// A glTF file being imported: its contents and the user's choices in the import sheet.
struct PendingImport: Identifiable {
    let id = UUID()
    let url: URL
    let summary: GLTFSceneSummary
    var options: GLTFImportOptions
}

enum HeatMap: String, CaseIterable, Identifiable {
    case off, stretch, penetration
    var id: Self { self }
    var title: String { ["off": "Shaded", "stretch": "Stretch", "penetration": "Body Contact"][rawValue]! }
    var symbol: String { ["off": "circle.lefthalf.filled", "stretch": "arrow.left.and.right", "penetration": "hand.raised"][rawValue]! }
}

/// Typical woven and knit fabrics (areal density, membrane and bending stiffness).
enum FabricPreset: String, CaseIterable, Identifiable {
    case jersey, cotton, denim, silk, leather
    var id: Self { self }
    var title: String { rawValue.capitalized }
    var material: ClothMaterial {
        var m = ClothMaterial()
        switch self {
        case .jersey: (m.arealDensity, m.stretchStiffness, m.bendingStiffness) = (0.18, 1_200, 0.6e-5)
        case .cotton: (m.arealDensity, m.stretchStiffness, m.bendingStiffness) = (0.24, 5_000, 2e-5)
        case .denim: (m.arealDensity, m.stretchStiffness, m.bendingStiffness) = (0.40, 12_000, 8e-5)
        case .silk: (m.arealDensity, m.stretchStiffness, m.bendingStiffness) = (0.08, 2_500, 0.2e-5)
        case .leather: (m.arealDensity, m.stretchStiffness, m.bendingStiffness) = (0.80, 18_000, 30e-5)
        }
        return m
    }
    static func matching(_ m: ClothMaterial) -> FabricPreset? {
        allCases.first { let p = $0.material; return p.arealDensity == m.arealDensity && p.stretchStiffness == m.stretchStiffness && p.bendingStiffness == m.bendingStiffness }
    }
}

/// Samples shipped in the app bundle (Xcode and Scripts/make-app.sh copy Resources/ there);
/// `swift run` falls back to the source tree.
enum StudioResources {
    static var sampleShirt: URL? { url("Shirt", "glb") }
    static var demoModel: URL? { url("DemoSleeve", "nclothmodel") }
    private static func url(_ name: String, _ ext: String) -> URL? {
        if let url = Bundle.main.url(forResource: name, withExtension: ext) { return url }
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Resources/\(name).\(ext)")
        return FileManager.default.fileExists(atPath: source.path) ? source : nil
    }
}

@MainActor @Observable
final class StudioModel {
    var documents: [StudioDocument] = []
    var selection: StudioDocument.ID?
    // Playback.
    var sequenceIndex = 0
    var frame = 0
    var isPlaying = true
    var showNeural = true
    var showBody = true
    var heatMap = HeatMap.off
    // Panels.
    var showInspector = true
    var pendingImport: PendingImport?
    var isImporting = false
    var notes: [String] = []
    var errorMessage: String?
    // Training.
    var isTraining = false
    var trainingDocument: StudioDocument.ID?
    var progress: TrainingProgress?
    var history: [LossSample] = []
    var trainingStarted: Date?
    var isEvaluating = false
    private var stopRequested = StopBox()

    private(set) var recents: [URL] = []
    private static let recentsKey = "NCSRecentProjects"
    static let modelFileName = "model.nclothmodel"

    var current: StudioDocument? {
        get { documents.first { $0.id == selection } }
        set { if let newValue, let i = documents.firstIndex(where: { $0.id == newValue.id }) { documents[i] = newValue } }
    }

    init() {
        recents = (UserDefaults.standard.stringArray(forKey: Self.recentsKey) ?? [])
            .map { URL(fileURLWithPath: $0) }.filter { FileManager.default.fileExists(atPath: $0.path) }
    }

    // MARK: Documents

    func add(_ doc: StudioDocument) {
        documents.append(doc); select(doc.id)
    }

    func select(_ id: StudioDocument.ID?) {
        selection = id; frame = 0; sequenceIndex = 0
        if let doc = current { showNeural = doc.model != nil; evaluateCurrent() }
    }

    func close(_ id: StudioDocument.ID) {
        guard !(isTraining && trainingDocument == id) else { errorMessage = "Stop training before closing this project."; return }
        documents.removeAll { $0.id == id }
        if selection == id { select(documents.last?.id) }
    }

    /// The built-in demo sleeve, with its bundled pre-trained model when available.
    func addDemo() {
        let project = DemoProject.make()
        var model: NeuralClothModel?
        if let url = StudioResources.demoModel, let data = try? Data(contentsOf: url), let m = try? NeuralClothModel(data: data),
           m.header.garmentVertices == project.garment.vertices.count { model = m }
        add(StudioDocument(url: nil, project: project, model: model, source: "Built-in demo"))
    }

    func openSampleShirt() {
        guard let url = StudioResources.sampleShirt else { errorMessage = "The sample shirt is missing from this build."; return }
        beginImport(url)
    }

    /// Opens a project folder, a glTF scene (through the import sheet) or a model for the current project.
    func open(_ url: URL) {
        switch url.pathExtension.lowercased() {
        case "glb", "gltf": beginImport(url)
        case "nclothmodel": importModel(url)
        default: openProject(url)
        }
    }

    func openProject(_ url: URL) {
        if let existing = documents.first(where: { $0.url?.standardizedFileURL == url.standardizedFileURL }) { select(existing.id); return }
        do {
            let project = try ClothProject.load(from: url)
            var doc = StudioDocument(url: url, project: project, source: url.lastPathComponent)
            let modelURL = url.appendingPathComponent(Self.modelFileName)
            if let data = try? Data(contentsOf: modelURL), let model = try? NeuralClothModel(data: data),
               model.header.garmentVertices == project.garment.vertices.count { doc.model = model }
            add(doc); noteRecent(url)
        } catch { errorMessage = "\(error)" }
    }

    func beginImport(_ url: URL) {
        isImporting = true
        Task {
            defer { isImporting = false }
            do {
                let summary = try await Task.detached { try GLTFImporter.inspect(url) }.value
                guard let body = summary.suggestedBody else {
                    errorMessage = "\(url.lastPathComponent) has no skinned mesh to use as the body. Export the character with its armature."
                    return
                }
                guard let garment = summary.suggestedGarment else {
                    errorMessage = "\(url.lastPathComponent) needs a second mesh for the garment."
                    return
                }
                guard !summary.clips.isEmpty else {
                    errorMessage = "\(url.lastPathComponent) has no animations. Export at least one action with the armature."
                    return
                }
                pendingImport = PendingImport(url: url, summary: summary, options: GLTFImportOptions(body: body, garment: garment))
            } catch { errorMessage = "\(error)" }
        }
    }

    func finishImport(_ pending: PendingImport) {
        pendingImport = nil; isImporting = true
        Task {
            defer { isImporting = false }
            do {
                let result = try await Task.detached { try GLTFImporter.importProject(from: pending.url, options: pending.options) }.value
                add(StudioDocument(url: nil, project: result.project, source: pending.url.lastPathComponent, isEdited: true))
                notes = result.notes
            } catch { errorMessage = "\(error)" }
        }
    }

    /// Imports a scene with the suggested body, garment and every clip (scripted launches).
    func importDirectly(_ url: URL) {
        do {
            let summary = try GLTFImporter.inspect(url)
            guard let body = summary.suggestedBody, let garment = summary.suggestedGarment else { return }
            let result = try GLTFImporter.importProject(from: url, options: GLTFImportOptions(body: body, garment: garment))
            add(StudioDocument(url: nil, project: result.project, source: url.lastPathComponent))
        } catch { errorMessage = "\(error)" }
    }

    func importModel(_ url: URL) {
        guard var doc = current else { errorMessage = "Open the project the model was trained for first."; return }
        do {
            let model = try NeuralClothModel(data: Data(contentsOf: url))
            guard model.header.garmentVertices == doc.project.garment.vertices.count else {
                errorMessage = "That model was trained for a different garment."; return
            }
            doc.model = model; doc.evaluation = nil; doc.isEdited = true; current = doc; showNeural = true
            evaluateCurrent()
        } catch { errorMessage = "\(error)" }
    }

    /// Saves the project folder, with the trained model inside it when there is one.
    func save(to url: URL? = nil) {
        guard var doc = current, let target = url ?? doc.url else { return }
        do {
            try doc.project.save(to: target)
            let modelURL = target.appendingPathComponent(Self.modelFileName)
            if let model = doc.model { try model.encoded().write(to: modelURL, options: .atomic) }
            else { try? FileManager.default.removeItem(at: modelURL) }
            doc.url = target; doc.isEdited = false; doc.source = target.lastPathComponent
            current = doc; noteRecent(target)
        } catch { errorMessage = "\(error)" }
    }

    func exportModel(to url: URL) {
        guard let model = current?.model else { return }
        do { try model.encoded().write(to: url, options: .atomic) } catch { errorMessage = "\(error)" }
    }

    func exportGLTF(to url: URL, baked: Bool) {
        guard let doc = current else { return }
        let model = baked ? doc.model : nil
        Task {
            do {
                let data = try await Task.detached { try GLTFExporter.export(project: doc.project, model: model) }.value
                try data.write(to: url, options: .atomic)
            } catch { errorMessage = "\(error)" }
        }
    }

    /// Applies an edit to the current project; a trained model no longer matches it.
    func update(_ change: (inout ClothProject) -> Void) {
        guard var doc = current, !isTraining else { return }
        let before = doc.project
        change(&doc.project)
        guard doc.project != before else { return }
        if doc.project.garment != before.garment || doc.project.training != before.training || doc.project.material != before.material {
            doc.model = nil; doc.evaluation = nil; showNeural = false
        }
        doc.isEdited = true; current = doc
    }

    func clearRecents() { recents = []; UserDefaults.standard.removeObject(forKey: Self.recentsKey) }

    private func noteRecent(_ url: URL) {
        recents = [url] + recents.filter { $0.standardizedFileURL != url.standardizedFileURL }
        recents = Array(recents.prefix(8))
        UserDefaults.standard.set(recents.map(\.path), forKey: Self.recentsKey)
    }

    // MARK: Playback

    func advance() {
        guard isPlaying, let doc = current, doc.project.sequences.indices.contains(sequenceIndex) else { return }
        frame = (frame + 1) % doc.project.sequences[sequenceIndex].frameCount
    }

    // MARK: Training

    var etaSeconds: Double? {
        guard let p = progress, p.stepsPerSecond > 0, let doc = documents.first(where: { $0.id == trainingDocument }) else { return nil }
        let remaining = (p.phaseSteps - p.step) + (p.phase == .statics ? doc.project.training.dynamicSteps : 0)
        return Double(max(remaining, 0)) / Double(p.stepsPerSecond)
    }

    func startTraining() {
        guard !isTraining, let doc = current else { return }
        isTraining = true; trainingDocument = doc.id; history = []; progress = nil; errorMessage = nil; trainingStarted = .now
        let stop = StopBox(); stopRequested = stop
        let project = doc.project, id = doc.id
        Task.detached(priority: .userInitiated) {
            do {
                let trainer = try NeuralClothTrainer(project: project)
                let model = try trainer.train(reportInterval: 25, progress: { p in
                    Task { @MainActor in self.record(p, project: project) }
                }, shouldContinue: { !stop.isStopped })
                await MainActor.run {
                    if let i = self.documents.firstIndex(where: { $0.id == id }) {
                        self.documents[i].model = model; self.documents[i].evaluation = nil; self.documents[i].isEdited = true
                    }
                    self.isTraining = false; self.trainingDocument = nil
                    if self.selection == id { self.showNeural = true; self.evaluateCurrent() }
                }
            } catch {
                await MainActor.run { self.errorMessage = "\(error)"; self.isTraining = false; self.trainingDocument = nil }
            }
        }
    }

    func stopTraining() { stopRequested.stop() }

    private func record(_ p: TrainingProgress, project: ClothProject) {
        progress = p
        let offset = p.phase == .dynamics ? project.training.staticSteps : 0
        for (term, value) in [("Total", p.loss), ("Membrane", p.membrane), ("Bending", p.bending), ("Collision", p.collision), ("Inertia", p.inertia)] {
            history.append(LossSample(step: offset + p.step, phase: p.phase, term: term, value: Double(value)))
        }
    }

    /// Energy of the trained garment against plain skinning, computed in the background.
    func evaluateCurrent() {
        guard let doc = current, let model = doc.model, doc.evaluation == nil, !isEvaluating else { return }
        isEvaluating = true
        let id = doc.id, project = doc.project
        Task {
            let result = try? await Task.detached(priority: .utility) { try ClothEvaluation.evaluate(project: project, model: model) }.value
            isEvaluating = false
            if let i = documents.firstIndex(where: { $0.id == id }), documents[i].model == model { documents[i].evaluation = result }
            evaluateCurrent()          // the selection may have changed meanwhile
        }
    }
}

final class StopBox: @unchecked Sendable {
    private let lock = NSLock(); private var stopped = false
    var isStopped: Bool { lock.withLock { stopped } }
    func stop() { lock.withLock { stopped = true } }
}

/// CPU pose evaluation for the viewport (body, skinned garment and neural garment).
struct PosedFrame {
    var body: [SIMD3<Float>], garment: [SIMD3<Float>]
    static func evaluate(_ doc: StudioDocument, sequence: Int, frame: Int, neural: Bool, state: inout [Float]) -> PosedFrame {
        let p = doc.project, seq = p.sequences[sequence]
        let matrices = Kinematics.skinningMatrices(skeleton: p.skeleton, model: Kinematics.modelTransforms(skeleton: p.skeleton, sequence: seq, frame: frame))
        var garmentRest = p.garment.vertices
        if neural, let model = doc.model {
            let drivers = model.header.driverJoints.compactMap { p.skeleton.names.firstIndex(of: $0) }
            let (w, next) = model.step(features: Kinematics.features(skeleton: p.skeleton, sequence: seq, frame: frame, drivers: drivers, gravity: model.header.schema == "neural-cloth-model/2" ? p.material.gravity : nil), state: state)
            state = next
            garmentRest = zip(garmentRest, model.displacement(weights: w)).map { $0 + $1 }
        }
        return PosedFrame(body: Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices),
                          garment: Kinematics.skin(garmentRest, skin: p.garment.skin, matrices: matrices))
    }
}
