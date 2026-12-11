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
    /// Bumped on every change to the project or the model, so caches (energy timeline,
    /// qualification) can key on (id, revision) instead of comparing whole projects.
    var revision = 0
    static func == (a: StudioDocument, b: StudioDocument) -> Bool { a.id == b.id }
    func hash(into h: inout Hasher) { h.combine(id) }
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
    var title: String {
        switch self {
        case .off: String(localized: "Shaded")
        case .stretch: String(localized: "Stretch")
        case .penetration: String(localized: "Body Contact")
        }
    }
    var symbol: String { ["off": "circle.lefthalf.filled", "stretch": "arrow.left.and.right", "penetration": "hand.raised"][rawValue]! }
}

/// Typical woven and knit fabrics (areal density, membrane and bending stiffness).
enum FabricPreset: String, CaseIterable, Identifiable {
    case jersey, cotton, denim, silk, leather
    var id: Self { self }
    var title: String {
        switch self {
        case .jersey: String(localized: "Jersey")
        case .cotton: String(localized: "Cotton")
        case .denim: String(localized: "Denim")
        case .silk: String(localized: "Silk")
        case .leather: String(localized: "Leather")
        }
    }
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
    /// Body shape the viewport previews: nil is the project's own body, otherwise an index into
    /// `current.project.shapes`. Reset when the selection changes. Read `previewShape` for a value
    /// that is always valid for the current project; pass it to `PosedFrame.evaluate(shape:)`.
    var shapeIndex: Int?
    // Panels.
    var showInspector = true
    var showQualification = false
    var pendingImport: PendingImport?
    var isImporting = false
    var notes: [String] = []
    /// Shown in an alert. Setting it plays the error cue, unless the caller already played a more specific one.
    var errorMessage: String? {
        didSet {
            if errorMessage == nil { errorFix = nil }
            if errorMessage != nil, errorMessage != oldValue, !quietError { cue(.error) }
        }
    }
    /// The fix the error alert offers as a button, when there is one.
    var errorFix: ErrorFix?
    @ObservationIgnored private var quietError = false
    // Training. The running queue job mirrors its state here for the training panel.
    var isTraining = false
    var trainingDocument: StudioDocument.ID?
    var progress: TrainingProgress?
    var history = LossHistory()
    var trainingStarted: Date?
    var isEvaluating = false
    var jobs: [TrainingJob] = []
    var runningJob: TrainingJob.ID?
    /// Last measured training rate, for estimating waiting jobs.
    var lastStepsPerSecond: Double?
    var stopRequested = StopBox()
    var isEvaluatingJob = false
    /// Pause holds the queue: no job starts until Resume.
    var queuePaused = false
    var queueSession = QueueSession()
    /// Runs training jobs; tests replace it with a CPU fake.
    @ObservationIgnored var trainingRunner = TrainingRunner.metal
    // Garment check (the dry run before training).
    var garmentCheck: GarmentCheckRun?
    var showGarmentCheck = false
    // Sound cues, silent while a clip records.
    @ObservationIgnored let sounds: SoundPlaying
    var isRecordingClip = false
    // Analysis caches, keyed by document revision.
    var timelines: [EnergyTimelineKey: EnergyTimeline] = [:]
    var timelineInFlight: EnergyTimelineKey?
    var qualification: QualificationRun?

    private(set) var recents: [URL] = []
    static let recentsKey = "NCSRecentProjects"
    static let recentsLimit = 8
    @ObservationIgnored let defaults: UserDefaults
    /// Where training jobs write their checkpoints (Application Support; tests use a temporary folder).
    @ObservationIgnored var checkpointDirectory = StudioModel.defaultCheckpointDirectory
    static let modelFileName = "model.nclothmodel"
    private var coalescing: (key: String, document: StudioDocument.ID, at: Date)?

    var current: StudioDocument? {
        get { documents.first { $0.id == selection } }
        set { if let newValue, let i = documents.firstIndex(where: { $0.id == newValue.id }) { documents[i] = newValue } }
    }

    /// `shapeIndex` when it names a shape of the current project, otherwise nil (the base body).
    var previewShape: Int? {
        guard let i = shapeIndex, let doc = current, doc.project.shapes.indices.contains(i) else { return nil }
        return i
    }

    /// `defaults` holds the recent projects; tests pass their own suite. `pruneCheckpoints` is off in tests.
    init(sounds: SoundPlaying = SilentSounds(), defaults: UserDefaults = .standard, pruneCheckpoints: Bool = true) {
        self.sounds = sounds; self.defaults = defaults
        if pruneCheckpoints { Self.pruneCheckpoints() }
        recents = (defaults.stringArray(forKey: Self.recentsKey) ?? [])
            .map { URL(fileURLWithPath: $0) }.filter { FileManager.default.fileExists(atPath: $0.path) }
    }

    /// Plays a cue, except while a clip records.
    func cue(_ cue: SoundCue) {
        guard !isRecordingClip else { return }
        sounds.play(cue)
    }

    /// Shows an error with a fix the alert offers as a button.
    func fail(_ message: String, fix: ErrorFix?) {
        errorMessage = message; errorFix = fix
    }

    /// Runs `body` without the error cue (the caller plays its own).
    func quietly(_ body: () -> Void) { quietError = true; body(); quietError = false }

    // MARK: Documents

    func add(_ doc: StudioDocument) {
        documents.append(doc); select(doc.id)
    }

    func select(_ id: StudioDocument.ID?) {
        selection = id; frame = 0; sequenceIndex = 0; shapeIndex = nil
        if let doc = current { showNeural = doc.model != nil; evaluateCurrent() }
    }

    func close(_ id: StudioDocument.ID) {
        guard !(isTraining && trainingDocument == id) else { errorMessage = String(localized: "Stop training before closing this project."); return }
        documents.removeAll { $0.id == id }
        timelines = timelines.filter { $0.key.document != id }
        if qualification?.document == id { qualification?.cancel(); qualification = nil }
        if selection == id { select(documents.last?.id) }
    }

    /// The built-in demo sleeve, with its bundled pre-trained model when available.
    func addDemo() {
        let project = DemoProject.make()
        var model: NeuralClothModel?
        if let url = StudioResources.demoModel, let data = try? Data(contentsOf: url), let m = try? NeuralClothModel(data: data),
           m.compatibility(with: project).isEmpty { model = Self.upgraded(m).model }
        add(StudioDocument(url: nil, project: project, model: model, source: String(localized: "Built-in demo")))
    }

    func openSampleShirt() {
        guard let url = StudioResources.sampleShirt else { errorMessage = String(localized: "The sample shirt is missing from this build."); return }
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
               model.compatibility(with: project).isEmpty {
                let upgrade = Self.upgraded(model)
                doc.model = upgrade.model
                if let note = upgrade.note { notes = [note]; doc.isEdited = upgrade.model != model }
            }
            add(doc); noteRecent(url)
        } catch {
            if !FileManager.default.fileExists(atPath: url.path) {
                forgetRecent(url)
                errorMessage = String(localized: "\(url.lastPathComponent) isn't where it was. It may have been moved, renamed or deleted; open it from its new place with File > Open.")
            } else {
                errorMessage = String(localized: "\(url.lastPathComponent) couldn't be opened: \(String(describing: error))")
            }
        }
    }

    func beginImport(_ url: URL) {
        isImporting = true
        Task {
            defer { isImporting = false }
            do {
                let summary = try await Task.detached { try GLTFImporter.inspect(url) }.value
                let file = url.lastPathComponent
                guard let body = summary.suggestedBody else {
                    fail(String(localized: "\(file) has no skinned mesh to use as the body. Export the character with its armature."), fix: .openGarmentGuide)
                    return
                }
                guard let garment = summary.suggestedGarment else {
                    fail(String(localized: "\(file) needs a second mesh for the garment."), fix: .openGarmentGuide)
                    return
                }
                guard !summary.clips.isEmpty else {
                    fail(String(localized: "\(file) has no animations. Export at least one action with the armature."), fix: .openGarmentGuide)
                    return
                }
                pendingImport = PendingImport(url: url, summary: summary, options: GLTFImportOptions(body: body, garment: garment))
            } catch { fail(String(localized: "\(url.lastPathComponent) couldn't be read: \(String(describing: error))"), fix: .openGarmentGuide) }
        }
    }

    func finishImport(_ pending: PendingImport) {
        pendingImport = nil; isImporting = true
        Task {
            defer { isImporting = false }
            do {
                let result = try await Task.detached { try GLTFImporter.importProject(from: pending.url, options: pending.options) }.value
                add(StudioDocument(url: nil, project: result.project, source: pending.url.lastPathComponent, isEdited: true))
                notes = result.structuredNotes.isEmpty ? result.notes : result.structuredNotes.map(GarmentCheckText.localized)
                cue(.import)
            } catch { fail(String(localized: "\(pending.url.lastPathComponent) couldn't be imported: \(String(describing: error))"), fix: .openGarmentGuide) }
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

    /// Lifts an older model to the current format with the library's migration (as `neural-cloth migrate`
    /// does): v2 gains zero-weight shape inputs and keeps its exact output; v1 cannot be migrated and
    /// plays as it is. The note says what happened, nil when the model was already current.
    static func upgraded(_ model: NeuralClothModel) -> (model: NeuralClothModel, note: String?) {
        let version = model.header.version
        guard version < 3 else { return (model, nil) }
        do {
            let migrated = try model.migrated()
            let to = migrated.header.version
            return (migrated, String(localized: "Upgraded the model from version \(version) to \(to). It gives exactly the same cloth as before, on any body shape; retrain to learn body shapes."))
        } catch {
            return (model, String(localized: "This is a version \(version) model, which can't be upgraded: it has no gravity input or provenance. It plays as it is; retrain to get a current model."))
        }
    }

    func importModel(_ url: URL) {
        guard var doc = current else { errorMessage = String(localized: "Open the project the model was trained for first."); return }
        do {
            let loaded = try NeuralClothModel(data: Data(contentsOf: url))
            if let issue = loaded.compatibility(with: doc.project).first {
                switch issue {
                case .vertexCount, .topology: errorMessage = String(localized: "That model was trained for a different garment.")
                case .missingDriver(let name): errorMessage = String(localized: "Driver joint \(name) is missing from the project.")
                case .missingShapeJoint(let name): errorMessage = String(localized: "Shape joint \(name) is missing from the project.")
                case .featureSize: errorMessage = String(localized: "The model feature size does not match its joints.")
                }
                return
            }
            let upgrade = Self.upgraded(loaded)
            doc.model = upgrade.model; doc.evaluation = nil; doc.isEdited = true; doc.revision += 1; current = doc; showNeural = true
            if let note = upgrade.note { notes = [note] }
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
        do { try model.encoded().write(to: url, options: .atomic); cue(.exportComplete) } catch { errorMessage = "\(error)" }
    }

    func exportGLTF(to url: URL, baked: Bool) {
        guard let doc = current else { return }
        let model = baked ? doc.model : nil
        Task {
            do {
                let data = try await Task.detached { try GLTFExporter.export(project: doc.project, model: model) }.value
                try data.write(to: url, options: .atomic)
                cue(.exportComplete)
            } catch { errorMessage = "\(error)" }
        }
    }

    func exportUSD(to url: URL) async {
        guard let doc = current else { return }
        do {
            try await Task.detached {
                let data = try USDExporter.export(project: doc.project, model: doc.model, packaged: url.pathExtension.lowercased() == "usdz")
                try data.write(to: url, options: .atomic)
            }.value
            cue(.exportComplete)
        } catch { errorMessage = "\(error)" }
    }

    func exportRuntime(to directory: URL) async {
        guard let doc = current, let model = doc.model else { return }
        do {
            try await Task.detached {
                // Keep the generated files and the model together under known filenames.
                _ = try NeuralClothRuntimeExport.write(to: directory, model: ("garment.nclothmodel", try model.encoded()))
            }.value
            cue(.exportComplete)
        } catch { errorMessage = "\(error)" }
    }

    // MARK: Editing and undo

    /// What an inspector edit can change, so undo can put it all back (an edit that clears the model
    /// restores the model on undo).
    struct EditSnapshot: Sendable {
        var project: ClothProject, model: NeuralClothModel?, evaluation: ClothEvaluation?
    }

    /// Applies an edit to the current project; a trained model no longer matches a new garment, fabric
    /// or network. With an undo manager the edit is undoable under `action`; edits sharing a `coalesce`
    /// key within a second (a slider drag, a stepper held down) undo as one.
    func update(undo: UndoManager? = nil, action: String? = nil, coalesce: String? = nil, _ change: (inout ClothProject) -> Void) {
        // Queued jobs train a snapshot, so only the project that is training right now is locked.
        guard var doc = current, !(isTraining && trainingDocument == doc.id) else { return }
        let before = EditSnapshot(project: doc.project, model: doc.model, evaluation: doc.evaluation)
        change(&doc.project)
        guard doc.project != before.project else { return }
        if doc.project.garment != before.project.garment || doc.project.training != before.project.training || doc.project.material != before.project.material {
            doc.model = nil; doc.evaluation = nil; showNeural = false
        } else if doc.project.sequences != before.project.sequences || doc.project.shapes != before.project.shapes || doc.project.body != before.project.body {
            doc.evaluation = nil
        }
        doc.isEdited = true; doc.revision += 1; current = doc
        evaluateCurrent()
        guard let undo else { return }
        let now = Date()
        if let key = coalesce, let c = coalescing, c.key == key, c.document == doc.id, now.timeIntervalSince(c.at) < 1, undo.canUndo {
            coalescing = (key, doc.id, now)      // the registration already made holds the state before the drag
            return
        }
        coalescing = coalesce.map { ($0, doc.id, now) }
        register(before, for: doc.id, undo: undo, action: action ?? String(localized: "Edit"))
    }

    private func register(_ snapshot: EditSnapshot, for id: StudioDocument.ID, undo: UndoManager, action: String) {
        let box = UndoBox(undo)
        undo.registerUndo(withTarget: self) { studio in
            MainActor.assumeIsolated { studio.restore(snapshot, in: id, undo: box.manager, action: action) }
        }
        undo.setActionName(action)
    }

    /// Puts a document back to a snapshot and registers the inverse, so undo and redo alternate.
    private func restore(_ snapshot: EditSnapshot, in id: StudioDocument.ID, undo: UndoManager?, action: String) {
        guard let i = documents.firstIndex(where: { $0.id == id }) else { return }
        guard !(isTraining && trainingDocument == id) else { errorMessage = String(localized: "Stop training before undoing changes to this project."); return }
        coalescing = nil
        let inverse = EditSnapshot(project: documents[i].project, model: documents[i].model, evaluation: documents[i].evaluation)
        documents[i].project = snapshot.project; documents[i].model = snapshot.model; documents[i].evaluation = snapshot.evaluation
        documents[i].isEdited = true; documents[i].revision += 1
        if selection == id {
            if snapshot.model == nil { showNeural = false }
            if !snapshot.project.sequences.indices.contains(sequenceIndex) { sequenceIndex = 0; frame = 0 }
            evaluateCurrent()
        }
        if let undo { register(inverse, for: id, undo: undo, action: action) }
    }

    func clearRecents() { recents = []; defaults.removeObject(forKey: Self.recentsKey) }

    /// Puts a project first in the recent list (at most `recentsLimit`, no duplicates).
    func noteRecent(_ url: URL) {
        recents = [url] + recents.filter { $0.standardizedFileURL != url.standardizedFileURL }
        recents = Array(recents.prefix(Self.recentsLimit))
        defaults.set(recents.map(\.path), forKey: Self.recentsKey)
    }

    func forgetRecent(_ url: URL) {
        recents.removeAll { $0.standardizedFileURL == url.standardizedFileURL }
        defaults.set(recents.map(\.path), forKey: Self.recentsKey)
    }

    // MARK: Playback

    func advance() {
        guard isPlaying, let doc = current, doc.project.sequences.indices.contains(sequenceIndex) else { return }
        frame = (frame + 1) % doc.project.sequences[sequenceIndex].frameCount
    }

    /// Moves the playhead by `delta` frames, wrapping, and pauses.
    func step(by delta: Int) {
        guard let doc = current, let seq = doc.project.sequences[safe: sequenceIndex] else { return }
        isPlaying = false
        frame = ((frame + delta) % seq.frameCount + seq.frameCount) % seq.frameCount
    }

    func selectSequence(_ index: Int) {
        guard let doc = current, doc.project.sequences.indices.contains(index) else { return }
        sequenceIndex = index; frame = 0
    }

    func cycleSequence(by delta: Int) {
        guard let n = current?.project.sequences.count, n > 0 else { return }
        selectSequence(((sequenceIndex + delta) % n + n) % n)
    }

    /// Shows one frame of one body: used by the qualification panel and the energy timeline.
    func jump(sequence: Int, frame: Int, shape: Int?) {
        guard let doc = current, let seq = doc.project.sequences[safe: sequence] else { return }
        isPlaying = false
        sequenceIndex = sequence
        self.frame = min(max(frame, 0), seq.frameCount - 1)
        shapeIndex = shape.flatMap { doc.project.shapes.indices.contains($0) ? $0 : nil }
    }

    // MARK: Evaluation

    /// Energy of the trained garment against plain skinning, computed in the background.
    func evaluateCurrent() {
        guard let doc = current, let model = doc.model, doc.evaluation == nil, !isEvaluating else { return }
        // A finished Train job measures its own result and hands it to the document.
        guard !jobs.contains(where: { $0.appliesToDocument && $0.documentID == doc.id && $0.awaitingEvaluation }) else { return }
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

/// A fix the error alert can offer.
enum ErrorFix: Equatable, Sendable {
    /// Open "Bring Your Own Garment", which says how to export a body, a garment and animation.
    case openGarmentGuide
    /// Run the garment check, which names what is wrong and how to fix it.
    case checkGarment

    var title: String {
        switch self {
        case .openGarmentGuide: String(localized: "Open the Garment Guide")
        case .checkGarment: String(localized: "Check Garment")
        }
    }
}

final class StopBox: @unchecked Sendable {
    private let lock = NSLock(); private var stopped = false
    var isStopped: Bool { lock.withLock { stopped } }
    func stop() { lock.withLock { stopped = true } }
}

/// Carries the window's undo manager into an undo handler (only ever touched on the main actor).
private final class UndoBox: @unchecked Sendable {
    weak var manager: UndoManager?
    init(_ manager: UndoManager) { self.manager = manager }
}

extension ClothProject {
    /// The project as worn by one body: nil is its own body, otherwise `shapes[shape]` (the library's
    /// `variants`, computed for that one shape only).
    func variant(_ shape: Int?) -> ClothProject {
        guard let shape, shapes.indices.contains(shape) else { var base = self; base.shapes = []; return base }
        var one = self; one.shapes = [shapes[shape]]
        return one.variants[1]
    }
}

/// CPU pose evaluation for the viewport (body, skinned garment and neural garment).
struct PosedFrame {
    var body: [SIMD3<Float>], garment: [SIMD3<Float>]

    /// Network input for one frame, built as `ClothEvaluation` builds it: driver rotations and root motion,
    /// gravity for v2+ models (the sequence's override or the material's), then shape features for models
    /// with shape inputs. Nil when the project lacks a joint the model needs.
    static func features(_ project: ClothProject, sequence: Int, frame: Int, model: NeuralClothModel) -> [Float]? {
        let seq = project.sequences[sequence]
        guard let layout = try? ClothFeatureLayout(model: model.header, skeleton: project.skeleton) else { return nil }
        let shape = Kinematics.shapeFeatures(skeleton: project.skeleton, body: project.body, joints: layout.shapeJoints)
        return layout.features(sequence: seq, frame: frame, skeleton: project.skeleton,
                               gravity: seq.gravity ?? project.material.gravity, shape: shape)
    }

    /// `shape` previews one of the project's body shapes (pass `StudioModel.previewShape`); nil is the base body.
    static func evaluate(_ doc: StudioDocument, sequence: Int, frame: Int, neural: Bool, shape: Int? = nil, state: inout [Float]) -> PosedFrame {
        let p = doc.project.variant(shape), seq = p.sequences[sequence]
        let matrices = Kinematics.skinningMatrices(skeleton: p.skeleton, model: Kinematics.modelTransforms(skeleton: p.skeleton, sequence: seq, frame: frame))
        var garmentRest = p.garment.vertices
        if neural, let model = doc.model, let input = features(p, sequence: sequence, frame: frame, model: model) {
            let (w, next) = model.step(features: input, state: state)
            state = next
            garmentRest = zip(garmentRest, model.displacement(weights: w)).map { $0 + $1 }
        }
        return PosedFrame(body: Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices),
                          garment: Kinematics.skin(garmentRest, skin: p.garment.skin, matrices: matrices))
    }
}
