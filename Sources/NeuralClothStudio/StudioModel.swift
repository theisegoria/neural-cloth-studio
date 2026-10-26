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
    static func == (a: StudioDocument, b: StudioDocument) -> Bool { a.id == b.id }
    func hash(into h: inout Hasher) { h.combine(id) }
}

struct LossSample: Identifiable {
    let id = UUID()
    let step: Int, phase: TrainingPhase, term: String, value: Double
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
    // Training.
    var isTraining = false
    var progress: TrainingProgress?
    var history: [LossSample] = []
    var errorMessage: String?
    private var stopRequested = StopBox()

    var current: StudioDocument? {
        get { documents.first { $0.id == selection } }
        set { if let newValue, let i = documents.firstIndex(where: { $0.id == newValue.id }) { documents[i] = newValue } }
    }

    init() { addDemo() }

    func addDemo() {
        let doc = StudioDocument(url: nil, project: DemoProject.make())
        documents.append(doc); selection = doc.id
    }

    func open(_ url: URL) {
        do {
            let project = try ClothProject.load(from: url)
            let doc = StudioDocument(url: url, project: project)
            documents.append(doc); selection = doc.id; frame = 0; sequenceIndex = 0
        } catch { errorMessage = "\(error)" }
    }

    func importModel(_ url: URL) {
        guard var doc = current else { return }
        do {
            let model = try NeuralClothModel(data: Data(contentsOf: url))
            guard model.header.garmentVertices == doc.project.garment.vertices.count else {
                errorMessage = "That model was trained for a different garment."; return
            }
            doc.model = model; current = doc; showNeural = true
        } catch { errorMessage = "\(error)" }
    }

    func exportModel(to url: URL) {
        guard let model = current?.model else { return }
        do { try model.encoded().write(to: url, options: .atomic) } catch { errorMessage = "\(error)" }
    }

    func advance() {
        guard isPlaying, let doc = current, doc.project.sequences.indices.contains(sequenceIndex) else { return }
        frame = (frame + 1) % doc.project.sequences[sequenceIndex].frameCount
    }

    func startTraining() {
        guard !isTraining, let doc = current else { return }
        isTraining = true; history = []; progress = nil; errorMessage = nil
        let stop = StopBox(); stopRequested = stop
        let project = doc.project, id = doc.id
        Task.detached(priority: .userInitiated) {
            do {
                let trainer = try NeuralClothTrainer(project: project)
                let model = try trainer.train(reportInterval: 25, progress: { p in
                    Task { @MainActor in self.record(p) }
                }, shouldContinue: { !stop.isStopped })
                await MainActor.run {
                    if let i = self.documents.firstIndex(where: { $0.id == id }) { self.documents[i].model = model }
                    self.isTraining = false; self.showNeural = true
                }
            } catch {
                await MainActor.run { self.errorMessage = "\(error)"; self.isTraining = false }
            }
        }
    }

    func stopTraining() { stopRequested.stop() }

    private func record(_ p: TrainingProgress) {
        progress = p
        let offset = p.phase == .dynamics ? (current?.project.training.staticSteps ?? 0) : 0
        for (term, value) in [("Total", p.loss), ("Membrane", p.membrane), ("Bending", p.bending), ("Collision", p.collision), ("Inertia", p.inertia)] {
            history.append(LossSample(step: offset + p.step, phase: p.phase, term: term, value: Double(value)))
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
            let (w, next) = model.step(features: Kinematics.features(skeleton: p.skeleton, sequence: seq, frame: frame, drivers: drivers), state: state)
            state = next
            garmentRest = zip(garmentRest, model.displacement(weights: w)).map { $0 + $1 }
        }
        return PosedFrame(body: Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices),
                          garment: Kinematics.skin(garmentRest, skin: p.garment.skin, matrices: matrices))
    }
}
