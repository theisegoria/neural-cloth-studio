import Foundation
import NeuralClothKit
import Observation
import simd

// MARK: Energy timeline

struct EnergyTimelineKey: Hashable, Sendable {
    var document: StudioDocument.ID, revision: Int, sequence: Int, shape: Int?
}

/// Total garment energy per frame of one sequence (joules), for plain skinning and, with a model,
/// after the neural displacement. Measured as `ClothEvaluation` measures, frame by frame.
struct EnergyTimeline: Sendable {
    var skinned: [Double]
    var neural: [Double]?

    /// The series the "worst frame" controls rank: neural when there is a model, otherwise skinned.
    var ranked: [Double] { neural ?? skinned }

    /// Frames from highest energy down, keeping only local peaks (so one bad stretch is one stop).
    var worstFrames: [Int] {
        let e = ranked
        let peaks = e.indices.filter { i in (i == 0 || e[i] >= e[i - 1]) && (i == e.count - 1 || e[i] >= e[i + 1]) }
        return peaks.sorted { e[$0] > e[$1] }
    }

    /// The next worst frame after `frame` in `worstFrames` order, wrapping to the worst.
    func nextWorst(after frame: Int) -> Int? {
        let order = worstFrames
        guard !order.isEmpty else { return nil }
        if let i = order.firstIndex(of: frame) { return order[(i + 1) % order.count] }
        return order[0]
    }

    static func compute(project: ClothProject, sequence: Int, model: NeuralClothModel?, shouldContinue: () -> Bool) -> EnergyTimeline? {
        let seq = project.sequences[sequence]
        let rest = ClothRest(project: project)
        let topology = TriangleContactTopology(rest: project.body.vertices, triangles: project.body.triangles)
        var measured = project; measured.material.gravity = seq.gravity ?? project.material.gravity
        var skinned: [Double] = [], neural: [Double] = [], state: [Float] = []
        skinned.reserveCapacity(seq.frameCount)
        let runsModel = model.map { PosedFrame.features(project, sequence: sequence, frame: 0, model: $0) != nil } ?? false
        for f in 0..<seq.frameCount {
            guard shouldContinue() else { return nil }
            let matrices = Kinematics.skinningMatrices(skeleton: project.skeleton, model: Kinematics.modelTransforms(skeleton: project.skeleton, sequence: seq, frame: f))
            let base = Kinematics.skin(project.garment.vertices, skin: project.garment.skin, matrices: matrices)
            let body = Kinematics.skin(project.body.vertices, skin: project.body.skin, matrices: matrices)
            let surface = TriangleContactSearch(topology: topology, positions: body)
            let contacts = base.compactMap { surface.nearest($0) }
            guard contacts.count == base.count else { return nil }
            skinned.append(ClothEnergy.evaluate(project: measured, rest: rest, positions: base,
                                                bodyPoints: contacts.map(\.point), bodyNormals: contacts.map(\.normal)).total)
            if runsModel, let model, let input = PosedFrame.features(project, sequence: sequence, frame: f, model: model) {
                let (w, next) = model.step(features: input, state: state)
                state = next
                let displaced = zip(project.garment.vertices, model.displacement(weights: w)).map { $0 + $1 }
                let posed = Kinematics.skin(displaced, skin: project.garment.skin, matrices: matrices)
                let near = zip(posed, contacts).compactMap { surface.nearest($0, hint: $1.triangle) }
                guard near.count == posed.count else { return nil }
                neural.append(ClothEnergy.evaluate(project: measured, rest: rest, positions: posed,
                                                   bodyPoints: near.map(\.point), bodyNormals: near.map(\.normal)).total)
            }
        }
        return EnergyTimeline(skinned: skinned, neural: runsModel ? neural : nil)
    }
}

extension StudioModel {
    var timelineKey: EnergyTimelineKey? {
        guard let doc = current, doc.project.sequences.indices.contains(sequenceIndex) else { return nil }
        return EnergyTimelineKey(document: doc.id, revision: doc.revision, sequence: sequenceIndex, shape: previewShape)
    }

    var currentTimeline: EnergyTimeline? { timelineKey.flatMap { timelines[$0] } }

    /// Computes the current sequence's timeline off the main actor unless it is cached. Called from a
    /// view task keyed on `timelineKey`, so a change of sequence, shape or revision cancels the old run.
    func loadTimeline() async {
        guard let key = timelineKey, timelines[key] == nil, let doc = current else { return }
        let project = doc.project.variant(key.shape), model = doc.model, sequence = key.sequence
        timelineInFlight = key
        defer { if timelineInFlight == key { timelineInFlight = nil } }
        let stop = StopBox()
        let result = await withTaskCancellationHandler {
            await Task.detached(priority: .utility) {
                EnergyTimeline.compute(project: project, sequence: sequence, model: model, shouldContinue: { !stop.isStopped })
            }.value
        } onCancel: { stop.stop() }
        guard let result, !Task.isCancelled else { return }
        // Keep the cache small: older revisions of this document are stale.
        timelines = timelines.filter { $0.key.document != key.document || $0.key.revision == key.revision }
        timelines[key] = result
    }

    func jumpToNextWorstFrame() {
        guard let next = currentTimeline?.nextWorst(after: frame) else { return }
        isPlaying = false; frame = next
    }
}

// MARK: Input qualification

/// One sampled frame of one body: the closest the skinned garment comes to the body.
struct QualifiedFrame: Codable, Identifiable, Sendable, Hashable {
    var id: String { "\(shape ?? -1)-\(sequence)-\(frame)" }
    /// Nil for the project's own body, otherwise the index in `project.shapes`.
    var shape: Int?
    var body: String
    var sequence: Int
    var motion: String
    var frame: Int
    var minimumSignedDistance: Float
    var failedSamples: Int
    var samples: Int
}

/// The exported receipt: the library's merged `ClothInputQualification` plus the worst frames.
struct QualificationReceipt: Encodable {
    var format = "neural-cloth-studio/input-qualification/1"
    var project: String
    var date: Date
    var frameStride: Int
    var passed: Bool
    var qualification: ClothInputQualification
    var bodies: [String]
    var worstFrames: [QualifiedFrame]
}

/// Runs the library's `ClothInputQualification` (clearance of the skinned garment over every motion and
/// body shape) with its per-frame report, so it can show progress, stop early and name the worst frames.
/// The library prepares each body once and measures frames in parallel; the merged result is exactly
/// the whole-project qualification.
@MainActor @Observable
final class QualificationRun: Identifiable {
    enum Phase: Equatable { case running, finished, cancelled, failed(String) }

    let id = UUID()
    let document: StudioDocument.ID
    let revision: Int
    let projectName: String
    let frameStride: Int
    let started = Date()
    var phase = Phase.running
    var done = 0
    let total: Int
    var frames: [QualifiedFrame] = []
    var result: ClothInputQualification?
    private let stop = StopBox()

    var fraction: Double { Double(done) / Double(max(total, 1)) }
    var passed: Bool { phase == .finished && (result?.passed ?? false) }
    /// Frames ordered from least clearance up.
    var worst: [QualifiedFrame] { frames.sorted { $0.minimumSignedDistance < $1.minimumSignedDistance } }
    var failedFrames: Int { frames.filter { $0.failedSamples > 0 }.count }

    /// Called once when the run finishes (not when it is stopped or fails): passed or not.
    @ObservationIgnored var onFinish: ((Bool) -> Void)?

    init(document: StudioDocument, frameStride: Int) {
        self.document = document.id; revision = document.revision; projectName = document.project.name
        self.frameStride = max(frameStride, 1)
        let perBody = document.project.sequences.reduce(0) { $0 + ($1.frameCount + max(frameStride, 1) - 1) / max(frameStride, 1) }
        total = perBody * (1 + document.project.shapes.count)
        start(document.project)
    }

    func cancel() { stop.stop() }

    private func start(_ project: ClothProject) {
        let stride = frameStride, stop = stop
        Task.detached(priority: .userInitiated) { [weak self] in
            do {
                let names = [String(localized: "Base body")] + project.shapes.map(\.name)
                let motions = project.sequences.map(\.name)
                var batch: [QualifiedFrame] = []
                var lastReport = Date.distantPast
                let merged = try ClothInputQualification.evaluate(project, frameStride: stride, shouldContinue: { !stop.isStopped }) { f in
                    batch.append(QualifiedFrame(shape: f.variant == 0 ? nil : f.variant - 1, body: names[f.variant], sequence: f.sequence,
                                                motion: motions[f.sequence], frame: f.frame, minimumSignedDistance: f.minimumSignedDistance,
                                                failedSamples: f.failedSamples, samples: f.samples))
                    if Date().timeIntervalSince(lastReport) > 0.1 {
                        let out = batch; batch = []; lastReport = Date()
                        Task { @MainActor [weak self] in self?.report(out) }
                    }
                }
                let out = batch
                await self?.report(out)
                await self?.end(merged == nil ? .cancelled : .finished, merged: merged)
            } catch {
                await self?.end(.failed("\(error)"), merged: nil)
            }
        }
    }

    private func report(_ batch: [QualifiedFrame]) {
        frames += batch; done += batch.count
    }

    private func end(_ phase: Phase, merged: ClothInputQualification?) {
        self.phase = phase; result = merged
        if let merged { done = max(done, merged.frames) }
        if phase == .finished { onFinish?(merged?.passed ?? false) }
    }

    func receipt() -> QualificationReceipt? {
        guard phase == .finished, let result else { return nil }
        let bodies = Array(Set(frames.map(\.body))).sorted()
        return QualificationReceipt(project: projectName, date: started, frameStride: frameStride, passed: result.passed,
                                    qualification: result, bodies: bodies, worstFrames: Array(worst.prefix(20)))
    }

    func receiptJSON() throws -> Data? {
        guard let receipt = receipt() else { return nil }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
        return try encoder.encode(receipt)
    }
}

extension StudioModel {
    /// Starts (or restarts) qualification of the current project.
    func qualifyCurrent(frameStride: Int = 1) {
        guard let doc = current else { return }
        qualification?.cancel()
        let run = QualificationRun(document: doc, frameStride: frameStride)
        run.onFinish = { [weak self] passed in self?.cue(passed ? .qualifyPassed : .qualifyFailed) }
        qualification = run
    }

    /// The run for the current document, if it is still for this revision.
    var currentQualification: QualificationRun? {
        guard let q = qualification, let doc = current, q.document == doc.id else { return nil }
        return q
    }
}
