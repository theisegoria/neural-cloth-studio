import Foundation
import simd

/// Everything the training graph needs for one body frame, cached on the CPU. When predicted
/// contacts are enabled, the cache is specific to the static network snapshot.
public struct FrameInputs: Sendable {
    public var features: [Float]          // raw (unnormalised) features, length F
    public var gravity: [Float]           // 3: this frame's gravity, m/s^2
    public var blendedSkin: [Float]       // V x 12: per-vertex blended 3x4 skin matrix rows
    public var bodyPoints: [Float]        // V x 3: nearest posed body point to each skinned garment vertex
    public var bodyNormals: [Float]       // V x 3: that body point's normal
    public var pinTargets: [Float]        // P x 3: skinned rest positions of pinned vertices
}

/// Frames of every pose sequence, sampled as windows of consecutive frames for the dynamic
/// branch and the inertia loss. Deterministic for a given seed.
public final class TrainingDataset: @unchecked Sendable {
    public struct FrameID: Hashable, Sendable { public var sequence: Int; public var frame: Int; public var shape: Int = 0 }
    public let project: ClothProject
    public let layout: ClothFeatureLayout
    public let drivers: [Int]
    public let featureSize: Int
    /// The project's body, then each body shape.
    public let variants: [ClothProject]
    public let rests: [ClothRest]
    public let shapeInputs: [[Float]]
    /// Sequence indices that training batches draw from, and those held out for validation.
    public let trainingSequences: [Int], validationSequences: [Int]
    /// Per variant: the body's contact topology (refit per frame, not rebuilt) and each garment vertex's nearest body
    /// triangle at rest, which seeds that vertex's posed query.
    let contactTopologies: [TriangleContactTopology]
    let contactHints: [[Int32]]
    public private(set) var featureMean: [Float] = []
    public private(set) var featureScale: [Float] = []
    private struct CacheKey: Hashable { let id: FrameID; let generation: Int }
    private var cache: [CacheKey: FrameInputs] = [:]
    private var contactSource: NeuralClothModel?
    private var contactGeneration = 0

    func setContactSource(_ model: NeuralClothModel?, generation: Int) {
        lock.lock()
        contactSource = model
        contactGeneration = generation
        cache.removeAll(keepingCapacity: true)
        lock.unlock()
    }
    private let lock = NSLock()
    private let cacheLimit: Int
    private var random: SplitMix64

    public init(project: ClothProject, cacheBytes: Int = 1 << 30) throws {
        try project.validate()
        self.project = project
        let held = project.training.validationSequences ?? []
        for name in held where !project.sequences.contains(where: { $0.name == name }) {
            throw ClothProjectError.invalid("validation sequence \(name) is not in the project")
        }
        let validation = project.sequences.indices.filter { held.contains(project.sequences[$0].name) }
        let training = project.sequences.indices.filter { !validation.contains($0) }
        validationSequences = validation; trainingSequences = training
        guard training.contains(where: { project.sequences[$0].frameCount >= project.training.window }) else {
            throw ClothProjectError.invalid("no training sequence (outside the validation set) is as long as the training window")
        }
        guard validation.isEmpty || validation.contains(where: { project.sequences[$0].frameCount >= project.training.window }) else {
            throw ClothProjectError.invalid("no validation sequence is as long as the training window")
        }
        layout = ClothFeatureLayout(training: project.training, skeleton: project.skeleton)
        drivers = layout.drivers
        featureSize = layout.size
        variants = project.variants
        rests = variants.map { ClothRest(project: $0) }
        shapeInputs = variants.map { $0.shapeFeatures() }
        let topologies = variants.map { TriangleContactTopology(rest: $0.body.vertices, triangles: $0.body.triangles) }
        contactTopologies = topologies
        contactHints = zip(variants, topologies).map { p, topology in
            let rest = TriangleContactSearch(topology: topology, positions: p.body.vertices)
            return p.garment.vertices.map { Int32(rest.nearest($0)?.triangle ?? -1) }
        }
        let perFrame = project.garment.vertices.count * 18 * 4 + featureSize * 4
        cacheLimit = max(64, cacheBytes / max(perFrame, 1))
        random = SplitMix64(seed: project.training.seed)
        computeNormalisation()
    }

    /// Per-feature mean and inverse standard deviation over every frame of every training sequence (held-out ones
    /// excluded, so validation measures poses the network has never been normalised on either).
    private func computeNormalisation() {
        var sum = [Double](repeating: 0, count: featureSize), sum2 = sum, n = 0.0
        for s in trainingSequences {
            let seq = project.sequences[s]
            for f in 0..<seq.frameCount {
                let x = layout.features(sequence: seq, frame: f, skeleton: project.skeleton, gravity: seq.gravity ?? project.material.gravity, shape: [])
                let motion = x.count
                for i in 0..<motion { sum[i] += Double(x[i]); sum2[i] += Double(x[i]) * Double(x[i]) }
                n += 1
            }
        }
        // Each shape counts as much as the whole corpus: every shape is seen with every frame.
        let motion = featureSize - project.shapeInputSize
        for shape in shapeInputs { for (i, x) in shape.enumerated() {
            sum[motion + i] += Double(x) * n / Double(shapeInputs.count); sum2[motion + i] += Double(x) * Double(x) * n / Double(shapeInputs.count)
        } }
        featureMean = sum.map { Float($0 / n) }
        featureScale = (0..<featureSize).map { i in
            let variance = max(sum2[i] / n - (sum[i] / n) * (sum[i] / n), 0)
            return variance > 1e-10 ? Float(1 / variance.squareRoot()) : 1
        }
    }

    /// Replaces the normalisation with a checkpoint's, so a resumed run feeds exactly the features it trained on.
    func restoreNormalisation(mean: [Float], scale: [Float]) throws {
        guard mean.count == featureSize, scale.count == featureSize else { throw ClothProjectError.invalid("checkpoint feature size differs from the project") }
        featureMean = mean; featureScale = scale
    }

    /// The window sampler's state before its next draw; setting it replays the draws from that point.
    public var samplerState: UInt64 {
        get { random.state }
        set { random = SplitMix64(seed: newValue) }
    }

    public func normalise(_ x: [Float]) -> [Float] { (0..<featureSize).map { (x[$0] - featureMean[$0]) * featureScale[$0] } }

    /// Peak |weight| per basis vector over sequences spread through the corpus, each on one body, run as the engine runs them.
    public func peakWeights(of model: NeuralClothModel, sequences: Int = 32, frames: Int = 240) -> [Float] {
        var peaks = [Float](repeating: 0, count: model.header.basisSize)
        let every = max(1, project.sequences.count / sequences)
        for (order, s) in stride(from: 0, to: project.sequences.count, by: every).enumerated() {
            let sequence = project.sequences[s], shape = shapeInputs[order % shapeInputs.count]
            var state: [Float] = []
            for f in 0..<min(sequence.frameCount, frames) {
                let x = layout.features(sequence: sequence, frame: f, skeleton: project.skeleton, gravity: sequence.gravity ?? project.material.gravity, shape: shape)
                let result = model.step(features: x, state: state)
                state = result.state
                for (k, w) in result.weights.enumerated() { peaks[k] = max(peaks[k], abs(w)) }
            }
        }
        return peaks
    }

    /// A batch of windows: `batch` windows of `window` consecutive frames each (row-major frames).
    public func sampleWindows(batch: Int, window: Int) -> [FrameID] {
        Self.windows(from: trainingSequences, of: project, shapes: variants.count, batch: batch, window: window, random: &random)
    }

    /// A fixed validation set: `count` batches of windows from the held-out sequences, drawn from their own generator so
    /// they are the same at every report and never disturb the training sampler. Empty without validation sequences.
    public func validationWindows(batch: Int, window: Int, count: Int) -> [[FrameID]] {
        guard !validationSequences.isEmpty else { return [] }
        var generator = SplitMix64(seed: project.training.seed ^ 0x5641_4C49_4441_5445)
        return (0..<count).map { _ in Self.windows(from: validationSequences, of: project, shapes: variants.count, batch: batch, window: window, random: &generator) }
    }

    private static func windows(from sequences: [Int], of project: ClothProject, shapes: Int, batch: Int, window: Int,
                                random: inout SplitMix64) -> [FrameID] {
        let eligible = sequences.filter { project.sequences[$0].frameCount >= window }
        precondition(!eligible.isEmpty, "no sequence is as long as the training window")
        var ids: [FrameID] = []; ids.reserveCapacity(batch * window)
        for _ in 0..<batch {
            let s = eligible[Int(random.next() % UInt64(eligible.count))], seq = project.sequences[s]
            let start = Int(random.next() % UInt64(seq.frameCount - window + 1))
            let shape = shapes > 1 ? Int(random.next() % UInt64(shapes)) : 0
            for t in 0..<window { ids.append(FrameID(sequence: s, frame: start + t, shape: shape)) }
        }
        return ids
    }

    /// Inputs for many frames, computed concurrently and cached.
    public func inputs(for ids: [FrameID]) -> [FrameInputs] {
        var result = [FrameInputs?](repeating: nil, count: ids.count)
        var missing: [Int] = []
        lock.lock()
        let generation = contactGeneration, source = contactSource
        for (i, id) in ids.enumerated() {
            if let hit = cache[CacheKey(id: id, generation: generation)] { result[i] = hit }
            else { missing.append(i) }
        }
        lock.unlock()
        let missingIDs = missing.map { ids[$0] }
        let computed = DisjointWrites<FrameInputs?>(count: missingIDs.count, initial: nil)
        DispatchQueue.concurrentPerform(iterations: missingIDs.count) { k in computed[k] = self.compute(missingIDs[k], contactSource: source) }
        lock.lock()
        for (k, i) in missing.enumerated() {
            result[i] = computed[k]
            if generation == contactGeneration, cache.count < cacheLimit {
                cache[CacheKey(id: ids[i], generation: generation)] = computed[k]
            }
        }
        lock.unlock()
        return result.map { $0! }
    }

    func features(for id: FrameID) -> [Float] {
        let p = variants[id.shape], seq = p.sequences[id.sequence]
        return layout.features(sequence: seq, frame: id.frame, skeleton: p.skeleton,
                               gravity: seq.gravity ?? p.material.gravity, shape: shapeInputs[id.shape])
    }

    private func compute(_ id: FrameID, contactSource: NeuralClothModel?) -> FrameInputs {
        let p = variants[id.shape], seq = p.sequences[id.sequence]
        let model = Kinematics.modelTransforms(skeleton: p.skeleton, sequence: seq, frame: id.frame)
        let matrices = Kinematics.skinningMatrices(skeleton: p.skeleton, model: model)
        var blended = [Float](repeating: 0, count: 12 * p.garment.vertices.count)
        Kinematics.blendedSkin(skin: p.garment.skin, matrices: matrices, into: &blended, offset: 0)
        let garmentBase = Kinematics.skin(p.garment.vertices, skin: p.garment.skin, matrices: matrices)
        let gravity = seq.gravity ?? p.material.gravity
        let features = features(for: id)
        let predicted: [SIMD3<Float>]? = contactSource.map { model in
            let displaced = zip(p.garment.vertices, model.displacement(weights: model.staticWeights(features))).map(+)
            return Kinematics.skin(displaced, skin: p.garment.skin, matrices: matrices)
        }
        let body = Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices)
        let surface = TriangleContactSearch(topology: contactTopologies[id.shape], positions: body)
        let hints = contactHints[id.shape]
        var points = [Float](repeating: 0, count: 3 * garmentBase.count), normals = points
        for (v, x) in garmentBase.enumerated() {
            let base = surface.nearest(x, hint: Int(hints[v]))!
            let hit = predicted.flatMap { surface.nearest($0[v], hint: base.triangle) } ?? base
            points[3 * v] = hit.point.x; points[3 * v + 1] = hit.point.y; points[3 * v + 2] = hit.point.z
            normals[3 * v] = hit.normal.x; normals[3 * v + 1] = hit.normal.y; normals[3 * v + 2] = hit.normal.z
        }
        let pins = p.pinned.flatMap { v -> [Float] in let x = garmentBase[Int(v)]; return [x.x, x.y, x.z] }
        return FrameInputs(features: features,
                           gravity: [gravity.x, gravity.y, gravity.z],
                           blendedSkin: blended, bodyPoints: points, bodyNormals: normals, pinTargets: pins)
    }
}

/// Draws training batches one ahead: while the caller runs step s on the GPU, batch s+1's inputs are computed on the
/// CPU. Windows are drawn on the caller's thread in order, so the sample sequence is exactly the synchronous one.
/// With `prepare`, each batch is also turned into its final form (the trainer packs it into GPU buffers) on the
/// prefetch queue, so the caller's thread does nothing but run the step.
public final class TrainingBatchPrefetch: @unchecked Sendable {
    public struct Batch: Sendable {
        public let ids: [TrainingDataset.FrameID]; public let frames: [FrameInputs]
        /// What `prepare` made of this batch, when there is a `prepare`.
        public let prepared: (any Sendable)?
        public init(ids: [TrainingDataset.FrameID], frames: [FrameInputs], prepared: (any Sendable)? = nil) {
            self.ids = ids; self.frames = frames; self.prepared = prepared
        }
    }
    public typealias Prepare = @Sendable (_ ids: [TrainingDataset.FrameID], _ frames: [FrameInputs]) -> any Sendable
    private final class Pending: @unchecked Sendable {
        let ids: [TrainingDataset.FrameID]; let group = DispatchGroup(); var frames: [FrameInputs] = []; var prepared: (any Sendable)?
        /// The sampler state this batch was drawn from: where a resumed run must restart, since the batch is not yet used.
        let sampler: UInt64
        init(ids: [TrainingDataset.FrameID], sampler: UInt64) { self.ids = ids; self.sampler = sampler }
    }
    public let dataset: TrainingDataset
    let batch: Int, window: Int
    private let prepare: Prepare?
    private var pending: Pending?
    private let queue = DispatchQueue(label: "neural-cloth.batch-prefetch", qos: .userInitiated)

    public init(dataset: TrainingDataset, batch: Int, window: Int, prepare: Prepare? = nil) {
        self.dataset = dataset; self.batch = batch; self.window = window; self.prepare = prepare
    }

    private func start() -> Pending {
        let sampler = dataset.samplerState
        let job = Pending(ids: dataset.sampleWindows(batch: batch, window: window), sampler: sampler), dataset = dataset, prepare = prepare
        queue.async(group: job.group) {
            job.frames = dataset.inputs(for: job.ids)
            job.prepared = prepare?(job.ids, job.frames)
        }
        return job
    }

    /// This step's batch; the next one starts computing before this returns.
    public func next() -> Batch {
        let current = pending ?? start()
        current.group.wait()
        pending = start()
        return Batch(ids: current.ids, frames: current.frames, prepared: current.prepared)
    }

    /// The sampler state that draws the next batch `next()` returns: the drawn-ahead batch's origin when one is pending.
    public var resumeSamplerState: UInt64 { pending?.sampler ?? dataset.samplerState }

    deinit { pending?.group.wait() }
}

/// Fixed-size buffer written concurrently at disjoint indices (each iteration owns one slot).
final class DisjointWrites<Element>: @unchecked Sendable {
    private let storage: UnsafeMutableBufferPointer<Element>
    init(count: Int, initial: Element) { storage = .allocate(capacity: count); storage.initialize(repeating: initial) }
    deinit { storage.deinitialize(); storage.deallocate() }
    subscript(i: Int) -> Element { get { storage[i] } set { storage[i] = newValue } }
}

/// Small deterministic PRNG (Steele, Lea & Flood 2014).
public struct SplitMix64: Sendable {
    /// The whole generator state: `SplitMix64(seed: g.state)` continues exactly where `g` is.
    public private(set) var state: UInt64
    public init(seed: UInt64) { state = seed }
    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    /// Standard normal sample (Box-Muller).
    public mutating func normal() -> Float {
        let u1 = max(Double(next() >> 11) / Double(1 << 53), 1e-300), u2 = Double(next() >> 11) / Double(1 << 53)
        return Float((-2 * log(u1)).squareRoot() * cos(2 * .pi * u2))
    }
}
