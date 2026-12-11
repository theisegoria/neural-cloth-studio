import Foundation
import Metal
import MetalPerformanceShadersGraph

public enum TrainingPhase: String, Sendable, Codable { case statics = "static", dynamics = "dynamic" }

public struct TrainingProgress: Sendable, Codable, Equatable {
    public var phase: TrainingPhase
    public var step: Int, phaseSteps: Int
    /// Mean energy per frame (J) and its terms, weighted as trained.
    public var loss: Float
    public var membrane: Float, bending: Float, gravity: Float, collision: Float, inertia: Float, pinning: Float
    public var stepsPerSecond: Double
    /// Mean energy per frame of the held-out validation windows under this phase's loss (nil without validation sequences).
    public var validation: Float? = nil
    public var learningRate: Float? = nil
    public var gradientNorm: Float? = nil
}

public enum NeuralClothTrainingError: Error, CustomStringConvertible {
    case noMetalDevice, mixedFrameRates, nonFinite(Int, checkpoint: URL?, learningRate: Float)
    public var description: String {
        switch self {
        case .noMetalDevice: "No Metal device"
        case .mixedFrameRates: "Dynamic training needs one frame rate across sequences"
        case .nonFinite(let step, let checkpoint, let rate):
            "Loss became non-finite at step \(step)" + (checkpoint.map { ". Resume with --resume \($0.path) --lr \(rate / 2)" } ?? "")
        }
    }
}

/// Unsupervised physics-loss trainer on MPSGraph (GPU). The graph holds both branches:
/// static w_s = MLP(f) and dynamic w_d = head(GRU(f_1..T)); displacement D = w * basis
/// (rest space), posed garment P = blendedSkin * [rest + D; 1]. Phase 1 trains the MLP and
/// basis on the quasi-static energy; phase 2 trains the GRU and head on the full energy
/// with inertia, keeping phase-1 parameters frozen.
public final class NeuralClothTrainer: @unchecked Sendable {
    public let dataset: TrainingDataset
    let project: ClothProject
    let rest: ClothRest
    let device: MTLDevice, queue: MTLCommandQueue, graphDevice: MPSGraphDevice
    let graph = MPSGraph()
    let B: Int, T: Int, N: Int, F: Int, V: Int, K: Int, H: Int, P: Int
    let timeStep: Float
    let burnIn: Int
    let learningRate: MPSGraphTensor

    // Placeholders.
    let features: MPSGraphTensor, skin: MPSGraphTensor, bodyPoints: MPSGraphTensor, bodyNormals: MPSGraphTensor, gravityInput: MPSGraphTensor
    let pinTargets: MPSGraphTensor?
    /// Rest quantities of the graded garment: constants for one body, per-frame placeholders across body shapes.
    struct RestTensors { var positions, m00, m10, m01, m11, area, angle, hingeWeight, mass: MPSGraphTensor }
    private(set) var restTensors: RestTensors!
    let graded: Bool
    /// Batches are drawn one step ahead, so the CPU prepares step s+1's inputs while the GPU runs step s. Dropped on
    /// restore, so the next batch is drawn from the checkpoint's sampler state rather than the stale one.
    private var prefetch: TrainingBatchPrefetch?
    private var contactGeneration = 0
    private var contactSnapshot: [String: [Float]] = [:]
    private var contactParameters: [Parameter] { staticParameters + [basis!] }

    private func contactModel(values: [String: [Float]], mean: [Float], scale: [Float]) throws -> NeuralClothModel {
        try NeuralClothModel.assemble(project: project, featureSize: F, featureMean: mean, featureScale: scale,
                                      includeDynamics: false) { values[$0]! }
    }

    private func refreshContacts() throws {
        let sampler = prefetch?.resumeSamplerState ?? dataset.samplerState
        prefetch = nil
        dataset.samplerState = sampler
        let parameters = contactParameters
        let out = graph.run(with: queue, feeds: [:], targetTensors: parameters.map(\.value), targetOperations: nil)
        let values = Dictionary(uniqueKeysWithValues: parameters.map { ($0.name, read(out[$0.value]!)) })
        let model = try contactModel(values: values, mean: dataset.featureMean, scale: dataset.featureScale)
        contactSnapshot = values
        contactGeneration += 1
        dataset.setContactSource(model, generation: contactGeneration)
    }
    private var batches: TrainingBatchPrefetch {
        if let prefetch { return prefetch }
        // Each batch is packed into the graph's input buffers on the prefetch queue, off this thread.
        let packer = self.packer
        let p = TrainingBatchPrefetch(dataset: dataset, batch: B, window: T) { ids, frames in packer.pack(ids: ids, frames: frames) }
        prefetch = p; return p
    }
    /// Graded rest tensors per body shape, flattened once rather than on every step.
    private var gradedRest: [(tensor: MPSGraphTensor, size: Int, width: Int, values: [[Float]])] = []
    // Parameters.
    struct Parameter { let name: String; let value: MPSGraphTensor; let shape: [Int] }
    private(set) var staticParameters: [Parameter] = [], dynamicParameters: [Parameter] = []
    private(set) var basis: Parameter!
    /// Every graph variable (parameters, Adam moments, beta powers): the state a checkpoint holds, in creation order.
    private(set) var variables: [Parameter] = []
    /// Per variable, a placeholder and the assign that loads it, so a checkpoint restores into the built graph.
    private var loaders: [String: (placeholder: MPSGraphTensor, assign: MPSGraphOperation)] = [:]
    /// Phase and steps completed in it; `train` continues from here.
    public private(set) var position: (phase: TrainingPhase, step: Int) = (.statics, 0)
    /// Every progress report so far (restored with a checkpoint).
    public private(set) var reports: [TrainingProgress] = []
    // Outputs.
    private(set) var staticLoss: MPSGraphTensor!, dynamicLoss: MPSGraphTensor!
    private(set) var staticTerms: [MPSGraphTensor] = [], dynamicTerms: [MPSGraphTensor] = []
    private var staticGradientNorm: MPSGraphTensor?, dynamicGradientNorm: MPSGraphTensor?
    private(set) var staticUpdates: [MPSGraphOperation] = [], dynamicUpdates: [MPSGraphOperation] = []

    public init(project: ClothProject) throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { throw NeuralClothTrainingError.noMetalDevice }
        self.device = device; self.queue = queue; graphDevice = MPSGraphDevice(mtlDevice: device)
        dataset = try TrainingDataset(project: project)
        self.project = project; rest = ClothRest(project: project)
        let c = project.training
        B = c.batchSize; T = c.window; N = B * T; F = dataset.featureSize; V = project.garment.vertices.count
        K = c.basisSize; H = c.dynamicHidden; P = project.pinned.count
        let rates = Set(project.sequences.map(\.framesPerSecond))
        if c.dynamicSteps > 0, rates.count != 1 { throw NeuralClothTrainingError.mixedFrameRates }
        timeStep = 1 / (project.sequences.first?.framesPerSecond ?? 30)
        burnIn = c.burnInFrames ?? 0
        learningRate = graph.placeholder(shape: [1].ns, dataType: .float32, name: "learningRate")
        features = graph.placeholder(shape: [B, T + burnIn, F].ns, dataType: .float32, name: "features")
        skin = graph.placeholder(shape: [N, V, 3, 4].ns, dataType: .float32, name: "blendedSkin")
        bodyPoints = graph.placeholder(shape: [N, V, 3].ns, dataType: .float32, name: "bodyPoints")
        bodyNormals = graph.placeholder(shape: [N, V, 3].ns, dataType: .float32, name: "bodyNormals")
        pinTargets = P > 0 ? graph.placeholder(shape: [N, P, 3].ns, dataType: .float32, name: "pinTargets") : nil
        gravityInput = graph.placeholder(shape: [N, 1, 3].ns, dataType: .float32, name: "gravity")
        graded = dataset.variants.count > 1
        build()
        if graded {
            let r = restTensors!, tri = project.garment.triangles.count, hinges = rest.hinges.count, stiffness = project.material.bendingStiffness
            let data = dataset
            func rows(_ tensor: MPSGraphTensor, _ size: Int, _ width: Int = 1, _ values: (Int) -> [Float]) {
                gradedRest.append((tensor, size, width, data.variants.indices.map(values)))
            }
            rows(r.positions, V, 3) { data.variants[$0].garment.vertices.flatMap { [$0.x, $0.y, $0.z] } }
            rows(r.m00, tri) { data.rests[$0].inverseRest.map(\.x) }; rows(r.m10, tri) { data.rests[$0].inverseRest.map(\.y) }
            rows(r.m01, tri) { data.rests[$0].inverseRest.map(\.z) }; rows(r.m11, tri) { data.rests[$0].inverseRest.map(\.w) }
            rows(r.area, tri) { data.rests[$0].restArea }; rows(r.angle, hinges) { data.rests[$0].restAngle }
            rows(r.hingeWeight, hinges) { data.rests[$0].hingeWeight.map { $0 * stiffness } }
            rows(r.mass, V) { data.rests[$0].vertexMass }
        }
    }

    // MARK: Graph construction

    /// The step-0 network (NeuralClothDryRun.swift), drawn once in this trainer's creation order.
    private var initial: NeuralClothInitialParameters!
    private func parameter(_ name: String, _ shape: [Int]) -> Parameter {
        let values = initial.values(name)
        precondition(values.count == shape.reduce(1, *), "initial \(name) has the wrong size")
        return variable(name, values, shape)
    }
    private func variable(_ name: String, _ values: [Float], _ shape: [Int]) -> Parameter {
        let data = values.withUnsafeBytes { Data($0) }
        let p = Parameter(name: name, value: graph.variable(with: data, shape: shape.ns, dataType: .float32, name: name), shape: shape)
        variables.append(p)
        return p
    }
    private func constant(_ values: [Float], _ shape: [Int]) -> MPSGraphTensor {
        graph.constant(values.withUnsafeBytes { Data($0) }, shape: shape.ns, dataType: .float32)
    }
    private func indices(_ values: [Int32]) -> MPSGraphTensor {
        graph.constant(values.withUnsafeBytes { Data($0) }, shape: [values.count].ns, dataType: .int32)
    }
    private func scalar(_ v: Float) -> MPSGraphTensor { graph.constant(Double(v), dataType: .float32) }
    private func add(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { graph.addition(a, b, name: nil) }
    private func sub(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { graph.subtraction(a, b, name: nil) }
    private func mul(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { graph.multiplication(a, b, name: nil) }
    private func sum(_ a: MPSGraphTensor, axes: [Int]) -> MPSGraphTensor { graph.reductionSum(with: a, axes: axes.ns, name: nil) }
    private func dense(_ x: MPSGraphTensor, _ w: Parameter, _ b: Parameter?) -> MPSGraphTensor {
        let y = graph.matrixMultiplication(primary: x, secondary: w.value, name: nil)
        return b.map { add(y, $0.value) } ?? y
    }
    /// Component slice along the last axis (rank-3 tensors [.., .., 3]).
    private func component(_ a: MPSGraphTensor, _ i: Int) -> MPSGraphTensor { graph.sliceTensor(a, dimension: 2, start: i, length: 1, name: nil) }
    private func cross(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor {
        let (ax, ay, az) = (component(a, 0), component(a, 1), component(a, 2))
        let (bx, by, bz) = (component(b, 0), component(b, 1), component(b, 2))
        return graph.concatTensors([sub(mul(ay, bz), mul(az, by)), sub(mul(az, bx), mul(ax, bz)), sub(mul(ax, by), mul(ay, bx))], dimension: 2, name: nil)
    }
    private func dot(_ a: MPSGraphTensor, _ b: MPSGraphTensor) -> MPSGraphTensor { sum(mul(a, b), axes: [2]) }
    private func gather(_ p: MPSGraphTensor, _ idx: MPSGraphTensor) -> MPSGraphTensor {
        graph.gather(withUpdatesTensor: p, indicesTensor: idx, axis: 1, batchDimensions: 0, name: nil)
    }

    private func makeRestTensors() -> RestTensors {
        let tri = project.garment.triangles.count, hinges = rest.hinges.count
        func tensor(_ name: String, _ values: [Float], _ size: Int, _ width: Int = 1) -> MPSGraphTensor {
            graded ? graph.placeholder(shape: [N, size, width].ns, dataType: .float32, name: name) : constant(values, [1, size, width])
        }
        let mi = rest.inverseRest
        return RestTensors(positions: tensor("restPositions", project.garment.vertices.flatMap { [$0.x, $0.y, $0.z] }, V, 3),
                           m00: tensor("m00", mi.map(\.x), tri), m10: tensor("m10", mi.map(\.y), tri),
                           m01: tensor("m01", mi.map(\.z), tri), m11: tensor("m11", mi.map(\.w), tri),
                           area: tensor("restArea", rest.restArea, tri), angle: tensor("restAngle", rest.restAngle, hinges),
                           hingeWeight: tensor("hingeWeight", rest.hingeWeight.map { $0 * project.material.bendingStiffness }, hinges),
                           mass: tensor("vertexMass", rest.vertexMass, V))
    }

    private func build() {
        initial = NeuralClothInitialParameters(training: project.training, featureSize: F, vertices: V)
        restTensors = makeRestTensors()
        let c = project.training
        // Static MLP (He init) and basis (small; starts at the skinned garment).
        var inputs = F
        for (i, h) in (c.staticHidden + [K]).enumerated() {
            staticParameters.append(parameter("static\(i).W", [inputs, h]))
            staticParameters.append(parameter("static\(i).b", [h]))
            inputs = h
        }
        basis = parameter("basis", [K, 3 * V])
        // GRU (Glorot-like init) and its output head (zero: dynamics start at w_d = 0).
        for gate in ["z", "r", "n"] {
            dynamicParameters.append(parameter("gru.W\(gate)", [F, H]))
            dynamicParameters.append(parameter("gru.b\(gate)", [H]))
            dynamicParameters.append(parameter("gru.U\(gate)", [H, H]))
        }
        dynamicParameters.append(parameter("head.W", [H, K]))
        dynamicParameters.append(parameter("head.b", [K]))

        // Static branch on all N frames.
        let supervised = burnIn == 0 ? features : graph.sliceTensor(features, dimension: 1, start: burnIn, length: T, name: nil)
        let flat = graph.reshape(supervised, shape: [N, F].ns, name: nil)
        var x = flat
        for layer in 0..<(c.staticHidden.count + 1) {
            x = dense(x, staticParameters[2 * layer], staticParameters[2 * layer + 1])
            if layer < c.staticHidden.count { x = graph.reLU(with: x, name: nil) }
        }
        let staticWeights = x  // [N, K]

        // Dynamic branch: GRU unrolled over the window, zero initial state per window.
        func p(_ name: String) -> Parameter { dynamicParameters.first { $0.name == name }! }
        var h = graph.constant(0, shape: [B, H].ns, dataType: .float32)
        var states: [MPSGraphTensor] = []
        for t in 0..<(T + burnIn) {
            let xt = graph.reshape(graph.sliceTensor(features, dimension: 1, start: t, length: 1, name: nil), shape: [B, F].ns, name: nil)
            let z = graph.sigmoid(with: add(dense(xt, p("gru.Wz"), p("gru.bz")), dense(h, p("gru.Uz"), nil)), name: nil)
            let r = graph.sigmoid(with: add(dense(xt, p("gru.Wr"), p("gru.br")), dense(h, p("gru.Ur"), nil)), name: nil)
            let n = graph.tanh(with: add(dense(xt, p("gru.Wn"), p("gru.bn")), dense(mul(r, h), p("gru.Un"), nil)), name: nil)
            h = add(mul(sub(scalar(1), z), n), mul(z, h))
            if t >= burnIn { states.append(graph.reshape(h, shape: [B, 1, H].ns, name: nil)) }
        }
        let hidden = graph.reshape(graph.concatTensors(states, dimension: 1, name: nil), shape: [N, H].ns, name: nil)
        let dynamicWeights = add(staticWeights, dense(hidden, p("head.W"), p("head.b")))

        let (sl, st) = energy(weights: staticWeights, inertia: false)
        let (dl, dt) = energy(weights: dynamicWeights, inertia: true)
        staticLoss = sl; staticTerms = st; dynamicLoss = dl; dynamicTerms = dt
        (staticUpdates, staticGradientNorm) = adam(loss: sl, parameters: staticParameters + [basis], prefix: "s")
        (dynamicUpdates, dynamicGradientNorm) = adam(loss: dl, parameters: dynamicParameters, prefix: "d")
        for v in variables {
            let input = graph.placeholder(shape: v.shape.ns, dataType: .float32, name: "load." + v.name)
            loaders[v.name] = (input, graph.assign(v.value, tensor: input, name: nil))
        }
    }

    /// Mean energy per frame and its six terms for blend weights [N, K].
    private func energy(weights: MPSGraphTensor, inertia useInertia: Bool) -> (MPSGraphTensor, [MPSGraphTensor]) {
        let m = project.material, w = project.training.weights, (lambda, mu) = m.lame
        // Posed garment P [N, V, 3] = A [N,V,3,4] * [rest + D; 1].
        let displacement = graph.reshape(graph.matrixMultiplication(primary: weights, secondary: basis.value, name: nil), shape: [N, V, 3].ns, name: nil)
        let r = restTensors!
        let local = add(r.positions, displacement)
        let homogeneous = graph.reshape(graph.concatTensors([local, graph.constant(1, shape: [N, V, 1].ns, dataType: .float32)], dimension: 2, name: nil),
                                        shape: [N, V, 4, 1].ns, name: nil)
        let posed = graph.reshape(graph.matrixMultiplication(primary: skin, secondary: homogeneous, name: nil), shape: [N, V, 3].ns, name: nil)
        let frames = scalar(Float(N))

        // Membrane (plane-stress StVK).
        let tri = project.garment.triangles
        let x0 = gather(posed, indices(tri.map { Int32($0.x) })), x1 = gather(posed, indices(tri.map { Int32($0.y) }))
        let x2 = gather(posed, indices(tri.map { Int32($0.z) }))
        let e1 = sub(x1, x0), e2 = sub(x2, x0)
        let f0 = add(mul(e1, r.m00), mul(e2, r.m10)), f1 = add(mul(e1, r.m01), mul(e2, r.m11))
        let half = scalar(0.5), one = scalar(1)
        let e00 = mul(half, sub(dot(f0, f0), one)), e11 = mul(half, sub(dot(f1, f1), one)), e01 = mul(half, dot(f0, f1))
        let trace = add(e00, e11)
        let trace2 = add(add(mul(e00, e00), mul(e11, e11)), mul(scalar(2), mul(e01, e01)))
        let psi = add(mul(scalar(mu), trace2), mul(scalar(0.5 * lambda), mul(trace, trace)))
        let membrane = graph.division(sum(mul(r.area, psi), axes: [0, 1, 2]), frames, name: nil)

        // Bending (discrete shells).
        var bending = scalar(0)
        if !rest.hinges.isEmpty {
            let hg = rest.hinges
            let h0 = gather(posed, indices(hg.map { Int32($0.x) })), h1 = gather(posed, indices(hg.map { Int32($0.y) }))
            let ha = gather(posed, indices(hg.map { Int32($0.z) })), hb = gather(posed, indices(hg.map { Int32($0.w) }))
            let e = sub(h1, h0), nA = cross(e, sub(ha, h0)), nB = cross(sub(hb, h0), e)
            let length = graph.squareRoot(with: dot(e, e), name: nil)
            let sine = graph.division(dot(cross(nA, nB), e), length, name: nil), cosine = dot(nA, nB)
            let angle = graph.atan2(withPrimaryTensor: sine, secondaryTensor: cosine, name: nil)
            let delta = sub(angle, r.angle)
            let d = graph.atan2(withPrimaryTensor: graph.sin(with: delta, name: nil),
                                secondaryTensor: graph.cos(with: delta, name: nil), name: nil)
            let perHinge = mul(r.hingeWeight, mul(d, d))
            bending = graph.division(sum(perHinge, axes: [0, 1, 2]), frames, name: nil)
        }

        // Gravity potential.
        let mass = r.mass
        let height = dot(posed, gravityInput)
        let gravity = graph.division(graph.negative(with: sum(mul(mass, height), axes: [0, 1, 2]), name: nil), frames, name: nil)

        // Body collision: cubic penalty below the margin along the body normal.
        let gap = sub(scalar(m.collisionMargin), dot(bodyNormals, sub(posed, bodyPoints)))
        let inside = graph.reLU(with: gap, name: nil)
        let collision = graph.division(sum(mul(scalar(m.collisionStiffness), mul(inside, mul(inside, inside))), axes: [0, 1, 2]), frames, name: nil)

        // Pinning.
        var pinning = scalar(0)
        if let targets = pinTargets {
            let pinned = gather(posed, indices(project.pinned.map { Int32($0) }))
            let d = sub(pinned, targets)
            pinning = graph.division(sum(mul(scalar(ClothEnergy.pinningStiffness), mul(d, d)), axes: [0, 1, 2]), frames, name: nil)
        }

        // Inertia over consecutive window frames t >= 2.
        var inertia = scalar(0)
        if useInertia, T >= 3 {
            let windows = graph.reshape(posed, shape: [B, T, V, 3].ns, name: nil)
            let a = graph.sliceTensor(windows, dimension: 1, start: 2, length: T - 2, name: nil)
            let b = graph.sliceTensor(windows, dimension: 1, start: 1, length: T - 2, name: nil)
            let cc = graph.sliceTensor(windows, dimension: 1, start: 0, length: T - 2, name: nil)
            let acceleration = add(sub(a, mul(scalar(2), b)), cc)
            let perVertex = sum(mul(acceleration, acceleration), axes: [3])                        // [B, T-2, V, 1]
            let windowMass = graded ? graph.sliceTensor(graph.reshape(r.mass, shape: [B, T, V, 1].ns, name: nil), dimension: 1, start: 0, length: T - 2, name: nil) : graph.reshape(r.mass, shape: [1, 1, V, 1].ns, name: nil)
            let weighted = mul(windowMass, perVertex)
            inertia = graph.division(mul(scalar(1 / (2 * timeStep * timeStep)), sum(weighted, axes: [0, 1, 2, 3])),
                                     scalar(Float(B * (T - 2))), name: nil)
        }

        let terms = [membrane, bending, gravity, collision, inertia, pinning].map { graph.reshape($0, shape: [1].ns, name: nil) }
        let weighted = zip(terms, [w.membrane, w.bending, w.gravity, w.collision, useInertia ? w.inertia : 0, w.pinning])
            .map { mul($0, scalar($1)) }
        return (weighted.dropFirst().reduce(weighted[0], add), terms)
    }

    /// Adam (Kingma & Ba 2015) with bias correction through beta-power variables.
    private func adam(loss: MPSGraphTensor, parameters: [Parameter], prefix: String) -> ([MPSGraphOperation], MPSGraphTensor?) {
        let gradients = graph.gradients(of: loss, with: parameters.map(\.value), name: nil)
        let (beta1, beta2): (Float, Float) = (0.9, 0.999)
        let b1p = variable("\(prefix).beta1Power", [beta1], [1]).value, b2p = variable("\(prefix).beta2Power", [beta2], [1]).value
        var norm: MPSGraphTensor?, clippingScale: MPSGraphTensor?
        if let clip = project.training.gradientClipNorm {
            let squares = parameters.compactMap { p in gradients[p.value].map { sum(mul($0, $0), axes: Array(p.shape.indices)) } }
            let magnitude = graph.squareRoot(with: squares.reduce(scalar(0), add), name: nil)
            let ratio = graph.division(scalar(clip), add(magnitude, scalar(1e-12)), name: nil)
            norm = magnitude
            clippingScale = graph.minimum(scalar(1), ratio, name: nil)
        }
        var operations: [MPSGraphOperation] = []
        for p in parameters {
            guard let g = gradients[p.value] else { continue }
            let zeros = [Float](repeating: 0, count: p.shape.reduce(1, *))
            let momentum = variable("\(p.name).m", zeros, p.shape).value, velocity = variable("\(p.name).v", zeros, p.shape).value
            let gradient = clippingScale.map { mul(g, $0) } ?? g
            let out = graph.adam(learningRate: learningRate, beta1: scalar(beta1), beta2: scalar(beta2), epsilon: scalar(1e-8),
                                 beta1Power: b1p, beta2Power: b2p, values: p.value, momentum: momentum, velocity: velocity,
                                 maximumVelocity: nil, gradient: gradient, name: nil)
            operations.append(graph.assign(p.value, tensor: out[0], name: nil))
            operations.append(graph.assign(momentum, tensor: out[1], name: nil))
            operations.append(graph.assign(velocity, tensor: out[2], name: nil))
        }
        operations.append(graph.assign(b1p, tensor: mul(b1p, scalar(beta1)), name: nil))
        operations.append(graph.assign(b2p, tensor: mul(b2p, scalar(beta2)), name: nil))
        return (operations, norm)
    }

    // MARK: Training

    /// One step's graph inputs, packed straight into shared GPU buffers in the graph's layout: normalised features,
    /// blended skin, body contacts, gravity, pin targets and, across body shapes, the graded rest. Each value is written
    /// once (no intermediate arrays), on whichever thread prepares the batch: the prefetch queue during training.
    final class FeedPack: @unchecked Sendable {
        let feeds: [MPSGraphTensor: MPSGraphTensorData]
        init(_ feeds: [MPSGraphTensor: MPSGraphTensorData]) { self.feeds = feeds }
    }

    /// What packing needs, captured once the graph is built, so the prefetch queue never touches the trainer itself.
    struct FeedPacker: @unchecked Sendable {
        let device: MTLDevice, graphDevice: MPSGraphDevice, dataset: TrainingDataset
        let features: MPSGraphTensor, skin: MPSGraphTensor, bodyPoints: MPSGraphTensor, bodyNormals: MPSGraphTensor, gravity: MPSGraphTensor
        let pinTargets: MPSGraphTensor?
        let gradedRest: [(tensor: MPSGraphTensor, size: Int, width: Int, values: [[Float]])]
        let B: Int, T: Int, N: Int, F: Int, V: Int, P: Int, burnIn: Int

        func pack(ids: [TrainingDataset.FrameID], frames: [FrameInputs]) -> FeedPack {
            var feeds: [MPSGraphTensor: MPSGraphTensorData] = [:]
            // Rows of `width` floats, one per frame, into a [shape] tensor.
            func put(_ tensor: MPSGraphTensor, _ shape: [Int], width: Int, _ row: (Int, UnsafeMutablePointer<Float>) -> Void) {
                let count = shape.reduce(1, *)
                let rows = count / width
                guard let buffer = device.makeBuffer(length: max(4 * count, 4), options: .storageModeShared) else {
                    var values = [Float](repeating: 0, count: count)
                    values.withUnsafeMutableBufferPointer { b in for n in 0..<rows { row(n, b.baseAddress! + n * width) } }
                    feeds[tensor] = MPSGraphTensorData(device: graphDevice, data: values.withUnsafeBytes { Data($0) }, shape: shape.ns, dataType: .float32)
                    return
                }
                let base = buffer.contents().bindMemory(to: Float.self, capacity: max(count, 1))
                for n in 0..<rows { row(n, base + n * width) }
                feeds[tensor] = MPSGraphTensorData(buffer, shape: shape.ns, dataType: .float32)
            }
            func copy(_ values: [Float], to p: UnsafeMutablePointer<Float>) {
                values.withUnsafeBufferPointer { if let b = $0.baseAddress { p.update(from: b, count: $0.count) } }
            }
            let mean = dataset.featureMean, scale = dataset.featureScale, F = F
            let featureWindow = T + burnIn
            put(features, [B, featureWindow, F], width: F) { n, p in
                let batchStart = (n / featureWindow) * T, t = n % featureWindow - burnIn
                let x: [Float]
                if t >= 0 { x = frames[batchStart + t].features }
                else {
                    var id = ids[batchStart]
                    id.frame = max(0, id.frame + t)
                    x = dataset.features(for: id)
                }
                for i in 0..<F { p[i] = (x[i] - mean[i]) * scale[i] }          // as TrainingDataset.normalise
            }
            put(skin, [N, V, 3, 4], width: 12 * V) { n, p in copy(frames[n].blendedSkin, to: p) }
            put(bodyPoints, [N, V, 3], width: 3 * V) { n, p in copy(frames[n].bodyPoints, to: p) }
            put(bodyNormals, [N, V, 3], width: 3 * V) { n, p in copy(frames[n].bodyNormals, to: p) }
            put(gravity, [N, 1, 3], width: 3) { n, p in copy(frames[n].gravity, to: p) }
            for g in gradedRest { put(g.tensor, [N, g.size, g.width], width: g.size * g.width) { n, p in copy(g.values[ids[n].shape], to: p) } }
            if let pins = pinTargets { put(pins, [N, P, 3], width: 3 * P) { n, p in copy(frames[n].pinTargets, to: p) } }
            return FeedPack(feeds)
        }
    }

    private lazy var packer = FeedPacker(device: device, graphDevice: graphDevice, dataset: dataset, features: features, skin: skin,
                                         bodyPoints: bodyPoints, bodyNormals: bodyNormals, gravity: gravityInput, pinTargets: pinTargets,
                                         gradedRest: gradedRest, B: B, T: T, N: N, F: F, V: V, P: P, burnIn: burnIn)

    func packFeeds(ids: [TrainingDataset.FrameID], frames: [FrameInputs]) -> FeedPack { packer.pack(ids: ids, frames: frames) }

    private func tensorData(_ values: [Float], _ shape: [Int]) -> MPSGraphTensorData {
        MPSGraphTensorData(device: graphDevice, data: values.withUnsafeBytes { Data($0) }, shape: shape.ns, dataType: .float32)
    }
    private func feeds(_ batch: TrainingBatchPrefetch.Batch) -> [MPSGraphTensor: MPSGraphTensorData] {
        (batch.prepared as? FeedPack ?? packFeeds(ids: batch.ids, frames: batch.frames)).feeds
    }
    private func read(_ data: MPSGraphTensorData) -> [Float] {
        var out = [Float](repeating: 0, count: data.shape.map(\.intValue).reduce(1, *))
        data.mpsndarray().readBytes(&out, strideBytes: nil)
        return out
    }

    /// Runs both phases. `progress` is called every `reportInterval` steps; return false from
    /// `shouldContinue` to stop early (the model trained so far is still returned).
    public func train(reportInterval: Int = 50, progress: (TrainingProgress) -> Void = { _ in },
                      shouldContinue: () -> Bool = { true }) throws -> NeuralClothModel {
        try train(reportInterval: reportInterval, progress: progress, shouldContinue: shouldContinue, checkpointURL: nil)
    }

    /// As `train(reportInterval:progress:shouldContinue:)`, continuing from `position` (or from `resumeFrom`, restored
    /// first) and saving the whole training state to `checkpointURL` every `checkpointInterval` steps of a phase
    /// (0: never), when stopped and when done. Steps already completed are not repeated.
    public func train(reportInterval: Int = 50, progress: (TrainingProgress) -> Void = { _ in },
                      shouldContinue: () -> Bool = { true }, checkpointURL: URL?, checkpointInterval: Int = 0,
                      resumeFrom: URL? = nil) throws -> NeuralClothModel {
        if let resumeFrom { try restore(try NeuralClothCheckpoint(contentsOf: resumeFrom)) }
        let c = project.training, reportInterval = max(reportInterval, 1)
        var lastCheckpoint = resumeFrom
        let refreshInterval = c.contactRefreshInterval ?? 0
        func save() throws {
            if let checkpointURL {
                try checkpoint().write(to: checkpointURL)
                lastCheckpoint = checkpointURL
            }
        }
        for (phase, steps, loss, terms, updates) in [(TrainingPhase.statics, c.staticSteps, staticLoss!, staticTerms, staticUpdates),
                                                      (.dynamics, c.dynamicSteps, dynamicLoss!, dynamicTerms, dynamicUpdates)] {
            // A phase before the saved one is done; the saved one continues after its last completed step.
            if phase == .statics, position.phase == .dynamics { continue }
            let first = phase == position.phase ? position.step + 1 : 1
            guard steps > 0, first <= steps else { continue }
            if refreshInterval > 0, phase == .dynamics, position.phase != .dynamics { try refreshContacts() }
            position = (phase, first - 1)
            var clock = Date(), reported = first - 1
            for step in first...steps {
                guard shouldContinue() else {
                    try save()
                    return try exportModel(includeDynamics: position.phase == .dynamics && position.step > 0)
                }
                let report = step % reportInterval == 0 || step == steps
                let norm = phase == .statics ? staticGradientNorm : dynamicGradientNorm
                let targets = report ? [loss] + terms + (norm.map { [$0] } ?? []) : [loss]
                var rate = c.learningRate
                if let schedule = c.learningRateSchedule, schedule.kind == .cosine {
                    let fraction = Float(step - 1) / Float(max(steps - 1, 1))
                    rate *= schedule.finalScale + (1 - schedule.finalScale) * 0.5 * (1 + cos(.pi * fraction))
                }
                var input = feeds(batches.next())
                input[learningRate] = tensorData([rate], [1])
                let out = graph.run(with: queue, feeds: input, targetTensors: targets, targetOperations: updates)
                let currentLoss = read(out[loss]!)[0]
                guard currentLoss.isFinite else {
                    throw NeuralClothTrainingError.nonFinite(step, checkpoint: lastCheckpoint, learningRate: c.learningRate)
                }
                position = (phase, step)
                if report {
                    let values = [currentLoss] + terms.map { read(out[$0]!)[0] }
                    guard values.allSatisfy(\.isFinite) else { throw NeuralClothTrainingError.nonFinite(step, checkpoint: lastCheckpoint, learningRate: c.learningRate) }
                    let stepsPerSecond = Double(step - reported) / max(Date().timeIntervalSince(clock), 1e-9); clock = Date(); reported = step
                    var p = TrainingProgress(phase: phase, step: step, phaseSteps: steps, loss: values[0], membrane: values[1], bending: values[2],
                                             gravity: values[3], collision: values[4], inertia: values[5], pinning: values[6], stepsPerSecond: stepsPerSecond)
                    p.validation = validationEnergy(loss)
                    if c.learningRateSchedule?.kind == .cosine { p.learningRate = rate }
                    p.gradientNorm = norm.map { read(out[$0]!)[0] }
                    reports.append(p)
                    progress(p)
                }
                if refreshInterval > 0, phase == .statics, step % refreshInterval == 0 { try refreshContacts() }
                if checkpointInterval > 0, step % checkpointInterval == 0, step != steps { try save() }
            }
        }
        try save()
        return try exportModel(includeDynamics: c.dynamicSteps > 0)
    }

    /// Fixed held-out windows (ids only: their inputs come from the dataset cache, not resident GPU buffers).
    private lazy var validationSet = dataset.validationWindows(batch: B, window: T, count: Self.validationBatches)
    static let validationBatches = 4

    /// Mean of `loss` over the validation set, without updates.
    private func validationEnergy(_ loss: MPSGraphTensor) -> Float? {
        guard !validationSet.isEmpty else { return nil }
        let total = validationSet.reduce(Float(0)) { sum, ids in
            let batch = TrainingBatchPrefetch.Batch(ids: ids, frames: dataset.inputs(for: ids))
            return sum + read(graph.run(with: queue, feeds: feeds(batch), targetTensors: [loss], targetOperations: nil)[loss]!)[0]
        }
        return total / Float(validationSet.count)
    }

    /// Raw energy terms for the supplied windows, without changing model or optimiser state.
    func energyTerms(ids: [TrainingDataset.FrameID], dynamic: Bool) throws -> [Float] {
        guard ids.count == B * T else { throw ClothProjectError.invalid("energy terms need B*T frame IDs") }
        let terms = dynamic ? dynamicTerms : staticTerms
        let feeds = packFeeds(ids: ids, frames: dataset.inputs(for: ids)).feeds
        let out = graph.run(with: queue, feeds: feeds, targetTensors: terms, targetOperations: nil)
        return terms.map { read(out[$0]!)[0] }
    }

    // MARK: Checkpoints

    /// The whole training state as it stands: every variable, the position, the sampler and the normalisation.
    public func checkpoint() throws -> NeuralClothCheckpoint {
        let out = graph.run(with: queue, feeds: [:], targetTensors: variables.map(\.value), targetOperations: nil)
        var header = NeuralClothCheckpoint.Header(
            projectName: project.name, topologyIdentity: ClothProvenance.topology(project.garment),
            trainingSHA256: try ClothProvenance.training(project), training: project.training,
            phase: position.phase, step: position.step,
            samplerState: String(prefetch?.resumeSamplerState ?? dataset.samplerState, radix: 16),
            featureMean: dataset.featureMean, featureScale: dataset.featureScale,
            tensors: variables.map { .init(name: $0.name, shape: $0.shape) }, reports: reports,
            savedAt: ISO8601DateFormatter().string(from: Date()))
        var tensors = variables.map { read(out[$0.value]!) }
        if (project.training.contactRefreshInterval ?? 0) > 0 {
            header.contactGeneration = contactGeneration
            for p in contactParameters {
                header.tensors.append(.init(name: "contact." + p.name, shape: p.shape))
                tensors.append(contactSnapshot[p.name] ?? read(out[p.value]!))
            }
        }
        return NeuralClothCheckpoint(header: header, tensors: tensors)
    }

    /// Loads a checkpoint into this trainer; the next `train` continues where it was saved. The project must be the
    /// one it was saved from up to step counts: same garment, feature size and network (every variable must match).
    public func restore(_ checkpoint: NeuralClothCheckpoint) throws {
        let h = checkpoint.header
        guard h.topologyIdentity == ClothProvenance.topology(project.garment) else {
            throw ClothProjectError.invalid("the checkpoint was saved for a different garment")
        }
        let interval = project.training.contactRefreshInterval ?? 0
        let extras = interval > 0 ? contactParameters : []
        let names = Set(variables.map(\.name) + extras.map { "contact." + $0.name })
        guard (h.training.contactRefreshInterval ?? 0) == interval,
              (interval > 0 ? h.contactGeneration.map { $0 >= 0 } == true : h.contactGeneration == nil),
              h.tensors.count == names.count, checkpoint.tensors.count == names.count, Set(h.tensors.map(\.name)) == names,
              let sampler = checkpoint.sampler else {
            throw ClothProjectError.invalid("the checkpoint's network differs from this project's")
        }
        var feeds: [MPSGraphTensor: MPSGraphTensorData] = [:], assigns: [MPSGraphOperation] = []
        for v in variables {
            guard let i = h.tensors.firstIndex(where: { $0.name == v.name }), h.tensors[i].shape == v.shape, let loader = loaders[v.name] else {
                throw ClothProjectError.invalid("checkpoint tensor \(v.name) has the wrong shape")
            }
            feeds[loader.placeholder] = tensorData(checkpoint.tensors[i], v.shape); assigns.append(loader.assign)
        }
        var snapshot: [String: [Float]] = [:]
        for p in extras {
            guard let i = h.tensors.firstIndex(where: { $0.name == "contact." + p.name }), h.tensors[i].shape == p.shape else {
                throw ClothProjectError.invalid("checkpoint contact tensor \(p.name) has the wrong shape")
            }
            snapshot[p.name] = checkpoint.tensors[i]
        }
        let generation = h.contactGeneration ?? 0
        let source = generation > 0 ? try contactModel(values: snapshot, mean: h.featureMean, scale: h.featureScale) : nil
        prefetch = nil                       // waits for any drawn-ahead batch (packed with the old normalisation), then forgets it
        try dataset.restoreNormalisation(mean: h.featureMean, scale: h.featureScale)
        _ = graph.run(with: queue, feeds: feeds, targetTensors: [], targetOperations: assigns)
        dataset.samplerState = sampler
        contactGeneration = generation
        contactSnapshot = generation > 0 ? snapshot : [:]
        if interval > 0 { dataset.setContactSource(source, generation: generation) }
        position = (h.phase, h.step); reports = h.reports
    }

    /// Current parameters as a model (graph [in, out] matrices transposed to row-major [out x in]).
    public func exportModel(includeDynamics: Bool) throws -> NeuralClothModel {
        let parameters = staticParameters + [basis!] + dynamicParameters
        let out = graph.run(with: queue, feeds: [:], targetTensors: parameters.map(\.value), targetOperations: nil)
        var values: [String: [Float]] = [:]
        for p in parameters { values[p.name] = read(out[p.value]!) }
        // The same assembly and provenance a dry run writes for the step-0 network (NeuralClothDryRun.swift).
        let model = try NeuralClothModel.assemble(project: project, featureSize: F, featureMean: dataset.featureMean, featureScale: dataset.featureScale,
                                                  includeDynamics: includeDynamics) { values[$0]! }
        return model.conditioned(peaks: dataset.peakWeights(of: model))
    }
}

extension Array where Element == Int { var ns: [NSNumber] { map { NSNumber(value: $0) } } }
