import Foundation
import Metal
import MetalPerformanceShadersGraph

public enum TrainingPhase: String, Sendable, Codable { case statics = "static", dynamics = "dynamic" }

public struct TrainingProgress: Sendable {
    public var phase: TrainingPhase
    public var step: Int, phaseSteps: Int
    /// Mean energy per frame (J) and its terms, weighted as trained.
    public var loss: Float
    public var membrane: Float, bending: Float, gravity: Float, collision: Float, inertia: Float, pinning: Float
    public var stepsPerSecond: Double
}

public enum NeuralClothTrainingError: Error, CustomStringConvertible {
    case noMetalDevice, mixedFrameRates, nonFinite(Int)
    public var description: String {
        switch self {
        case .noMetalDevice: "No Metal device"
        case .mixedFrameRates: "Dynamic training needs one frame rate across sequences"
        case .nonFinite(let step): "Loss became non-finite at step \(step)"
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

    // Placeholders.
    let features: MPSGraphTensor, skin: MPSGraphTensor, bodyPoints: MPSGraphTensor, bodyNormals: MPSGraphTensor, gravityInput: MPSGraphTensor
    let pinTargets: MPSGraphTensor?
    /// Rest quantities of the graded garment: constants for one body, per-frame placeholders across body shapes.
    struct RestTensors { var positions, m00, m10, m01, m11, area, angle, hingeWeight, mass: MPSGraphTensor }
    private(set) var restTensors: RestTensors!
    let graded: Bool
    /// Batches are drawn one step ahead, so the CPU prepares step s+1's inputs while the GPU runs step s.
    private lazy var batches = TrainingBatchPrefetch(dataset: dataset, batch: B, window: T)
    /// Graded rest tensors per body shape, flattened once rather than on every step.
    private var gradedRest: [(tensor: MPSGraphTensor, size: Int, width: Int, values: [[Float]])] = []
    // Parameters.
    struct Parameter { let name: String; let value: MPSGraphTensor; let shape: [Int] }
    private(set) var staticParameters: [Parameter] = [], dynamicParameters: [Parameter] = []
    private(set) var basis: Parameter!
    // Outputs.
    private(set) var staticLoss: MPSGraphTensor!, dynamicLoss: MPSGraphTensor!
    private(set) var staticTerms: [MPSGraphTensor] = [], dynamicTerms: [MPSGraphTensor] = []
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
        timeStep = 1 / (rates.first ?? 30)
        features = graph.placeholder(shape: [B, T, F].ns, dataType: .float32, name: "features")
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

    private var random = SplitMix64(seed: 0)
    private func parameter(_ name: String, _ shape: [Int], scale: Float) -> Parameter {
        let count = shape.reduce(1, *)
        let values = (0..<count).map { _ in scale == 0 ? 0 : random.normal() * scale }
        let data = values.withUnsafeBytes { Data($0) }
        return Parameter(name: name, value: graph.variable(with: data, shape: shape.ns, dataType: .float32, name: name), shape: shape)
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
        random = SplitMix64(seed: project.training.seed)
        restTensors = makeRestTensors()
        let c = project.training
        // Static MLP (He init) and basis (small; starts at the skinned garment).
        var inputs = F
        for (i, h) in (c.staticHidden + [K]).enumerated() {
            staticParameters.append(parameter("static\(i).W", [inputs, h], scale: (2 / Float(inputs)).squareRoot()))
            staticParameters.append(parameter("static\(i).b", [h], scale: 0))
            inputs = h
        }
        basis = parameter("basis", [K, 3 * V], scale: 1e-4)
        // GRU (Glorot-like init) and its output head (zero: dynamics start at w_d = 0).
        let g = (1 / Float(F + H)).squareRoot()
        for gate in ["z", "r", "n"] {
            dynamicParameters.append(parameter("gru.W\(gate)", [F, H], scale: g))
            dynamicParameters.append(parameter("gru.b\(gate)", [H], scale: 0))
            dynamicParameters.append(parameter("gru.U\(gate)", [H, H], scale: g))
        }
        dynamicParameters.append(parameter("head.W", [H, K], scale: 0))
        dynamicParameters.append(parameter("head.b", [K], scale: 0))

        // Static branch on all N frames.
        let flat = graph.reshape(features, shape: [N, F].ns, name: nil)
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
        for t in 0..<T {
            let xt = graph.reshape(graph.sliceTensor(features, dimension: 1, start: t, length: 1, name: nil), shape: [B, F].ns, name: nil)
            let z = graph.sigmoid(with: add(dense(xt, p("gru.Wz"), p("gru.bz")), dense(h, p("gru.Uz"), nil)), name: nil)
            let r = graph.sigmoid(with: add(dense(xt, p("gru.Wr"), p("gru.br")), dense(h, p("gru.Ur"), nil)), name: nil)
            let n = graph.tanh(with: add(dense(xt, p("gru.Wn"), p("gru.bn")), dense(mul(r, h), p("gru.Un"), nil)), name: nil)
            h = add(mul(sub(scalar(1), z), n), mul(z, h))
            states.append(graph.reshape(h, shape: [B, 1, H].ns, name: nil))
        }
        let hidden = graph.reshape(graph.concatTensors(states, dimension: 1, name: nil), shape: [N, H].ns, name: nil)
        let dynamicWeights = add(staticWeights, dense(hidden, p("head.W"), p("head.b")))

        let (sl, st) = energy(weights: staticWeights, inertia: false)
        let (dl, dt) = energy(weights: dynamicWeights, inertia: true)
        staticLoss = sl; staticTerms = st; dynamicLoss = dl; dynamicTerms = dt
        staticUpdates = adam(loss: sl, parameters: staticParameters + [basis], prefix: "s")
        dynamicUpdates = adam(loss: dl, parameters: dynamicParameters, prefix: "d")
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
            let d = sub(angle, r.angle)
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
    private func adam(loss: MPSGraphTensor, parameters: [Parameter], prefix: String) -> [MPSGraphOperation] {
        let gradients = graph.gradients(of: loss, with: parameters.map(\.value), name: nil)
        let (beta1, beta2): (Float, Float) = (0.9, 0.999)
        let b1p = graph.variable(with: [beta1].withUnsafeBytes { Data($0) }, shape: [1].ns, dataType: .float32, name: "\(prefix).beta1Power")
        let b2p = graph.variable(with: [beta2].withUnsafeBytes { Data($0) }, shape: [1].ns, dataType: .float32, name: "\(prefix).beta2Power")
        let lr = scalar(project.training.learningRate)
        var operations: [MPSGraphOperation] = []
        for p in parameters {
            guard let g = gradients[p.value] else { continue }
            let zeros = Data(count: 4 * p.shape.reduce(1, *))
            let momentum = graph.variable(with: zeros, shape: p.shape.ns, dataType: .float32, name: "\(p.name).m")
            let velocity = graph.variable(with: zeros, shape: p.shape.ns, dataType: .float32, name: "\(p.name).v")
            let out = graph.adam(learningRate: lr, beta1: scalar(beta1), beta2: scalar(beta2), epsilon: scalar(1e-8),
                                 beta1Power: b1p, beta2Power: b2p, values: p.value, momentum: momentum, velocity: velocity,
                                 maximumVelocity: nil, gradient: g, name: nil)
            operations.append(graph.assign(p.value, tensor: out[0], name: nil))
            operations.append(graph.assign(momentum, tensor: out[1], name: nil))
            operations.append(graph.assign(velocity, tensor: out[2], name: nil))
        }
        operations.append(graph.assign(b1p, tensor: mul(b1p, scalar(beta1)), name: nil))
        operations.append(graph.assign(b2p, tensor: mul(b2p, scalar(beta2)), name: nil))
        return operations
    }

    // MARK: Training

    private func tensorData(_ values: [Float], _ shape: [Int]) -> MPSGraphTensorData {
        MPSGraphTensorData(device: graphDevice, data: values.withUnsafeBytes { Data($0) }, shape: shape.ns, dataType: .float32)
    }
    private func feeds() -> [MPSGraphTensor: MPSGraphTensorData] {
        let batch = batches.next()
        let ids = batch.ids, frames = batch.frames
        var f: [MPSGraphTensor: MPSGraphTensorData] = [
            features: tensorData(frames.flatMap { dataset.normalise($0.features) }, [B, T, F]),
            skin: tensorData(frames.flatMap(\.blendedSkin), [N, V, 3, 4]),
            bodyPoints: tensorData(frames.flatMap(\.bodyPoints), [N, V, 3]),
            bodyNormals: tensorData(frames.flatMap(\.bodyNormals), [N, V, 3]),
            gravityInput: tensorData(frames.flatMap(\.gravity), [N, 1, 3]),
        ]
        let shapes = ids.map(\.shape)
        for g in gradedRest { f[g.tensor] = tensorData(shapes.flatMap { g.values[$0] }, [N, g.size, g.width]) }
        if let pins = pinTargets { f[pins] = tensorData(frames.flatMap(\.pinTargets), [N, P, 3]) }
        return f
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
        let c = project.training
        for (phase, steps, loss, terms, updates) in [(TrainingPhase.statics, c.staticSteps, staticLoss!, staticTerms, staticUpdates),
                                                      (.dynamics, c.dynamicSteps, dynamicLoss!, dynamicTerms, dynamicUpdates)] {
            var clock = Date()
            for step in 1...max(steps, 1) where steps > 0 {
                guard shouldContinue() else { return try exportModel(includeDynamics: phase == .dynamics && step > 1) }
                let report = step % reportInterval == 0 || step == steps
                let targets = report ? [loss] + terms : [loss]
                let out = graph.run(with: queue, feeds: feeds(), targetTensors: targets, targetOperations: updates)
                if report {
                    let values = targets.map { read(out[$0]!)[0] }
                    guard values.allSatisfy(\.isFinite) else { throw NeuralClothTrainingError.nonFinite(step) }
                    let rate = Double(reportInterval) / max(Date().timeIntervalSince(clock), 1e-9); clock = Date()
                    progress(TrainingProgress(phase: phase, step: step, phaseSteps: steps, loss: values[0], membrane: values[1], bending: values[2],
                                              gravity: values[3], collision: values[4], inertia: values[5], pinning: values[6], stepsPerSecond: rate))
                }
            }
        }
        return try exportModel(includeDynamics: c.dynamicSteps > 0)
    }

    /// Current parameters as a model (graph [in, out] matrices transposed to row-major [out x in]).
    public func exportModel(includeDynamics: Bool) throws -> NeuralClothModel {
        let tensors = staticParameters.map(\.value) + [basis.value] + dynamicParameters.map(\.value)
        let out = graph.run(with: queue, feeds: [:], targetTensors: tensors, targetOperations: nil)
        func values(_ p: Parameter) -> [Float] { read(out[p.value]!) }
        func layer(_ w: Parameter, _ b: Parameter?) -> DenseLayer {
            let (inputs, outputs) = (w.shape[0], w.shape[1]), raw = values(w)
            var rowMajor = [Float](repeating: 0, count: inputs * outputs)
            for i in 0..<inputs { for o in 0..<outputs { rowMajor[o * inputs + i] = raw[i * outputs + o] } }
            return DenseLayer(inputs: inputs, outputs: outputs, weights: rowMajor, bias: b.map(values) ?? [Float](repeating: 0, count: outputs))
        }
        let c = project.training
        let staticLayers = (0..<(c.staticHidden.count + 1)).map { layer(staticParameters[2 * $0], staticParameters[2 * $0 + 1]) }
        var gru: GRUCell?, head: DenseLayer?
        if includeDynamics {
            func p(_ name: String) -> Parameter { dynamicParameters.first { $0.name == name }! }
            gru = GRUCell(inputs: F, hidden: H, wz: layer(p("gru.Wz"), p("gru.bz")), wr: layer(p("gru.Wr"), p("gru.br")), wn: layer(p("gru.Wn"), p("gru.bn")),
                          uz: layer(p("gru.Uz"), nil), ur: layer(p("gru.Ur"), nil), un: layer(p("gru.Un"), nil))
            head = layer(p("head.W"), p("head.b"))
        }
        var header = NeuralClothModelHeader(name: project.name, garmentVertices: V, basisSize: K, driverJoints: c.driverJoints, featureSize: F,
                                            featureMean: dataset.featureMean, featureScale: dataset.featureScale, staticHidden: c.staticHidden,
                                            dynamicHidden: H, framesPerSecond: 1 / timeStep, hasDynamics: includeDynamics)
        header.schema = NeuralClothModel.schema
        header.shapeJoints = c.shapeJoints ?? []
        header.shapeSpaceSHA256 = ClothProvenance.shapes(project)
        header.featureRootJoint = project.skeleton.names[0]
        header.topologyIdentity = ClothProvenance.topology(project.garment)
        header.materialSHA256 = try ClothProvenance.digest(project.material)
        header.trainingSHA256 = try ClothProvenance.training(project)
        let model = NeuralClothModel(header: header, staticLayers: staticLayers, gru: gru, dynamicOutput: head, basis: values(basis))
        return model.conditioned(peaks: dataset.peakWeights(of: model))
    }
}

extension Array where Element == Int { var ns: [NSNumber] { map { NSNumber(value: $0) } } }
