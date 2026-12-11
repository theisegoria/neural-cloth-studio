import Foundation
import simd

/// The network a training run starts from, drawn on the CPU exactly as `NeuralClothTrainer` needs it: SplitMix64 seeded
/// by `training.seed`, He init for the static MLP, 1e-4 for the basis (it starts at the skinned garment), Glorot-like for
/// the GRU, zero biases and a zero dynamic head (dynamics start at w_d = 0), drawn in the trainer's creation order.
/// Weights use the graph's [inputs, outputs] layout. The trainer takes its initial variables from here, so a dry run's
/// model is the trainer's step 0.
public struct NeuralClothInitialParameters: Sendable {
    public struct Tensor: Sendable, Equatable { public let name: String; public let shape: [Int]; public let values: [Float] }
    /// static<i>.W, static<i>.b for each hidden layer and the K-output layer.
    public let staticTensors: [Tensor]
    public let basis: Tensor
    /// gru.W<g>, gru.b<g>, gru.U<g> for g in z, r, n, then head.W and head.b.
    public let dynamicTensors: [Tensor]

    public init(training c: TrainingConfiguration, featureSize F: Int, vertices V: Int) {
        var random = SplitMix64(seed: c.seed)
        func tensor(_ name: String, _ shape: [Int], scale: Float) -> Tensor {
            let count = shape.reduce(1, *)
            return Tensor(name: name, shape: shape, values: (0..<count).map { _ in scale == 0 ? 0 : random.normal() * scale })
        }
        var statics: [Tensor] = [], inputs = F
        for (i, h) in (c.staticHidden + [c.basisSize]).enumerated() {
            statics.append(tensor("static\(i).W", [inputs, h], scale: (2 / Float(inputs)).squareRoot()))
            statics.append(tensor("static\(i).b", [h], scale: 0))
            inputs = h
        }
        staticTensors = statics
        basis = tensor("basis", [c.basisSize, 3 * V], scale: 1e-4)
        let H = c.dynamicHidden, g = (1 / Float(F + H)).squareRoot()
        var dynamics: [Tensor] = []
        for gate in ["z", "r", "n"] {
            dynamics.append(tensor("gru.W\(gate)", [F, H], scale: g))
            dynamics.append(tensor("gru.b\(gate)", [H], scale: 0))
            dynamics.append(tensor("gru.U\(gate)", [H, H], scale: g))
        }
        dynamics.append(tensor("head.W", [H, c.basisSize], scale: 0))
        dynamics.append(tensor("head.b", [c.basisSize], scale: 0))
        dynamicTensors = dynamics
    }

    public var all: [Tensor] { staticTensors + [basis] + dynamicTensors }
    /// Trainable floats (the Adam moments double it twice more on the GPU).
    public var count: Int { all.reduce(0) { $0 + $1.values.count } }
    public func values(_ name: String) -> [Float] { all.first { $0.name == name }!.values }
}

extension NeuralClothModel {
    /// A model from graph-layout tensors ([inputs, outputs] weights, transposed here to row-major [outputs x inputs]),
    /// with the header and provenance `NeuralClothTrainer.exportModel` writes. Not yet conditioned.
    static func assemble(project: ClothProject, featureSize F: Int, featureMean: [Float], featureScale: [Float],
                         includeDynamics: Bool, values: (String) -> [Float]) throws -> NeuralClothModel {
        let c = project.training, V = project.garment.vertices.count, K = c.basisSize, H = c.dynamicHidden
        func layer(_ w: String, _ b: String?, _ inputs: Int, _ outputs: Int) -> DenseLayer {
            let raw = values(w)
            var rowMajor = [Float](repeating: 0, count: inputs * outputs)
            for i in 0..<inputs { for o in 0..<outputs { rowMajor[o * inputs + i] = raw[i * outputs + o] } }
            return DenseLayer(inputs: inputs, outputs: outputs, weights: rowMajor, bias: b.map(values) ?? [Float](repeating: 0, count: outputs))
        }
        var staticLayers: [DenseLayer] = [], inputs = F
        for (i, h) in (c.staticHidden + [K]).enumerated() { staticLayers.append(layer("static\(i).W", "static\(i).b", inputs, h)); inputs = h }
        var gru: GRUCell?, head: DenseLayer?
        if includeDynamics {
            gru = GRUCell(inputs: F, hidden: H, wz: layer("gru.Wz", "gru.bz", F, H), wr: layer("gru.Wr", "gru.br", F, H), wn: layer("gru.Wn", "gru.bn", F, H),
                          uz: layer("gru.Uz", nil, H, H), ur: layer("gru.Ur", nil, H, H), un: layer("gru.Un", nil, H, H))
            head = layer("head.W", "head.b", H, K)
        }
        let rates = Set(project.sequences.map(\.framesPerSecond)), timeStep = 1 / (rates.first ?? 30)
        var header = NeuralClothModelHeader(name: project.name, garmentVertices: V, basisSize: K, driverJoints: c.driverJoints, featureSize: F,
                                            featureMean: featureMean, featureScale: featureScale, staticHidden: c.staticHidden,
                                            dynamicHidden: H, framesPerSecond: 1 / timeStep, hasDynamics: includeDynamics)
        if c.rootFeatures == .headingFree {
            header.schema = "neural-cloth-model/4"
            header.rootFeatures = RootFeatures.headingFree.rawValue
        }
        header.shapeJoints = c.shapeJoints ?? []
        header.shapeSpaceSHA256 = ClothProvenance.shapes(project)
        header.featureRootJoint = project.skeleton.names[0]
        header.topologyIdentity = ClothProvenance.topology(project.garment)
        header.materialSHA256 = try ClothProvenance.digest(project.material)
        header.trainingSHA256 = try ClothProvenance.training(project)
        return NeuralClothModel(header: header, staticLayers: staticLayers, gru: gru, dynamicOutput: head, basis: values("basis"))
    }
}

/// Everything a training run does on the CPU, without the GPU: load and validate the project, build the training
/// dataset (feature normalisation, contact topology, graded rests), draw and prepare real batches through the same
/// prefetcher, measure the energy of the skinned garment and of the step-0 network on those frames, and write the step-0
/// network as a model in the trained format. MPSGraph has only a Metal device (`MPSGraphDeviceType.metal`), so the
/// optimisation steps themselves cannot run here; this proves the project loads, its inputs step and its model exports.
public enum NeuralClothDryRun {
    public static let modelNameSuffix = " (dry run: untrained step-0 network)"

    public struct Report: Sendable, Codable, Equatable {
        public var contactRefreshInterval: Int? = nil
        public var project: String
        public var garmentVertices = 0, garmentTriangles = 0, bodyVertices = 0, joints = 0, drivers = 0
        public var sequences = 0, frames = 0, bodyShapes = 0, featureSize = 0, basisSize = 0
        public var trainableParameters = 0
        public var batchSize = 0, window = 0, staticSteps = 0, dynamicSteps = 0
        /// Seconds to build the dataset (normalisation over every training frame, contact topology per body).
        public var datasetSeconds = 0.0
        /// Seconds to prepare each drawn batch on the CPU: the input half of every training step, which the trainer
        /// overlaps with the GPU's previous step, so it bounds the step rate from above.
        public var batchSeconds: [Double] = []
        /// float32 bytes fed to the graph per step (features, blended skin, contacts, gravity, pins, graded rests).
        public var feedBytesPerStep = 0
        /// The dataset's frame cache limit (bytes); frames beyond it are recomputed.
        public var cacheBytes = 0
        /// Mean energy per frame (J) over the drawn frames: plain skinning, then the step-0 network (static branch).
        public var skinned: [String: Double] = [:], initial: [String: Double] = [:]
        public var measuredFrames = 0
        public var peakInitialWeight: Float = 0
    }

    static func terms(_ t: ClothEnergy.Terms) -> [String: Double] {
        ["membrane": t.membrane, "bending": t.bending, "gravity": t.gravity, "collision": t.collision, "pinning": t.pinning, "total": t.total]
    }

    /// Runs the dry run over `batches` drawn batches and returns its report and the step-0 model.
    public static func run(project: ClothProject, batches: Int, cacheBytes: Int = 1 << 30) throws -> (report: Report, model: NeuralClothModel) {
        try project.validate()
        let c = project.training
        guard batches > 0 else { throw ClothProjectError.invalid("a dry run needs at least one batch") }
        var r = Report(project: project.name)
        r.contactRefreshInterval = project.training.contactRefreshInterval
        r.garmentVertices = project.garment.vertices.count; r.garmentTriangles = project.garment.triangles.count
        r.bodyVertices = project.body.vertices.count; r.joints = project.skeleton.names.count; r.drivers = c.driverJoints.count
        r.sequences = project.sequences.count; r.frames = project.sequences.reduce(0) { $0 + $1.frameCount }
        r.batchSize = c.batchSize; r.window = c.window; r.staticSteps = c.staticSteps; r.dynamicSteps = c.dynamicSteps
        r.basisSize = c.basisSize; r.cacheBytes = cacheBytes

        var clock = Date()
        let dataset = try TrainingDataset(project: project, cacheBytes: cacheBytes)
        r.datasetSeconds = Date().timeIntervalSince(clock)
        r.bodyShapes = dataset.variants.count; r.featureSize = dataset.featureSize
        let rates = Set(project.sequences.map(\.framesPerSecond))
        if c.dynamicSteps > 0, rates.count != 1 { throw NeuralClothTrainingError.mixedFrameRates }

        let initial = NeuralClothInitialParameters(training: c, featureSize: dataset.featureSize, vertices: r.garmentVertices)
        r.trainableParameters = initial.count
        var model = try NeuralClothModel.assemble(project: project, featureSize: dataset.featureSize, featureMean: dataset.featureMean,
                                                  featureScale: dataset.featureScale, includeDynamics: c.dynamicSteps > 0, values: initial.values)
        model = model.conditioned(peaks: dataset.peakWeights(of: model))
        model.header.name = project.name + modelNameSuffix

        // Feed per step, as NeuralClothTrainer.feeds builds it.
        let N = c.batchSize * c.window, V = r.garmentVertices, P = project.pinned.count
        var perFrame = dataset.featureSize + 12 * V + 3 * V + 3 * V + 3 + 3 * P
        if dataset.variants.count > 1 { perFrame += 3 * V + 5 * r.garmentTriangles + 2 * dataset.rests[0].hinges.count + V }
        r.feedBytesPerStep = 4 * N * perFrame

        let prefetch = TrainingBatchPrefetch(dataset: dataset, batch: c.batchSize, window: c.window)
        var skinned = ClothEnergy.Terms(), neural = ClothEnergy.Terms(), measured = 0
        for _ in 0..<batches {
            clock = Date()
            let batch = prefetch.next()
            r.batchSeconds.append(Date().timeIntervalSince(clock))
            for (id, frame) in zip(batch.ids, batch.frames) {
                var variant = dataset.variants[id.shape]
                variant.material.gravity = SIMD3(frame.gravity[0], frame.gravity[1], frame.gravity[2])
                let rest = dataset.rests[id.shape]
                let weights = model.staticWeights(frame.features)
                r.peakInitialWeight = max(r.peakInitialWeight, weights.map(abs).max() ?? 0)
                let displacement = model.displacement(weights: weights)
                // P = A [x; 1] with A the vertex's blended 3x4 skin matrix, rows in order (Kinematics.blendedSkin).
                let m = frame.blendedSkin
                func pose(_ local: [SIMD3<Float>]) -> [SIMD3<Float>] {
                    local.enumerated().map { v, x in
                        let o = 12 * v
                        return SIMD3(m[o] * x.x + m[o + 1] * x.y + m[o + 2] * x.z + m[o + 3],
                                     m[o + 4] * x.x + m[o + 5] * x.y + m[o + 6] * x.z + m[o + 7],
                                     m[o + 8] * x.x + m[o + 9] * x.y + m[o + 10] * x.z + m[o + 11])
                    }
                }
                func vectors(_ f: [Float]) -> [SIMD3<Float>] { stride(from: 0, to: f.count, by: 3).map { SIMD3(f[$0], f[$0 + 1], f[$0 + 2]) } }
                let points = vectors(frame.bodyPoints), normals = vectors(frame.bodyNormals)
                let pins = P > 0 ? vectors(frame.pinTargets) : nil
                skinned.accumulate(ClothEnergy.evaluate(project: variant, rest: rest, positions: pose(variant.garment.vertices),
                                                        bodyPoints: points, bodyNormals: normals, pinTargets: pins))
                neural.accumulate(ClothEnergy.evaluate(project: variant, rest: rest, positions: pose(zip(variant.garment.vertices, displacement).map { $0 + $1 }),
                                                       bodyPoints: points, bodyNormals: normals, pinTargets: pins))
                measured += 1
            }
        }
        let n = Double(max(measured, 1))
        r.skinned = terms(skinned.scaled(1 / n)); r.initial = terms(neural.scaled(1 / n)); r.measuredFrames = measured
        guard r.skinned.values.allSatisfy(\.isFinite), r.initial.values.allSatisfy(\.isFinite) else {
            throw ClothProjectError.invalid("the energy of the drawn frames is not finite")
        }
        return (r, model)
    }
}
