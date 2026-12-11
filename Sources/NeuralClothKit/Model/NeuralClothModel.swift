import Accelerate
import Foundation
import CryptoKit
import simd

/// Dense layer y = W x + b, W row-major (outputs x inputs).
public struct DenseLayer: Sendable, Equatable {
    public var inputs: Int, outputs: Int
    public var weights: [Float], bias: [Float]
    public init(inputs: Int, outputs: Int, weights: [Float], bias: [Float]) {
        self.inputs = inputs; self.outputs = outputs; self.weights = weights; self.bias = bias
    }
    public func apply(_ x: [Float]) -> [Float] {
        precondition(x.count == inputs)
        // y (outputs x 1) = W (outputs x inputs) * x (inputs x 1), then + b.
        var y = [Float](repeating: 0, count: outputs)
        vDSP_mmul(weights, 1, x, 1, &y, 1, vDSP_Length(outputs), 1, vDSP_Length(inputs))
        vDSP_vadd(y, 1, bias, 1, &y, 1, vDSP_Length(outputs))
        return y
    }
}

/// Gated recurrent unit (Cho et al. 2014), reset gate applied before the hidden matmul:
///   z = sig(Wz x + Uz h + bz), r = sig(Wr x + Ur h + br), n = tanh(Wn x + Un (r * h) + bn),
///   h' = (1 - z) * n + z * h.
public struct GRUCell: Sendable, Equatable {
    public var inputs: Int, hidden: Int
    public var wz: DenseLayer, wr: DenseLayer, wn: DenseLayer   // x -> hidden (carry the biases)
    public var uz: DenseLayer, ur: DenseLayer, un: DenseLayer   // h -> hidden (zero bias)
    public func step(_ x: [Float], _ h: [Float]) -> [Float] {
        let z = zip(wz.apply(x), uz.apply(h)).map { sigmoid($0 + $1) }
        let r = zip(wr.apply(x), ur.apply(h)).map { sigmoid($0 + $1) }
        let rh = zip(r, h).map(*)
        let n = zip(wn.apply(x), un.apply(rh)).map { tanh($0 + $1) }
        return (0..<hidden).map { (1 - z[$0]) * n[$0] + z[$0] * h[$0] }
    }
}
@inline(__always) func sigmoid(_ x: Float) -> Float { 1 / (1 + exp(-x)) }

public struct NeuralClothModelHeader: Codable, Sendable, Equatable {
    public var schema = NeuralClothModel.schema
    public var featureRootJoint: String? = nil
    public var rootFeatures: String? = nil
    public var topologyIdentity: String? = nil
    public var materialSHA256: String? = nil
    public var trainingSHA256: String? = nil
    /// Model v3: joints of the body-shape input and the digest of the shapes trained on.
    public var shapeJoints: [String]? = nil
    public var shapeSpaceSHA256: String? = nil
    public var name: String
    public var garmentVertices: Int
    public var basisSize: Int
    public var driverJoints: [String]
    public var featureSize: Int
    public var featureMean: [Float]
    public var featureScale: [Float]
    public var staticHidden: [Int]
    public var dynamicHidden: Int
    /// Fixed frame rate the dynamic branch was trained at. The caller steps the runtime at this rate.
    public var framesPerSecond: Float
    public var hasDynamics: Bool
    /// Body-shape inputs after the gravity feature: bone length and radius per shape joint.
    public var shapeSize: Int { 2 * (shapeJoints ?? []).count }
    /// File version implied by the schema.
    public var version: UInt32 {
        switch schema {
        case "neural-cloth-model/1": 1
        case "neural-cloth-model/2": 2
        case NeuralClothModel.schema: 3
        case "neural-cloth-model/4": 4
        default: 0
        }
    }
    public var rootHeadingFree: Bool { rootFeatures == RootFeatures.headingFree.rawValue }
    /// v2 and later take gravity and carry provenance.
    public var hasProvenance: Bool { version >= 2 }
}

/// A trained neural cloth model. Rest-space displacement D = sum_k w_k * basis_k with
/// w = staticMLP(f) + dynamicHead(GRU(f, h)); the engine applies the basis as K morph
/// targets before skinning. ReLU hidden activations.
public struct NeuralClothModel: Sendable, Equatable {
    public static let schema = "neural-cloth-model/3"
    public static let magic: [UInt8] = Array("NCLM".utf8)
    public static let version: UInt32 = 4

    public var header: NeuralClothModelHeader
    public var staticLayers: [DenseLayer]        // hidden layers then the K-output layer
    public var gru: GRUCell?
    public var dynamicOutput: DenseLayer?
    /// K x (3V) row-major: basis[k * 3V + 3v + c].
    public var basis: [Float]

    public func normalized(_ features: [Float]) -> [Float] {
        zip(zip(features, header.featureMean), header.featureScale).map { ($0.0 - $0.1) * $1 }
    }
    public func staticWeights(_ features: [Float]) -> [Float] {
        var x = normalized(features)
        for (i, layer) in staticLayers.enumerated() {
            x = layer.apply(x)
            if i < staticLayers.count - 1 { x = x.map { max($0, 0) } }
        }
        return x
    }
    /// One runtime step: returns the blend weights and the next GRU state (empty without dynamics).
    public func step(features: [Float], state: [Float]) -> (weights: [Float], state: [Float]) {
        var w = staticWeights(features)
        guard let gru, let head = dynamicOutput else { return (w, []) }
        let h0 = state.isEmpty ? [Float](repeating: 0, count: gru.hidden) : state
        let h = gru.step(normalized(features), h0)
        for (k, d) in head.apply(h).enumerated() { w[k] += d }
        return (w, h)
    }
    public func displacement(weights: [Float]) -> [SIMD3<Float>] {
        let v = header.garmentVertices, k = header.basisSize
        var d = [Float](repeating: 0, count: 3 * v)
        // d (1 x 3V) = w (1 x K) * basis (K x 3V)
        vDSP_mmul(weights, 1, basis, 1, &d, 1, 1, vDSP_Length(3 * v), vDSP_Length(k))
        return (0..<v).map { SIMD3(d[3 * $0], d[3 * $0 + 1], d[3 * $0 + 2]) }
    }
}

// MARK: - Weight range
extension NeuralClothModel {
    /// Largest blend weight a shipped model should reach on its corpus. The engine clamps at 8, so this leaves a margin
    /// for poses outside the corpus.
    public static let weightLimit: Float = 4

    /// Training leaves the scale between a weight and its basis vector free, but the engine's batched dispatch clamps
    /// weights. This moves scale from every output that peaks above `limit` into its basis vector, so displacement is
    /// unchanged and no weight on the corpus reaches the clamp.
    public func conditioned(peaks: [Float], limit: Float = NeuralClothModel.weightLimit) -> NeuralClothModel {
        precondition(peaks.count == header.basisSize && limit > 0)
        let scale = peaks.map { $0 > limit ? $0 / limit : 1 }, vector = 3 * header.garmentVertices
        func shrunk(_ layer: DenseLayer) -> DenseLayer {
            var out = layer
            for o in 0..<layer.outputs {
                for i in 0..<layer.inputs { out.weights[o * layer.inputs + i] /= scale[o] }
                out.bias[o] /= scale[o]
            }
            return out
        }
        var out = self
        out.staticLayers[out.staticLayers.count - 1] = shrunk(out.staticLayers[out.staticLayers.count - 1])
        out.dynamicOutput = out.dynamicOutput.map(shrunk)
        for k in 0..<header.basisSize { for i in 0..<vector { out.basis[k * vector + i] *= scale[k] } }
        return out
    }
}

// MARK: - Migration
extension NeuralClothModel {
    /// Lifts a v2 model to v3. The new shape inputs get zero weights in every input layer, so the migrated model gives
    /// exactly the old output for any body shape: it runs on any body, without having learned shape. V1 has no gravity
    /// input or provenance, so it can only be retrained.
    public func migrated(shapeJoints: [String] = []) throws -> NeuralClothModel {
        guard header.version == 2 else {
            if (3...Self.version).contains(header.version) { return self }
            throw ClothProjectError.io("a v1 model has no gravity input or provenance; retrain it")
        }
        guard Set(shapeJoints).count == shapeJoints.count else { throw ClothProjectError.io("shape joints repeat") }
        var out = self
        let extra = 2 * shapeJoints.count
        out.header.schema = Self.schema; out.header.shapeJoints = shapeJoints
        out.header.shapeSpaceSHA256 = ClothProvenance.noShapes
        out.header.featureSize += extra
        out.header.featureMean += [Float](repeating: 0, count: extra); out.header.featureScale += [Float](repeating: 1, count: extra)
        func widened(_ layer: DenseLayer) -> DenseLayer {
            var weights: [Float] = []; weights.reserveCapacity((layer.inputs + extra) * layer.outputs)
            for o in 0..<layer.outputs {
                weights += layer.weights[(o * layer.inputs)..<((o + 1) * layer.inputs)]
                weights += [Float](repeating: 0, count: extra)
            }
            return DenseLayer(inputs: layer.inputs + extra, outputs: layer.outputs, weights: weights, bias: layer.bias)
        }
        out.staticLayers[0] = widened(out.staticLayers[0])
        if var gru = out.gru {
            gru.inputs += extra; gru.wz = widened(gru.wz); gru.wr = widened(gru.wr); gru.wn = widened(gru.wn); out.gru = gru
        }
        return out
    }
}

// MARK: - .nclothmodel file
// "NCLM" | UInt32 version | UInt32 header bytes | JSON header | float32 tensors in order:
//   static layers (weights, bias) in order; then, when hasDynamics, GRU wz wr wn (weights, bias),
//   uz ur un (weights only), dynamic output (weights, bias); then the basis (K x 3V).
extension NeuralClothModel {
    public func encoded() throws -> Data {
        var data = Data(Self.magic)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        // Sorted keys: the same model always encodes to the same bytes (JSONEncoder's key order is otherwise unspecified,
        // which made two encodings of one model differ now and then). Readers don't depend on key order.
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        let json = try encoder.encode(header)
        u32(header.version); u32(UInt32(json.count)); data.append(json)
        func floats(_ f: [Float]) { f.withUnsafeBytes { data.append(contentsOf: $0) } }
        for l in staticLayers { floats(l.weights); floats(l.bias) }
        if header.hasDynamics, let g = gru, let o = dynamicOutput {
            for l in [g.wz, g.wr, g.wn] { floats(l.weights); floats(l.bias) }
            for l in [g.uz, g.ur, g.un] { floats(l.weights) }
            floats(o.weights); floats(o.bias)
        }
        floats(basis)
        return data
    }

    public init(data: Data) throws {
        var cursor = 0
        func take(_ n: Int) throws -> Data {
            guard n >= 0, n <= data.count - cursor else { throw ClothProjectError.io("model file truncated") }
            defer { cursor += n }; return data.subdata(in: (data.startIndex + cursor)..<(data.startIndex + cursor + n))
        }
        func u32() throws -> UInt32 { try take(4).withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) } }
        guard Array(try take(4)) == Self.magic else { throw ClothProjectError.io("not a .nclothmodel file") }
        let version = try u32()
        guard (1...Self.version).contains(version) else { throw ClothProjectError.io("unsupported .nclothmodel version") }
        let header = try JSONDecoder().decode(NeuralClothModelHeader.self, from: try take(Int(try u32())))
        guard header.version == version, header.garmentVertices > 0, header.basisSize > 0,
              !header.staticHidden.isEmpty, header.staticHidden.allSatisfy({ $0 > 0 }),
              !header.hasDynamics || header.dynamicHidden > 0,
              header.framesPerSecond.isFinite, header.framesPerSecond > 0,
              header.featureSize == 6 * header.driverJoints.count + (version == 1 ? 6 : 9) + header.shapeSize, header.featureMean.count == header.featureSize, header.featureScale.count == header.featureSize
        else { throw ClothProjectError.io("model header is inconsistent") }
        guard version == 4 ? header.rootHeadingFree : header.rootFeatures == nil else {
            throw ClothProjectError.io("model root feature mode does not match the file version")
        }
        if version < 3, header.shapeJoints != nil || header.shapeSpaceSHA256 != nil { throw ClothProjectError.io("shape input needs model v3") }
        if version >= 2 {
            guard let root = header.featureRootJoint, !root.isEmpty else { throw ClothProjectError.io("missing feature root joint") }
            let digests = [(header.topologyIdentity, 16), (header.materialSHA256, 64), (header.trainingSHA256, 64)] + (version >= 3 ? [(header.shapeSpaceSHA256, 64)] : [])
            for (value, size) in digests {
                guard let value, value.count == size, value.allSatisfy({ "0123456789abcdef".contains($0) }) else {
                    throw ClothProjectError.io("model provenance is missing or malformed")
                }
            }
        }
        func floats(_ dimensions: Int...) throws -> [Float] {
            let bytes = try modelTensorBytes(dimensions, limit: data.count - cursor)
            return try take(bytes).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        func dense(_ i: Int, _ o: Int, bias: Bool = true) throws -> DenseLayer {
            DenseLayer(inputs: i, outputs: o, weights: try floats(i, o), bias: bias ? try floats(o) : [Float](repeating: 0, count: o))
        }
        var layers: [DenseLayer] = [], inputs = header.featureSize
        for h in header.staticHidden + [header.basisSize] { layers.append(try dense(inputs, h)); inputs = h }
        var gru: GRUCell?, output: DenseLayer?
        if header.hasDynamics {
            let f = header.featureSize, h = header.dynamicHidden
            let wz = try dense(f, h), wr = try dense(f, h), wn = try dense(f, h)
            let uz = try dense(h, h, bias: false), ur = try dense(h, h, bias: false), un = try dense(h, h, bias: false)
            gru = GRUCell(inputs: f, hidden: h, wz: wz, wr: wr, wn: wn, uz: uz, ur: ur, un: un)
            output = try dense(h, header.basisSize)
        }
        let basis = try floats(header.basisSize, 3, header.garmentVertices)
        guard cursor == data.count else { throw ClothProjectError.io("model file has trailing bytes") }
        self.init(header: header, staticLayers: layers, gru: gru, dynamicOutput: output, basis: basis)
    }
}

/// Check every multiplication before slicing or allocating a tensor.
func modelTensorBytes(_ dimensions: [Int], limit: Int) throws -> Int {
    var bytes = MemoryLayout<Float>.stride
    for dimension in dimensions {
        let (next, overflow) = bytes.multipliedReportingOverflow(by: dimension)
        guard dimension > 0, !overflow, next <= limit else {
            throw ClothProjectError.io("tensor dimensions exceed the remaining file data")
        }
        bytes = next
    }
    return bytes
}

/// Exact-order mesh binding; float32 xyz and uint32 triangles, without SIMD padding.
public enum ClothProvenance {
    /// Digest of an empty shape set.
    public static let noShapes = SHA256.hash(data: Data()).map { String(format: "%02x", $0) }.joined()
    public static func shapes(_ project: ClothProject) -> String {
        guard !project.shapes.isEmpty else { return noShapes }
        var hash = SHA256()
        func floats(_ values: [Float]) { values.withUnsafeBytes { hash.update(bufferPointer: $0) } }
        for s in project.shapes {
            hash.update(data: Data(s.name.utf8)); hash.update(data: Data([0]))
            floats(s.bodyDeltas.flatMap { [$0.x, $0.y, $0.z] }); floats(s.garmentDeltas.flatMap { [$0.x, $0.y, $0.z] })
            floats(s.restLocal.flatMap(\.flatColumns)); floats(s.inverseBind.flatMap(\.flatColumns))
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
    public static func topology(_ mesh: SurfaceMesh) -> String {
        var hash: UInt64 = 0xcbf29ce484222325
        func word(_ word: UInt32) { for shift in stride(from: 0, to: 32, by: 8) { hash = (hash ^ UInt64((word >> shift) & 255)) &* 0x100000001b3 } }
        for p in mesh.vertices { word(p.x.bitPattern); word(p.y.bitPattern); word(p.z.bitPattern) }
        for t in mesh.triangles { word(t.x); word(t.y); word(t.z) }
        return String(format: "%016llx", hash)
    }
    public static func training(_ project: ClothProject) throws -> String {
        var hash = SHA256()
        func append(_ text: String) { hash.update(data: Data(text.utf8)); hash.update(data: Data([0])) }
        func word(_ value: Float) { var bits = value.bitPattern.littleEndian; withUnsafeBytes(of: &bits) { hash.update(data: Data($0)) } }
        var training = project.training
        if training.learningRateSchedule?.kind == .constant { training.learningRateSchedule = nil }
        if training.rootFeatures == .local { training.rootFeatures = nil }
        if training.burnInFrames == 0 { training.burnInFrames = nil }
        if training.contactRefreshInterval == 0 { training.contactRefreshInterval = nil }
        append(try digest(training)); append(topology(project.body)); append(topology(project.garment))
        for name in project.skeleton.names { append(name) }
        append(shapes(project))
        for sequence in project.sequences {
            append(sequence.name); word(sequence.framesPerSecond)
            if let g = sequence.gravity { word(g.x); word(g.y); word(g.z) }
            for q in sequence.rotations { for i in 0..<4 { word(q.vector[i]) } }
            for p in sequence.rootTranslations + sequence.translations { word(p.x); word(p.y); word(p.z) }
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
    public static func digest<T: Encodable>(_ value: T) throws -> String {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        return SHA256.hash(data: try encoder.encode(value)).map { String(format: "%02x", $0) }.joined()
    }
}

public enum ModelCompatibilityIssue: Sendable, Equatable {
    case vertexCount(expected: Int, found: Int), topology
    case missingDriver(String), missingShapeJoint(String)
    case featureSize(expected: Int, found: Int)

    var message: String {
        switch self {
        case .vertexCount: "the model was trained for a different garment"
        case .topology: "model topology identity differs from garment"
        case .missingDriver(let name): "driver joint \(name) is missing"
        case .missingShapeJoint(let name): "shape joint \(name) is missing"
        case .featureSize: "model feature size does not match its joints"
        }
    }
}

extension NeuralClothModel {
    public func compatibility(with project: ClothProject) -> [ModelCompatibilityIssue] {
        var issues: [ModelCompatibilityIssue] = []
        if header.garmentVertices != project.garment.vertices.count {
            issues.append(.vertexCount(expected: project.garment.vertices.count, found: header.garmentVertices))
        }
        if header.hasProvenance && header.topologyIdentity != ClothProvenance.topology(project.garment) {
            issues.append(.topology)
        }
        let names = Set(project.skeleton.names)
        for name in header.driverJoints where !names.contains(name) { issues.append(.missingDriver(name)) }
        for name in header.shapeJoints ?? [] where !names.contains(name) { issues.append(.missingShapeJoint(name)) }
        let size = 6 * header.driverJoints.count + (header.hasProvenance ? 9 : 6) + header.shapeSize
        if header.featureSize != size { issues.append(.featureSize(expected: size, found: header.featureSize)) }
        return issues
    }

    public func checkCompatible(with project: ClothProject) throws {
        if let issue = compatibility(with: project).first { throw ClothProjectError.invalid(issue.message) }
    }
}
