import Accelerate
import Foundation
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
    public var name: String
    public var garmentVertices: Int
    public var basisSize: Int
    public var driverJoints: [String]
    public var featureSize: Int
    public var featureMean: [Float]
    public var featureScale: [Float]
    public var staticHidden: [Int]
    public var dynamicHidden: Int
    /// Frame rate the dynamic branch was trained at; the runtime resamples features to it.
    public var framesPerSecond: Float
    public var hasDynamics: Bool
}

/// A trained neural cloth model. Rest-space displacement D = sum_k w_k * basis_k with
/// w = staticMLP(f) + dynamicHead(GRU(f, h)); the engine applies the basis as K morph
/// targets before skinning. ReLU hidden activations.
public struct NeuralClothModel: Sendable, Equatable {
    public static let schema = "neural-cloth-model/1"
    public static let magic: [UInt8] = Array("NCLM".utf8)
    public static let version: UInt32 = 1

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

// MARK: - .nclothmodel file
// "NCLM" | UInt32 version | UInt32 header bytes | JSON header | float32 tensors in order:
//   static layers (weights, bias) in order; then, when hasDynamics, GRU wz wr wn (weights, bias),
//   uz ur un (weights only), dynamic output (weights, bias); then the basis (K x 3V).
extension NeuralClothModel {
    public func encoded() throws -> Data {
        var data = Data(Self.magic)
        func u32(_ v: UInt32) { withUnsafeBytes(of: v.littleEndian) { data.append(contentsOf: $0) } }
        let json = try JSONEncoder().encode(header)
        u32(Self.version); u32(UInt32(json.count)); data.append(json)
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
            guard cursor + n <= data.count else { throw ClothProjectError.io("model file truncated") }
            defer { cursor += n }; return data.subdata(in: cursor..<cursor + n)
        }
        func u32() throws -> UInt32 { try take(4).withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) } }
        guard Array(try take(4)) == Self.magic else { throw ClothProjectError.io("not a .nclothmodel file") }
        guard try u32() == Self.version else { throw ClothProjectError.io("unsupported .nclothmodel version") }
        let header = try JSONDecoder().decode(NeuralClothModelHeader.self, from: try take(Int(try u32())))
        guard header.schema == Self.schema, header.featureMean.count == header.featureSize, header.featureScale.count == header.featureSize
        else { throw ClothProjectError.io("model header is inconsistent") }
        func floats(_ n: Int) throws -> [Float] { try take(4 * n).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
        func dense(_ i: Int, _ o: Int, bias: Bool = true) throws -> DenseLayer {
            DenseLayer(inputs: i, outputs: o, weights: try floats(i * o), bias: bias ? try floats(o) : [Float](repeating: 0, count: o))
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
        let basis = try floats(header.basisSize * 3 * header.garmentVertices)
        guard cursor == data.count else { throw ClothProjectError.io("model file has trailing bytes") }
        self.init(header: header, staticLayers: layers, gru: gru, dynamicOutput: output, basis: basis)
    }
}
