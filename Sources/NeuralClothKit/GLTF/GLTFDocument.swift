import Foundation
import simd

// A dependency-free glTF 2.0 reader and writer covering what garment import and baked export
// need: binary (.glb) and JSON (.gltf with embedded or sibling buffers), accessors (float and
// integer, normalised or not, interleaved), meshes, skins, node hierarchies and TRS
// animations with LINEAR, STEP and CUBICSPLINE interpolation.

public enum GLTFError: Error, CustomStringConvertible, Equatable {
    case invalid(String)
    case unsupported(String)
    public var description: String {
        switch self {
        case .invalid(let s): "Not a readable glTF file: \(s)"
        case .unsupported(let s): "Unsupported glTF content: \(s)"
        }
    }
}

/// The subset of the glTF 2.0 JSON schema this package reads and writes.
struct GLTFJSON: Codable {
    struct Asset: Codable { var version: String; var generator: String? }
    struct Buffer: Codable { var byteLength: Int; var uri: String? }
    struct BufferView: Codable { var buffer: Int; var byteOffset: Int?; var byteLength: Int; var byteStride: Int?; var target: Int? }
    struct Accessor: Codable {
        struct Sparse: Codable { var count: Int }
        var bufferView: Int?; var byteOffset: Int?; var componentType: Int; var normalized: Bool?
        var count: Int; var type: String; var min: [Float]?; var max: [Float]?; var sparse: Sparse?
    }
    struct Primitive: Codable {
        var attributes: [String: Int]; var indices: Int?; var mode: Int?; var material: Int?; var targets: [[String: Int]]?
    }
    struct MeshExtras: Codable { var targetNames: [String]? }
    struct Mesh: Codable { var name: String?; var primitives: [Primitive]; var weights: [Float]?; var extras: MeshExtras? }
    struct Node: Codable {
        var name: String?; var children: [Int]?; var mesh: Int?; var skin: Int?
        var matrix: [Float]?; var translation: [Float]?; var rotation: [Float]?; var scale: [Float]?; var weights: [Float]?
    }
    struct Skin: Codable { var name: String?; var joints: [Int]; var inverseBindMatrices: Int?; var skeleton: Int? }
    struct Animation: Codable {
        struct Target: Codable { var node: Int?; var path: String }
        struct Channel: Codable { var sampler: Int; var target: Target }
        struct Sampler: Codable { var input: Int; var output: Int; var interpolation: String? }
        var name: String?; var channels: [Channel]; var samplers: [Sampler]
    }
    struct Material: Codable {
        struct PBR: Codable { var baseColorFactor: [Float]?; var metallicFactor: Float?; var roughnessFactor: Float? }
        var name: String?; var pbrMetallicRoughness: PBR?; var doubleSided: Bool?
    }
    struct Scene: Codable { var name: String?; var nodes: [Int]? }

    var asset: Asset
    var scene: Int?
    var scenes: [Scene]?
    var nodes: [Node]?
    var meshes: [Mesh]?
    var materials: [Material]?
    var skins: [Skin]?
    var animations: [Animation]?
    var accessors: [Accessor]?
    var bufferViews: [BufferView]?
    var buffers: [Buffer]?
    var extensionsUsed: [String]?
    var extensionsRequired: [String]?
}

/// A parsed glTF asset with its binary buffers resolved.
struct GLTFDocument {
    var json: GLTFJSON
    var buffers: [Data]

    var nodes: [GLTFJSON.Node] { json.nodes ?? [] }
    var meshes: [GLTFJSON.Mesh] { json.meshes ?? [] }
    var skins: [GLTFJSON.Skin] { json.skins ?? [] }
    var animations: [GLTFJSON.Animation] { json.animations ?? [] }

    init(contentsOf url: URL) throws {
        let data: Data
        do { data = try Data(contentsOf: url, options: .mappedIfSafe) }
        catch { throw GLTFError.invalid("cannot read \(url.lastPathComponent)") }
        try self.init(data: data, baseURL: url.deletingLastPathComponent())
    }

    init(data: Data, baseURL: URL?) throws {
        var jsonData = data, binary: Data?
        if data.count >= 12, data.le32(0) == 0x4654_6C67 {            // "glTF"
            guard data.le32(4) == 2 else { throw GLTFError.unsupported("glTF binary version \(data.le32(4)); only 2 is supported") }
            let length = min(Int(data.le32(8)), data.count)
            var offset = 12, json: Data?
            while offset + 8 <= length {
                let chunkLength = Int(data.le32(offset)), type = data.le32(offset + 4)
                let start = offset + 8, end = start + chunkLength
                guard chunkLength >= 0, end <= length else { throw GLTFError.invalid("a chunk runs past the end of the file") }
                let chunk = Data(data[data.startIndex + start ..< data.startIndex + end])
                if type == 0x4E4F_534A, json == nil { json = chunk }                 // "JSON"
                else if type == 0x004E_4942, binary == nil { binary = chunk }        // "BIN\0"
                offset = end
            }
            guard let json else { throw GLTFError.invalid("the binary file has no JSON chunk") }
            jsonData = json
        }
        let decoded: GLTFJSON
        do { decoded = try JSONDecoder().decode(GLTFJSON.self, from: jsonData) }
        catch { throw GLTFError.invalid("the JSON does not match glTF 2.0 (\(error.localizedDescription))") }
        guard decoded.asset.version.hasPrefix("2") else { throw GLTFError.unsupported("glTF version \(decoded.asset.version)") }
        for ext in decoded.extensionsRequired ?? [] where ext != "KHR_mesh_quantization" && ext != "KHR_materials_variants" {
            throw GLTFError.unsupported("the file requires \(ext). Export without mesh compression (Draco or meshopt).")
        }
        json = decoded
        buffers = try (decoded.buffers ?? []).enumerated().map { i, buffer in
            let bytes: Data
            if let uri = buffer.uri {
                if uri.hasPrefix("data:") {
                    guard let comma = uri.firstIndex(of: ","), let d = Data(base64Encoded: String(uri[uri.index(after: comma)...])) else {
                        throw GLTFError.invalid("buffer \(i) has a malformed data URI")
                    }
                    bytes = d
                } else {
                    guard let baseURL, let path = uri.removingPercentEncoding,
                          let d = try? Data(contentsOf: baseURL.appendingPathComponent(path), options: .mappedIfSafe) else {
                        throw GLTFError.invalid("buffer \(i) file \(uri) is missing next to the .gltf")
                    }
                    bytes = d
                }
            } else {
                guard i == 0, let binary else { throw GLTFError.invalid("buffer \(i) has no data") }
                bytes = binary
            }
            guard bytes.count >= buffer.byteLength else { throw GLTFError.invalid("buffer \(i) is shorter than declared") }
            return bytes
        }
    }

    // MARK: Accessors

    static func componentCount(_ type: String) -> Int? {
        ["SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16][type]
    }
    static func componentSize(_ componentType: Int) -> Int? {
        [5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4][componentType]
    }

    /// Calls `body(element, component, byteOffset)` for every component of accessor `index`
    /// after checking every byte lies inside its buffer.
    private func layout(_ index: Int) throws -> (accessor: GLTFJSON.Accessor, comps: Int, size: Int, data: Data?, base: Int, stride: Int) {
        guard let accessors = json.accessors, accessors.indices.contains(index) else { throw GLTFError.invalid("accessor \(index) does not exist") }
        let a = accessors[index]
        guard let comps = Self.componentCount(a.type), let size = Self.componentSize(a.componentType), a.count >= 0 else {
            throw GLTFError.invalid("accessor \(index) has an unknown type")
        }
        guard a.sparse == nil else { throw GLTFError.unsupported("sparse accessors (accessor \(index))") }
        guard let viewIndex = a.bufferView else { return (a, comps, size, nil, 0, 0) }      // all zeros
        guard let views = json.bufferViews, views.indices.contains(viewIndex) else { throw GLTFError.invalid("buffer view \(viewIndex) does not exist") }
        let view = views[viewIndex]
        guard buffers.indices.contains(view.buffer) else { throw GLTFError.invalid("buffer \(view.buffer) does not exist") }
        let element = comps * size, stride = view.byteStride ?? element
        let viewStart = view.byteOffset ?? 0, base = viewStart + (a.byteOffset ?? 0)
        guard stride >= element, viewStart + view.byteLength <= buffers[view.buffer].count,
              a.count == 0 || base + stride * (a.count - 1) + element <= viewStart + view.byteLength else {
            throw GLTFError.invalid("accessor \(index) reads outside its buffer")
        }
        return (a, comps, size, buffers[view.buffer], base, stride)
    }

    /// Accessor values as floats (count x components), applying normalisation when declared.
    func floats(_ index: Int) throws -> [Float] {
        let (a, comps, size, data, base, stride) = try layout(index)
        guard let data else { return [Float](repeating: 0, count: a.count * comps) }
        let normalized = a.normalized ?? false
        var out = [Float](); out.reserveCapacity(a.count * comps)
        data.withUnsafeBytes { raw in
            for e in 0..<a.count { for c in 0..<comps {
                let o = base + e * stride + c * size
                let v: Float
                switch a.componentType {
                case 5126: v = raw.loadUnaligned(fromByteOffset: o, as: Float.self)
                case 5120: let x = Float(raw.loadUnaligned(fromByteOffset: o, as: Int8.self)); v = normalized ? max(x / 127, -1) : x
                case 5121: let x = Float(raw.loadUnaligned(fromByteOffset: o, as: UInt8.self)); v = normalized ? x / 255 : x
                case 5122: let x = Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: Int16.self))); v = normalized ? max(x / 32767, -1) : x
                case 5123: let x = Float(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt16.self))); v = normalized ? x / 65535 : x
                default: v = Float(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt32.self)))
                }
                out.append(v)
            } }
        }
        return out
    }

    /// Accessor values as unsigned integers (indices and joint numbers).
    func uints(_ index: Int) throws -> [UInt32] {
        let (a, comps, size, data, base, stride) = try layout(index)
        guard [5121, 5123, 5125].contains(a.componentType) else { throw GLTFError.invalid("accessor \(index) must hold unsigned integers") }
        guard let data else { return [UInt32](repeating: 0, count: a.count * comps) }
        var out = [UInt32](); out.reserveCapacity(a.count * comps)
        data.withUnsafeBytes { raw in
            for e in 0..<a.count { for c in 0..<comps {
                let o = base + e * stride + c * size
                switch size {
                case 1: out.append(UInt32(raw.loadUnaligned(fromByteOffset: o, as: UInt8.self)))
                case 2: out.append(UInt32(UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt16.self))))
                default: out.append(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: o, as: UInt32.self)))
                }
            } }
        }
        return out
    }

    func count(_ index: Int) -> Int { json.accessors?[safe: index]?.count ?? 0 }

    // MARK: Nodes

    /// Rest translation, rotation and scale of a node (decomposing `matrix` when given).
    func restTRS(_ node: Int) -> (t: SIMD3<Float>, r: simd_quatf, s: SIMD3<Float>) {
        let n = nodes[node]
        if let m = n.matrix, m.count == 16 { return GLTFMath.decompose(GLTFMath.matrix(m)) }
        let t = n.translation.map { SIMD3($0[0], $0[1], $0[2]) } ?? .zero
        let r = n.rotation.map { simd_normalize(simd_quatf(vector: SIMD4($0[0], $0[1], $0[2], $0[3]))) } ?? simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        let s = n.scale.map { SIMD3($0[0], $0[1], $0[2]) } ?? .one
        return (t, r, s)
    }

    func localMatrix(_ node: Int) -> simd_float4x4 {
        if let m = nodes[node].matrix, m.count == 16 { return GLTFMath.matrix(m) }
        let (t, r, s) = restTRS(node)
        return GLTFMath.compose(t, r, s)
    }

    /// Parent node of every node (nil for scene roots).
    func parents() throws -> [Int?] {
        var parent = [Int?](repeating: nil, count: nodes.count)
        for (i, n) in nodes.enumerated() {
            for c in n.children ?? [] {
                guard nodes.indices.contains(c), parent[c] == nil, c != i else { throw GLTFError.invalid("node \(i) has an invalid child \(c)") }
                parent[c] = i
            }
        }
        // Reject cycles.
        for start in nodes.indices {
            var seen = 0, p = parent[start]
            while let q = p { seen += 1; if seen > nodes.count { throw GLTFError.invalid("the node hierarchy has a cycle") }; p = parent[q] }
        }
        return parent
    }

    func worldMatrices(parents: [Int?]) -> [simd_float4x4] {
        var world = [simd_float4x4?](repeating: nil, count: nodes.count)
        func resolve(_ i: Int) -> simd_float4x4 {
            if let w = world[i] { return w }
            let w = parents[i].map { resolve($0) * localMatrix(i) } ?? localMatrix(i)
            world[i] = w
            return w
        }
        return nodes.indices.map(resolve)
    }
}

/// One animation channel's keyframes, sampled at arbitrary times.
struct GLTFTrack {
    var times: [Float]
    var values: [Float]
    var components: Int
    var interpolation: String
    var isRotation: Bool

    var duration: Float { times.last ?? 0 }

    func sample(_ t: Float) -> [Float] {
        let n = times.count, c = components
        let cubic = interpolation == "CUBICSPLINE"
        func key(_ k: Int) -> [Float] { let o = cubic ? (3 * k + 1) * c : k * c; return Array(values[o ..< o + c]) }
        guard n > 1, t > times[0] else { return key(0) }
        guard t < times[n - 1] else { return key(n - 1) }
        var lo = 0, hi = n - 1                   // times[lo] <= t < times[hi]
        while hi - lo > 1 { let mid = (lo + hi) / 2; if times[mid] <= t { lo = mid } else { hi = mid } }
        let dt = times[hi] - times[lo], u = dt > 0 ? (t - times[lo]) / dt : 0
        var out: [Float]
        switch interpolation {
        case "STEP": return key(lo)
        case "CUBICSPLINE":
            let v0 = key(lo), v1 = key(hi)
            let b0 = Array(values[(3 * lo + 2) * c ..< (3 * lo + 3) * c]), a1 = Array(values[(3 * hi) * c ..< (3 * hi + 1) * c])
            let u2 = u * u, u3 = u2 * u
            out = (0..<c).map { i in
                (2 * u3 - 3 * u2 + 1) * v0[i] + (u3 - 2 * u2 + u) * dt * b0[i] + (-2 * u3 + 3 * u2) * v1[i] + (u3 - u2) * dt * a1[i]
            }
        default:
            let v0 = key(lo), v1 = key(hi)
            if isRotation {
                let q = simd_slerp(simd_quatf(vector: SIMD4(v0[0], v0[1], v0[2], v0[3])), simd_quatf(vector: SIMD4(v1[0], v1[1], v1[2], v1[3])), u)
                return [q.vector.x, q.vector.y, q.vector.z, q.vector.w]
            }
            out = (0..<c).map { v0[$0] + (v1[$0] - v0[$0]) * u }
        }
        if isRotation {
            let q = simd_normalize(SIMD4(out[0], out[1], out[2], out[3]))
            return [q.x, q.y, q.z, q.w]
        }
        return out
    }
}

enum GLTFMath {
    static func matrix(_ m: [Float]) -> simd_float4x4 {
        simd_float4x4(columns: (SIMD4(m[0], m[1], m[2], m[3]), SIMD4(m[4], m[5], m[6], m[7]),
                                SIMD4(m[8], m[9], m[10], m[11]), SIMD4(m[12], m[13], m[14], m[15])))
    }
    static func compose(_ t: SIMD3<Float>, _ r: simd_quatf, _ s: SIMD3<Float>) -> simd_float4x4 {
        let rm = simd_float3x3(r)
        return simd_float4x4(columns: (SIMD4(rm.columns.0 * s.x, 0), SIMD4(rm.columns.1 * s.y, 0),
                                       SIMD4(rm.columns.2 * s.z, 0), SIMD4(t, 1)))
    }
    /// Translation, rotation and (positive) scale of an affine transform without shear.
    static func decompose(_ m: simd_float4x4) -> (t: SIMD3<Float>, r: simd_quatf, s: SIMD3<Float>) {
        let c0 = SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z), c1 = SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z)
        let c2 = SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z)
        var s = SIMD3(simd_length(c0), simd_length(c1), simd_length(c2))
        if simd_dot(simd_cross(c0, c1), c2) < 0 { s.x = -s.x }        // a reflection lives in the scale
        let safe = SIMD3(s.x != 0 ? s.x : 1, s.y != 0 ? s.y : 1, s.z != 0 ? s.z : 1)
        let r = simd_quatf(simd_float3x3(columns: (c0 / safe.x, c1 / safe.y, c2 / safe.z)))
        return (SIMD3(m.columns.3.x, m.columns.3.y, m.columns.3.z), simd_normalize(r), s)
    }
    static func transformPoint(_ m: simd_float4x4, _ p: SIMD3<Float>) -> SIMD3<Float> {
        let q = m * SIMD4(p, 1); return SIMD3(q.x, q.y, q.z)
    }
    static func floats(_ m: simd_float4x4) -> [Float] {
        [m.columns.0, m.columns.1, m.columns.2, m.columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] }
    }
}

extension Data {
    func le32(_ offset: Int) -> UInt32 {
        var v: UInt32 = 0
        withUnsafeBytes { raw in v = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: offset, as: UInt32.self)) }
        return v
    }
}

extension Array {
    subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil }
}
