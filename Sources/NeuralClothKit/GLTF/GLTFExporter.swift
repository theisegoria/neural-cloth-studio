import Foundation
import simd

/// Writes a project, and optionally a trained model baked over its pose sequences, as a binary
/// glTF 2.0 file: the rig, the skinned body and garment, one animation per sequence and, with
/// a model, the K basis shapes as morph targets driven by a per-frame morph-weight track.
/// Blender, Unreal, Unity, Godot and three.js import the result directly.
public enum GLTFExporter {
    public static func export(project: ClothProject, model: NeuralClothModel?, includeBody: Bool = true) throws -> Data {
        try export(project: project, model: model, includeBody: includeBody, skinGarment: true)
    }

    static func export(project: ClothProject, model: NeuralClothModel?, includeBody: Bool, skinGarment: Bool) throws -> Data {
        try project.validate()
        try model?.checkCompatible(with: project)
        var b = GLBBuilder()
        let skeleton = project.skeleton, n = skeleton.count

        // Rig: node j is joint j.
        var nodes: [GLTFJSON.Node] = skeleton.restLocal.enumerated().map { j, m in
            let (t, r, s) = GLTFMath.decompose(m)
            return GLTFJSON.Node(name: skeleton.names[j], translation: [t.x, t.y, t.z],
                                 rotation: [r.vector.x, r.vector.y, r.vector.z, r.vector.w], scale: [s.x, s.y, s.z])
        }
        for j in 0..<n where skeleton.parents[j] >= 0 {
            let p = Int(skeleton.parents[j]); nodes[p].children = (nodes[p].children ?? []) + [j]
        }
        b.json.skins = [.init(name: "Rig", joints: Array(0..<n),
                              inverseBindMatrices: b.add(skeleton.inverseBind.flatMap(GLTFMath.floats), type: "MAT4", count: n))]
        b.json.materials = [
            .init(name: "Body", pbrMetallicRoughness: .init(baseColorFactor: [0.62, 0.64, 0.68, 1], metallicFactor: 0, roughnessFactor: 0.75)),
            .init(name: "Cloth", pbrMetallicRoughness: .init(baseColorFactor: [0.16, 0.42, 0.86, 1], metallicFactor: 0, roughnessFactor: 0.9),
                  doubleSided: true),
        ]

        struct RenderVertex: Hashable {
            let simulationVertex: UInt32
            let uv: SIMD2<Float>
        }

        func primitive(_ mesh: SurfaceMesh, positions: [SIMD3<Float>], material: Int, skinned: Bool,
                       pinned: [UInt32] = [], targets: [[Float]] = []) -> GLTFJSON.Primitive {
            let normals = Kinematics.vertexNormals(positions, triangles: mesh.triangles)
            var indices = mesh.triangles.flatMap { [$0.x, $0.y, $0.z] }
            var gather = Array(positions.indices)
            var textureCoordinates: [SIMD2<Float>] = []
            if material == 1, let uv = mesh.cornerUVs {
                var renderIndices: [RenderVertex: UInt32] = [:]
                gather.removeAll(keepingCapacity: true)
                indices = zip(indices, uv).map { simulationVertex, coordinate in
                    let key = RenderVertex(simulationVertex: simulationVertex, uv: coordinate)
                    if let existing = renderIndices[key] { return existing }
                    let index = UInt32(gather.count)
                    renderIndices[key] = index
                    gather.append(Int(simulationVertex))
                    textureCoordinates.append(coordinate)
                    return index
                }
            }
            let count = gather.count
            var attributes = [
                "POSITION": b.add(gather.flatMap { let p = positions[$0]; return [p.x, p.y, p.z] }, type: "VEC3", count: count, bounds: true, target: 34962),
                "NORMAL": b.add(gather.flatMap { let n = normals[$0]; return [n.x, n.y, n.z] }, type: "VEC3", count: count, target: 34962),
            ]
            if !textureCoordinates.isEmpty {
                attributes["TEXCOORD_0"] = b.add(textureCoordinates.flatMap { [$0.x, $0.y] }, type: "VEC2", count: count, target: 34962)
            }
            if skinned {
                attributes["JOINTS_0"] = b.add(u16: gather.flatMap { let j = mesh.skin.joints[$0]; return [j.x, j.y, j.z, j.w] }, type: "VEC4", count: count)
                attributes["WEIGHTS_0"] = b.add(gather.flatMap { let w = mesh.skin.weights[$0]; return [w.x, w.y, w.z, w.w] }, type: "VEC4", count: count, target: 34962)
            }
            if !pinned.isEmpty {
                let pins = Set(pinned.map(Int.init))
                let pin: [Float] = gather.map { pins.contains($0) ? 1 : 0 }
                attributes["_PIN"] = b.add(pin, type: "SCALAR", count: count, target: 34962)
            }
            let indexAccessor = b.add(u32: indices, count: indices.count)
            let morphs = targets.map { target in
                let positions = gather.flatMap { i in target[(3 * i)..<(3 * i + 3)] }
                return ["POSITION": b.add(positions, type: "VEC3", count: count, bounds: true, target: 34962)]
            }
            return .init(attributes: attributes, indices: indexAccessor, mode: 4, material: material, targets: morphs.isEmpty ? nil : morphs)
        }

        var meshNodes: [Int] = []
        if includeBody {
            b.json.meshes = (b.json.meshes ?? []) + [.init(name: "Body", primitives: [primitive(project.body, positions: project.body.vertices, material: 0, skinned: true)])]
            nodes.append(.init(name: "Body", mesh: b.json.meshes!.count - 1, skin: 0)); meshNodes.append(nodes.count - 1)
        }
        let k = model?.header.basisSize ?? 0, v = project.garment.vertices.count
        let targets: [[Float]] = model.map { m in (0..<k).map { Array(m.basis[$0 * 3 * v ..< ($0 + 1) * 3 * v]) } } ?? []
        var garmentPositions = project.garment.vertices
        if !skinGarment {
            var model = [simd_float4x4](repeating: matrix_identity_float4x4, count: n)
            for j in 0..<n { model[j] = skeleton.parents[j] < 0 ? skeleton.restLocal[j] : model[Int(skeleton.parents[j])] * skeleton.restLocal[j] }
            garmentPositions = Kinematics.skin(garmentPositions, skin: project.garment.skin, matrices: Kinematics.skinningMatrices(skeleton: skeleton, model: model))
        }
        b.json.meshes = (b.json.meshes ?? []) + [.init(
            name: project.name,
            primitives: [primitive(project.garment, positions: garmentPositions, material: 1, skinned: skinGarment, pinned: project.pinned, targets: targets)],
            weights: k > 0 ? [Float](repeating: 0, count: k) : nil,
            extras: k > 0 ? .init(targetNames: (0..<k).map { String(format: "basis_%02d", $0) }) : nil)]
        nodes.append(.init(name: project.name, mesh: b.json.meshes!.count - 1, skin: skinGarment ? 0 : nil))
        let garmentNode = nodes.count - 1; meshNodes.append(garmentNode)
        b.json.nodes = nodes
        b.json.scenes = [.init(name: project.name, nodes: (0..<n).filter { skeleton.parents[$0] < 0 } + meshNodes)]
        b.json.scene = 0

        // One animation per pose sequence, sampled at its frames.
        b.json.animations = []
        for seq in project.sequences {
            let frames = seq.frameCount
            let input = b.add((0..<frames).map { Float($0) / seq.framesPerSecond }, type: "SCALAR", count: frames, bounds: true)
            var channels: [GLTFJSON.Animation.Channel] = [], samplers: [GLTFJSON.Animation.Sampler] = []
            func channel(node: Int, path: String, values: [Float], type: String, count: Int) {
                samplers.append(.init(input: input, output: b.add(values, type: type, count: count), interpolation: "LINEAR"))
                channels.append(.init(sampler: samplers.count - 1, target: .init(node: node, path: path)))
            }
            for j in 0..<n {
                channel(node: j, path: "rotation", values: (0..<frames).flatMap { f -> [Float] in
                    let q = seq.rotation(frame: f, joint: j, jointCount: n).vector; return [q.x, q.y, q.z, q.w] }, type: "VEC4", count: frames)
                if j == 0 {
                    channel(node: j, path: "translation", values: seq.rootTranslations.flatMap { [$0.x, $0.y, $0.z] }, type: "VEC3", count: frames)
                } else if !seq.translations.isEmpty {
                    channel(node: j, path: "translation", values: (0..<frames).flatMap { f -> [Float] in
                        let t = seq.translations[f * n + j]; return [t.x, t.y, t.z] }, type: "VEC3", count: frames)
                }
            }
            if let model {
                // Features as the model was trained: a v3 model takes gravity (and shape inputs) too, which the inline
                // bake here used to omit, tripping DenseLayer's input-size precondition.
                let weights = try NeuralClothBake.weights(project: project, model: model, sequence: seq).flatMap { $0 }
                channel(node: garmentNode, path: "weights", values: weights, type: "SCALAR", count: frames * k)
            }
            b.json.animations!.append(.init(name: seq.name, channels: channels, samplers: samplers))
        }
        return try b.glb()
    }
}

/// Packs accessors into a single binary buffer and serialises a .glb container.
struct GLBBuilder {
    var json = GLTFJSON(asset: .init(version: "2.0", generator: "Neural Cloth Studio"))
    var bin = Data()

    mutating func add(_ values: [Float], type: String, count: Int, bounds: Bool = false, target: Int? = nil) -> Int {
        var accessor = GLTFJSON.Accessor(bufferView: view(values, target: target), componentType: 5126, count: count, type: type)
        if bounds, let comps = GLTFDocument.componentCount(type), count > 0 {
            accessor.min = (0..<comps).map { c in stride(from: c, to: values.count, by: comps).map { values[$0] }.min()! }
            accessor.max = (0..<comps).map { c in stride(from: c, to: values.count, by: comps).map { values[$0] }.max()! }
        }
        return append(accessor)
    }
    mutating func add(u16 values: [UInt16], type: String, count: Int) -> Int {
        append(.init(bufferView: view(values, target: 34962), componentType: 5123, count: count, type: type))
    }
    mutating func add(u32 values: [UInt32], count: Int) -> Int {
        append(.init(bufferView: view(values, target: 34963), componentType: 5125, count: count, type: "SCALAR"))
    }

    private mutating func append(_ a: GLTFJSON.Accessor) -> Int {
        json.accessors = (json.accessors ?? []) + [a]
        return json.accessors!.count - 1
    }
    private mutating func view<T: BitwiseCopyable>(_ values: [T], target: Int?) -> Int {
        while bin.count % 4 != 0 { bin.append(0) }
        let offset = bin.count
        values.withUnsafeBytes { bin.append(contentsOf: $0) }
        json.bufferViews = (json.bufferViews ?? []) + [.init(buffer: 0, byteOffset: offset, byteLength: values.count * MemoryLayout<T>.stride, target: target)]
        return json.bufferViews!.count - 1
    }

    func glb() throws -> Data {
        var j = json
        var body = bin
        while body.count % 4 != 0 { body.append(0) }
        j.buffers = [.init(byteLength: body.count)]
        var text = try JSONEncoder().encode(j)
        while text.count % 4 != 0 { text.append(0x20) }
        var out = Data()
        func u32(_ v: Int) { withUnsafeBytes(of: UInt32(v).littleEndian) { out.append(contentsOf: $0) } }
        u32(0x4654_6C67); u32(2); u32(12 + 8 + text.count + 8 + body.count)
        u32(text.count); u32(0x4E4F_534A); out.append(text)
        u32(body.count); u32(0x004E_4942); out.append(body)
        return out
    }
}

extension GLTFJSON.Node {
    init(name: String? = nil, mesh: Int? = nil, skin: Int? = nil, translation: [Float]? = nil, rotation: [Float]? = nil, scale: [Float]? = nil) {
        self.init(name: name, children: nil, mesh: mesh, skin: skin, matrix: nil, translation: translation, rotation: rotation, scale: scale, weights: nil)
    }
}

extension GLTFJSON.Accessor {
    init(bufferView: Int, componentType: Int, count: Int, type: String) {
        self.init(bufferView: bufferView, byteOffset: nil, componentType: componentType, normalized: nil, count: count, type: type, min: nil, max: nil, sparse: nil)
    }
}

extension GLTFJSON.BufferView {
    init(buffer: Int, byteOffset: Int, byteLength: Int, target: Int?) {
        self.init(buffer: buffer, byteOffset: byteOffset, byteLength: byteLength, byteStride: nil, target: target)
    }
}

extension GLTFJSON.Buffer {
    init(byteLength: Int) { self.init(byteLength: byteLength, uri: nil) }
}

extension GLTFJSON {
    init(asset: Asset) {
        self.init(asset: asset, scene: nil, scenes: nil, nodes: nil, meshes: nil, materials: nil, skins: nil, animations: nil,
                  accessors: nil, bufferViews: nil, buffers: nil, extensionsUsed: nil, extensionsRequired: nil)
    }
}

extension GLTFJSON.Material {
    init(name: String, pbrMetallicRoughness: PBR) { self.init(name: name, pbrMetallicRoughness: pbrMetallicRoughness, doubleSided: nil) }
}
