import Foundation
import simd

// `Name.nclothproject/` layout (all binary files little-endian, tightly packed):
//   project.json                 manifest (schema below), material, training, skeleton names/parents
//   skeleton.rest.f32            joints x 16 floats, column-major rest local transforms
//   skeleton.inverse_bind.f32    joints x 16 floats, column-major inverse bind matrices
//   body.vertices.f32 / .triangles.u32 / .joints.u16 / .weights.f32
//   garment.vertices.f32 / .triangles.u32 / .joints.u16 / .weights.f32
//   garment.pinned.u32           optional
//   pose.<i>.rotations.f32       frames x joints x (x, y, z, w)
//   pose.<i>.root.f32            frames x (x, y, z)
//   pose.<i>.translations.f32    optional frames x joints x (x, y, z) local joint translations
//   shape.<i>.body.f32           schema 2: body vertices x (x, y, z) deltas from the base body
//   shape.<i>.garment.f32        schema 2: garment vertices x (x, y, z) deltas, the garment refitted to that body
//   shape.<i>.rest.f32           schema 2: joints x 16 floats
//   shape.<i>.inverse_bind.f32   schema 2: joints x 16 floats
public enum ClothProjectFormat {
    public static let schema = "neural-cloth-project/2"
    public static let readableSchemas: Set<String> = ["neural-cloth-project/1", schema]
    public static let fileExtension = "nclothproject"
}

private struct Manifest: Codable {
    var schema: String
    var name: String
    var joints: [String]
    var parents: [Int32]
    var material: ClothMaterial
    var training: TrainingConfiguration
    var sequences: [SequenceEntry]
    var bodyVertices: Int, bodyTriangles: Int, garmentVertices: Int, garmentTriangles: Int, pinned: Int
    var shapes: [String]?
    var garmentCornerUVs: Bool?
    struct SequenceEntry: Codable { var name: String; var framesPerSecond: Float; var frames: Int; var translations: Bool?; var gravity: [Float]? }
}

extension ClothProject {
    public static func load(from url: URL) throws -> ClothProject {
        let manifestData: Data
        do { manifestData = try Data(contentsOf: url.appendingPathComponent("project.json")) }
        catch { throw ClothProjectError.io("cannot read project.json in \(url.path)") }
        let m: Manifest
        do { m = try JSONDecoder().decode(Manifest.self, from: manifestData) }
        catch { throw ClothProjectError.io("project.json does not decode: \(error)") }
        guard ClothProjectFormat.readableSchemas.contains(m.schema) else { throw ClothProjectError.io("unsupported schema \(m.schema)") }
        let r = BinaryDirectory(url: url)
        let jointCount = m.joints.count
        let skeleton = Skeleton(names: m.joints, parents: m.parents,
                                restLocal: try r.matrices("skeleton.rest.f32", count: jointCount),
                                inverseBind: try r.matrices("skeleton.inverse_bind.f32", count: jointCount))
        func mesh(_ prefix: String, vertices: Int, triangles: Int) throws -> SurfaceMesh {
            SurfaceMesh(vertices: try r.float3("\(prefix).vertices.f32", count: vertices),
                        triangles: try r.uint3("\(prefix).triangles.u32", count: triangles),
                        skin: Skin(joints: try r.ushort4("\(prefix).joints.u16", count: vertices),
                                   weights: try r.float4("\(prefix).weights.f32", count: vertices)),
                        cornerUVs: prefix == "garment" && m.garmentCornerUVs == true ? try r.float2("garment.cornerUVs.f32", count: triangles * 3) : nil)
        }
        var sequences: [PoseSequence] = []
        for (i, s) in m.sequences.enumerated() {
            let q = try r.float4("pose.\(i).rotations.f32", count: s.frames * jointCount).map { simd_quatf(vector: $0) }
            sequences.append(PoseSequence(name: s.name, framesPerSecond: s.framesPerSecond, rotations: q,
                                          rootTranslations: try r.float3("pose.\(i).root.f32", count: s.frames),
                                          translations: s.translations == true
                                              ? try r.float3("pose.\(i).translations.f32", count: s.frames * jointCount) : [],
                                          gravity: try s.gravity.map { g in
                                              guard g.count == 3 else { throw ClothProjectError.io("sequence \(s.name) gravity must hold 3 numbers") }
                                              return SIMD3(g[0], g[1], g[2])
                                          }))
        }
        let shapes = try (m.shapes ?? []).enumerated().map { i, name in
            BodyShape(name: name, bodyDeltas: try r.float3("shape.\(i).body.f32", count: m.bodyVertices),
                      garmentDeltas: try r.float3("shape.\(i).garment.f32", count: m.garmentVertices),
                      restLocal: try r.matrices("shape.\(i).rest.f32", count: jointCount),
                      inverseBind: try r.matrices("shape.\(i).inverse_bind.f32", count: jointCount))
        }
        let project = ClothProject(name: m.name, skeleton: skeleton,
                                   body: try mesh("body", vertices: m.bodyVertices, triangles: m.bodyTriangles),
                                   garment: try mesh("garment", vertices: m.garmentVertices, triangles: m.garmentTriangles),
                                   pinned: m.pinned > 0 ? try r.uint32("garment.pinned.u32", count: m.pinned) : [],
                                   material: m.material, training: m.training, sequences: sequences, shapes: shapes)
        try project.validate()
        return project
    }

    public func save(to url: URL) throws {
        try validate()
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        let m = Manifest(schema: ClothProjectFormat.schema, name: name, joints: skeleton.names, parents: skeleton.parents,
                         material: material, training: training,
                         sequences: sequences.map { .init(name: $0.name, framesPerSecond: $0.framesPerSecond, frames: $0.frameCount,
                                                                  translations: $0.translations.isEmpty ? nil : true,
                                                                  gravity: $0.gravity.map { [$0.x, $0.y, $0.z] }) },
                         bodyVertices: body.vertices.count, bodyTriangles: body.triangles.count,
                         garmentVertices: garment.vertices.count, garmentTriangles: garment.triangles.count, pinned: pinned.count,
                         shapes: shapes.isEmpty ? nil : shapes.map(\.name), garmentCornerUVs: garment.cornerUVs == nil ? nil : true)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(m).write(to: url.appendingPathComponent("project.json"), options: .atomic)
        let w = BinaryDirectory(url: url)
        try w.write("skeleton.rest.f32", skeleton.restLocal.flatMap(\.flatColumns))
        try w.write("skeleton.inverse_bind.f32", skeleton.inverseBind.flatMap(\.flatColumns))
        for (prefix, mesh) in [("body", body), ("garment", garment)] {
            try w.write("\(prefix).vertices.f32", mesh.vertices.flatMap { [$0.x, $0.y, $0.z] })
            try w.write("\(prefix).triangles.u32", mesh.triangles.flatMap { [$0.x, $0.y, $0.z] })
            try w.write("\(prefix).joints.u16", mesh.skin.joints.flatMap { [$0.x, $0.y, $0.z, $0.w] })
            try w.write("\(prefix).weights.f32", mesh.skin.weights.flatMap { [$0.x, $0.y, $0.z, $0.w] })
        }
        if let uv = garment.cornerUVs { try w.write("garment.cornerUVs.f32", uv.flatMap { [$0.x, $0.y] }) }
        if !pinned.isEmpty { try w.write("garment.pinned.u32", pinned) }
        for (i, s) in sequences.enumerated() {
            try w.write("pose.\(i).rotations.f32", s.rotations.flatMap { [$0.vector.x, $0.vector.y, $0.vector.z, $0.vector.w] })
            try w.write("pose.\(i).root.f32", s.rootTranslations.flatMap { [$0.x, $0.y, $0.z] })
            if !s.translations.isEmpty { try w.write("pose.\(i).translations.f32", s.translations.flatMap { [$0.x, $0.y, $0.z] }) }
        }
        for (i, s) in shapes.enumerated() {
            try w.write("shape.\(i).body.f32", s.bodyDeltas.flatMap { [$0.x, $0.y, $0.z] })
            try w.write("shape.\(i).garment.f32", s.garmentDeltas.flatMap { [$0.x, $0.y, $0.z] })
            try w.write("shape.\(i).rest.f32", s.restLocal.flatMap(\.flatColumns))
            try w.write("shape.\(i).inverse_bind.f32", s.inverseBind.flatMap(\.flatColumns))
        }
    }
}

extension simd_float4x4 {
    var flatColumns: [Float] { [columns.0, columns.1, columns.2, columns.3].flatMap { [$0.x, $0.y, $0.z, $0.w] } }
}

/// Exact-size little-endian array files. Apple silicon is little-endian; the reader still
/// refuses any size mismatch instead of truncating or padding.
struct BinaryDirectory {
    let url: URL
    func data(_ name: String, bytes: Int) throws -> Data {
        let d: Data
        do { d = try Data(contentsOf: url.appendingPathComponent(name), options: .mappedIfSafe) }
        catch { throw ClothProjectError.io("missing \(name)") }
        guard d.count == bytes else { throw ClothProjectError.io("\(name) has \(d.count) bytes, expected \(bytes)") }
        return d
    }
    func array<T: BitwiseCopyable>(_ name: String, count: Int, of _: T.Type) throws -> [T] {
        let d = try data(name, bytes: count * MemoryLayout<T>.stride)
        return d.withUnsafeBytes { raw in Array(raw.bindMemory(to: T.self)) }
    }
    func float2(_ n: String, count: Int) throws -> [SIMD2<Float>] {
        let f = try array(n, count: count * 2, of: Float.self)
        return (0..<count).map { SIMD2(f[2 * $0], f[2 * $0 + 1]) }
    }
    func float3(_ n: String, count: Int) throws -> [SIMD3<Float>] {
        let f = try array(n, count: count * 3, of: Float.self)
        return (0..<count).map { SIMD3(f[3 * $0], f[3 * $0 + 1], f[3 * $0 + 2]) }
    }
    func float4(_ n: String, count: Int) throws -> [SIMD4<Float>] {
        let f = try array(n, count: count * 4, of: Float.self)
        return (0..<count).map { SIMD4(f[4 * $0], f[4 * $0 + 1], f[4 * $0 + 2], f[4 * $0 + 3]) }
    }
    func uint3(_ n: String, count: Int) throws -> [SIMD3<UInt32>] {
        let u = try array(n, count: count * 3, of: UInt32.self)
        return (0..<count).map { SIMD3(u[3 * $0], u[3 * $0 + 1], u[3 * $0 + 2]) }
    }
    func uint32(_ n: String, count: Int) throws -> [UInt32] { try array(n, count: count, of: UInt32.self) }
    func ushort4(_ n: String, count: Int) throws -> [SIMD4<UInt16>] {
        let u = try array(n, count: count * 4, of: UInt16.self)
        return (0..<count).map { SIMD4(u[4 * $0], u[4 * $0 + 1], u[4 * $0 + 2], u[4 * $0 + 3]) }
    }
    func matrices(_ n: String, count: Int) throws -> [simd_float4x4] {
        let f = try array(n, count: count * 16, of: Float.self)
        return (0..<count).map { i in
            let c = { (k: Int) in SIMD4(f[16 * i + 4 * k], f[16 * i + 4 * k + 1], f[16 * i + 4 * k + 2], f[16 * i + 4 * k + 3]) }
            return simd_float4x4(columns: (c(0), c(1), c(2), c(3)))
        }
    }
    func write<T: BitwiseCopyable>(_ name: String, _ values: [T]) throws {
        try values.withUnsafeBytes { Data($0) }.write(to: url.appendingPathComponent(name), options: .atomic)
    }
}
