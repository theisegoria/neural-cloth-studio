import Foundation
import simd

/// Blend weights of a model played over a project's sequences, as an engine runs it: GRU state carried frame to frame,
/// the gravity feature when the model takes one, the base body's shape features when it has shape inputs.
public enum NeuralClothBake {
    /// Weights per frame (frames x K) of `sequence` on the project's own body.
    public static func weights(project: ClothProject, model: NeuralClothModel, sequence: PoseSequence) throws -> [[Float]] {
        let h = model.header
        let drivers = try h.driverJoints.map { name in
            guard let j = project.skeleton.names.firstIndex(of: name) else { throw ClothProjectError.invalid("driver joint \(name) is missing from the rig") }
            return j
        }
        let shape = h.shapeSize > 0 ? Kinematics.shapeFeatures(skeleton: project.skeleton, body: project.body, joints: try (h.shapeJoints ?? []).map { name in
            guard let j = project.skeleton.names.firstIndex(of: name) else { throw ClothProjectError.invalid("shape joint \(name) is missing from the rig") }
            return j
        }) : []
        // The feature size says whether the model was trained with gravity (v2+) or without (v1).
        let takesGravity = h.featureSize == 6 * drivers.count + 9 + h.shapeSize
        guard takesGravity || h.featureSize == 6 * drivers.count + 6 + h.shapeSize else { throw ClothProjectError.invalid("model feature size does not match its joints") }
        var state: [Float] = [], out: [[Float]] = []
        out.reserveCapacity(sequence.frameCount)
        for f in 0..<sequence.frameCount {
            let x = Kinematics.features(skeleton: project.skeleton, sequence: sequence, frame: f, drivers: drivers,
                                        gravity: takesGravity ? sequence.gravity ?? project.material.gravity : nil) + shape
            let (w, next) = model.step(features: x, state: state)
            guard w.allSatisfy(\.isFinite) else { throw ClothProjectError.invalid("the model gives non-finite weights on \(sequence.name) frame \(f)") }
            state = next; out.append(w)
        }
        return out
    }

    /// Refuses a model trained for another garment.
    static func check(_ model: NeuralClothModel, against project: ClothProject) throws {
        guard model.header.garmentVertices == project.garment.vertices.count else { throw ClothProjectError.invalid("the model was trained for a different garment") }
        if model.header.hasProvenance, model.header.topologyIdentity != ClothProvenance.topology(project.garment) {
            throw ClothProjectError.invalid("model topology identity differs from garment")
        }
    }
}

/// Writes a project, and optionally a model baked over its pose sequences, as text USD (`.usda`, hand-written; no
/// ModelIO): a UsdSkel skeleton under one SkelRoot, the skinned body and garment, the K basis shapes as BlendShape
/// prims on the garment, and one SkelAnimation per sequence carrying joint tracks and the baked blend-shape weight
/// track. The same content `GLTFExporter` writes. An `animation` variant set on the SkelRoot picks the sequence that
/// plays (the first by default). `usdz` packs the layer into a USDZ package (stored zip, 64-byte aligned data).
public enum USDExporter {
    public static func usda(project: ClothProject, model: NeuralClothModel?, includeBody: Bool = true) throws -> String {
        try project.validate()
        if let model { try NeuralClothBake.check(model, against: project) }
        let skeleton = project.skeleton, n = skeleton.count
        let fps = project.sequences[0].framesPerSecond
        var out = USDAWriter()

        // Identifiers: USD prim names and joint path elements must be identifiers; originals go to customData.
        var used = Set<String>()
        func identifier(_ name: String, fallback: String) -> String {
            var s = String(name.unicodeScalars.map { ($0.isASCII && (CharacterSet.alphanumerics.contains($0) || $0 == "_")) ? Character($0) : "_" })
            if s.isEmpty { s = fallback }
            if s.first!.isNumber { s = "_" + s }
            var unique = s, k = 1
            while used.contains(unique) { k += 1; unique = "\(s)_\(k)" }
            used.insert(unique); return unique
        }
        let reserved = ["Root", "Skeleton", "Body", "Materials", "Animations"]
        used.formUnion(reserved)
        let jointNames = skeleton.names.enumerated().map { identifier($1, fallback: "joint\($0)") }
        var jointPaths = [String](repeating: "", count: n)
        for j in 0..<n { jointPaths[j] = skeleton.parents[j] < 0 ? jointNames[j] : jointPaths[Int(skeleton.parents[j])] + "/" + jointNames[j] }
        let garmentName = identifier(project.name, fallback: "Garment")
        let sequenceNames = project.sequences.enumerated().map { identifier($1.name, fallback: "sequence\($0)") }
        let k = model?.header.basisSize ?? 0
        let shapeNames = (0..<k).map { String(format: "basis_%02d", $0) }
        let jointsToken = "uniform token[] joints = " + USDAWriter.tokens(jointPaths)
        let endTime = project.sequences.map { Double($0.frameCount - 1) * Double(fps / $0.framesPerSecond) }.max() ?? 0

        out.line("#usda 1.0")
        out.open("(")
        out.line("defaultPrim = \"Root\"")
        out.line("doc = \"Neural Cloth Studio: \(USDAWriter.escaped(project.name))\"")
        out.line("metersPerUnit = 1")
        out.line("upAxis = \"Y\"")
        out.line("timeCodesPerSecond = \(USDAWriter.number(fps))")
        out.line("framesPerSecond = \(USDAWriter.number(fps))")
        out.line("startTimeCode = 0")
        out.line("endTimeCode = \(USDAWriter.number(endTime))")
        out.close(")")
        out.line("")

        out.open("def SkelRoot \"Root\" (")
        out.line("prepend apiSchemas = [\"SkelBindingAPI\"]")
        out.line("variants = { string animation = \"\(sequenceNames[0])\" }")
        out.line("prepend variantSets = \"animation\"")
        out.close(")")
        out.open("{")
        out.line("rel skel:skeleton = </Root/Skeleton>")
        out.open("variantSet \"animation\" = {")
        for name in sequenceNames {
            out.open("\"\(name)\" {")
            out.line("rel skel:animationSource = </Root/Animations/\(name)>")
            out.close("}")
        }
        out.close("}")
        out.line("")

        // Skeleton: world-space bind transforms are the inverse binds inverted (the meshes bind at identity).
        out.open("def Skeleton \"Skeleton\" (")
        out.line("prepend apiSchemas = [\"SkelBindingAPI\"]")
        out.line("customData = { string[] jointNames = \(USDAWriter.strings(skeleton.names)) }")
        out.close(")")
        out.open("{")
        out.line(jointsToken)
        out.line("uniform matrix4d[] bindTransforms = " + USDAWriter.matrices(skeleton.inverseBind.map(\.inverse)))
        out.line("uniform matrix4d[] restTransforms = " + USDAWriter.matrices(skeleton.restLocal))
        out.close("}")

        func mesh(_ name: String, _ surface: SurfaceMesh, material: String, doubleSided: Bool, originalName: String? = nil, shapes: [[Float]] = []) {
            out.line("")
            out.open("def Mesh \"\(name)\" (")
            out.line("prepend apiSchemas = [\"SkelBindingAPI\", \"MaterialBindingAPI\"]")
            if let originalName { out.line("customData = { string originalName = \"\(USDAWriter.escaped(originalName))\" }") }
            out.close(")")
            out.open("{")
            out.line("uniform bool doubleSided = \(doubleSided ? 1 : 0)")
            out.line("uniform token orientation = \"rightHanded\"")
            out.line("uniform token subdivisionScheme = \"none\"")
            out.line("int[] faceVertexCounts = " + USDAWriter.ints([Int](repeating: 3, count: surface.triangles.count)))
            out.line("int[] faceVertexIndices = " + USDAWriter.ints(surface.triangles.flatMap { [Int($0.x), Int($0.y), Int($0.z)] }))
            out.line("point3f[] points = " + USDAWriter.vectors(surface.vertices))
            out.line("float3[] extent = " + USDAWriter.vectors(USDAWriter.extent(surface.vertices)))
            out.open("normal3f[] normals = " + USDAWriter.vectors(Kinematics.vertexNormals(surface.vertices, triangles: surface.triangles)) + " (")
            out.line("interpolation = \"vertex\"")
            out.close(")")
            out.open("int[] primvars:skel:jointIndices = " + USDAWriter.ints(zip(surface.skin.joints, surface.skin.weights).flatMap { j, w in
                // An unused influence may name any joint; UsdSkel checks every index, so point those at joint 0.
                (0..<4).map { w[$0] > 0 ? Int(j[$0]) : 0 } }) + " (")
            out.line("elementSize = 4"); out.line("interpolation = \"vertex\"")
            out.close(")")
            out.open("float[] primvars:skel:jointWeights = " + USDAWriter.floats(surface.skin.weights.flatMap { [$0.x, $0.y, $0.z, $0.w] }) + " (")
            out.line("elementSize = 4"); out.line("interpolation = \"vertex\"")
            out.close(")")
            out.line("matrix4d primvars:skel:geomBindTransform = " + USDAWriter.matrix(matrix_identity_float4x4))
            out.line("rel skel:skeleton = </Root/Skeleton>")
            out.line("rel material:binding = </Root/Materials/\(material)>")
            if !shapes.isEmpty {
                out.line("uniform token[] skel:blendShapes = " + USDAWriter.tokens(shapeNames))
                out.line("rel skel:blendShapeTargets = [" + shapeNames.map { "</Root/\(name)/\($0)>" }.joined(separator: ", ") + "]")
                for (s, offsets) in zip(shapeNames, shapes) {
                    out.open("def BlendShape \"\(s)\" {")
                    out.line("uniform vector3f[] offsets = " + USDAWriter.vectors(stride(from: 0, to: offsets.count, by: 3).map { SIMD3(offsets[$0], offsets[$0 + 1], offsets[$0 + 2]) }))
                    out.close("}")
                }
            }
            out.close("}")
        }
        if includeBody { mesh("Body", project.body, material: "Body", doubleSided: false) }
        let v3 = 3 * project.garment.vertices.count
        mesh(garmentName, project.garment, material: "Cloth", doubleSided: true, originalName: project.name,
             shapes: model.map { m in (0..<k).map { Array(m.basis[($0 * v3)..<(($0 + 1) * v3)]) } } ?? [])

        // Materials: the same plain colours as the glTF export.
        out.line("")
        out.open("def Scope \"Materials\" {")
        for (name, color, roughness) in [("Body", SIMD3<Float>(0.62, 0.64, 0.68), Float(0.75)), ("Cloth", SIMD3(0.16, 0.42, 0.86), 0.9)] {
            out.open("def Material \"\(name)\" {")
            out.line("token outputs:surface.connect = </Root/Materials/\(name)/Surface.outputs:surface>")
            out.open("def Shader \"Surface\" {")
            out.line("uniform token info:id = \"UsdPreviewSurface\"")
            out.line("color3f inputs:diffuseColor = \(USDAWriter.vector(color))")
            out.line("float inputs:metallic = 0")
            out.line("float inputs:roughness = \(USDAWriter.number(roughness))")
            out.line("token outputs:surface")
            out.close("}")
            out.close("}")
        }
        out.close("}")

        // One SkelAnimation per sequence: local joint tracks as modelTransforms builds them, and the baked weights.
        out.line("")
        out.open("def Scope \"Animations\" {")
        let restTranslations = skeleton.restLocal.map { SIMD3($0.columns.3.x, $0.columns.3.y, $0.columns.3.z) }
        let scales = skeleton.restLocal.map { m in SIMD3(simd_length(SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z)),
                                                         simd_length(SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z)),
                                                         simd_length(SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z))) }
        for (seq, name) in zip(project.sequences, sequenceNames) {
            let step = Double(fps / seq.framesPerSecond)
            func time(_ f: Int) -> String { USDAWriter.number(Double(f) * step) }
            out.open("def SkelAnimation \"\(name)\" (")
            out.line("customData = { string originalName = \"\(USDAWriter.escaped(seq.name))\" }")
            out.close(")")
            out.open("{")
            out.line(jointsToken)
            out.line("half3[] scales = " + USDAWriter.vectors(scales))
            out.open("float3[] translations.timeSamples = {")
            for f in 0..<seq.frameCount {
                let t = (0..<n).map { j in j == 0 ? seq.rootTranslations[f] : seq.translations.isEmpty ? restTranslations[j] : seq.translations[f * n + j] }
                out.line("\(time(f)): \(USDAWriter.vectors(t)),")
            }
            out.close("}")
            out.open("quatf[] rotations.timeSamples = {")
            for f in 0..<seq.frameCount {
                out.line("\(time(f)): \(USDAWriter.quaternions((0..<n).map { seq.rotation(frame: f, joint: $0, jointCount: n) })),")
            }
            out.close("}")
            if let model {
                out.line("uniform token[] blendShapes = " + USDAWriter.tokens(shapeNames))
                out.open("float[] blendShapeWeights.timeSamples = {")
                for (f, w) in try NeuralClothBake.weights(project: project, model: model, sequence: seq).enumerated() {
                    out.line("\(time(f)): \(USDAWriter.floats(w)),")
                }
                out.close("}")
            }
            out.close("}")
        }
        out.close("}")
        out.close("}")
        return out.text
    }

    /// The `.usda` text as a USDZ package: an uncompressed zip whose only entry is the root layer, data 64-byte aligned.
    public static func usdz(project: ClothProject, model: NeuralClothModel?, includeBody: Bool = true) throws -> Data {
        let layer = try usda(project: project, model: model, includeBody: includeBody)
        return USDZArchive.package([("scene.usda", Data(layer.utf8))])
    }

    /// `.usdz` for a URL ending in usdz, `.usda` otherwise.
    public static func export(project: ClothProject, model: NeuralClothModel?, includeBody: Bool = true, packaged: Bool) throws -> Data {
        packaged ? try usdz(project: project, model: model, includeBody: includeBody) : Data(try usda(project: project, model: model, includeBody: includeBody).utf8)
    }
}

/// Indented USDA text and value formatting. Numbers use Swift's shortest round-trip form, which USD parses exactly.
struct USDAWriter {
    private(set) var text = ""
    private var depth = 0

    mutating func line(_ s: String) {
        if !s.isEmpty { text += String(repeating: "    ", count: depth) }
        text += s; text += "\n"
    }
    /// Writes `s` and indents until the matching `close`.
    mutating func open(_ s: String) { line(s); depth += 1 }
    mutating func close(_ s: String) { depth -= 1; line(s) }

    static func number(_ v: Float) -> String { v == v.rounded() && abs(v) < 1e7 ? String(Int(v)) : "\(v)" }
    static func number(_ v: Double) -> String { v == v.rounded() && abs(v) < 1e15 ? String(Int(v)) : "\(v)" }
    static func escaped(_ s: String) -> String {
        s.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"").replacingOccurrences(of: "\n", with: "\\n")
    }
    static func ints(_ v: [Int]) -> String { "[" + v.map(String.init).joined(separator: ", ") + "]" }
    static func floats(_ v: [Float]) -> String { "[" + v.map { number($0) }.joined(separator: ", ") + "]" }
    static func vector(_ p: SIMD3<Float>) -> String { "(\(number(p.x)), \(number(p.y)), \(number(p.z)))" }
    static func vectors(_ v: [SIMD3<Float>]) -> String { "[" + v.map(vector).joined(separator: ", ") + "]" }
    /// USD quaternions are written real part first.
    static func quaternions(_ q: [simd_quatf]) -> String {
        "[" + q.map { "(\(number($0.real)), \(number($0.imag.x)), \(number($0.imag.y)), \(number($0.imag.z)))" }.joined(separator: ", ") + "]"
    }
    /// USD's row-vector convention puts the translation in the last row, so each simd column is written as a row.
    static func matrix(_ m: simd_float4x4) -> String {
        let c = [m.columns.0, m.columns.1, m.columns.2, m.columns.3]
        return "(" + c.map { "(\(number($0.x)), \(number($0.y)), \(number($0.z)), \(number($0.w)))" }.joined(separator: ", ") + ")"
    }
    static func matrices(_ m: [simd_float4x4]) -> String { "[" + m.map(matrix).joined(separator: ", ") + "]" }
    static func tokens(_ t: [String]) -> String { "[" + t.map { "\"\(escaped($0))\"" }.joined(separator: ", ") + "]" }
    static func strings(_ t: [String]) -> String { tokens(t) }
    static func extent(_ p: [SIMD3<Float>]) -> [SIMD3<Float>] {
        [p.reduce(SIMD3(repeating: .infinity)) { simd_min($0, $1) }, p.reduce(SIMD3(repeating: -.infinity)) { simd_max($0, $1) }]
    }
}

/// USDZ packaging (USDZ spec): a zip with stored (uncompressed) entries, each entry's data starting on a 64-byte
/// boundary (padding lives in the local header's extra field), the root layer first.
enum USDZArchive {
    static func package(_ entries: [(name: String, data: Data)]) -> Data {
        var out = Data(), central = Data()
        func u16(_ v: Int, _ d: inout Data) { withUnsafeBytes(of: UInt16(v).littleEndian) { d.append(contentsOf: $0) } }
        func u32(_ v: UInt32, _ d: inout Data) { withUnsafeBytes(of: v.littleEndian) { d.append(contentsOf: $0) } }
        let (time, date) = (0, (2026 - 1980) << 9 | 1 << 5 | 1)    // fixed timestamp: identical input, identical file
        for (name, data) in entries {
            let offset = out.count, nameBytes = Data(name.utf8), crc = crc32(data)
            // Local header is 30 bytes + name + extra; the extra field (id 0x1986, as Pixar's packager) pads to 64.
            var padding = (64 - (offset + 30 + nameBytes.count + 4) % 64) % 64
            if padding < 0 { padding += 64 }
            u32(0x0403_4B50, &out); u16(20, &out); u16(0, &out); u16(0, &out); u16(time, &out); u16(date, &out)
            u32(crc, &out); u32(UInt32(data.count), &out); u32(UInt32(data.count), &out)
            u16(nameBytes.count, &out); u16(4 + padding, &out); out.append(nameBytes)
            u16(0x1986, &out); u16(padding, &out); out.append(Data(count: padding))
            precondition(out.count % 64 == 0)
            out.append(data)
            u32(0x0201_4B50, &central); u16(20, &central); u16(20, &central); u16(0, &central); u16(0, &central)
            u16(time, &central); u16(date, &central); u32(crc, &central); u32(UInt32(data.count), &central); u32(UInt32(data.count), &central)
            u16(nameBytes.count, &central); u16(0, &central); u16(0, &central); u16(0, &central); u16(0, &central)
            u32(0, &central); u32(UInt32(offset), &central); central.append(nameBytes)
        }
        let centralOffset = out.count
        out.append(central)
        u32(0x0605_4B50, &out); u16(0, &out); u16(0, &out); u16(entries.count, &out); u16(entries.count, &out)
        u32(UInt32(central.count), &out); u32(UInt32(centralOffset), &out); u16(0, &out)
        return out
    }

    /// CRC-32 (IEEE 802.3, reflected), as zip requires.
    static func crc32(_ data: Data) -> UInt32 {
        let table: [UInt32] = (0..<256).map { i in
            var c = UInt32(i)
            for _ in 0..<8 { c = c & 1 != 0 ? 0xEDB8_8320 ^ (c >> 1) : c >> 1 }
            return c
        }
        var crc: UInt32 = 0xFFFF_FFFF
        for byte in data { crc = table[Int((crc ^ UInt32(byte)) & 0xFF)] ^ (crc >> 8) }
        return crc ^ 0xFFFF_FFFF
    }
}
