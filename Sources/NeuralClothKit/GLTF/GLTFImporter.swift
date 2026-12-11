import Foundation
import simd

/// What a glTF file offers for garment import: its mesh objects and animation clips.
public struct GLTFSceneSummary: Sendable, Equatable {
    public struct MeshObject: Identifiable, Sendable, Hashable {
        /// Node index in the file.
        public let id: Int
        public let name: String
        public let vertexCount: Int
        public let triangleCount: Int
        public let isSkinned: Bool
        /// Whether every triangle primitive carries TEXCOORD_0. Training doesn't need UVs; texturing the result does.
        public var hasUVs = true
    }
    public struct Clip: Identifiable, Sendable, Hashable {
        /// Animation index in the file.
        public let id: Int
        public let name: String
        public let duration: Float
    }
    public var objects: [MeshObject]
    public var clips: [Clip]
    /// Best guesses for the body (largest skinned mesh) and the garment.
    public var suggestedBody: Int?
    public var suggestedGarment: Int?
}

public struct GLTFImportOptions: Sendable, Equatable {
    /// Node index of the skinned body mesh.
    public var body: Int
    /// Node index of the garment mesh (skinned to the same rig, or unskinned).
    public var garment: Int
    /// Animation indices to sample; nil imports every clip.
    public var clips: [Int]?
    public var framesPerSecond: Float = 30
    /// Project name; the garment's name when nil.
    public var name: String?
    public init(body: Int, garment: Int, clips: [Int]? = nil, framesPerSecond: Float = 30, name: String? = nil) {
        self.body = body; self.garment = garment; self.clips = clips; self.framesPerSecond = framesPerSecond; self.name = name
    }
}

public struct ImportNote: Sendable, Equatable {
    public var id: String
    public var values: [String: Double] = [:]
    public var text: String
    public var names: [String] = []
}

/// A training project built from a glTF scene, with notes on everything the import changed.
public struct GLTFImportResult: Sendable {
    public var project: ClothProject
    public var notes: [String]
    public var structuredNotes: [ImportNote] = []
}

/// Builds training projects from glTF 2.0 scenes exported by Blender, Maya, Houdini and others.
///
/// The body must be a skinned mesh. The garment is either skinned to the same rig or a plain
/// mesh in the rest pose, in which case its skin weights are transferred from the nearest body
/// triangle. Vertices split at UV and normal seams are welded, so seams do not tear. Garment
/// vertices with a `_PIN` attribute above 0.5 follow the body exactly.
public enum GLTFImporter {
    public static func inspect(_ url: URL) throws -> GLTFSceneSummary { try summary(GLTFDocument(contentsOf: url)) }

    public static func importProject(from url: URL, options: GLTFImportOptions) throws -> GLTFImportResult {
        try importProject(GLTFDocument(contentsOf: url), options: options)
    }

    static func summary(_ doc: GLTFDocument) throws -> GLTFSceneSummary {
        var objects: [GLTFSceneSummary.MeshObject] = []
        for (i, node) in doc.nodes.enumerated() {
            guard let m = node.mesh, let mesh = doc.meshes[safe: m] else { continue }
            var vertices = 0, triangles = 0, uvs = true
            for p in mesh.primitives where (p.mode ?? 4) == 4 {
                let v = p.attributes["POSITION"].map(doc.count) ?? 0
                vertices += v
                if v > 0, p.attributes["TEXCOORD_0"] == nil { uvs = false }
                triangles += (p.indices.map(doc.count) ?? v) / 3
            }
            guard vertices > 0 else { continue }
            let name = node.name ?? mesh.name ?? "Mesh \(i)"
            objects.append(.init(id: i, name: name, vertexCount: vertices, triangleCount: triangles, isSkinned: node.skin != nil, hasUVs: uvs))
        }
        let clips = try doc.animations.enumerated().map { i, a in
            GLTFSceneSummary.Clip(id: i, name: a.name ?? "Animation \(i + 1)",
                                  duration: try a.samplers.map { try doc.floats($0.input).max() ?? 0 }.max() ?? 0)
        }
        let bodyWords = ["body", "skin", "character", "mannequin", "human", "avatar", "base", "smpl"]
        let garmentWords = ["shirt", "dress", "sleeve", "cloth", "garment", "skirt", "jacket", "coat", "pants", "trouser",
                            "tshirt", "top", "hoodie", "cape", "cloak", "robe", "gown", "sweater", "vest", "shorts", "tunic"]
        func matches(_ o: GLTFSceneSummary.MeshObject, _ words: [String]) -> Bool { words.contains { o.name.lowercased().contains($0) } }
        let skinned = objects.filter(\.isSkinned)
        let body = (skinned.filter { matches($0, bodyWords) && !matches($0, garmentWords) }.max { $0.vertexCount < $1.vertexCount }
                    ?? skinned.max { $0.vertexCount < $1.vertexCount })?.id
        let others = objects.filter { $0.id != body }
        let garment = (others.first { matches($0, garmentWords) } ?? others.max { $0.vertexCount < $1.vertexCount })?.id
        return GLTFSceneSummary(objects: objects, clips: clips, suggestedBody: body, suggestedGarment: garment)
    }

    // MARK: Import

    /// A joint before conversion: `offset` is the static transform of any non-joint nodes
    /// between it and its parent joint (or the scene root), folded into the joint.
    private struct RigJoint {
        var name: String
        var parent: Int
        var offset: simd_float4x4
        var restT: SIMD3<Float>, restR: simd_quatf, restS: SIMD3<Float>
        /// Per clip, per frame local (translation, rotation) before the offset.
        var frames: [[(t: SIMD3<Float>, r: simd_quatf)]]
        var animatesTranslation = false
        var effectiveRest: simd_float4x4 { offset * GLTFMath.compose(restT, restR, restS) }
    }

    private struct MeshData {
        var positions: [SIMD3<Float>] = []
        var joints: [SIMD4<UInt16>] = []
        var weights: [SIMD4<Float>] = []
        var pinned: [Bool] = []
        var triangles: [SIMD3<UInt32>] = []
        var cornerUVs: [SIMD2<Float>]? = nil
    }

    static func importProject(_ doc: GLTFDocument, options: GLTFImportOptions) throws -> GLTFImportResult {
        var notes: [ImportNote] = []
        let nodes = doc.nodes
        guard nodes.indices.contains(options.body), nodes[options.body].mesh != nil else {
            throw GLTFError.invalid("the chosen body is not a mesh")
        }
        guard nodes.indices.contains(options.garment), nodes[options.garment].mesh != nil else {
            throw GLTFError.invalid("the chosen garment is not a mesh")
        }
        guard options.body != options.garment else { throw GLTFError.invalid("choose different meshes for the body and the garment") }
        guard let skinIndex = nodes[options.body].skin, let skin = doc.skins[safe: skinIndex], !skin.joints.isEmpty else {
            throw GLTFError.invalid("the body must be a skinned mesh (deformed by an armature)")
        }
        guard options.framesPerSecond >= 1, options.framesPerSecond <= 240 else { throw GLTFError.invalid("frames per second must be 1-240") }
        let parents = try doc.parents()
        let world = doc.worldMatrices(parents: parents)

        // Skeleton: skin joints, parents first, with non-joint ancestors folded into offsets.
        let jointNodes = skin.joints
        guard Set(jointNodes).count == jointNodes.count, jointNodes.allSatisfy(nodes.indices.contains) else {
            throw GLTFError.invalid("the skin lists invalid or repeated joints")
        }
        let jointSet = Set(jointNodes)
        func parentJoint(_ node: Int) -> (joint: Int?, offset: simd_float4x4) {
            var offset = matrix_identity_float4x4, p = parents[node]
            while let q = p, !jointSet.contains(q) { offset = doc.localMatrix(q) * offset; p = parents[q] }
            return (p, offset)
        }
        var order: [Int] = []                                   // node indices, parents first
        var children: [Int: [Int]] = [:], roots: [Int] = []
        for n in jointNodes { if let pj = parentJoint(n).joint { children[pj, default: []].append(n) } else { roots.append(n) } }
        func visit(_ n: Int) { order.append(n); for c in children[n] ?? [] { visit(c) } }
        roots.forEach(visit)
        let synthetic = roots.count > 1
        if synthetic { notes.append(.init(id: "root-group", values: ["count": Double(roots.count)], text: "The rig has \(roots.count) root joints; they were placed under a new \"root\" joint.")) }

        // Clips.
        let clipIndices = options.clips ?? Array(doc.animations.indices)
        guard !clipIndices.isEmpty else { throw GLTFError.invalid("the file has no animations. Export at least one action with the armature.") }
        var tracks: [[Int: [String: GLTFTrack]]] = []        // clip -> node -> path -> track
        var clipFrames: [Int] = [], clipNames: [String] = []
        var ignoredScale = false, ignoredNonJoint = false
        for c in clipIndices {
            guard let anim = doc.animations[safe: c] else { throw GLTFError.invalid("animation \(c) does not exist") }
            var byNode: [Int: [String: GLTFTrack]] = [:]
            for channel in anim.channels {
                guard let node = channel.target.node, let sampler = anim.samplers[safe: channel.sampler] else { continue }
                let path = channel.target.path
                guard jointSet.contains(node) else { if path != "weights" { ignoredNonJoint = true }; continue }
                if path == "scale" {
                    // Exporters often write constant unit scale tracks; only real scale animation is worth a note.
                    let rest = doc.restTRS(node).s, values = try doc.floats(sampler.output)
                    if stride(from: 0, to: values.count - 2, by: 3).contains(where: { simd_distance(SIMD3(values[$0], values[$0 + 1], values[$0 + 2]), rest) > 1e-4 }) {
                        ignoredScale = true
                    }
                }
                guard path == "translation" || path == "rotation" else { continue }
                let comps = path == "rotation" ? 4 : 3
                let times = try doc.floats(sampler.input), values = try doc.floats(sampler.output)
                let interpolation = sampler.interpolation ?? "LINEAR"
                guard !times.isEmpty, values.count == times.count * comps * (interpolation == "CUBICSPLINE" ? 3 : 1),
                      zip(times, times.dropFirst()).allSatisfy({ $0 <= $1 }) else {
                    throw GLTFError.invalid("animation \(anim.name ?? "\(c)") has a malformed \(path) channel")
                }
                byNode[node, default: [:]][path] = GLTFTrack(times: times, values: values, components: comps,
                                                             interpolation: interpolation, isRotation: path == "rotation")
            }
            let duration = byNode.values.flatMap(\.values).map(\.duration).max() ?? 0
            tracks.append(byNode)
            clipFrames.append(max(3, Int((duration * options.framesPerSecond + 1e-3).rounded(.down)) + 1))
            clipNames.append(anim.name ?? "Animation \(c + 1)")
        }
        if ignoredScale { notes.append(.init(id: "scale-animation", text: "Scale animation was ignored; joints keep their rest scale.")) }
        if ignoredNonJoint { notes.append(.init(id: "outside-rig", text: "Animation on nodes outside the rig (for example the armature object) was ignored.")) }

        var rig: [RigJoint] = []
        var jointIndex: [Int: Int] = [:]                          // node -> rig index
        if synthetic {
            rig.append(RigJoint(name: "root", parent: -1, offset: matrix_identity_float4x4, restT: .zero,
                                restR: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), restS: .one,
                                frames: clipFrames.map { [(SIMD3<Float>, simd_quatf)](repeating: (.zero, simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)), count: $0) }))
        }
        for n in order {
            let (pj, offset) = parentJoint(n)
            let rest = doc.restTRS(n)
            var joint = RigJoint(name: nodes[n].name ?? "joint\(n)", parent: pj.map { jointIndex[$0]! } ?? (synthetic ? 0 : -1),
                                 offset: offset, restT: rest.t, restR: rest.r, restS: rest.s, frames: [])
            for (c, byNode) in tracks.enumerated() {
                let t = byNode[n]?["translation"], r = byNode[n]?["rotation"]
                if let t, t.times.count > 1 || simd_distance(SIMD3(t.values[0], t.values[1], t.values[2]), rest.t) > 1e-6 { joint.animatesTranslation = true }
                joint.frames.append((0..<clipFrames[c]).map { f in
                    let time = Float(f) / options.framesPerSecond
                    let tv = t?.sample(time), rv = r?.sample(time)
                    return (tv.map { SIMD3($0[0], $0[1], $0[2]) } ?? rest.t, rv.map { simd_quatf(vector: SIMD4($0[0], $0[1], $0[2], $0[3])) } ?? rest.r)
                })
            }
            jointIndex[n] = rig.count
            rig.append(joint)
        }
        var names = Set<String>()
        for i in rig.indices { while names.contains(rig[i].name) { rig[i].name += "_" }; names.insert(rig[i].name) }

        // Inverse binds, indexed by rig joint.
        var inverseBind = [simd_float4x4](repeating: matrix_identity_float4x4, count: rig.count)
        if let ibm = skin.inverseBindMatrices {
            let f = try doc.floats(ibm)
            guard f.count == 16 * jointNodes.count else { throw GLTFError.invalid("the skin's inverse bind matrices do not match its joints") }
            for (k, n) in jointNodes.enumerated() { inverseBind[jointIndex[n]!] = GLTFMath.matrix(Array(f[16 * k ..< 16 * k + 16])) }
        }
        if synthetic { inverseBind[0] = matrix_identity_float4x4 }

        // Rest-pose model transforms (scene rest) and skinning matrices, for weight transfer.
        func restModel(_ rig: [RigJoint]) -> [simd_float4x4] {
            var m = [simd_float4x4](repeating: matrix_identity_float4x4, count: rig.count)
            for i in rig.indices { m[i] = rig[i].parent < 0 ? rig[i].effectiveRest : m[rig[i].parent] * rig[i].effectiveRest }
            return m
        }
        let restSkinning = zip(restModel(rig), inverseBind).map { $0 * $1 }

        // Meshes.
        func read(_ nodeIndex: Int, skinMap: [Int]?) throws -> MeshData {
            var out = MeshData()
            if nodeIndex == options.garment { out.cornerUVs = [] }
            guard let mesh = doc.meshes[safe: nodes[nodeIndex].mesh!] else { throw GLTFError.invalid("node \(nodeIndex) has no mesh") }
            for p in mesh.primitives {
                guard (p.mode ?? 4) == 4 else { continue }
                guard let pos = p.attributes["POSITION"] else { continue }
                let base = UInt32(out.positions.count)
                let xyz = try doc.floats(pos), count = xyz.count / 3
                out.positions += (0..<count).map { SIMD3(xyz[3 * $0], xyz[3 * $0 + 1], xyz[3 * $0 + 2]) }
                if let skinMap {
                    guard let ja = p.attributes["JOINTS_0"], let wa = p.attributes["WEIGHTS_0"] else {
                        throw GLTFError.invalid("\(mesh.name ?? "a mesh") is skinned but a primitive has no JOINTS_0/WEIGHTS_0")
                    }
                    let j = try doc.uints(ja), w = try doc.floats(wa)
                    guard j.count == 4 * count, w.count == 4 * count else { throw GLTFError.invalid("skin attributes have the wrong size") }
                    for v in 0..<count {
                        var jj = SIMD4<UInt16>.zero, ww = SIMD4<Float>.zero
                        for k in 0..<4 where w[4 * v + k] > 0 {
                            let source = Int(j[4 * v + k])
                            guard skinMap.indices.contains(source) else { throw GLTFError.invalid("a vertex references joint \(source), outside the skin") }
                            jj[k] = UInt16(skinMap[source]); ww[k] = w[4 * v + k]
                        }
                        out.joints.append(jj); out.weights.append(ww)
                    }
                    if p.attributes["JOINTS_1"] != nil, !notes.contains(where: { $0.id == "four-influences" }) {
                        notes.append(.init(id: "four-influences", text: "Only the first four joint influences per vertex are used."))
                    }
                }
                if let pin = p.attributes["_PIN"] {
                    let values = try doc.floats(pin)
                    let comps = values.count / max(count, 1)
                    out.pinned += (0..<count).map { values[$0 * max(comps, 1)] > 0.5 }
                } else {
                    out.pinned += [Bool](repeating: false, count: count)
                }
                let indices = try p.indices.map(doc.uints) ?? (0..<UInt32(count)).map { $0 }
                guard indices.count % 3 == 0, indices.allSatisfy({ Int($0) < count }) else { throw GLTFError.invalid("\(mesh.name ?? "a mesh") has invalid triangle indices") }
                if out.cornerUVs != nil, !indices.isEmpty {
                    if let accessor = p.attributes["TEXCOORD_0"] {
                        let uv = try doc.floats(accessor)
                        guard uv.count == 2 * count, uv.allSatisfy(\.isFinite) else {
                            throw GLTFError.invalid("garment TEXCOORD_0 must have two finite values per vertex")
                        }
                        out.cornerUVs?.append(contentsOf: indices.map { SIMD2(uv[2 * Int($0)], uv[2 * Int($0) + 1]) })
                    } else {
                        out.cornerUVs = nil
                    }
                }
                for t in stride(from: 0, to: indices.count, by: 3) {
                    out.triangles.append(SIMD3(base + indices[t], base + indices[t + 1], base + indices[t + 2]))
                }
            }
            guard !out.triangles.isEmpty else { throw GLTFError.invalid("\(mesh.name ?? "a mesh") has no triangles") }
            return out
        }
        let bodySkinMap = jointNodes.map { jointIndex[$0]! }
        var body = try read(options.body, skinMap: bodySkinMap)
        normaliseWeights(&body, notes: &notes, what: "body")
        body = weld(body, name: "body", notes: &notes)
        // Contact normals follow the body's face winding: a body wound inward would pull the garment inside it.
        let bodyWinding = MeshWinding.oriented(body.triangles, positions: body.positions)
        body.triangles = bodyWinding.triangles
        notes += windingNotes(bodyWinding.report, what: "body")

        var garment: MeshData
        let garmentNode = nodes[options.garment]
        if let gs = garmentNode.skin, gs == skinIndex {
            garment = try read(options.garment, skinMap: bodySkinMap)
            normaliseWeights(&garment, notes: &notes, what: "garment")
        } else {
            // Unskinned garment (or a different skin): place it in the scene's rest pose, then
            // transfer weights from the nearest body triangle and express it in bind space.
            var other: [simd_float4x4]? = nil
            var otherMap: [Int]? = nil
            if let gs = garmentNode.skin, let s2 = doc.skins[safe: gs] {
                let ibm = try s2.inverseBindMatrices.map(doc.floats) ?? []
                other = s2.joints.enumerated().map { k, n in
                    world[n] * (ibm.count == 16 * s2.joints.count ? GLTFMath.matrix(Array(ibm[16 * k ..< 16 * k + 16])) : matrix_identity_float4x4)
                }
                otherMap = s2.joints.indices.map { $0 }
            }
            garment = try read(options.garment, skinMap: otherMap)
            if let other {
                garment.positions = garment.positions.indices.map { v in
                    var p = SIMD4<Float>.zero
                    for k in 0..<4 where garment.weights[v][k] > 0 { p += other[Int(garment.joints[v][k])] * SIMD4(garment.positions[v], 1) * garment.weights[v][k] }
                    return SIMD3(p.x, p.y, p.z)
                }
            } else {
                let m = world[options.garment]
                garment.positions = garment.positions.map { GLTFMath.transformPoint(m, $0) }
            }
            transferWeights(to: &garment, from: body, skinning: restSkinning)
            notes.append(.init(id: "transferred-weights", text: "The garment's skin weights were transferred from the nearest body surface."))
        }
        garment = weld(garment, name: "garment", notes: &notes)
        // Garment winding changes no energy, but mixed winding shades badly: make it consistent, never turn it inside out.
        let garmentWinding = MeshWinding.orientedWithFlips(garment.triangles, positions: garment.positions, outward: false)
        garment.triangles = garmentWinding.triangles
        if var uv = garment.cornerUVs {
            for t in garmentWinding.flipped.indices where garmentWinding.flipped[t] { uv.swapAt(t * 3 + 1, t * 3 + 2) }
            garment.cornerUVs = uv
        }
        notes += windingNotes(garmentWinding.report, what: "garment")

        // Drop static, unweighted root joints with a single child (for example a "root" bone
        // above the pelvis), so the training root is the joint that actually moves.
        var weighted = Set<Int>()
        for m in [body, garment] { for v in m.joints.indices { for k in 0..<4 where m.weights[v][k] > 0 { weighted.insert(Int(m.joints[v][k])) } } }
        var collapsed: [String] = []
        while rig.count > 1, !weighted.contains(0), rig.indices.filter({ rig[$0].parent == 0 }).count == 1,
              isStatic(rig[0]) {
            let child = rig.indices.first { rig[$0].parent == 0 }!
            rig[child].offset = rig[0].effectiveRest * rig[child].offset
            rig[child].parent = -1
            collapsed.append(rig[0].name)
            rig.removeFirst(); inverseBind.removeFirst()
            for i in rig.indices where rig[i].parent > 0 { rig[i].parent -= 1 }
            weighted = Set(weighted.map { $0 - 1 })
            body.joints = body.joints.map { SIMD4($0.x &- ($0.x > 0 ? 1 : 0), $0.y &- ($0.y > 0 ? 1 : 0), $0.z &- ($0.z > 0 ? 1 : 0), $0.w &- ($0.w > 0 ? 1 : 0)) }
            garment.joints = garment.joints.map { SIMD4($0.x &- ($0.x > 0 ? 1 : 0), $0.y &- ($0.y > 0 ? 1 : 0), $0.z &- ($0.z > 0 ? 1 : 0), $0.w &- ($0.w > 0 ? 1 : 0)) }
            // The child (now first in parents-first order) must be index 0.
            if child - 1 != 0 { throw GLTFError.invalid("could not re-root the rig at \(rig[child - 1].name)") }
        }
        if collapsed.count == 1 { notes.append(.init(id: "static-root", text: "The static root joint \"\(collapsed[0])\" carries no weight and was removed.", names: collapsed)) }
        if collapsed.count > 1 { notes.append(.init(id: "static-root", text: "Static root joints \(collapsed.map { "\"\($0)\"" }.joined(separator: ", ")) carry no weight and were removed.", names: collapsed)) }

        // Convert to the project's skeleton and pose sequences.
        let n = rig.count
        let skeleton = Skeleton(names: rig.map(\.name), parents: rig.map { Int32($0.parent) },
                                restLocal: rig.map(\.effectiveRest), inverseBind: inverseBind)
        let anyTranslation = rig.indices.dropFirst().contains { rig[$0].animatesTranslation }
        var sequences: [PoseSequence] = []
        let offsetRotations = rig.map { GLTFMath.decompose($0.offset).r }
        for (c, frames) in clipFrames.enumerated() {
            var rotations: [simd_quatf] = [], roots: [SIMD3<Float>] = [], translations: [SIMD3<Float>] = []
            rotations.reserveCapacity(frames * n)
            for f in 0..<frames {
                for j in 0..<n {
                    let (t, r) = rig[j].frames[c][f]
                    rotations.append(simd_normalize(offsetRotations[j] * r))
                    let moved = GLTFMath.transformPoint(rig[j].offset, t)
                    if j == 0 { roots.append(moved) }
                    if anyTranslation { translations.append(moved) }
                }
            }
            sequences.append(PoseSequence(name: clipNames[c], framesPerSecond: options.framesPerSecond, rotations: rotations,
                                          rootTranslations: roots, translations: translations))
        }

        // Driver joints: those carrying meaningful garment weight, plus their parents.
        var mass = [Float](repeating: 0, count: n)
        for v in garment.joints.indices { for k in 0..<4 { mass[Int(garment.joints[v][k])] += garment.weights[v][k] } }
        let top = mass.max() ?? 0
        var drivers = Set(mass.indices.filter { mass[$0] >= 0.02 * top && mass[$0] > 0 })
        for d in drivers where rig[d].parent >= 0 { drivers.insert(rig[d].parent) }
        var driverList = drivers.sorted()
        if driverList.count > 24 { driverList = Array(driverList.sorted { mass[$0] > mass[$1] }.prefix(24)).sorted() }

        var training = TrainingConfiguration()
        training.driverJoints = driverList.map { skeleton.names[$0] }
        training.window = min(8, max(3, clipFrames.max() ?? 3))
        let garmentName = garmentNode.name ?? doc.meshes[safe: garmentNode.mesh!]?.name ?? "Garment"
        let project = ClothProject(name: options.name ?? garmentName, skeleton: skeleton,
                                   body: SurfaceMesh(vertices: body.positions, triangles: body.triangles, skin: Skin(joints: body.joints, weights: body.weights)),
                                   garment: SurfaceMesh(vertices: garment.positions, triangles: garment.triangles, skin: Skin(joints: garment.joints, weights: garment.weights), cornerUVs: garment.cornerUVs),
                                   pinned: garment.pinned.indices.filter { garment.pinned[$0] }.map(UInt32.init),
                                   training: training, sequences: sequences)
        do { try project.validate() } catch { throw GLTFError.invalid("\(error)") }
        if !project.pinned.isEmpty { notes.append(.init(id: "pinned", values: ["count": Double(project.pinned.count)], text: "\(project.pinned.count) garment vertices are pinned (from the _PIN attribute).")) }
        if let issue = GarmentCheck.scaleIssue(project) { notes.append(.init(id: "scale", values: issue.values, text: "\(issue.title). \(issue.remedy)")) }
        if let m = garmentNode.mesh, let mesh = doc.meshes[safe: m], mesh.primitives.contains(where: { ($0.mode ?? 4) == 4 && $0.attributes["TEXCOORD_0"] == nil }) {
            notes.append(.init(id: "missing-uv", text: "The garment has no UV coordinates. Training doesn't need them, but texturing it in an engine does: unwrap it in your DCC and export again."))
        }
        // Legacy callers receive a single winding note per mesh, as before.
        let windingIDs: Set<String> = ["inverted", "inconsistent", "non-orientable"]
        var legacyNotes: [String] = [], previousWindingMesh: String?
        for note in notes {
            let parts = note.id.split(separator: "-", maxSplits: 1)
            let windingMesh = parts.count == 2 && windingIDs.contains(String(parts[1])) ? String(parts[0]) : nil
            if let windingMesh, windingMesh == previousWindingMesh { legacyNotes[legacyNotes.count - 1] += " " + note.text }
            else { legacyNotes.append(note.text) }
            previousWindingMesh = windingMesh
        }
        return GLTFImportResult(project: project, notes: legacyNotes, structuredNotes: notes)
    }

    /// What the import changed about a mesh's winding, or nil when nothing changed.
    static func windingNote(_ r: MeshWinding.Report, what: String) -> String? {
        let parts = windingNotes(r, what: what)
        return parts.isEmpty ? nil : parts.map(\.text).joined(separator: " ")
    }

    private static func windingNotes(_ r: MeshWinding.Report, what: String) -> [ImportNote] {
        var notes: [ImportNote] = []
        if r.invertedComponents > 0 {
            let text = what == "body"
                ? "The body was wound inside out (its faces pointed inward), so its winding was flipped: contact normals now point out of the body."
                : "\(r.invertedComponents) \(what) piece(s) were wound inside out and were flipped."
            notes.append(.init(id: "\(what)-inverted", values: ["count": Double(r.invertedComponents)], text: text))
        }
        if r.inconsistentComponents > 0 {
            let n = r.flippedTriangles - r.invertedTriangles
            notes.append(.init(id: "\(what)-inconsistent", values: ["count": Double(n)],
                               text: "\(n) \(what) triangles were wound against their neighbours and were flipped to match."))
        }
        if r.nonOrientableComponents > 0 {
            notes.append(.init(id: "\(what)-non-orientable", values: ["count": Double(r.nonOrientableComponents)],
                               text: "\(r.nonOrientableComponents) \(what) piece(s) can't be wound consistently (a twisted strip); check the mesh in your DCC."))
        }
        return notes
    }

    private static func isStatic(_ j: RigJoint) -> Bool {
        j.frames.allSatisfy { clip in clip.allSatisfy { simd_distance($0.t, j.restT) < 1e-5 && abs(simd_dot($0.r.vector, j.restR.vector)) > 1 - 1e-6 } }
    }

    /// Keeps weights non-negative, summing to one; unweighted vertices follow the first joint.
    private static func normaliseWeights(_ m: inout MeshData, notes: inout [ImportNote], what: String) {
        var fixed = 0
        for v in m.weights.indices {
            let w = simd_max(m.weights[v], .zero), s = w.sum()
            if s > 1e-6 { m.weights[v] = w / s } else { m.weights[v] = SIMD4(1, 0, 0, 0); m.joints[v] = .zero; fixed += 1 }
        }
        if fixed > 0 { notes.append(.init(id: "\(what)-unweighted", values: ["count": Double(fixed)], text: "\(fixed) \(what) vertices had no skin weight and now follow the root joint.")) }
    }

    /// Merges vertices at the same position (glTF splits them at UV and normal seams), drops
    /// degenerate and repeated triangles and vertices no triangle uses.
    private static func weld(_ m: MeshData, name: String, notes: inout [ImportNote]) -> MeshData {
        let tolerance: Float = 1e-6
        var keyToIndex: [SIMD3<Int64>: UInt32] = [:], remap = [UInt32](repeating: 0, count: m.positions.count)
        var out = MeshData()
        for (i, p) in m.positions.enumerated() {
            let key = SIMD3(Int64((p.x / tolerance).rounded()), Int64((p.y / tolerance).rounded()), Int64((p.z / tolerance).rounded()))
            if let existing = keyToIndex[key] {
                remap[i] = existing
                if m.pinned[i] { out.pinned[Int(existing)] = true }
            } else {
                let index = UInt32(out.positions.count)
                keyToIndex[key] = index; remap[i] = index
                out.positions.append(p); out.pinned.append(m.pinned[i])
                if !m.joints.isEmpty { out.joints.append(m.joints[i]); out.weights.append(m.weights[i]) }
            }
        }
        if m.cornerUVs != nil { out.cornerUVs = [] }
        var removed = 0
        var seen = Set<SIMD3<UInt32>>()
        for (i, t) in m.triangles.enumerated() {
            let r = SIMD3(remap[Int(t.x)], remap[Int(t.y)], remap[Int(t.z)])
            if SurfaceMesh.hasNoArea(r, positions: out.positions) { removed += 1; continue }
            let sorted = [r.x, r.y, r.z].sorted()
            guard seen.insert(SIMD3(sorted[0], sorted[1], sorted[2])).inserted else { continue }
            out.triangles.append(r)
            if let uv = m.cornerUVs { out.cornerUVs?.append(contentsOf: uv[(3 * i)..<(3 * i + 3)]) }
        }
        if removed > 0 { notes.append(.init(id: "\(name)-degenerate", values: ["count": Double(removed)], text: "\(removed) degenerate \(name) triangles were removed.")) }
        // Compact away unused vertices.
        var used = [Bool](repeating: false, count: out.positions.count)
        for t in out.triangles { used[Int(t.x)] = true; used[Int(t.y)] = true; used[Int(t.z)] = true }
        guard used.contains(false) else { return out }
        var compact = MeshData(), newIndex = [UInt32](repeating: 0, count: used.count)
        for i in used.indices where used[i] {
            newIndex[i] = UInt32(compact.positions.count)
            compact.positions.append(out.positions[i]); compact.pinned.append(out.pinned[i])
            if !out.joints.isEmpty { compact.joints.append(out.joints[i]); compact.weights.append(out.weights[i]) }
        }
        compact.triangles = out.triangles.map { SIMD3(newIndex[Int($0.x)], newIndex[Int($0.y)], newIndex[Int($0.z)]) }
        compact.cornerUVs = out.cornerUVs
        return compact
    }

    /// Gives each garment vertex (in scene rest-pose space) the interpolated skin weights of the
    /// closest point on the rest-posed body, then moves it into bind space.
    private static func transferWeights(to garment: inout MeshData, from body: MeshData, skinning: [simd_float4x4]) {
        let posed = Kinematics.skin(body.positions, skin: Skin(joints: body.joints, weights: body.weights), matrices: skinning)
        var incident = [[Int]](repeating: [], count: posed.count)
        for (t, tri) in body.triangles.enumerated() { incident[Int(tri.x)].append(t); incident[Int(tri.y)].append(t); incident[Int(tri.z)].append(t) }
        let extent = posed.reduce(into: (SIMD3<Float>(repeating: .infinity), SIMD3<Float>(repeating: -.infinity))) { $0.0 = simd_min($0.0, $1); $0.1 = simd_max($0.1, $1) }
        let grid = NearestPointGrid(points: posed, cellSize: max(simd_length(extent.1 - extent.0) / 64, 1e-3))
        garment.joints = []; garment.weights = []
        for (v, p) in garment.positions.enumerated() {
            let nearest = grid.nearest(to: p)
            var best: (d: Float, tri: Int, bary: SIMD3<Float>) = (.infinity, -1, .zero)
            for t in incident[nearest] {
                let tri = body.triangles[t]
                let (q, bary) = closestPoint(p, posed[Int(tri.x)], posed[Int(tri.y)], posed[Int(tri.z)])
                let d = simd_distance_squared(p, q)
                if d < best.d { best = (d, t, bary) }
            }
            var blend: [UInt16: Float] = [:]
            if best.tri >= 0 {
                let tri = body.triangles[best.tri]
                for (corner, b) in [(tri.x, best.bary.x), (tri.y, best.bary.y), (tri.z, best.bary.z)] {
                    for k in 0..<4 { blend[body.joints[Int(corner)][k], default: 0] += body.weights[Int(corner)][k] * b }
                }
            } else {
                for k in 0..<4 { blend[body.joints[nearest][k], default: 0] += body.weights[nearest][k] }
            }
            let top = blend.filter { $0.value > 1e-5 }.sorted { $0.value > $1.value }.prefix(4)
            var jj = SIMD4<UInt16>.zero, ww = SIMD4<Float>.zero
            for (k, e) in top.enumerated() { jj[k] = e.key; ww[k] = e.value }
            ww = ww.sum() > 0 ? ww / ww.sum() : SIMD4(1, 0, 0, 0)
            garment.joints.append(jj); garment.weights.append(ww)
            var m = simd_float4x4()
            for k in 0..<4 where ww[k] > 0 { m += skinning[Int(jj[k])] * ww[k] }
            garment.positions[v] = GLTFMath.transformPoint(m.inverse, p)
        }
    }

    /// Closest point on triangle abc to p, with its barycentric coordinates (Ericson, RTCD 5.1.5).
    static func closestPoint(_ p: SIMD3<Float>, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> (SIMD3<Float>, SIMD3<Float>) {
        let ab = b - a, ac = c - a, ap = p - a
        let d1 = simd_dot(ab, ap), d2 = simd_dot(ac, ap)
        if d1 <= 0, d2 <= 0 { return (a, SIMD3(1, 0, 0)) }
        let bp = p - b, d3 = simd_dot(ab, bp), d4 = simd_dot(ac, bp)
        if d3 >= 0, d4 <= d3 { return (b, SIMD3(0, 1, 0)) }
        let vc = d1 * d4 - d3 * d2
        if vc <= 0, d1 >= 0, d3 <= 0 { let v = d1 / (d1 - d3); return (a + v * ab, SIMD3(1 - v, v, 0)) }
        let cp = p - c, d5 = simd_dot(ab, cp), d6 = simd_dot(ac, cp)
        if d6 >= 0, d5 <= d6 { return (c, SIMD3(0, 0, 1)) }
        let vb = d5 * d2 - d1 * d6
        if vb <= 0, d2 >= 0, d6 <= 0 { let w = d2 / (d2 - d6); return (a + w * ac, SIMD3(1 - w, 0, w)) }
        let va = d3 * d6 - d5 * d4
        if va <= 0, d4 - d3 >= 0, d5 - d6 >= 0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); return (b + w * (c - b), SIMD3(0, 1 - w, w))
        }
        let denom = 1 / (va + vb + vc), v = vb * denom, w = vc * denom
        return (a + ab * v + ac * w, SIMD3(1 - v - w, v, w))
    }
}
