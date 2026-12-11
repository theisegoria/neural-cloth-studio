import Foundation
import simd

/// Forward kinematics, skinning and pose features (CPU, single precision; deterministic).
public enum Kinematics {
    /// Model-space joint transforms for one frame: rest local scale with the frame's local
    /// rotation; the root takes the frame's root translation, other joints their animated
    /// translation when the sequence has one and their rest translation otherwise.
    public static func modelTransforms(skeleton: Skeleton, sequence: PoseSequence, frame: Int) -> [simd_float4x4] {
        let n = skeleton.count
        var model = [simd_float4x4](repeating: matrix_identity_float4x4, count: n)
        for j in 0..<n {
            let rest = skeleton.restLocal[j]
            let translation = j == 0 ? sequence.rootTranslations[frame]
                : sequence.translations.isEmpty ? SIMD3(rest.columns.3.x, rest.columns.3.y, rest.columns.3.z)
                : sequence.translations[frame * n + j] + (skeleton.translationOffsets.isEmpty ? .zero : skeleton.translationOffsets[j])
            let scale = SIMD3(simd_length(SIMD3(rest.columns.0.x, rest.columns.0.y, rest.columns.0.z)),
                              simd_length(SIMD3(rest.columns.1.x, rest.columns.1.y, rest.columns.1.z)),
                              simd_length(SIMD3(rest.columns.2.x, rest.columns.2.y, rest.columns.2.z)))
            let r = simd_float3x3(sequence.rotation(frame: frame, joint: j, jointCount: n))
            let local = simd_float4x4(columns: (SIMD4(r.columns.0 * scale.x, 0), SIMD4(r.columns.1 * scale.y, 0),
                                                SIMD4(r.columns.2 * scale.z, 0), SIMD4(translation, 1)))
            let p = Int(skeleton.parents[j])
            model[j] = p < 0 ? local : model[p] * local
        }
        return model
    }

    /// Skinning matrices (model * inverse bind) for every joint.
    public static func skinningMatrices(skeleton: Skeleton, model: [simd_float4x4]) -> [simd_float4x4] {
        zip(model, skeleton.inverseBind).map { $0 * $1 }
    }

    /// Per-vertex blended 3x4 skin matrix (rows packed as 12 floats: row0, row1, row2).
    /// Training feeds these as constants: they depend only on the pose, not on the network.
    public static func blendedSkin(skin: Skin, matrices: [simd_float4x4], into out: inout [Float], offset: Int) {
        for v in 0..<skin.joints.count {
            let j = skin.joints[v], w = skin.weights[v]
            var m = simd_float4x4()
            for k in 0..<4 where w[k] > 0 { m += matrices[Int(j[k])] * w[k] }
            let base = offset + 12 * v
            for row in 0..<3 {
                out[base + 4 * row + 0] = m.columns.0[row]; out[base + 4 * row + 1] = m.columns.1[row]
                out[base + 4 * row + 2] = m.columns.2[row]; out[base + 4 * row + 3] = m.columns.3[row]
            }
        }
    }

    /// Linear blend skinning of rest positions (CPU reference and preview).
    public static func skin(_ rest: [SIMD3<Float>], skin: Skin, matrices: [simd_float4x4]) -> [SIMD3<Float>] {
        rest.indices.map { v in
            let j = skin.joints[v], w = skin.weights[v]
            var p = SIMD4<Float>.zero
            for k in 0..<4 where w[k] > 0 { p += (matrices[Int(j[k])] * SIMD4(rest[v], 1)) * w[k] }
            return SIMD3(p.x, p.y, p.z)
        }
    }

    /// Continuous 6D rotation representation (first two columns; Zhou et al. CVPR 2019).
    public static func rotation6D(_ q: simd_quatf) -> [Float] {
        let m = simd_float3x3(q)
        return [m.columns.0.x, m.columns.0.y, m.columns.0.z, m.columns.1.x, m.columns.1.y, m.columns.1.z]
    }

    /// Network input for one frame: 6D rotations of the driver joints, then the root's
    /// linear velocity and acceleration expressed in the root's own frame (finite differences;
    /// zero at the sequence start). Length 6 * drivers + 6, plus 3 when gravity is included.
    public static func features(skeleton: Skeleton, sequence: PoseSequence, frame: Int, drivers: [Int], gravity: SIMD3<Float>? = nil, rootHeadingFree: Bool = false) -> [Float] {
        let r = sequence.rootTranslations
        let p0 = r[frame], p1 = frame > 0 ? r[frame - 1] : p0, p2 = frame > 1 ? r[frame - 2] : p1
        return features(driverRotations: drivers.map { sequence.rotation(frame: frame, joint: $0, jointCount: skeleton.count) },
                        headingFreeDriverIndex: rootHeadingFree ? drivers.firstIndex(of: 0) : nil,
                        rootRotation: sequence.rotation(frame: frame, joint: 0, jointCount: skeleton.count),
                        translation: p0, previous: p1, previous2: p2, framesPerSecond: sequence.framesPerSecond, gravity: gravity)
    }

    private static func withoutHeading(_ rotation: simd_quatf) -> simd_quatf {
        let matrix = simd_float3x3(rotation)
        let forward = matrix.columns.2, right = matrix.columns.0
        let yaw = simd_length_squared(SIMD2(forward.x, forward.z)) < 1e-6
            ? atan2(-right.z, right.x) : atan2(forward.x, forward.z)
        return simd_quatf(angle: -yaw, axis: SIMD3(0, 1, 0)) * rotation
    }

    static func features(driverRotations: [simd_quatf], headingFreeDriverIndex: Int? = nil, rootRotation: simd_quatf, translation p0: SIMD3<Float>,
                         previous p1: SIMD3<Float>, previous2 p2: SIMD3<Float>, framesPerSecond: Float,
                         gravity: SIMD3<Float>?) -> [Float] {
        var f: [Float] = []
        f.reserveCapacity(6 * driverRotations.count + (gravity == nil ? 6 : 9))
        for (i, rotation) in driverRotations.enumerated() {
            f += rotation6D(i == headingFreeDriverIndex ? withoutHeading(rotation) : rotation)
        }
        let dt = 1 / framesPerSecond
        let toRoot = simd_float3x3(rootRotation).transpose
        let v = toRoot * ((p0 - p1) / dt), a = toRoot * ((p0 - 2 * p1 + p2) / (dt * dt))
        f += [v.x, v.y, v.z, a.x, a.y, a.z]
        if let gravity { let g = toRoot * gravity; f += [g.x, g.y, g.z] }
        return f
    }

    /// Body-shape input: for each joint, the length of its longest child bone and the mean distance from that bone
    /// segment of the vertices the joint dominates, in metres. Measured from any body on any skeleton, so a generated
    /// character needs no shared coefficient space. The engine computes the same numbers.
    public static func shapeFeatures(skeleton: Skeleton, body: SurfaceMesh, joints: [Int]) -> [Float] {
        var model = [simd_float4x4](repeating: matrix_identity_float4x4, count: skeleton.count)
        for j in 0..<skeleton.count {
            let p = Int(skeleton.parents[j])
            model[j] = p < 0 ? skeleton.restLocal[j] : model[p] * skeleton.restLocal[j]
        }
        func position(_ j: Int) -> SIMD3<Float> { SIMD3(model[j].columns.3.x, model[j].columns.3.y, model[j].columns.3.z) }
        var dominant = [Int32](repeating: -1, count: body.vertices.count)
        for v in body.vertices.indices {
            let w = body.skin.weights[v]; var best = 0
            for k in 1..<4 where w[k] > w[best] { best = k }
            dominant[v] = Int32(body.skin.joints[v][best])
        }
        var result: [Float] = []; result.reserveCapacity(2 * joints.count)
        for j in joints {
            let a = position(j); var tip = a, length: Float = 0
            for c in 0..<skeleton.count where Int(skeleton.parents[c]) == j {
                let d = simd_distance(a, position(c)); if d > length { length = d; tip = position(c) }
            }
            let axis = tip - a, squared = simd_length_squared(axis)
            var sum: Float = 0, count: Float = 0
            for v in body.vertices.indices where dominant[v] == Int32(j) {
                let u = squared > 0 ? max(0, min(1, simd_dot(body.vertices[v] - a, axis) / squared)) : 0
                sum += simd_distance(body.vertices[v], a + axis * u); count += 1
            }
            result += [length, count > 0 ? sum / count : 0]
        }
        return result
    }

    /// Area-weighted vertex normals.
    public static func vertexNormals(_ p: [SIMD3<Float>], triangles: [SIMD3<UInt32>]) -> [SIMD3<Float>] {
        var n = [SIMD3<Float>](repeating: .zero, count: p.count)
        for t in triangles {
            let a = Int(t.x), b = Int(t.y), c = Int(t.z)
            let face = simd_cross(p[b] - p[a], p[c] - p[a])
            n[a] += face; n[b] += face; n[c] += face
        }
        return n.map { simd_length($0) > 0 ? simd_normalize($0) : SIMD3(0, 1, 0) }
    }
}

/// Uniform hash grid for nearest-point queries against a point set (posed body vertices).
public struct NearestPointGrid: Sendable {
    let cell: Float
    let points: [SIMD3<Float>]
    var buckets: [SIMD3<Int32>: [Int32]] = [:]
    public init(points: [SIMD3<Float>], cellSize: Float) {
        precondition(cellSize > 0)
        self.cell = cellSize; self.points = points
        for (i, p) in points.enumerated() { buckets[key(p), default: []].append(Int32(i)) }
    }
    func key(_ p: SIMD3<Float>) -> SIMD3<Int32> { SIMD3(Int32((p.x / cell).rounded(.down)), Int32((p.y / cell).rounded(.down)), Int32((p.z / cell).rounded(.down))) }
    /// Index of the nearest point; searches expanding shells until a hit is provably nearest.
    public func nearest(to q: SIMD3<Float>) -> Int {
        let k = key(q)
        var best = -1, bestD = Float.infinity
        for radius in 0..<64 {
            for dx in -radius...radius { for dy in -radius...radius { for dz in -radius...radius
                where max(abs(dx), abs(dy), abs(dz)) == radius {
                    guard let bucket = buckets[k &+ SIMD3(Int32(dx), Int32(dy), Int32(dz))] else { continue }
                    for i in bucket { let d = simd_distance_squared(points[Int(i)], q); if d < bestD { bestD = d; best = Int(i) } }
            } } }
            // Any point in a farther shell is at least radius * cell away.
            if best >= 0, sqrt(bestD) <= Float(radius) * cell { return best }
        }
        if best >= 0 { return best }
        return points.indices.min { simd_distance_squared(points[$0], q) < simd_distance_squared(points[$1], q) } ?? 0
    }
}
