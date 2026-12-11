import Foundation
import simd

/// Rest-state data shared by the CPU reference energies and the MPSGraph training graph.
public struct ClothRest: Sendable {
    /// Per triangle: inverse of the rest 2x2 edge matrix in the triangle's own 2D frame,
    /// stored column-major (a, b, c, d) for [[a c],[b d]], and the rest area.
    public let inverseRest: [SIMD4<Float>]
    public let restArea: [Float]
    /// Interior edges: (edge vertex 0, edge vertex 1, opposite of triangle A, opposite of triangle B).
    public let hinges: [SIMD4<UInt32>]
    /// Rest dihedral angle (signed, radians) and discrete-shell weight 3|e|^2/(A_A + A_B) per hinge.
    public let restAngle: [Float]
    public let hingeWeight: [Float]
    public let vertexMass: [Float]

    public init(project: ClothProject) {
        let p = project.garment.vertices, tris = project.garment.triangles
        var inv: [SIMD4<Float>] = [], area: [Float] = []
        for (i, t) in tris.enumerated() {
            let x0 = p[Int(t.x)], e1 = p[Int(t.y)] - x0, e2 = p[Int(t.z)] - x0
            let u = simd_normalize(e1), n = simd_normalize(simd_cross(e1, e2)), v = simd_cross(n, u)
            // Rest edges in the triangle frame: columns (|e1|, 0) and (e2.u, e2.v).
            let a = simd_length(e1), b: Float = 0, c = simd_dot(e2, u), d = simd_dot(e2, v)
            let det = a * d - b * c
            precondition(det > 0, "garment triangle \(i) has no area")
            inv.append(SIMD4(d / det, -b / det, -c / det, a / det))
            area.append(0.5 * abs(det))
        }
        inverseRest = inv; restArea = area
        // Hinges from shared edges (manifold edges only).
        var edgeOwner: [SIMD2<UInt32>: (tri: Int, opposite: UInt32)] = [:]
        var hinges: [SIMD4<UInt32>] = [], angle: [Float] = [], weight: [Float] = []
        for (ti, t) in tris.enumerated() {
            for (a, b, o) in [(t.x, t.y, t.z), (t.y, t.z, t.x), (t.z, t.x, t.y)] {
                let key = SIMD2(min(a, b), max(a, b))
                if let other = edgeOwner.removeValue(forKey: key) {
                    let h = SIMD4(a, b, o, other.opposite)
                    hinges.append(h)
                    angle.append(ClothEnergy.dihedral(p, h))
                    let e = simd_length(p[Int(b)] - p[Int(a)])
                    weight.append(3 * e * e / max(area[ti] + area[other.tri], 1e-12))
                } else { edgeOwner[key] = (ti, o) }
            }
        }
        self.hinges = hinges; restAngle = angle; hingeWeight = weight
        vertexMass = project.garmentVertexMass()
    }
}

/// Energies in joules (CPU reference, double accumulation). Positions are posed garment
/// vertices of one frame; previous frames are needed only for inertia.
public enum ClothEnergy {
    /// Quadratic pin stiffness, N/m: pinned vertices track their skinned targets.
    public static let pinningStiffness: Float = 1e4
    public struct Terms: Sendable, Equatable {
        public var membrane: Double = 0, bending: Double = 0, gravity: Double = 0, collision: Double = 0, inertia: Double = 0, pinning: Double = 0
        public var total: Double { membrane + bending + gravity + collision + inertia + pinning }
        public init() {}
    }

    /// Signed dihedral angle of hinge (e0, e1, oA, oB): 0 for a flat sheet.
    public static func dihedral(_ p: [SIMD3<Float>], _ h: SIMD4<UInt32>) -> Float {
        let x0 = p[Int(h.x)], x1 = p[Int(h.y)], a = p[Int(h.z)], b = p[Int(h.w)]
        let e = x1 - x0, nA = simd_cross(e, a - x0), nB = simd_cross(b - x0, e)
        let le = simd_length(e)
        guard le > 0, simd_length(nA) > 0, simd_length(nB) > 0 else { return 0 }
        return atan2(simd_dot(simd_cross(nA, nB), e) / le, simd_dot(nA, nB))
    }

    public static func evaluate(project: ClothProject, rest: ClothRest, positions p: [SIMD3<Float>],
                                previousPositions: ([SIMD3<Float>], [SIMD3<Float>])? = nil,
                                timeStep: Float = 1 / 30,
                                bodyPoints: [SIMD3<Float>]? = nil, bodyNormals: [SIMD3<Float>]? = nil,
                                pinTargets: [SIMD3<Float>]? = nil) -> Terms {
        var t = Terms()
        let mat = project.material, (lambda, mu) = mat.lame
        for (i, tri) in project.garment.triangles.enumerated() {
            let x0 = p[Int(tri.x)], e1 = p[Int(tri.y)] - x0, e2 = p[Int(tri.z)] - x0
            let m = rest.inverseRest[i]
            // F = [e1 e2] * Dm^-1 (3x2); Green strain E = (F^T F - I) / 2.
            let f0 = e1 * m.x + e2 * m.y, f1 = e1 * m.z + e2 * m.w
            let e00 = 0.5 * (simd_dot(f0, f0) - 1), e11 = 0.5 * (simd_dot(f1, f1) - 1), e01 = 0.5 * simd_dot(f0, f1)
            let trace = e00 + e11, trace2 = e00 * e00 + e11 * e11 + 2 * e01 * e01
            t.membrane += Double(rest.restArea[i] * (mu * trace2 + 0.5 * lambda * trace * trace))
        }
        for (k, h) in rest.hinges.enumerated() {
            let delta = dihedral(p, h) - rest.restAngle[k]
            let d = atan2(sin(delta), cos(delta))
            t.bending += Double(mat.bendingStiffness * rest.hingeWeight[k] * d * d)
        }
        for (v, x) in p.enumerated() { t.gravity -= Double(rest.vertexMass[v] * simd_dot(mat.gravity, x)) }
        if let b = bodyPoints, let n = bodyNormals {
            for (v, x) in p.enumerated() {
                let gap = mat.collisionMargin - simd_dot(n[v], x - b[v])
                if gap > 0 { t.collision += Double(mat.collisionStiffness * gap * gap * gap) }
            }
        }
        if let (p1, p2) = previousPositions {
            let s = 1 / (2 * timeStep * timeStep)
            for v in p.indices { t.inertia += Double(s * rest.vertexMass[v] * simd_length_squared(p[v] - 2 * p1[v] + p2[v])) }
        }
        if let targets = pinTargets {
            for (i, v) in project.pinned.enumerated() { t.pinning += Double(pinningStiffness * simd_length_squared(p[Int(v)] - targets[i])) }
        }
        return t
    }
}
