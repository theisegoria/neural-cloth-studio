import simd

/// What a contact search keeps across frames of one body: the welded vertices, the edge of every triangle corner and the
/// BVH tree, all built from the rest positions. Posed frames of a skinned body only refit the tree's bounds, which keeps
/// every query exact (bounds stay conservative) and skips the per-frame welding, edge hashing and median-split sorts.
public struct TriangleContactTopology: Sendable {
    let triangles: [SIMD3<UInt32>]
    let canonical: [Int32]                 // welded id of each vertex (equal rest positions share one)
    let representative: [Int32]            // first vertex of each welded id
    let weldedCount: Int
    let cornerEdge: [Int32]                // 3 per triangle: edge id of corner k -> k+1, over welded ids
    let edgeCount: Int
    // BVH in build order: a node's children follow it, so a reverse sweep refits bottom up.
    let left: [Int32], right: [Int32]       // -1 at leaves
    let firstFace: [Int32], faceCount: [Int32]
    let faces: [Int32]

    public init(rest positions: [SIMD3<Float>], triangles: [SIMD3<UInt32>]) {
        self.triangles = triangles
        var welded: [SIMD3<Float>: Int32] = [:], canonical: [Int32] = [], representative: [Int32] = []
        canonical.reserveCapacity(positions.count)
        for (i, p) in positions.enumerated() {
            if let c = welded[p] { canonical.append(c) } else {
                let c = Int32(welded.count); welded[p] = c; canonical.append(c); representative.append(Int32(i))
            }
        }
        self.canonical = canonical; self.representative = representative; weldedCount = welded.count
        struct Edge: Hashable { let a: Int32; let b: Int32; init(_ x: Int32, _ y: Int32) { a = min(x, y); b = max(x, y) } }
        var edges: [Edge: Int32] = [:], corner: [Int32] = []
        corner.reserveCapacity(3 * triangles.count)
        for t in triangles {
            let ids = [Int(t.x), Int(t.y), Int(t.z)]
            for k in 0..<3 {
                let e = Edge(canonical[ids[k]], canonical[ids[(k + 1) % 3]])
                if let id = edges[e] { corner.append(id) } else { let id = Int32(edges.count); edges[e] = id; corner.append(id) }
            }
        }
        cornerEdge = corner; edgeCount = edges.count
        // Median split along the longest axis of the node bounds, exactly as the per-frame build did.
        var left: [Int32] = [], right: [Int32] = [], first: [Int32] = [], count: [Int32] = [], order: [Int32] = []
        func build(_ faces: [Int]) -> Int {
            var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
            for i in faces { let t = triangles[i]; for v in [t.x, t.y, t.z] { lo = simd_min(lo, positions[Int(v)]); hi = simd_max(hi, positions[Int(v)]) } }
            let index = left.count
            left.append(-1); right.append(-1); first.append(-1); count.append(0)
            if faces.count <= 8 {
                first[index] = Int32(order.count); count[index] = Int32(faces.count); order += faces.map { Int32($0) }
                return index
            }
            let extent = hi - lo; let axis = extent.x > extent.y ? (extent.x > extent.z ? 0 : 2) : (extent.y > extent.z ? 1 : 2)
            func center(_ i: Int) -> Float { let t = triangles[i]; return positions[Int(t.x)][axis] + positions[Int(t.y)][axis] + positions[Int(t.z)][axis] }
            let sorted = faces.sorted { let a = center($0), b = center($1); return a == b ? $0 < $1 : a < b }
            let mid = sorted.count / 2
            let l = build(Array(sorted[..<mid])), r = build(Array(sorted[mid...]))
            left[index] = Int32(l); right[index] = Int32(r)
            return index
        }
        if !triangles.isEmpty { _ = build(Array(triangles.indices)) }
        self.left = left; self.right = right; firstFace = first; faceCount = count; faces = order
    }

    /// Whether these posed positions weld as the rest positions did: every vertex coincides with its welded
    /// representative. (Distinct rest vertices that happen to coincide when posed are not detected; a skinned body
    /// moves coincident seam duplicates together, and distinct ones apart.)
    func welds(_ positions: [SIMD3<Float>]) -> Bool {
        guard positions.count == canonical.count else { return false }
        for i in positions.indices where positions[i] != positions[Int(representative[Int(canonical[i])])] { return false }
        return true
    }
}

/// Exact closest-point triangle BVH. Collision normals come from the contacted face,
/// with edge and vertex pseudonormals. Collapsed body faces contribute no normal.
public struct TriangleContactSearch: Sendable {
    public struct Contact: Sendable { public let point: SIMD3<Float>; public let normal: SIMD3<Float>; public let triangle: Int }
    private let topology: TriangleContactTopology
    private var vertexNormals: [SIMD3<Float>] = []
    private var edgeNormals: [SIMD3<Float>] = []
    private var lo: [SIMD3<Float>] = [], hi: [SIMD3<Float>] = []
    private let positions: [SIMD3<Float>]

    public init(positions: [SIMD3<Float>], triangles: [SIMD3<UInt32>]) {
        self.init(fitted: TriangleContactTopology(rest: positions, triangles: triangles), positions: positions)
    }

    /// A posed frame of the topology's body. Falls back to a full build when the frame does not weld as the rest did.
    public init(topology: TriangleContactTopology, positions: [SIMD3<Float>]) {
        if topology.welds(positions) { self.init(fitted: topology, positions: positions) }
        else { self.init(positions: positions, triangles: topology.triangles) }
    }

    private init(fitted topology: TriangleContactTopology, positions: [SIMD3<Float>]) {
        self.topology = topology; self.positions = positions
        let triangles = topology.triangles
        vertexNormals = Array(repeating: .zero, count: topology.weldedCount)
        edgeNormals = Array(repeating: .zero, count: topology.edgeCount)
        for (f, t) in triangles.enumerated() {
            // SIMD lanes, not an array: no allocation per triangle on this per-frame path.
            let indices = SIMD3<Int>(Int(t.x), Int(t.y), Int(t.z)), a = positions[Int(t.x)], b = positions[Int(t.y)], c = positions[Int(t.z)]
            let cross = simd_cross(b - a, c - a)
            guard simd_length_squared(cross) > 0 else { continue }
            let normal = simd_normalize(cross)
            for k in 0..<3 {
                let i = indices[k], j = indices[(k + 1) % 3], l = indices[(k + 2) % 3]
                let u = simd_normalize(positions[j] - positions[i]), v = simd_normalize(positions[l] - positions[i])
                let angle = acos(max(-1, min(1, simd_dot(u, v))))
                vertexNormals[Int(topology.canonical[i])] += normal * angle
                edgeNormals[Int(topology.cornerEdge[3 * f + k])] += normal
            }
        }
        // Refit: leaves from their faces, then every parent from its children (children follow parents).
        let n = topology.left.count
        lo = Array(repeating: SIMD3(repeating: .infinity), count: n); hi = Array(repeating: SIMD3(repeating: -.infinity), count: n)
        for node in stride(from: n - 1, through: 0, by: -1) {
            let l = Int(topology.left[node])
            if l >= 0 {
                let r = Int(topology.right[node])
                lo[node] = simd_min(lo[l], lo[r]); hi[node] = simd_max(hi[l], hi[r])
            } else {
                var a = SIMD3<Float>(repeating: .infinity), b = SIMD3<Float>(repeating: -.infinity)
                let first = Int(topology.firstFace[node])
                for s in first..<(first + Int(topology.faceCount[node])) {
                    let t = triangles[Int(topology.faces[s])]
                    for k in 0..<3 { let p = positions[Int(t[k])]; a = simd_min(a, p); b = simd_max(b, p) }
                }
                lo[node] = a; hi[node] = b
            }
        }
    }

    /// `hint` is a triangle likely to be nearest (the rest pose's, or last frame's): its distance seeds the search bound, so
    /// most of the tree is pruned. The result is still the exact closest point; only a tie may pick another triangle.
    public func nearest(_ p: SIMD3<Float>, hint: Int? = nil) -> Contact? {
        guard !lo.isEmpty else { return nil }
        let t = topology
        var best = Float.infinity, bestFace = -1, bestPoint = SIMD3<Float>.zero
        if let f = hint, f >= 0, f < t.triangles.count {
            let tri = t.triangles[f]
            bestPoint = Self.closest(p, positions[Int(tri.x)], positions[Int(tri.y)], positions[Int(tri.z)])
            best = simd_distance_squared(p, bestPoint); bestFace = f
        }
        withUnsafeTemporaryAllocation(of: Int32.self, capacity: 256) { stack in
            var depth = 1; stack[0] = 0
            while depth > 0 {
                depth -= 1; let i = Int(stack[depth])
                let delta = simd_max(simd_max(lo[i] - p, p - hi[i]), SIMD3<Float>.zero)
                if simd_length_squared(delta) > best { continue }
                if t.left[i] >= 0 {
                    precondition(depth + 2 <= stack.count, "contact BVH deeper than its traversal stack")
                    stack[depth] = t.left[i]; stack[depth + 1] = t.right[i]; depth += 2
                    continue
                }
                let first = Int(t.firstFace[i])
                for s in first..<(first + Int(t.faceCount[i])) {
                    let f = Int(t.faces[s]), tri = t.triangles[f]
                    let point = Self.closest(p, positions[Int(tri.x)], positions[Int(tri.y)], positions[Int(tri.z)]), distance = simd_distance_squared(p, point)
                    if distance < best { best = distance; bestFace = f; bestPoint = point }
                }
            }
        }
        return bestFace < 0 ? nil : Contact(point: bestPoint, normal: contactNormal(bestPoint, bestFace), triangle: bestFace)
    }
    // Angle-weighted pseudonormals give the correct inside sign when the
    // nearest point lies on an edge/vertex. An arbitrary incident face does not.
    private func contactNormal(_ point: SIMD3<Float>, _ face: Int) -> SIMD3<Float> {
        let t = topology.triangles[face], ids = SIMD3<Int>(Int(t.x), Int(t.y), Int(t.z))
        let cross = simd_cross(positions[ids[1]] - positions[ids[0]], positions[ids[2]] - positions[ids[0]])
        let faceNormal = simd_length_squared(cross) > 0 ? simd_normalize(cross) : .zero
        func normal(_ v: SIMD3<Float>) -> SIMD3<Float> { simd_length_squared(v) > 0 ? simd_normalize(v) : faceNormal }
        for k in 0..<3 where simd_distance_squared(point, positions[ids[k]]) < 1e-12 { return normal(vertexNormals[Int(topology.canonical[ids[k]])]) }
        for k in 0..<3 {
            let i = ids[k], j = ids[(k + 1) % 3], a = positions[i], b = positions[j], edge = b - a
            guard simd_length_squared(edge) > 0 else { continue }
            let u = max(0, min(1, simd_dot(point - a, edge) / simd_length_squared(edge)))
            if simd_distance_squared(point, a + edge * u) < 1e-12 { return normal(edgeNormals[Int(topology.cornerEdge[3 * face + k])]) }
        }
        return faceNormal
    }
    private static func closest(_ p: SIMD3<Float>,_ a: SIMD3<Float>,_ b: SIMD3<Float>,_ c: SIMD3<Float>) -> SIMD3<Float> {
        let ab=b-a, ac=c-a, ap=p-a, d1=simd_dot(ab,ap), d2=simd_dot(ac,ap)
        if simd_length_squared(simd_cross(ab, ac)) == 0 {
            // A collapsed triangle is the segment between its farthest endpoints.
            let bc = c - b
            let (start, edge) = simd_length_squared(ab) >= max(simd_length_squared(ac), simd_length_squared(bc))
                ? (a, ab) : simd_length_squared(ac) >= simd_length_squared(bc) ? (a, ac) : (b, bc)
            let length2 = simd_length_squared(edge)
            return length2 > 0 ? start + edge * max(0, min(1, simd_dot(p-start, edge)/length2)) : start
        }
        if d1<=0 && d2<=0 { return a }
        let bp=p-b, d3=simd_dot(ab,bp), d4=simd_dot(ac,bp)
        if d3>=0 && d4<=d3 { return b }
        let vc=d1*d4-d3*d2
        if vc<=0 && d1>=0 && d3<=0 { return a+ab*(d1/(d1-d3)) }
        let cp=p-c, d5=simd_dot(ab,cp), d6=simd_dot(ac,cp)
        if d6>=0 && d5<=d6 { return c }
        let vb=d5*d2-d1*d6
        if vb<=0 && d2>=0 && d6<=0 { return a+ac*(d2/(d2-d6)) }
        let va=d3*d6-d5*d4
        if va<=0 && d4-d3>=0 && d5-d6>=0 { return b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6))) }
        let inverse=1/(va+vb+vc); return a+ab*(vb*inverse)+ac*(vc*inverse)
    }
}
