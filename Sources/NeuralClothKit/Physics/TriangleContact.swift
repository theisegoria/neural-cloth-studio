import simd

/// Exact closest-point triangle BVH. Collision normals come from the contacted face,
/// not a nearest vertex; degenerate triangles are excluded by project validation.
public struct TriangleContactSearch: Sendable {
    public struct Contact: Sendable { public let point: SIMD3<Float>; public let normal: SIMD3<Float>; public let triangle: Int }
    private struct Node: Sendable { var lo: SIMD3<Float>; var hi: SIMD3<Float>; var left: Int = -1; var right: Int = -1; var faces: [Int] = [] }
    private struct Edge: Hashable, Sendable { let a: Int; let b: Int; init(_ x: Int,_ y: Int) { a=min(x,y); b=max(x,y) } }
    private var canonical: [Int] = []
    private var vertexNormals: [SIMD3<Float>] = []
    private var edgeNormals: [Edge: SIMD3<Float>] = [:]
    private var nodes: [Node] = []
    private let positions: [SIMD3<Float>]
    private let triangles: [SIMD3<UInt32>]
    public init(positions: [SIMD3<Float>], triangles: [SIMD3<UInt32>]) {
        self.positions = positions; self.triangles = triangles
        var welded: [SIMD3<Float>: Int] = [:]
        for p in positions { if let i=welded[p] { canonical.append(i) } else { let i=welded.count; welded[p]=i; canonical.append(i) } }
        vertexNormals=Array(repeating:.zero,count:welded.count)
        for t in triangles {
            let indices=[Int(t.x),Int(t.y),Int(t.z)], a=positions[Int(t.x)],b=positions[Int(t.y)],c=positions[Int(t.z)]
            let normal=simd_normalize(simd_cross(b-a,c-a))
            for k in 0..<3 {
                let i=indices[k],j=indices[(k+1)%3],l=indices[(k+2)%3]
                let u=simd_normalize(positions[j]-positions[i]),v=simd_normalize(positions[l]-positions[i])
                let angle=acos(max(-1,min(1,simd_dot(u,v))))
                vertexNormals[canonical[i]] += normal*angle
                edgeNormals[Edge(canonical[i],canonical[j]),default:.zero] += normal
            }
        }
        func build(_ faces: [Int]) -> Int {
            var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity)
            for i in faces { let t = triangles[i]; for v in [t.x,t.y,t.z] { lo = simd_min(lo,positions[Int(v)]); hi = simd_max(hi,positions[Int(v)]) } }
            let index = nodes.count; nodes.append(Node(lo: lo, hi: hi))
            if faces.count <= 8 { nodes[index].faces = faces; return index }
            let extent = hi - lo; let axis = extent.x > extent.y ? (extent.x > extent.z ? 0 : 2) : (extent.y > extent.z ? 1 : 2)
            func center(_ i: Int) -> Float { let t = triangles[i]; return positions[Int(t.x)][axis]+positions[Int(t.y)][axis]+positions[Int(t.z)][axis] }
            let sorted = faces.sorted { let a=center($0), b=center($1); return a == b ? $0 < $1 : a < b }
            let mid = sorted.count / 2
            let left = build(Array(sorted[..<mid])), right = build(Array(sorted[mid...]))
            nodes[index].left = left; nodes[index].right = right; return index
        }
        if !triangles.isEmpty { _ = build(Array(triangles.indices)) }
    }
    public func nearest(_ p: SIMD3<Float>) -> Contact? {
        guard !nodes.isEmpty else { return nil }
        var stack = [0], best = Float.infinity, result: Contact?
        while let i = stack.popLast() {
            let node = nodes[i]; let delta = simd_max(simd_max(node.lo-p,p-node.hi),SIMD3<Float>.zero)
            if simd_length_squared(delta) > best { continue }
            if node.left >= 0 { stack.append(node.left); stack.append(node.right); continue }
            for f in node.faces {
                let t=triangles[f], a=positions[Int(t.x)], b=positions[Int(t.y)], c=positions[Int(t.z)]
                let point=Self.closest(p,a,b,c), distance=simd_distance_squared(p,point)
                if distance < best { best=distance; result=Contact(point: point,normal: contactNormal(point,t),triangle:f) }
            }
        }
        return result
    }
    // Angle-weighted pseudonormals give the correct inside sign when the
    // nearest point lies on an edge/vertex. An arbitrary incident face does not.
    private func contactNormal(_ point: SIMD3<Float>,_ t: SIMD3<UInt32>) -> SIMD3<Float> {
        let ids=[Int(t.x),Int(t.y),Int(t.z)]
        for i in ids where simd_distance_squared(point,positions[i]) < 1e-12 { return simd_normalize(vertexNormals[canonical[i]]) }
        for k in 0..<3 {
            let i=ids[k],j=ids[(k+1)%3],a=positions[i],b=positions[j],edge=b-a
            let u=max(0,min(1,simd_dot(point-a,edge)/simd_length_squared(edge)))
            if simd_distance_squared(point,a+edge*u)<1e-12 { return simd_normalize(edgeNormals[Edge(canonical[i],canonical[j])]!) }
        }
        return simd_normalize(simd_cross(positions[ids[1]]-positions[ids[0]],positions[ids[2]]-positions[ids[0]]))
    }
    private static func closest(_ p: SIMD3<Float>,_ a: SIMD3<Float>,_ b: SIMD3<Float>,_ c: SIMD3<Float>) -> SIMD3<Float> {
        let ab=b-a, ac=c-a, ap=p-a, d1=simd_dot(ab,ap), d2=simd_dot(ac,ap)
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
