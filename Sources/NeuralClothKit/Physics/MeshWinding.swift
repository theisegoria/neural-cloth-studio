import simd

/// Triangle winding: whether neighbouring triangles agree, and whether each closed or tube-like piece faces outward.
///
/// Collision normals come from the body's face winding (`TriangleContactSearch`), so a body wound inward pushes the
/// garment into it during training: the garment collapses inside the body. Garment winding does not change any energy
/// (bending angles come from the hinge's own vertex order), but an inconsistent garment shades badly.
public enum MeshWinding {
    public struct Report: Sendable, Equatable, Codable {
        public var triangles = 0
        /// Pieces connected through edges shared by exactly two triangles.
        public var components = 0
        /// Triangles whose winding changes in `oriented` (both kinds below).
        public var flippedTriangles = 0
        /// Pieces wound against most of their own triangles' neighbours: a minority of their triangles flips.
        public var inconsistentComponents = 0
        /// Pieces wound consistently but inward (negative volume about their centroid): every triangle flips.
        public var invertedComponents = 0
        /// Triangles in those inside-out pieces.
        public var invertedTriangles = 0
        /// Pieces with no consistent winding at all (a Möbius-like strip); left as they are.
        public var nonOrientableComponents = 0
        /// Flat or ambiguous pieces whose outside can't be told from their shape; made consistent but not turned.
        public var ambiguousComponents = 0
        /// Edges used by more than two triangles.
        public var nonManifoldEdges = 0
        /// Edges used by one triangle (open borders: a sleeve cuff, a neck hole).
        public var boundaryEdges = 0

        /// Consistent and outward: `oriented` would change nothing.
        public var isClean: Bool { flippedTriangles == 0 }
    }

    /// The mesh's triangles wound consistently across every manifold edge and, piece by piece, outward: each piece's
    /// signed volume about its own area centroid is positive. That holds for closed bodies and for open tubes (an arm, a
    /// torso without caps) whose centroid lies inside. Flat pieces keep the winding most of their triangles had.
    /// Flipping a triangle swaps its last two corners, so a mesh oriented twice is unchanged.
    public static func oriented(_ triangles: [SIMD3<UInt32>], positions: [SIMD3<Float>], outward: Bool = true) -> (triangles: [SIMD3<UInt32>], report: Report) {
        let result = orientedWithFlips(triangles, positions: positions, outward: outward)
        return (result.triangles, result.report)
    }

    static func orientedWithFlips(_ triangles: [SIMD3<UInt32>], positions: [SIMD3<Float>], outward: Bool = true) -> (triangles: [SIMD3<UInt32>], report: Report, flipped: [Bool]) {
        var report = Report()
        report.triangles = triangles.count
        guard !triangles.isEmpty else { return (triangles, report, [Bool](repeating: false, count: triangles.count)) }
        // Directed edge uses: for each undirected edge, the triangles using it and whether they run low -> high.
        struct Use { var triangle: Int32; var ascending: Bool }
        var uses: [SIMD2<UInt32>: [Use]] = [:]
        uses.reserveCapacity(triangles.count * 3 / 2)
        for (t, tri) in triangles.enumerated() {
            for (a, b) in [(tri.x, tri.y), (tri.y, tri.z), (tri.z, tri.x)] {
                uses[SIMD2(min(a, b), max(a, b)), default: []].append(Use(triangle: Int32(t), ascending: a < b))
            }
        }
        // Neighbours across manifold edges, with whether the neighbour must flip relative to this triangle to agree.
        var neighbours = [[(Int32, Bool)]](repeating: [], count: triangles.count)
        for list in uses.values {
            switch list.count {
            case 1: report.boundaryEdges += 1
            case 2:
                let (p, q) = (list[0], list[1])
                // Agreeing triangles run a shared edge in opposite directions.
                let flip = p.ascending == q.ascending
                neighbours[Int(p.triangle)].append((q.triangle, flip)); neighbours[Int(q.triangle)].append((p.triangle, flip))
            default: report.nonManifoldEdges += 1
            }
        }

        var flipped = [Bool](repeating: false, count: triangles.count)
        var visited = [Bool](repeating: false, count: triangles.count)
        var queue: [Int] = []
        for seed in triangles.indices where !visited[seed] {
            report.components += 1
            var members: [Int] = [seed], orientable = true
            visited[seed] = true; queue = [seed]
            while let t = queue.popLast() {
                for (n, flip) in neighbours[t] {
                    let want = flipped[t] != flip
                    if visited[Int(n)] { if flipped[Int(n)] != want { orientable = false }; continue }
                    visited[Int(n)] = true; flipped[Int(n)] = want
                    members.append(Int(n)); queue.append(Int(n))
                }
            }
            guard orientable else {
                report.nonOrientableComponents += 1
                for t in members { flipped[t] = false }
                continue
            }
            // Keep the winding most triangles already have.
            if 2 * members.reduce(0, { $0 + (flipped[$1] ? 1 : 0) }) > members.count { for t in members { flipped[t].toggle() } }
            if outward {
                // Signed volume about the piece's area centroid, relative to area x mean distance (0 for a flat piece).
                var area: Float = 0, centre = SIMD3<Float>.zero
                for t in members {
                    let (a, b, c) = corners(triangles[t], positions)
                    let w = simd_length(simd_cross(b - a, c - a)) / 2
                    area += w; centre += w * (a + b + c) / 3
                }
                if area > 0 {
                    centre /= area
                    var volume: Float = 0, spread: Float = 0
                    for t in members {
                        var (a, b, c) = corners(triangles[t], positions)
                        if flipped[t] { swap(&b, &c) }
                        let n = simd_cross(b - a, c - a)       // twice the area, along the face normal
                        volume += simd_dot((a + b + c) / 3 - centre, n) / 6
                        spread += simd_length(n) / 2 * simd_distance((a + b + c) / 3, centre)
                    }
                    if spread > 0, abs(volume) < 0.01 * spread {
                        report.ambiguousComponents += 1
                    } else if volume < 0 {
                        for t in members { flipped[t].toggle() }
                    }
                } else {
                    report.ambiguousComponents += 1
                }
            }
            let changed = members.reduce(0) { $0 + (flipped[$1] ? 1 : 0) }
            if changed == members.count { report.invertedComponents += 1; report.invertedTriangles += changed }
            else if changed > 0 { report.inconsistentComponents += 1 }
            report.flippedTriangles += changed
        }
        guard report.flippedTriangles > 0 else { return (triangles, report, [Bool](repeating: false, count: triangles.count)) }
        let result = triangles.enumerated().map { t, tri in flipped[t] ? SIMD3(tri.x, tri.z, tri.y) : tri }
        return (result, report, flipped)
    }

    private static func corners(_ t: SIMD3<UInt32>, _ p: [SIMD3<Float>]) -> (SIMD3<Float>, SIMD3<Float>, SIMD3<Float>) {
        (p[Int(t.x)], p[Int(t.y)], p[Int(t.z)])
    }
}
