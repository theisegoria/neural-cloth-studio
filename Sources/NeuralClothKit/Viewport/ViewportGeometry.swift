import simd

// Pure viewport geometry: the orbit camera and its rays, CPU picking against posed triangles,
// brush gathering, the left-right mirror map and open boundary loops. Nothing here touches
// RealityKit or SwiftUI; the app's viewport and pin painting use it, and the library tests cover it.

/// A ray in one coordinate space; `direction` is unit length.
public struct ViewportRay: Equatable, Sendable {
    public var origin: SIMD3<Float>
    public var direction: SIMD3<Float>
    public init(origin: SIMD3<Float>, direction: SIMD3<Float>) { self.origin = origin; self.direction = direction }
    public func at(_ t: Float) -> SIMD3<Float> { origin + t * direction }
}

/// The nearest triangle a ray meets.
public struct ViewportHit: Equatable, Sendable {
    public var triangle: Int
    public var distance: Float
    public var point: SIMD3<Float>
    /// Weights of the triangle's three corners at `point`.
    public var barycentric: SIMD3<Float>
    public init(triangle: Int, distance: Float, point: SIMD3<Float>, barycentric: SIMD3<Float>) {
        self.triangle = triangle; self.distance = distance; self.point = point; self.barycentric = barycentric
    }
}

/// A camera orbiting a target, in world space. Yaw 0 looks from +Z (the front of a glTF character)
/// toward the target; positive pitch looks down from above.
public struct OrbitCamera: Equatable, Sendable {
    public var target: SIMD3<Float> = .zero
    public var yaw: Float = 0.5
    public var pitch: Float = 0.15
    public var distance: Float = 1.4
    /// Vertical field of view in degrees.
    public var fieldOfView: Float = 40
    public var orthographic = false
    public init() {}

    public static let pitchLimit: Float = .pi / 2 - 0.01
    public static let distanceRange: ClosedRange<Float> = 0.05...50

    /// Unit vector from the target to the eye.
    public var offsetDirection: SIMD3<Float> {
        let p = min(max(pitch, -Self.pitchLimit), Self.pitchLimit)
        return SIMD3(cos(p) * sin(yaw), sin(p), cos(p) * cos(yaw))
    }
    public var eye: SIMD3<Float> { target + distance * offsetDirection }
    /// Where the rendering camera sits: the eye, or for an orthographic view a point well behind it,
    /// so zooming in (which shrinks the view, not the distance) never clips the near plane.
    public var renderEye: SIMD3<Float> { orthographic ? target + max(distance, 10) * offsetDirection : eye }

    /// Right, up and forward (toward the target) unit vectors.
    public var basis: (right: SIMD3<Float>, up: SIMD3<Float>, forward: SIMD3<Float>) {
        let f = -offsetDirection
        let r = simd_normalize(simd_cross(f, SIMD3(0, 1, 0)))
        return (r, simd_cross(r, f), f)
    }

    /// Camera-to-world transform with the camera looking down its -Z axis (RealityKit's convention).
    public var transform: simd_float4x4 {
        let (r, u, f) = basis, e = renderEye
        return simd_float4x4(SIMD4(r, 0), SIMD4(u, 0), SIMD4(-f, 0), SIMD4(e, 1))
    }

    public var tanHalfFieldOfView: Float { tan(fieldOfView * .pi / 360) }
    /// Height of the view at the target in metres: the orthographic camera's extent.
    public var viewHeight: Float { 2 * distance * tanHalfFieldOfView }

    /// The ray under a point in a view of `viewSize` points, origin top-left, y down.
    public func ray(at point: SIMD2<Float>, viewSize: SIMD2<Float>) -> ViewportRay {
        let (r, u, f) = basis
        let aspect = viewSize.x / max(viewSize.y, 1)
        let ndc = SIMD2(2 * point.x / max(viewSize.x, 1) - 1, 1 - 2 * point.y / max(viewSize.y, 1))
        let t = tanHalfFieldOfView
        if orthographic {
            let half = distance * t
            return ViewportRay(origin: renderEye + r * (ndc.x * half * aspect) + u * (ndc.y * half), direction: f)
        }
        return ViewportRay(origin: eye, direction: simd_normalize(r * (ndc.x * t * aspect) + u * (ndc.y * t) + f))
    }

    /// The view point of a world position (the inverse of `ray`), or nil behind a perspective camera.
    public func project(_ world: SIMD3<Float>, viewSize: SIMD2<Float>) -> SIMD2<Float>? {
        let (r, u, f) = basis
        let aspect = viewSize.x / max(viewSize.y, 1), t = tanHalfFieldOfView
        let v = world - eye
        let depth = orthographic ? distance : simd_dot(v, f)
        guard depth > 1e-6 else { return nil }
        let x = simd_dot(v, r) / (depth * t * aspect), y = simd_dot(v, u) / (depth * t)
        return SIMD2((x + 1) / 2 * viewSize.x, (1 - y) / 2 * viewSize.y)
    }

    /// Turns the camera by a drag of `delta` points.
    public mutating func orbit(by delta: SIMD2<Float>) {
        yaw = remainder(yaw - delta.x * 0.008, 2 * .pi)
        pitch = min(max(pitch + delta.y * 0.008, -Self.pitchLimit), Self.pitchLimit)
    }

    /// Slides the target so the scene follows a drag of `delta` points in a view `viewHeightPoints` tall.
    public mutating func pan(by delta: SIMD2<Float>, viewHeightPoints: Float) {
        let (r, u, _) = basis
        let metresPerPoint = viewHeight / max(viewHeightPoints, 1)
        target += (-r * delta.x + u * delta.y) * metresPerPoint
    }

    /// Moves toward (factor < 1) or away from (factor > 1) the target.
    public mutating func zoom(by factor: Float) {
        guard factor.isFinite, factor > 0 else { return }
        distance = min(max(distance * factor, Self.distanceRange.lowerBound), Self.distanceRange.upperBound)
    }

    /// Centres the box and backs off until its bounding sphere fits the vertical field of view.
    public mutating func frame(min lo: SIMD3<Float>, max hi: SIMD3<Float>, margin: Float = 1.12) {
        guard lo.x <= hi.x, lo.y <= hi.y, lo.z <= hi.z else { return }
        target = (lo + hi) / 2
        let radius = max(simd_length(hi - lo) / 2, 0.01)
        distance = min(max(radius / sin(fieldOfView * .pi / 360) * margin, Self.distanceRange.lowerBound), Self.distanceRange.upperBound)
    }
}

public enum ViewportGeometry {
    /// Two-sided Moller-Trumbore intersection; returns (t, u, v) with the hit at (1-u-v) a + u b + v c.
    public static func intersect(_ ray: ViewportRay, _ a: SIMD3<Float>, _ b: SIMD3<Float>, _ c: SIMD3<Float>) -> (t: Float, u: Float, v: Float)? {
        let e1 = b - a, e2 = c - a
        let p = simd_cross(ray.direction, e2)
        let det = simd_dot(e1, p)
        guard abs(det) > 1e-12 else { return nil }
        let inv = 1 / det
        let s = ray.origin - a
        let u = simd_dot(s, p) * inv
        guard u >= 0, u <= 1 else { return nil }
        let q = simd_cross(s, e1)
        let v = simd_dot(ray.direction, q) * inv
        guard v >= 0, u + v <= 1 else { return nil }
        let t = simd_dot(e2, q) * inv
        return t > 0 ? (t, u, v) : nil
    }

    /// The nearest triangle under the ray (brute force: a garment pick costs well under a millisecond).
    public static func pick(_ ray: ViewportRay, positions: [SIMD3<Float>], triangles: [SIMD3<UInt32>]) -> ViewportHit? {
        var best: ViewportHit?
        for (i, t) in triangles.enumerated() {
            let ia = Int(t.x), ib = Int(t.y), ic = Int(t.z)
            guard ia < positions.count, ib < positions.count, ic < positions.count,
                  let h = intersect(ray, positions[ia], positions[ib], positions[ic]) else { continue }
            if h.t < best?.distance ?? .infinity {
                best = ViewportHit(triangle: i, distance: h.t, point: ray.at(h.t), barycentric: SIMD3(1 - h.u - h.v, h.u, h.v))
            }
        }
        return best
    }

    /// The triangle corner nearest a hit.
    public static func nearestCorner(_ hit: ViewportHit, triangles: [SIMD3<UInt32>]) -> UInt32 {
        let t = triangles[hit.triangle], w = hit.barycentric
        return w.x >= w.y && w.x >= w.z ? t.x : (w.y >= w.z ? t.y : t.z)
    }

    /// Vertices within `radius` of `center`. With `facing`, vertices whose normal points away from it
    /// (the far side of a sleeve or a fold) are skipped.
    public static func vertices(within radius: Float, of center: SIMD3<Float>, positions: [SIMD3<Float>],
                         normals: [SIMD3<Float>]? = nil, facing: SIMD3<Float>? = nil) -> [UInt32] {
        let r2 = radius * radius
        var out: [UInt32] = []
        for (i, p) in positions.enumerated() where simd_distance_squared(p, center) <= r2 {
            if let normals, let facing, i < normals.count, simd_dot(normals[i], facing) < 0 { continue }
            out.append(UInt32(i))
        }
        return out
    }

    /// For each vertex, the vertex at its mirror image across x = 0 (nil when none lies within `tolerance`).
    public static func mirrorMap(_ rest: [SIMD3<Float>], tolerance: Float) -> [UInt32?] {
        let cell = max(tolerance, 1e-6)
        func key(_ p: SIMD3<Float>) -> SIMD3<Int32> {
            SIMD3(Int32((p.x / cell).rounded(.down)), Int32((p.y / cell).rounded(.down)), Int32((p.z / cell).rounded(.down)))
        }
        var grid: [SIMD3<Int32>: [Int]] = [:]
        for (i, p) in rest.enumerated() { grid[key(p), default: []].append(i) }
        let t2 = tolerance * tolerance
        return rest.map { p in
            let m = SIMD3(-p.x, p.y, p.z), k = key(m)
            var best: (Int, Float)?
            for dx: Int32 in -1...1 { for dy: Int32 in -1...1 { for dz: Int32 in -1...1 {
                for j in grid[k &+ SIMD3(dx, dy, dz)] ?? [] {
                    let d = simd_distance_squared(rest[j], m)
                    if d <= t2, d < best?.1 ?? .infinity { best = (j, d) }
                }
            } } }
            return best.map { UInt32($0.0) }
        }
    }

    /// Open boundary loops: chains of edges used by exactly one triangle, walked in triangle winding
    /// order. A chain that cannot close (a non-manifold corner) is returned open.
    public static func boundaryLoops(triangles: [SIMD3<UInt32>]) -> [[UInt32]] {
        var uses: [SIMD2<UInt32>: Int] = [:]
        for t in triangles {
            for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] { uses[SIMD2(min(a, b), max(a, b)), default: 0] += 1 }
        }
        var next: [UInt32: [UInt32]] = [:]
        var remaining = 0
        for t in triangles {
            for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] where uses[SIMD2(min(a, b), max(a, b))] == 1 {
                next[a, default: []].append(b); remaining += 1
            }
        }
        var loops: [[UInt32]] = []
        while remaining > 0, let start = next.keys.min() {
            var loop: [UInt32] = [start]
            var v = start
            while var outs = next[v], let w = outs.popLast() {
                next[v] = outs.isEmpty ? nil : outs; remaining -= 1
                if w == start { break }
                loop.append(w); v = w
            }
            loops.append(loop)
        }
        return loops.sorted { $0.count > $1.count }
    }

    /// The loop with a vertex nearest `point`, and that distance.
    public static func nearestLoop(_ loops: [[UInt32]], to point: SIMD3<Float>, positions: [SIMD3<Float>]) -> (index: Int, distance: Float)? {
        var best: (Int, Float)?
        for (i, loop) in loops.enumerated() {
            for v in loop where Int(v) < positions.count {
                let d = simd_distance(positions[Int(v)], point)
                if d < best?.1 ?? .infinity { best = (i, d) }
            }
        }
        return best
    }

    /// Adds or removes vertices (and their mirror images) from a pin set.
    public static func apply(_ vertices: [UInt32], to pins: inout Set<UInt32>, erase: Bool, mirror: [UInt32?]? = nil) {
        for v in vertices {
            let m = mirror.flatMap { Int(v) < $0.count ? $0[Int(v)] : nil }
            if erase { pins.remove(v); if let m { pins.remove(m) } } else { pins.insert(v); if let m { pins.insert(m) } }
        }
    }

    /// Axis-aligned bounds, or nil for no points.
    public static func bounds<S: Sequence>(_ points: S) -> (min: SIMD3<Float>, max: SIMD3<Float>)? where S.Element == SIMD3<Float> {
        var lo = SIMD3<Float>(repeating: .infinity), hi = SIMD3<Float>(repeating: -.infinity), any = false
        for p in points { lo = simd_min(lo, p); hi = simd_max(hi, p); any = true }
        return any ? (lo, hi) : nil
    }
}
