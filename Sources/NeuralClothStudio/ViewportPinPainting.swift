import NeuralClothKit
import simd

/// Pin painting: a stroke edits `pendingPins` (which the viewport draws) and commits to the
/// project once when it ends, so one stroke is one edit.
extension ViewportState {
    /// The posed garment a stroke paints on, in the garment's model space.
    struct PaintSurface {
        var positions: [SIMD3<Float>]
        var normals: [SIMD3<Float>]
        /// Rest positions (for the mirror map) and triangles (for picking and edge loops).
        var rest: [SIMD3<Float>]
        var triangles: [SIMD3<UInt32>]
    }

    var isStroking: Bool { pendingPins != nil }

    /// Starts a stroke from the project's pins. `invert` (the Option key) swaps add and erase.
    func beginStroke(pinned: [UInt32], invert: Bool = false) {
        pendingPins = Set(pinned)
        strokeErase = erase != invert
    }

    /// Applies the brush or the edge-loop tool where the ray meets the garment; returns the hit.
    @discardableResult
    func paint(_ ray: ViewportRay, on surface: PaintSurface) -> ViewportHit? {
        guard let hit = ViewportGeometry.pick(ray, positions: surface.positions, triangles: surface.triangles) else { return nil }
        guard var pins = pendingPins else { return hit }
        let mirror = mirrorX ? mirrorMap(rest: surface.rest) : nil
        var vertices: [UInt32]
        switch pinTool {
        case .brush:
            let n = Self.normal(at: hit, surface)
            vertices = ViewportGeometry.vertices(within: brushRadius, of: hit.point, positions: surface.positions, normals: surface.normals, facing: n)
            if vertices.isEmpty { vertices = [ViewportGeometry.nearestCorner(hit, triangles: surface.triangles)] }
        case .loop:
            let loops = boundaryLoops(triangles: surface.triangles)
            guard let near = ViewportGeometry.nearestLoop(loops, to: hit.point, positions: surface.positions) else { return hit }
            vertices = loops[near.index]
        }
        ViewportGeometry.apply(vertices, to: &pins, erase: strokeErase, mirror: mirror)
        if pins != pendingPins { pendingPins = pins }
        return hit
    }

    /// Commits the stroke as one project edit.
    func endStroke(_ studio: StudioModel) {
        guard let pins = pendingPins else { return }
        pendingPins = nil
        let sorted = pins.sorted()
        if sorted != studio.current?.project.pinned { studio.update { $0.pinned = sorted } }
    }

    func cancelStroke() { pendingPins = nil }

    /// Places the brush cursor under a ray (nil when it misses the garment).
    func hover(_ ray: ViewportRay?, on surface: PaintSurface?) {
        guard let ray, let surface, let hit = ViewportGeometry.pick(ray, positions: surface.positions, triangles: surface.triangles) else {
            if cursor != nil { cursor = nil }
            return
        }
        let c = BrushCursor(point: hit.point, normal: Self.normal(at: hit, surface))
        if c != cursor { cursor = c }
    }

    /// Pins (or with `erase`, unpins) every open edge loop: hems, cuffs, collars and waistbands at once.
    func pinAllBoundaryLoops(_ studio: StudioModel) {
        guard let doc = studio.current else { return }
        var pins = Set(doc.project.pinned)
        ViewportGeometry.apply(boundaryLoops(triangles: doc.project.garment.triangles).flatMap { $0 }, to: &pins, erase: erase)
        let sorted = pins.sorted()
        if sorted != doc.project.pinned { studio.update { $0.pinned = sorted } }
    }

    static func normal(at hit: ViewportHit, _ s: PaintSurface) -> SIMD3<Float> {
        let t = s.triangles[hit.triangle], w = hit.barycentric
        guard Int(max(t.x, t.y, t.z)) < s.normals.count else { return [0, 0, 1] }
        let n = w.x * s.normals[Int(t.x)] + w.y * s.normals[Int(t.y)] + w.z * s.normals[Int(t.z)]
        return simd_length_squared(n) > 1e-12 ? simd_normalize(n) : [0, 0, 1]
    }
}
