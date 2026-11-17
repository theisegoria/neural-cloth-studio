import NeuralClothKit
import Observation
import simd

/// Everything the viewport shows beyond the studio's playback state: the camera, display and
/// compare modes, the body shape and the pin-painting tools. `ClothViewport` makes its own unless
/// one is passed in or put in the environment (`.environment(viewportState)`), which lets the
/// toolbar, menus and `ViewportControls` share it.
@MainActor @Observable
final class ViewportState {
    enum CameraPreset: String, CaseIterable, Identifiable {
        case front, back, left, right, threeQuarter, top
        var id: Self { self }
        var title: String { self == .threeQuarter ? "Three-Quarter" : rawValue.capitalized }
        var symbol: String {
            switch self {
            case .front: "person.fill"
            case .back: "person.fill.turn.down"
            case .left: "arrow.left.to.line"
            case .right: "arrow.right.to.line"
            case .threeQuarter: "rotate.3d"
            case .top: "arrow.down.to.line"
            }
        }
        /// Yaw and pitch. The character faces +Z, so its left side is +X and its right side -X.
        var angles: (yaw: Float, pitch: Float) {
            switch self {
            case .front: (0, 0.05)
            case .back: (.pi, 0.05)
            case .left: (.pi / 2, 0.05)
            case .right: (-.pi / 2, 0.05)
            case .threeQuarter: (.pi / 4, 0.25)
            case .top: (0, OrbitCamera.pitchLimit)
            }
        }
    }

    enum GarmentDisplay: String, CaseIterable, Identifiable {
        case shaded, wireframe, shadedWireframe
        var id: Self { self }
        var title: String { ["shaded": "Shaded", "wireframe": "Wireframe", "shadedWireframe": "Shaded Wireframe"][rawValue]! }
        var symbol: String { ["shaded": "cube.fill", "wireframe": "cube", "shadedWireframe": "cube.transparent"][rawValue]! }
    }

    enum CompareMode: String, CaseIterable, Identifiable {
        case off, sideBySide, ghost
        var id: Self { self }
        var title: String { ["off": "Single", "sideBySide": "Side by Side", "ghost": "Ghost"][rawValue]! }
        var symbol: String { ["off": "square", "sideBySide": "rectangle.split.2x1", "ghost": "square.on.square.dashed"][rawValue]! }
    }

    enum PinTool: String, CaseIterable, Identifiable {
        case brush, loop
        var id: Self { self }
        var title: String { self == .brush ? "Brush" : "Edge Loop" }
        var symbol: String { self == .brush ? "paintbrush.pointed" : "circle.dashed" }
    }

    /// Where the brush sits on the garment, in the garment's model space.
    struct BrushCursor: Equatable {
        var point: SIMD3<Float>
        var normal: SIMD3<Float>
    }

    enum FrameTarget { case all, selection }

    // Camera.
    var camera = OrbitCamera()
    var turntable = false
    /// Turntable speed in radians per second.
    var turntableSpeed: Float = 0.6
    // Display.
    var display = GarmentDisplay.shaded
    /// Side by side: plain skinning on the left, the selected garment (neural when trained) on the right.
    /// Ghost: plain skinning drawn translucent over it.
    var compare = CompareMode.off
    /// Index into `project.shapes`; nil shows the project's own body.
    var shapeIndex: Int?
    // Pin painting.
    var isPainting = false { didSet { if !isPainting { cursor = nil } } }
    var pinTool = PinTool.brush
    var erase = false
    /// Brush radius in metres, in the garment's own units.
    var brushRadius: Float = 0.02
    static let brushRadiusRange: ClosedRange<Float> = 0.002...0.2
    /// Also paint each vertex's mirror image across x = 0.
    var mirrorX = false
    /// Tint pinned vertices while not painting (only with the heat map off).
    var showPins = true
    /// The pin set while a stroke is under way; committed to the project when the stroke ends.
    var pendingPins: Set<UInt32>?
    var cursor: BrushCursor?

    /// Supplied by the viewport: world-space bounds of the whole scene or of the selection (the pins).
    @ObservationIgnored var bounds: (@MainActor (FrameTarget) -> (min: SIMD3<Float>, max: SIMD3<Float>)?)?
    @ObservationIgnored var strokeErase = false
    @ObservationIgnored private var mirrorCache: (key: [SIMD3<Float>], map: [UInt32?])?
    @ObservationIgnored private var loopCache: (key: [SIMD3<UInt32>], loops: [[UInt32]])?

    init() {}

    // MARK: Camera

    func apply(_ preset: CameraPreset) {
        let a = preset.angles
        camera.yaw = a.yaw; camera.pitch = a.pitch
    }

    /// Frames the garment and body (and the second figure when comparing side by side).
    func frameAll() { frame(.all) }

    /// Frames the pinned vertices, or everything when nothing is pinned.
    func frameSelection() { frame(.selection) }

    private func frame(_ target: FrameTarget) {
        guard let box = bounds?(target) ?? (target == .selection ? bounds?(.all) : nil) else { return }
        camera.frame(min: box.min, max: box.max)
    }

    func resetCamera() {
        let ortho = camera.orthographic
        camera = OrbitCamera(); camera.orthographic = ortho
        frameAll()
    }

    // MARK: Pins

    /// The mirror map of a rest garment, cached. Vertices pair within 0.5 % of the garment's size (at least 1 mm).
    func mirrorMap(rest: [SIMD3<Float>]) -> [UInt32?] {
        if let c = mirrorCache, c.key == rest { return c.map }
        let size = ViewportGeometry.bounds(rest).map { simd_length($0.max - $0.min) } ?? 1
        let map = ViewportGeometry.mirrorMap(rest, tolerance: max(0.005 * size, 0.001))
        mirrorCache = (rest, map)
        return map
    }

    func boundaryLoops(triangles: [SIMD3<UInt32>]) -> [[UInt32]] {
        if let c = loopCache, c.key == triangles { return c.loops }
        let loops = ViewportGeometry.boundaryLoops(triangles: triangles)
        loopCache = (triangles, loops)
        return loops
    }

    func clearPins(_ studio: StudioModel) {
        pendingPins = nil
        studio.update { $0.pinned = [] }
    }
}
