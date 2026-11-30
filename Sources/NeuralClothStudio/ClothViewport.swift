import AppKit
import CoreGraphics
import NeuralClothKit
import RealityKit
import SwiftUI

/// RealityKit viewport: body and garment as LowLevelMesh entities whose vertex buffers are
/// rewritten in place each frame (position, normal and a heat-map or pin coordinate per vertex),
/// lit by a procedural studio environment and grounded by contact shadows. Its own orbit camera
/// gives exact rays for CPU picking, which pin painting uses.
///
/// Mouse: drag orbits, Shift-drag pans, scroll or pinch zooms; on a trackpad two-finger scroll
/// orbits and Option-scroll pans. While painting pins, drag paints, Option-drag paints the
/// opposite way (erase while adding) and Command-drag orbits.
struct ClothViewport: View {
    @Environment(StudioModel.self) private var studio
    @Environment(ViewportState.self) private var injected: ViewportState?
    @State private var own = ViewportState()
    @State private var scene = ViewportScene()
    @State private var input = ViewportInputMonitor()
    @State private var dragMode: DragMode?
    @State private var lastDrag = CGSize.zero
    @State private var lastMagnification: CGFloat = 1
    private let explicitState: ViewportState?
    private let showsControls: Bool

    private enum DragMode { case orbit, pan, paint }

    /// `state` wins over one in the environment; with neither the viewport keeps its own.
    /// `showsControls` floats `ViewportControls` in the top trailing corner.
    init(state: ViewportState? = nil, showsControls: Bool = false) {
        explicitState = state
        self.showsControls = showsControls
    }

    private var state: ViewportState { explicitState ?? injected ?? own }

    var body: some View {
        let state = state
        GeometryReader { geo in
            RealityView { content in
                content.add(scene.root)
            } update: { _ in
                if let inputs = ViewportInputs(studio) { scene.update(inputs, state: state) }
            }
            .accessibilityLabel("Garment viewport")
            .gesture(drag(state, size: geo.size))
            .simultaneousGesture(magnify(state))
            .onContinuousHover(coordinateSpace: .local) { phase in
                switch phase {
                case .active(let point):
                    input.hovering = true
                    if state.isPainting, !state.isStroking {
                        state.hover(scene.localRay(state.camera.ray(at: SIMD2(Float(point.x), Float(point.y)), viewSize: Self.size(geo.size))), on: scene.paintSurface())
                    }
                case .ended:
                    input.hovering = false
                    if !state.isStroking { state.hover(nil, on: nil) }
                }
            }
            .onAppear {
                scene.attach(state)
                input.install { event in scroll(event, state: state, height: Float(geo.size.height)) }
            }
            .onChange(of: ObjectIdentifier(state)) { scene.attach(state) }
            .onDisappear { input.remove() }
            .task(id: state.turntable) { await spin(state) }
        }
        .overlay(alignment: .topTrailing) {
            if showsControls { ViewportControls(state: state).padding(18) }
        }
    }

    private static func size(_ s: CGSize) -> SIMD2<Float> { SIMD2(Float(s.width), Float(s.height)) }

    private func drag(_ state: ViewportState, size: CGSize) -> some Gesture {
        DragGesture(minimumDistance: 0, coordinateSpace: .local)
            .onChanged { value in
                if dragMode == nil {
                    let flags = NSEvent.modifierFlags
                    dragMode = flags.contains(.shift) ? .pan : (state.isPainting && !flags.contains(.command) ? .paint : .orbit)
                    lastDrag = .zero
                    if dragMode == .paint { state.beginStroke(pinned: studio.current?.project.pinned ?? [], invert: flags.contains(.option)) }
                }
                let delta = SIMD2(Float(value.translation.width - lastDrag.width), Float(value.translation.height - lastDrag.height))
                lastDrag = value.translation
                switch dragMode {
                case .orbit: state.camera.orbit(by: delta)
                case .pan: state.camera.pan(by: delta, viewHeightPoints: Float(size.height))
                case .paint:
                    guard let surface = scene.paintSurface() else { return }
                    let ray = scene.localRay(state.camera.ray(at: SIMD2(Float(value.location.x), Float(value.location.y)), viewSize: Self.size(size)))
                    if let hit = state.paint(ray, on: surface) {
                        state.cursor = .init(point: hit.point, normal: ViewportState.normal(at: hit, surface))
                    }
                case nil: break
                }
            }
            .onEnded { _ in
                if dragMode == .paint { state.endStroke(studio) }
                dragMode = nil
            }
    }

    private func magnify(_ state: ViewportState) -> some Gesture {
        MagnifyGesture()
            .onChanged { value in
                state.camera.zoom(by: Float(lastMagnification / max(value.magnification, 0.01)))
                lastMagnification = value.magnification
            }
            .onEnded { _ in lastMagnification = 1 }
    }

    /// Returns whether the event was used.
    private func scroll(_ event: NSEvent, state: ViewportState, height: Float) -> Bool {
        let d = SIMD2(Float(event.scrollingDeltaX), Float(event.scrollingDeltaY))
        guard d != .zero else { return false }
        let flags = event.modifierFlags
        if event.hasPreciseScrollingDeltas, !flags.contains(.command) {
            if flags.contains(.option) { state.camera.pan(by: d, viewHeightPoints: height) } else { state.camera.orbit(by: d) }
        } else {
            state.camera.zoom(by: exp(-d.y * (event.hasPreciseScrollingDeltas ? 0.01 : 0.08)))
        }
        return true
    }

    private func spin(_ state: ViewportState) async {
        var last = ContinuousClock.now
        while state.turntable, !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(16))
            let now = ContinuousClock.now
            let dt = Float((now - last) / .seconds(1))
            last = now
            state.camera.yaw = remainder(state.camera.yaw + state.turntableSpeed * min(dt, 0.1), 2 * .pi)
        }
    }
}

/// Scroll-wheel events while the pointer is over the viewport (SwiftUI has no scroll gesture for a
/// RealityView on macOS).
@MainActor
final class ViewportInputMonitor {
    var hovering = false
    private var monitor: Any?

    func install(_ handler: @escaping @MainActor (NSEvent) -> Bool) {
        guard monitor == nil else { return }
        monitor = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
            let used = MainActor.assumeIsolated { () -> Bool in
                guard let self, self.hovering else { return false }
                return handler(event)
            }
            return used ? nil : event
        }
    }

    func remove() {
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil
    }
}

/// What the scene shows from the studio, or from an offscreen capture that steps frames itself.
struct ViewportInputs {
    var document: StudioDocument
    var sequence: Int
    var frame: Int
    var neural: Bool
    var showBody: Bool
    var heatMap: HeatMap

    init(document: StudioDocument, sequence: Int, frame: Int, neural: Bool, showBody: Bool, heatMap: HeatMap) {
        self.document = document; self.sequence = sequence; self.frame = frame
        self.neural = neural; self.showBody = showBody; self.heatMap = heatMap
    }

    @MainActor init?(_ studio: StudioModel) {
        guard let doc = studio.current else { return nil }
        self.init(document: doc, sequence: studio.sequenceIndex, frame: studio.frame, neural: studio.showNeural,
                  showBody: studio.showBody, heatMap: studio.heatMap)
    }
}

@MainActor
final class ViewportScene {
    let root = Entity()
    let camera = Entity()
    private let stage = Entity()
    /// The selected garment and its body; in side-by-side compare, the right-hand figure.
    private let primary = Entity()
    /// Plain skinning for compare: the left-hand figure, or the ghost over the primary.
    private let secondary = Entity()
    private let cursor: ModelEntity
    private var bodyEntity: ModelEntity?, garmentEntity: ModelEntity?, wireEntity: ModelEntity?
    private var body2Entity: ModelEntity?, garment2Entity: ModelEntity?, floor: ModelEntity?
    private var bodyMesh: LowLevelMesh?, garmentMesh: LowLevelMesh?, wireMesh: LowLevelMesh?
    private var body2Mesh: LowLevelMesh?, garment2Mesh: LowLevelMesh?
    private let fabric: PhysicallyBasedMaterial, heat: PhysicallyBasedMaterial, pinned: PhysicallyBasedMaterial
    private let ghost: PhysicallyBasedMaterial, bodyMaterial: PhysicallyBasedMaterial
    private let wireLight: UnlitMaterial, wireDark: UnlitMaterial, brushAdd: UnlitMaterial, brushErase: UnlitMaterial
    private var documentID: UUID?, lastModel: NeuralClothModel?
    private var figure: (key: ClothProject, shape: Int?, model: NeuralClothModel?, value: ViewportBody)?
    private var recurrentState: [Float] = []
    private var lastPose: PoseKey?
    private var generation = 0
    private var posedBody: [SIMD3<Float>] = [], posedGarment: [SIMD3<Float>] = [], garmentNormals: [SIMD3<Float>] = []
    private var skinnedGarment: [SIMD3<Float>] = [], skinnedBody: [SIMD3<Float>] = []
    private var secondaryGeneration = -1, wireGeneration = -1
    private var drawn: DrawKey?
    private var garmentLook: GarmentLook?
    private var lastCamera: OrbitCamera?, lastCompare: ViewportState.CompareMode?, lastDisplay: ViewportState.GarmentDisplay?
    private var edges: [(a: Int, b: Int, rest: Float)] = []
    private var edgeRest: [SIMD3<Float>] = []
    private var baseRest: [SIMD3<Float>] = [], triangles: [SIMD3<UInt32>] = [], pinnedNow: [UInt32] = []
    private var figureWidth: Float = 0.5
    private var bodyVisible = true

    private struct PoseKey: Equatable { var sequence: Int, frame: Int, neural: Bool, shape: Int? }
    private struct DrawKey: Equatable { var generation: Int, heat: HeatMap, pins: Set<UInt32>? }
    private enum GarmentLook { case fabric, heat, pins }

    init() {
        root.addChild(stage)
        stage.addChild(primary); stage.addChild(secondary)
        secondary.isEnabled = false
        camera.components.set(PerspectiveCameraComponent(near: 0.01, far: 100, fieldOfViewInDegrees: 40))
        root.addChild(camera)
        let key = DirectionalLight()
        key.light.intensity = 2_400
        key.shadow = DirectionalLightComponent.Shadow(maximumDistance: 4, depthBias: 2)
        key.look(at: .zero, from: [0.9, 1.6, 1.2], relativeTo: nil)
        root.addChild(key)
        let rim = DirectionalLight()
        rim.light.intensity = 900
        rim.light.color = .init(red: 0.70, green: 0.80, blue: 1.0, alpha: 1)
        rim.look(at: .zero, from: [-1.0, 0.8, -1.2], relativeTo: nil)
        root.addChild(rim)
        if let environment = Self.studioEnvironment() {
            let ibl = Entity()
            ibl.components.set(ImageBasedLightComponent(source: .single(environment), intensityExponent: 0.4))
            root.addChild(ibl)
            stage.components.set(ImageBasedLightReceiverComponent(imageBasedLight: ibl))
        }

        var body = PhysicallyBasedMaterial()
        body.baseColor = .init(tint: .init(red: 0.80, green: 0.80, blue: 0.82, alpha: 1))
        body.roughness = 0.62
        body.faceCulling = .none
        bodyMaterial = body
        var cloth = PhysicallyBasedMaterial()
        cloth.baseColor = .init(tint: .init(red: 0.17, green: 0.36, blue: 0.86, alpha: 1))
        cloth.roughness = 0.88
        cloth.sheen = .init(tint: .init(red: 0.55, green: 0.70, blue: 1.0, alpha: 1))
        cloth.faceCulling = .none
        fabric = cloth
        var heatMaterial = PhysicallyBasedMaterial()
        if let ramp = Self.heatRamp() {
            heatMaterial.baseColor = .init(tint: .white, texture: .init(ramp))
            heatMaterial.emissiveColor = .init(color: .white, texture: .init(ramp))
            heatMaterial.emissiveIntensity = 0.35
        }
        heatMaterial.roughness = 0.8
        heatMaterial.faceCulling = .none
        heat = heatMaterial
        // The pin overlay keeps the fabric's own tint and sheen. Its strip is white where vertices are free, so free cloth
        // is tint x 1: exactly the plain fabric, whatever colour space the texture is sampled in (the strip used to
        // carry the fabric blue itself, which rendered paler than the tint). Pinned vertices are dark in the base and
        // glow pin orange.
        var pins = cloth
        if let t = Self.pinTextures() {
            pins.baseColor = .init(tint: cloth.baseColor.tint, texture: .init(t.base))
            pins.emissiveColor = .init(color: .white, texture: .init(t.emissive))
            pins.emissiveIntensity = 1
        }
        pinned = pins
        var ghostMaterial = PhysicallyBasedMaterial()
        ghostMaterial.baseColor = .init(tint: .init(red: 0.92, green: 0.94, blue: 1.0, alpha: 1))
        ghostMaterial.roughness = 0.7
        ghostMaterial.blending = .transparent(opacity: .init(floatLiteral: 0.32))
        ghostMaterial.faceCulling = .none
        ghost = ghostMaterial
        wireLight = UnlitMaterial(color: NSColor(white: 0.92, alpha: 1))
        wireDark = UnlitMaterial(color: NSColor(white: 0.05, alpha: 1))
        func brush(_ c: NSColor) -> UnlitMaterial {
            var m = UnlitMaterial(color: c); m.blending = .transparent(opacity: .init(floatLiteral: 0.35)); return m
        }
        brushAdd = brush(NSColor(red: 1.0, green: 0.56, blue: 0.12, alpha: 1))
        brushErase = brush(NSColor(red: 0.95, green: 0.20, blue: 0.25, alpha: 1))
        cursor = ModelEntity(mesh: .generateSphere(radius: 1), materials: [brushAdd])
        cursor.isEnabled = false
        primary.addChild(cursor)
    }

    /// Lets `ViewportState.frameAll()` and `frameSelection()` measure this scene.
    func attach(_ state: ViewportState) {
        state.bounds = { [weak self] target in self?.bounds(target) }
    }

    /// `camera` overrides the state's camera (an offscreen capture turning the view).
    func update(_ inputs: ViewportInputs, state: ViewportState, camera override: OrbitCamera? = nil, showCursor: Bool = true) {
        let doc = inputs.document
        guard doc.project.sequences.indices.contains(inputs.sequence) else { return }
        if doc.id != documentID { rebuild(doc); state.frameAll() }
        let shape = state.shapeIndex.flatMap { doc.project.shapes.indices.contains($0) ? $0 : nil }
        let (figure, figureChanged) = body(for: doc, shape: shape)
        let neural = inputs.neural && doc.model != nil
        let key = PoseKey(sequence: inputs.sequence, frame: inputs.frame, neural: neural, shape: shape)
        let modelChanged = doc.model != lastModel
        pinnedNow = doc.project.pinned

        // Pose only when playback, the garment mode, the model or the body changed: the camera and
        // the tools redraw without stepping the recurrent state.
        if key != lastPose || modelChanged || figureChanged {
            let continues = lastPose.map { $0.sequence == key.sequence && $0.frame + 1 == key.frame && $0.neural == neural && $0.shape == shape } ?? false
            if !continues || modelChanged || figureChanged { recurrentState = [] }
            let posed = figure.pose(sequence: inputs.sequence, frame: inputs.frame, model: neural ? doc.model : nil, state: &recurrentState)
            posedBody = posed.body; posedGarment = posed.garment
            garmentNormals = Kinematics.vertexNormals(posedGarment, triangles: triangles)
            if figure.project.garment.vertices != edgeRest { measureEdges(figure.project.garment.vertices) }
            write(posedBody, normals: nil, triangles: doc.project.body.triangles, u: nil, into: bodyMesh)
            lastPose = key; lastModel = doc.model; generation += 1
        }

        // Garment colour: the heat map, the pins (tinted through the u coordinate) or plain fabric.
        let heatShown = inputs.heatMap != .off && !state.isPainting
        let pinsShown = !heatShown && (state.isPainting || state.showPins)
        let pins: Set<UInt32>? = pinsShown ? (state.pendingPins ?? Set(doc.project.pinned)) : nil
        let draw = DrawKey(generation: generation, heat: heatShown ? inputs.heatMap : .off, pins: pins)
        if draw != drawn {
            var u: [Float]?
            if heatShown {
                u = heatMap(inputs.heatMap, doc: doc).map { 0.004 + 0.992 * $0 }
            } else if let pins, !pins.isEmpty {
                var flags = [Float](repeating: 0.25, count: posedGarment.count)
                for v in pins where Int(v) < flags.count { flags[Int(v)] = 0.75 }
                u = flags
            }
            write(posedGarment, normals: garmentNormals, triangles: triangles, u: u, into: garmentMesh)
            drawn = draw
        }
        let look: GarmentLook = heatShown ? .heat : (pins?.isEmpty == false ? .pins : .fabric)
        if look != garmentLook {
            garmentEntity?.model?.materials = [look == .heat ? heat : (look == .pins ? pinned : fabric)]
            garmentLook = look
        }

        updateWire(state.display, doc: doc)
        updateCompare(state.compare, figure: figure, doc: doc, showBody: inputs.showBody)
        bodyEntity?.isEnabled = inputs.showBody
        bodyVisible = inputs.showBody

        if showCursor, state.isPainting, let c = state.cursor {
            cursor.isEnabled = true
            cursor.position = c.point
            cursor.scale = .init(repeating: state.pinTool == .brush ? state.brushRadius : 0.004)
            cursor.model?.materials = [state.erase ? brushErase : brushAdd]
        } else {
            cursor.isEnabled = false
        }
        apply(override ?? state.camera)
    }

    // MARK: Picking and framing

    /// The posed primary garment in its model space (nil before the first frame).
    func paintSurface() -> ViewportState.PaintSurface? {
        guard !posedGarment.isEmpty, garmentNormals.count == posedGarment.count else { return nil }
        return .init(positions: posedGarment, normals: garmentNormals, rest: baseRest, triangles: triangles)
    }

    /// A world-space ray in the primary garment's model space.
    func localRay(_ ray: ViewportRay) -> ViewportRay {
        let o = primary.convert(position: ray.origin, from: nil)
        let d = primary.convert(position: ray.origin + ray.direction, from: nil) - o
        return ViewportRay(origin: o, direction: simd_length_squared(d) > 0 ? simd_normalize(d) : ray.direction)
    }

    /// World-space bounds of the visible figures, or of the pinned vertices (nil when none are pinned).
    func bounds(_ target: ViewportState.FrameTarget) -> (min: SIMD3<Float>, max: SIMD3<Float>)? {
        var corners: [SIMD3<Float>] = []
        func add(_ points: [SIMD3<Float>], _ entity: Entity) {
            guard let b = ViewportGeometry.bounds(points) else { return }
            for i in 0..<8 {
                let p = SIMD3(i & 1 == 0 ? b.min.x : b.max.x, i & 2 == 0 ? b.min.y : b.max.y, i & 4 == 0 ? b.min.z : b.max.z)
                corners.append(entity.convert(position: p, to: nil))
            }
        }
        switch target {
        case .selection:
            add(pinnedNow.compactMap { Int($0) < posedGarment.count ? posedGarment[Int($0)] : nil }, primary)
        case .all:
            add(posedGarment, primary)
            if bodyVisible { add(posedBody, primary) }
            if secondary.isEnabled, lastCompare == .sideBySide {
                add(skinnedGarment, secondary)
                if bodyVisible { add(skinnedBody, secondary) }
            }
        }
        return ViewportGeometry.bounds(corners)
    }

    // MARK: Building

    private func rebuild(_ doc: StudioDocument) {
        for e in [bodyEntity, garmentEntity, wireEntity, body2Entity, garment2Entity, floor] { e?.removeFromParent() }
        wireEntity = nil; wireMesh = nil; body2Entity = nil; garment2Entity = nil; body2Mesh = nil; garment2Mesh = nil; floor = nil
        documentID = doc.id; recurrentState = []; lastPose = nil; figure = nil; drawn = nil; garmentLook = nil
        secondaryGeneration = -1; wireGeneration = -1; lastCompare = nil; lastDisplay = nil; edgeRest = []
        secondary.isEnabled = false; primary.position = .zero
        baseRest = doc.project.garment.vertices; triangles = doc.project.garment.triangles

        (bodyEntity, bodyMesh) = makeEntity(vertices: doc.project.body.vertices.count, triangles: doc.project.body.triangles, material: bodyMaterial)
        (garmentEntity, garmentMesh) = makeEntity(vertices: doc.project.garment.vertices.count, triangles: triangles, material: fabric)
        for e in [bodyEntity, garmentEntity].compactMap({ $0 }) {
            e.components.set(GroundingShadowComponent(castsShadow: true))
            primary.addChild(e)
        }

        // Frame the garment; ground a full figure on a floor disc.
        let g = ViewportGeometry.bounds(doc.project.garment.vertices) ?? (.zero, .zero)
        let b = ViewportGeometry.bounds(doc.project.body.vertices) ?? g
        figureWidth = max(g.max.x - g.min.x, b.max.x - b.min.x, 0.1)
        let scale = 0.8 / max(simd_length(g.max - g.min), 0.05)
        stage.scale = .init(repeating: scale)
        stage.position = -(g.min + g.max) / 2 * scale
        if b.max.y - b.min.y > 0.8 {
            let disc = ModelEntity(mesh: .generateCylinder(height: 0.002, radius: 0.32 * max(b.max.x - b.min.x, b.max.z - b.min.z, 0.6)),
                                   materials: [{ var m = PhysicallyBasedMaterial(); m.baseColor = .init(tint: .init(red: 0.08, green: 0.09, blue: 0.11, alpha: 1)); m.roughness = 1.0; return m }()])
            disc.position = [(b.min.x + b.max.x) / 2, b.min.y - 0.002, (b.min.z + b.max.z) / 2]
            disc.components.set(GroundingShadowComponent(castsShadow: false, receivesShadow: true))
            stage.addChild(disc)
            floor = disc
        }
    }

    /// The body (own or shaped) for the document, rebuilt when the project's geometry, the shape or the model changes.
    private func body(for doc: StudioDocument, shape: Int?) -> (ViewportBody, changed: Bool) {
        var key = doc.project; key.pinned = []
        if let f = figure, f.shape == shape, f.model == doc.model, f.key == key { return (f.value, false) }
        let value = ViewportBody(doc.project, shape: shape, model: doc.model)
        figure = (key, shape, doc.model, value)
        return (value, true)
    }

    /// Rest edge lengths for the stretch map, on the garment as shaped.
    private func measureEdges(_ rest: [SIMD3<Float>]) {
        var seen = Set<SIMD2<UInt32>>()
        edges = []
        for t in triangles {
            for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
                guard seen.insert(SIMD2(min(a, b), max(a, b))).inserted else { continue }
                edges.append((Int(a), Int(b), max(simd_distance(rest[Int(a)], rest[Int(b)]), 1e-6)))
            }
        }
        edgeRest = rest
    }

    private func updateWire(_ display: ViewportState.GarmentDisplay, doc: StudioDocument) {
        garmentEntity?.isEnabled = display != .wireframe
        guard display != .shaded else {
            wireEntity?.isEnabled = false; lastDisplay = display
            return
        }
        if wireEntity == nil {
            if edges.isEmpty { measureEdges(baseRest) }
            (wireEntity, wireMesh) = makeWireEntity(vertices: baseRest.count, edges: edges.map { SIMD2(UInt32($0.a), UInt32($0.b)) })
            if let wireEntity { primary.addChild(wireEntity) }
            wireGeneration = -1; lastDisplay = nil
        }
        wireEntity?.isEnabled = true
        if display != lastDisplay { wireEntity?.model?.materials = [display == .wireframe ? wireLight : wireDark] }
        if wireGeneration != generation, let wireMesh, garmentNormals.count == posedGarment.count {
            // Lift the lines off the surface a little so the shaded garment does not hide them.
            let lift: Float = 0.0006
            let positions = posedGarment, normals = garmentNormals
            wireMesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
                let f = raw.bindMemory(to: Float.self)
                for (v, p) in positions.enumerated() {
                    let q = p + lift * normals[v]
                    f[3 * v] = q.x; f[3 * v + 1] = q.y; f[3 * v + 2] = q.z
                }
            }
            wireGeneration = generation
        }
        lastDisplay = display
    }

    private func updateCompare(_ mode: ViewportState.CompareMode, figure: ViewportBody, doc: StudioDocument, showBody: Bool) {
        guard mode != .off else {
            if lastCompare != .off {
                secondary.isEnabled = false; primary.position = .zero; floor?.scale = .one
                lastCompare = .off
            }
            return
        }
        if garment2Entity == nil {
            (body2Entity, body2Mesh) = makeEntity(vertices: doc.project.body.vertices.count, triangles: doc.project.body.triangles, material: bodyMaterial)
            (garment2Entity, garment2Mesh) = makeEntity(vertices: baseRest.count, triangles: triangles, material: fabric)
            body2Entity?.components.set(GroundingShadowComponent(castsShadow: true))
            for e in [body2Entity, garment2Entity].compactMap({ $0 }) { secondary.addChild(e) }
            secondaryGeneration = -1; lastCompare = nil
        }
        if secondaryGeneration != generation, let pose = lastPose {
            // The primary is neural when a model is shown; otherwise both figures are plain skinning.
            if pose.neural {
                var none: [Float] = []
                let s = figure.pose(sequence: pose.sequence, frame: pose.frame, model: nil, state: &none)
                skinnedBody = s.body; skinnedGarment = s.garment
            } else {
                skinnedBody = posedBody; skinnedGarment = posedGarment
            }
            write(skinnedGarment, normals: nil, triangles: triangles, u: nil, into: garment2Mesh)
            write(skinnedBody, normals: nil, triangles: doc.project.body.triangles, u: nil, into: body2Mesh)
            secondaryGeneration = generation
        }
        body2Entity?.isEnabled = mode == .sideBySide && showBody
        if mode != lastCompare {
            secondary.isEnabled = true
            let dx = mode == .sideBySide ? 0.6 * figureWidth : 0
            primary.position = [dx, 0, 0]; secondary.position = [-dx, 0, 0]
            floor?.scale = mode == .sideBySide ? [2.2, 1, 1] : .one
            garment2Entity?.model?.materials = [mode == .ghost ? ghost : fabric]
            if mode == .ghost {
                garment2Entity?.components.remove(GroundingShadowComponent.self)
            } else {
                garment2Entity?.components.set(GroundingShadowComponent(castsShadow: true))
            }
            lastCompare = mode
        }
    }

    private func apply(_ c: OrbitCamera) {
        guard c != lastCamera else { return }
        camera.transform = Transform(matrix: c.transform)
        if c.orthographic {
            var o = OrthographicCameraComponent()
            o.near = 0.01; o.far = 100; o.scale = c.viewHeight; o.scaleDirection = .vertical
            camera.components.remove(PerspectiveCameraComponent.self)
            camera.components.set(o)
        } else {
            camera.components.remove(OrthographicCameraComponent.self)
            camera.components.set(PerspectiveCameraComponent(near: 0.01, far: 100, fieldOfViewInDegrees: c.fieldOfView))
        }
        lastCamera = c
    }

    /// Per-vertex heat in [0, 1]: edge stretch or compression up to 15 %, or depth below the
    /// collision margin into the body up to 2 cm.
    private func heatMap(_ mode: HeatMap, doc: StudioDocument) -> [Float] {
        let garment = posedGarment, body = posedBody
        switch mode {
        case .off:
            return []
        case .stretch:
            var v = [Float](repeating: 0, count: garment.count)
            for e in edges {
                let s = abs(simd_distance(garment[e.a], garment[e.b]) / e.rest - 1)
                v[e.a] = max(v[e.a], s); v[e.b] = max(v[e.b], s)
            }
            return v.map { min($0 / 0.15, 1) }
        case .penetration:
            let normals = Kinematics.vertexNormals(body, triangles: doc.project.body.triangles)
            let grid = NearestPointGrid(points: body, cellSize: 0.02)
            let margin = doc.project.material.collisionMargin
            return garment.map { p in
                let n = grid.nearest(to: p)
                let depth = margin - simd_dot(p - body[n], normals[n])
                return min(max(depth / 0.02, 0), 1)
            }
        }
    }

    private func makeEntity(vertices: Int, triangles: [SIMD3<UInt32>], material: PhysicallyBasedMaterial) -> (ModelEntity?, LowLevelMesh?) {
        var descriptor = LowLevelMesh.Descriptor()
        descriptor.vertexAttributes = [.init(semantic: .position, format: .float3, offset: 0),
                                       .init(semantic: .normal, format: .float3, offset: 12),
                                       .init(semantic: .uv0, format: .float2, offset: 24)]
        descriptor.vertexLayouts = [.init(bufferIndex: 0, bufferStride: 32)]
        descriptor.vertexCapacity = vertices
        descriptor.indexCapacity = triangles.count * 3
        descriptor.indexType = .uint32
        guard let mesh = try? LowLevelMesh(descriptor: descriptor) else { return (nil, nil) }
        mesh.withUnsafeMutableIndices { raw in
            let out = raw.bindMemory(to: UInt32.self)
            for (i, t) in triangles.enumerated() { out[3 * i] = t.x; out[3 * i + 1] = t.y; out[3 * i + 2] = t.z }
        }
        mesh.parts.replaceAll([LowLevelMesh.Part(indexCount: triangles.count * 3, topology: .triangle,
                                                 bounds: BoundingBox(min: [-3, -3, -3], max: [3, 3, 3]))])
        guard let resource = try? MeshResource(from: mesh) else { return (nil, nil) }
        return (ModelEntity(mesh: resource, materials: [material]), mesh)
    }

    /// Garment edges as a line-topology mesh (positions only).
    private func makeWireEntity(vertices: Int, edges: [SIMD2<UInt32>]) -> (ModelEntity?, LowLevelMesh?) {
        var descriptor = LowLevelMesh.Descriptor()
        descriptor.vertexAttributes = [.init(semantic: .position, format: .float3, offset: 0)]
        descriptor.vertexLayouts = [.init(bufferIndex: 0, bufferStride: 12)]
        descriptor.vertexCapacity = vertices
        descriptor.indexCapacity = edges.count * 2
        descriptor.indexType = .uint32
        guard let mesh = try? LowLevelMesh(descriptor: descriptor) else { return (nil, nil) }
        mesh.withUnsafeMutableIndices { raw in
            let out = raw.bindMemory(to: UInt32.self)
            for (i, e) in edges.enumerated() { out[2 * i] = e.x; out[2 * i + 1] = e.y }
        }
        mesh.parts.replaceAll([LowLevelMesh.Part(indexCount: edges.count * 2, topology: .line,
                                                 bounds: BoundingBox(min: [-3, -3, -3], max: [3, 3, 3]))])
        guard let resource = try? MeshResource(from: mesh) else { return (nil, nil) }
        return (ModelEntity(mesh: resource, materials: [wireDark]), mesh)
    }

    /// Writes positions, normals (computed when nil) and a texture u per vertex (0 when nil).
    private func write(_ positions: [SIMD3<Float>], normals: [SIMD3<Float>]?, triangles: [SIMD3<UInt32>], u: [Float]?, into mesh: LowLevelMesh?) {
        guard let mesh, !positions.isEmpty else { return }
        let normals = normals ?? Kinematics.vertexNormals(positions, triangles: triangles)
        let u = u?.count == positions.count ? u : nil
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
            let f = raw.bindMemory(to: Float.self)
            for (v, p) in positions.enumerated() {
                let n = normals[v], b = 8 * v
                f[b] = p.x; f[b + 1] = p.y; f[b + 2] = p.z; f[b + 3] = n.x; f[b + 4] = n.y; f[b + 5] = n.z
                f[b + 6] = u?[v] ?? 0.004; f[b + 7] = 0.5
            }
        }
    }

    /// A soft studio: bright cool sky, warm horizon band, two soft boxes and a dark floor.
    static func studioEnvironment() -> EnvironmentResource? {
        let w = 256, h = 128
        var pixels = [UInt8](repeating: 255, count: w * h * 4)
        for y in 0..<h {
            let v = Float(y) / Float(h - 1)                       // 0 top, 1 bottom
            for x in 0..<w {
                let u = Float(x) / Float(w)
                var c: SIMD3<Float>
                if v < 0.5 {
                    let t = v / 0.5
                    c = simd_mix(SIMD3(0.92, 0.95, 1.0), SIMD3(0.55, 0.52, 0.50), SIMD3(repeating: t * t))
                } else {
                    c = simd_mix(SIMD3(0.30, 0.28, 0.27), SIMD3(0.06, 0.06, 0.07), SIMD3(repeating: min((v - 0.5) / 0.2, 1)))
                }
                for (cu, cv, power) in [(Float(0.15), Float(0.25), Float(2.2)), (0.62, 0.32, 1.1)] {
                    let du = min(abs(u - cu), 1 - abs(u - cu)), dv = v - cv
                    c += SIMD3(repeating: power * exp(-(du * du / 0.004 + dv * dv / 0.006)))
                }
                let o = 4 * (y * w + x)
                pixels[o] = UInt8(min(c.x, 1) * 255); pixels[o + 1] = UInt8(min(c.y, 1) * 255); pixels[o + 2] = UInt8(min(c.z, 1) * 255)
            }
        }
        guard let image = makeImage(pixels, width: w, height: h) else { return nil }
        return try? EnvironmentResource(equirectangular: image)
    }

    /// Blue (none) through teal and yellow to red (most), sampled along u.
    static func heatRamp() -> TextureResource? {
        let stops: [SIMD3<Float>] = [[0.12, 0.25, 0.62], [0.09, 0.62, 0.66], [0.95, 0.82, 0.25], [0.92, 0.33, 0.24]]
        return strip(256) { x in
            let t = Float(x) / 255 * Float(stops.count - 1)
            let i = min(Int(t), stops.count - 2), f = t - Float(i)
            return simd_mix(stops[i], stops[i + 1], SIMD3(repeating: f))
        }
    }

    /// White (the fabric tint shows through) on the left half of u, dark under a pin-orange glow on the right: a vertex
    /// at u 0.25 is free, at 0.75 pinned.
    static func pinTextures() -> (base: TextureResource, emissive: TextureResource)? {
        let pin = SIMD3<Float>(1.0, 0.56, 0.12)
        guard let base = strip(256, { $0 < 128 ? SIMD3(repeating: 1) : SIMD3(repeating: 0.08) }),
              let glow = strip(256, { $0 < 128 ? .zero : pin * 0.85 }) else { return nil }
        return (base, glow)
    }

    private static func strip(_ w: Int, _ color: (Int) -> SIMD3<Float>) -> TextureResource? {
        var pixels = [UInt8](repeating: 255, count: w * 4 * 4)
        for x in 0..<w {
            let c = simd_clamp(color(x), SIMD3<Float>(repeating: 0), SIMD3<Float>(repeating: 1))
            for row in 0..<4 {
                let o = 4 * (row * w + x)
                pixels[o] = UInt8(c.x * 255); pixels[o + 1] = UInt8(c.y * 255); pixels[o + 2] = UInt8(c.z * 255)
            }
        }
        guard let image = makeImage(pixels, width: w, height: 4) else { return nil }
        return try? TextureResource(image: image, options: .init(semantic: .color, mipmapsMode: .none))
    }

    private static func makeImage(_ pixels: [UInt8], width: Int, height: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * width,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
