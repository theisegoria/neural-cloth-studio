import CoreGraphics
import NeuralClothKit
import RealityKit
import SwiftUI

/// RealityKit viewport: body and garment as LowLevelMesh entities whose vertex buffers are
/// rewritten in place each frame (position, normal and a heat-map coordinate per vertex),
/// lit by a procedural studio environment and grounded by contact shadows.
struct ClothViewport: View {
    @Environment(StudioModel.self) private var studio
    @State private var scene = ViewportScene()

    var body: some View {
        RealityView { content in
            content.add(scene.root)
        } update: { _ in
            scene.update(studio)
        }
        .realityViewCameraControls(.orbit)
        .accessibilityLabel("Garment viewport")
    }
}

@MainActor
final class ViewportScene {
    let root = Entity()
    private let stage = Entity()
    private var bodyEntity: ModelEntity?, garmentEntity: ModelEntity?, floor: ModelEntity?
    private var bodyMesh: LowLevelMesh?, garmentMesh: LowLevelMesh?
    private var fabric: PhysicallyBasedMaterial?, heat: PhysicallyBasedMaterial?
    private var documentID: UUID?, modelID: NeuralClothModel?
    private var recurrentState: [Float] = []
    private var lastFrame = -1, lastSequence = -1, lastNeural = false, lastHeat = HeatMap.off
    private var edges: [(a: Int, b: Int, rest: Float)] = []

    init() {
        root.addChild(stage)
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
    }

    func update(_ studio: StudioModel) {
        guard let doc = studio.current, doc.project.sequences.indices.contains(studio.sequenceIndex) else { return }
        if doc.id != documentID { rebuild(doc) }
        let neural = studio.showNeural && doc.model != nil
        // Restart the recurrent state when playback jumps, the model changes or the garment mode changes.
        if studio.frame != lastFrame + 1 || studio.sequenceIndex != lastSequence || neural != lastNeural || doc.model != modelID { recurrentState = [] }
        let posed = PosedFrame.evaluate(doc, sequence: studio.sequenceIndex, frame: studio.frame, neural: neural, state: &recurrentState)
        let heatValues = heatMap(studio.heatMap, garment: posed.garment, body: posed.body, doc: doc)
        write(posed.body, triangles: doc.project.body.triangles, heat: nil, into: bodyMesh)
        write(posed.garment, triangles: doc.project.garment.triangles, heat: heatValues, into: garmentMesh)
        if studio.heatMap != lastHeat {
            if let material = studio.heatMap == .off ? fabric : heat { garmentEntity?.model?.materials = [material] }
        }
        bodyEntity?.isEnabled = studio.showBody
        lastFrame = studio.frame; lastSequence = studio.sequenceIndex; lastNeural = neural; lastHeat = studio.heatMap; modelID = doc.model
    }

    private func rebuild(_ doc: StudioDocument) {
        for e in [bodyEntity, garmentEntity, floor] { e?.removeFromParent() }
        floor = nil
        documentID = doc.id; recurrentState = []; lastFrame = -1; lastHeat = .off
        var body = PhysicallyBasedMaterial()
        body.baseColor = .init(tint: .init(red: 0.80, green: 0.80, blue: 0.82, alpha: 1))
        body.roughness = 0.62
        body.faceCulling = .none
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

        (bodyEntity, bodyMesh) = makeEntity(vertices: doc.project.body.vertices.count, triangles: doc.project.body.triangles, material: body)
        (garmentEntity, garmentMesh) = makeEntity(vertices: doc.project.garment.vertices.count, triangles: doc.project.garment.triangles, material: cloth)
        for e in [bodyEntity, garmentEntity].compactMap({ $0 }) {
            e.components.set(GroundingShadowComponent(castsShadow: true))
            stage.addChild(e)
        }

        // Rest edge lengths for the stretch map.
        var seen = Set<SIMD2<UInt32>>()
        edges = []
        let rest = doc.project.garment.vertices
        for t in doc.project.garment.triangles {
            for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
                guard seen.insert(SIMD2(min(a, b), max(a, b))).inserted else { continue }
                edges.append((Int(a), Int(b), max(simd_distance(rest[Int(a)], rest[Int(b)]), 1e-6)))
            }
        }

        // Frame the garment; ground a full figure on a floor disc.
        func bounds(_ p: [SIMD3<Float>]) -> (SIMD3<Float>, SIMD3<Float>) {
            p.reduce(into: (SIMD3<Float>(repeating: .infinity), SIMD3<Float>(repeating: -.infinity))) { $0.0 = simd_min($0.0, $1); $0.1 = simd_max($0.1, $1) }
        }
        let g = bounds(doc.project.garment.vertices), b = bounds(doc.project.body.vertices)
        let scale = 0.8 / max(simd_length(g.1 - g.0), 0.05)
        stage.scale = .init(repeating: scale)
        stage.position = -(g.0 + g.1) / 2 * scale
        if b.1.y - b.0.y > 0.8 {
            let disc = ModelEntity(mesh: .generateCylinder(height: 0.002, radius: 0.32 * max(b.1.x - b.0.x, b.1.z - b.0.z, 0.6)),
                                   materials: [{ var m = PhysicallyBasedMaterial(); m.baseColor = .init(tint: .init(red: 0.08, green: 0.09, blue: 0.11, alpha: 1)); m.roughness = 1.0; return m }()])
            disc.position = [(b.0.x + b.1.x) / 2, b.0.y - 0.002, (b.0.z + b.1.z) / 2]
            disc.components.set(GroundingShadowComponent(castsShadow: false, receivesShadow: true))
            stage.addChild(disc)
            floor = disc
        }
    }

    /// Per-vertex heat in [0, 1]: edge stretch or compression up to 15 %, or depth below the
    /// collision margin into the body up to 2 cm.
    private func heatMap(_ mode: HeatMap, garment: [SIMD3<Float>], body: [SIMD3<Float>], doc: StudioDocument) -> [Float] {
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

    private func write(_ positions: [SIMD3<Float>], triangles: [SIMD3<UInt32>], heat: [Float]?, into mesh: LowLevelMesh?) {
        guard let mesh else { return }
        let normals = Kinematics.vertexNormals(positions, triangles: triangles)
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
            let f = raw.bindMemory(to: Float.self)
            for (v, p) in positions.enumerated() {
                let n = normals[v], b = 8 * v
                f[b] = p.x; f[b + 1] = p.y; f[b + 2] = p.z; f[b + 3] = n.x; f[b + 4] = n.y; f[b + 5] = n.z
                f[b + 6] = 0.004 + 0.992 * (heat?.isEmpty == false ? heat![v] : 0); f[b + 7] = 0.5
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
        let w = 256
        var pixels = [UInt8](repeating: 255, count: w * 4 * 4)
        for x in 0..<w {
            let t = Float(x) / Float(w - 1) * Float(stops.count - 1)
            let i = min(Int(t), stops.count - 2), f = t - Float(i)
            let c = simd_mix(stops[i], stops[i + 1], SIMD3(repeating: f))
            for row in 0..<4 {
                let o = 4 * (row * w + x)
                pixels[o] = UInt8(c.x * 255); pixels[o + 1] = UInt8(c.y * 255); pixels[o + 2] = UInt8(c.z * 255)
            }
        }
        guard let image = makeImage(pixels, width: w, height: 4) else { return nil }
        return try? TextureResource(image: image, options: .init(semantic: .color))
    }

    private static func makeImage(_ pixels: [UInt8], width: Int, height: Int) -> CGImage? {
        guard let provider = CGDataProvider(data: Data(pixels) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * width,
                       space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                       provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
    }
}
