import Metal
import NeuralClothKit
import RealityKit
import SwiftUI

/// RealityKit viewport: body and garment as LowLevelMesh entities whose vertex buffers are
/// rewritten in place each frame (positions + normals, 24-byte packed vertices).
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
    }
}

@MainActor
final class ViewportScene {
    let root = Entity()
    private var bodyEntity: ModelEntity?, garmentEntity: ModelEntity?
    private var bodyMesh: LowLevelMesh?, garmentMesh: LowLevelMesh?
    private var documentID: UUID?
    private var recurrentState: [Float] = []
    private var lastFrame = -1, lastSequence = -1, lastNeural = false

    init() {
        let key = DirectionalLight()
        key.light.intensity = 3_000
        key.look(at: .zero, from: [0.8, 1.2, 1.0], relativeTo: nil)
        let fill = PointLight(); fill.light.intensity = 4_000; fill.position = [-0.8, 0.3, -0.6]
        root.addChild(key); root.addChild(fill)
    }

    func update(_ studio: StudioModel) {
        guard let doc = studio.current, doc.project.sequences.indices.contains(studio.sequenceIndex) else { return }
        if doc.id != documentID { rebuild(doc) }
        let neural = studio.showNeural && doc.model != nil
        // Restart the recurrent state when playback jumps or the garment mode changes.
        if studio.frame != lastFrame + 1 || studio.sequenceIndex != lastSequence || neural != lastNeural { recurrentState = [] }
        let posed = PosedFrame.evaluate(doc, sequence: studio.sequenceIndex, frame: studio.frame, neural: neural, state: &recurrentState)
        write(posed.body, triangles: doc.project.body.triangles, into: bodyMesh)
        write(posed.garment, triangles: doc.project.garment.triangles, into: garmentMesh)
        bodyEntity?.isEnabled = studio.showBody
        lastFrame = studio.frame; lastSequence = studio.sequenceIndex; lastNeural = neural
    }

    private func rebuild(_ doc: StudioDocument) {
        bodyEntity?.removeFromParent(); garmentEntity?.removeFromParent()
        documentID = doc.id; recurrentState = []
        (bodyEntity, bodyMesh) = makeEntity(vertices: doc.project.body.vertices.count, triangles: doc.project.body.triangles,
                                            color: .init(red: 0.78, green: 0.62, blue: 0.54, alpha: 1), roughness: 0.55)
        (garmentEntity, garmentMesh) = makeEntity(vertices: doc.project.garment.vertices.count, triangles: doc.project.garment.triangles,
                                                  color: .init(red: 0.10, green: 0.42, blue: 0.48, alpha: 1), roughness: 0.85)
        for e in [bodyEntity, garmentEntity].compactMap({ $0 }) { root.addChild(e) }
        // Frame the garment.
        let extent = doc.project.garment.vertices.reduce(into: (SIMD3<Float>(repeating: .infinity), SIMD3<Float>(repeating: -.infinity))) {
            $0.0 = simd_min($0.0, $1); $0.1 = simd_max($0.1, $1)
        }
        root.position = -(extent.0 + extent.1) / 2
    }

    private func makeEntity(vertices: Int, triangles: [SIMD3<UInt32>], color: NSColor, roughness: Float) -> (ModelEntity?, LowLevelMesh?) {
        var descriptor = LowLevelMesh.Descriptor()
        descriptor.vertexAttributes = [.init(semantic: .position, format: .float3, offset: 0), .init(semantic: .normal, format: .float3, offset: 12)]
        descriptor.vertexLayouts = [.init(bufferIndex: 0, bufferStride: 24)]
        descriptor.vertexCapacity = vertices
        descriptor.indexCapacity = triangles.count * 3
        descriptor.indexType = .uint32
        guard let mesh = try? LowLevelMesh(descriptor: descriptor) else { return (nil, nil) }
        mesh.withUnsafeMutableIndices { raw in
            let out = raw.bindMemory(to: UInt32.self)
            for (i, t) in triangles.enumerated() { out[3 * i] = t.x; out[3 * i + 1] = t.y; out[3 * i + 2] = t.z }
        }
        mesh.parts.replaceAll([LowLevelMesh.Part(indexCount: triangles.count * 3, topology: .triangle,
                                                 bounds: BoundingBox(min: [-2, -2, -2], max: [2, 2, 2]))])
        var material = PhysicallyBasedMaterial()
        material.baseColor = .init(tint: color)
        material.roughness = .init(floatLiteral: roughness)
        material.faceCulling = .none
        guard let resource = try? MeshResource(from: mesh) else { return (nil, nil) }
        return (ModelEntity(mesh: resource, materials: [material]), mesh)
    }

    private func write(_ positions: [SIMD3<Float>], triangles: [SIMD3<UInt32>], into mesh: LowLevelMesh?) {
        guard let mesh else { return }
        let normals = Kinematics.vertexNormals(positions, triangles: triangles)
        mesh.withUnsafeMutableBytes(bufferIndex: 0) { raw in
            let f = raw.bindMemory(to: Float.self)
            for (v, p) in positions.enumerated() {
                let n = normals[v], b = 6 * v
                f[b] = p.x; f[b + 1] = p.y; f[b + 2] = p.z; f[b + 3] = n.x; f[b + 4] = n.y; f[b + 5] = n.z
            }
        }
    }
}
