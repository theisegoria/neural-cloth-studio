import Foundation
import simd

/// A self-contained demo: a two-bone arm (shoulder, elbow) wearing a loose sleeve, with an
/// elbow-flexion motion. Small enough to train in minutes; useful for tests and first runs.
public enum DemoProject {
    public static func make(segments: Int = 48, rings: Int = 24, seconds: Float = 4, framesPerSecond: Float = 30, shapes: Int = 0) -> ClothProject {
        let armLength: Float = 0.6, elbowX: Float = 0.3
        // Skeleton: root at the shoulder, elbow at 0.3 m along +X.
        let names = ["shoulder", "elbow"], parents: [Int32] = [-1, 0]
        let restLocal = [matrix_identity_float4x4, translation(SIMD3(elbowX, 0, 0))]
        let inverseBind = [matrix_identity_float4x4, translation(SIMD3(-elbowX, 0, 0))]
        let skeleton = Skeleton(names: names, parents: parents, restLocal: restLocal, inverseBind: inverseBind)

        func tube(radius: Float, from x0: Float, to x1: Float) -> SurfaceMesh {
            var vertices: [SIMD3<Float>] = [], joints: [SIMD4<UInt16>] = [], weights: [SIMD4<Float>] = []
            for s in 0...segments {
                let x = x0 + (x1 - x0) * Float(s) / Float(segments)
                // Smooth elbow blend over +-4 cm.
                let t = simd_smoothstep(elbowX - 0.04, elbowX + 0.04, x)
                for r in 0..<rings {
                    let a = 2 * Float.pi * Float(r) / Float(rings)
                    vertices.append(SIMD3(x, radius * cos(a), radius * sin(a)))
                    joints.append(SIMD4(0, 1, 0, 0)); weights.append(SIMD4(1 - t, t, 0, 0))
                }
            }
            var triangles: [SIMD3<UInt32>] = []
            for s in 0..<segments { for r in 0..<rings {
                let a = UInt32(s * rings + r), b = UInt32(s * rings + (r + 1) % rings)
                let c = UInt32((s + 1) * rings + r), d = UInt32((s + 1) * rings + (r + 1) % rings)
                // Counter-clockwise seen from outside, so face normals (and contact normals) point out of the tube.
                triangles.append(SIMD3(a, b, c)); triangles.append(SIMD3(b, d, c))
            } }
            return SurfaceMesh(vertices: vertices, triangles: triangles, skin: Skin(joints: joints, weights: weights))
        }
        let body = tube(radius: 0.04, from: 0, to: armLength)
        let garment = tube(radius: 0.052, from: 0.04, to: armLength - 0.05)
        // Pin the cuff ring at the shoulder end so the sleeve cannot slide off.
        let pinned = (0..<rings).map { UInt32($0) }

        let frames = Int(seconds * framesPerSecond)
        var rotations: [simd_quatf] = [], roots: [SIMD3<Float>] = []
        for f in 0..<frames {
            let phase = Float(f) / framesPerSecond
            let flex = (1 - cos(phase * .pi)) * 0.5 * (120 * .pi / 180)          // 0..120 degrees and back
            let swing = 0.25 * sin(phase * 1.7)
            rotations.append(simd_quatf(angle: swing, axis: SIMD3(0, 1, 0)))
            rotations.append(simd_quatf(angle: flex, axis: SIMD3(0, 0, 1)))
            roots.append(.zero)
        }
        var training = TrainingConfiguration()
        training.driverJoints = ["shoulder", "elbow"]
        training.basisSize = 32; training.staticHidden = [128, 128]; training.dynamicHidden = 64
        training.staticSteps = 4_000; training.dynamicSteps = 2_000; training.batchSize = 8; training.window = 8
        var material = ClothMaterial(); material.stretchStiffness = 2_000
        if shapes > 0 { training.shapeJoints = ["shoulder"] }
        // Each shape thickens the arm and refits the sleeve by the same radial offset, keeping the clearance.
        let bodyShapes = (0..<shapes).map { i -> BodyShape in
            let extra = 0.01 * Float(i + 1)
            func radial(_ mesh: SurfaceMesh) -> [SIMD3<Float>] {
                mesh.vertices.map { p in let r = SIMD3(0, p.y, p.z); return simd_normalize(r) * extra }
            }
            return BodyShape(name: "thick \(i + 1)", bodyDeltas: radial(body), garmentDeltas: radial(garment), restLocal: restLocal, inverseBind: inverseBind)
        }
        return ClothProject(name: "Demo sleeve", skeleton: skeleton, body: body, garment: garment, pinned: pinned,
                            material: material, training: training,
                            sequences: [PoseSequence(name: "elbow flexion", framesPerSecond: framesPerSecond, rotations: rotations, rootTranslations: roots)],
                            shapes: bodyShapes)
    }
    static func translation(_ t: SIMD3<Float>) -> simd_float4x4 {
        var m = matrix_identity_float4x4; m.columns.3 = SIMD4(t, 1); return m
    }
}
