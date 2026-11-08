import Foundation
import simd

/// Exhaustive frame sampling over authored input clips. This is a geometric input
/// gate, not a claim of continuous collision or trained-model acceptance.
public struct ClothInputQualification: Codable, Sendable {
    public var frames = 0
    public var samples = 0
    public var failedSamples = 0
    public var minimumSignedDistance: Float = .greatestFiniteMagnitude
    public var requiredClearance: Float = 0.001
    public var passed: Bool { frames > 0 && samples > 0 && failedSamples == 0 }
    public static func evaluate(_ project: ClothProject, frameStride: Int = 1) throws -> Self {
        try project.validate()
        var result = Self()
        let bary: [SIMD3<Float>] = [[1,0,0],[0,1,0],[0,0,1],[0.5,0.5,0],[0,0.5,0.5],[0.5,0,0.5],[1.0/3,1.0/3,1.0/3]]
        for variant in project.variants {
            let topology = TriangleContactTopology(rest: variant.body.vertices, triangles: variant.body.triangles)
            for sequence in variant.sequences {
                for frame in stride(from: 0, to: sequence.frameCount, by: max(frameStride, 1)) {
                    let transform = Kinematics.modelTransforms(skeleton: variant.skeleton, sequence: sequence, frame: frame)
                    let matrices = Kinematics.skinningMatrices(skeleton: variant.skeleton, model: transform)
                    let body = Kinematics.skin(variant.body.vertices, skin: variant.body.skin, matrices: matrices)
                    let cloth = Kinematics.skin(variant.garment.vertices, skin: variant.garment.skin, matrices: matrices)
                    let surface = TriangleContactSearch(topology: topology, positions: body)
                    for t in variant.garment.triangles {
                        let a=cloth[Int(t.x)], b=cloth[Int(t.y)], c=cloth[Int(t.z)]
                        for w in bary {
                            let p=a*w.x+b*w.y+c*w.z
                            guard let hit=surface.nearest(p) else { throw ClothProjectError.invalid("empty body contact surface") }
                            let signed=simd_dot(p-hit.point,hit.normal)
                            guard signed.isFinite else { throw ClothProjectError.invalid("non-finite body contact") }
                            result.samples += 1; result.minimumSignedDistance=min(result.minimumSignedDistance,signed)
                            if signed < result.requiredClearance { result.failedSamples += 1 }
                        }
                    }
                    result.frames += 1
                }
            }
        }
        return result
    }
}
