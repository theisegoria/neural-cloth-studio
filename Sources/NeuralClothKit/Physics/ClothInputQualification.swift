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

    /// One sampled frame of one body: `variant` indexes `ClothProject.variants` (0 is the project's own body).
    public struct Frame: Codable, Sendable, Equatable {
        public var variant: Int, sequence: Int, frame: Int
        public var samples = 0, failedSamples = 0
        public var minimumSignedDistance: Float = .greatestFiniteMagnitude
    }

    public static func evaluate(_ project: ClothProject, frameStride: Int = 1) throws -> Self {
        try evaluate(project, frameStride: frameStride, frame: { _ in }) ?? Self()
    }

    /// As `evaluate(_:frameStride:)`, reporting each frame as it is measured, in order (bodies, then motions, then
    /// frames). Validation, the body variants and each body's contact topology are prepared once; frames are measured
    /// in parallel in chunks, so `shouldContinue` is polled between chunks and stopping returns nil. Merging the frames
    /// gives exactly the whole-project result: every frame's samples are the same, and counts and minima don't depend
    /// on order.
    public static func evaluate(_ project: ClothProject, frameStride: Int = 1, chunk: Int = 16,
                                shouldContinue: () -> Bool = { true }, frame report: (Frame) -> Void) throws -> Self? {
        try project.validate()
        var result = Self()
        let stride = max(frameStride, 1), chunk = max(chunk, 1)
        for (v, variant) in project.variants.enumerated() {
            let topology = TriangleContactTopology(rest: variant.body.vertices, triangles: variant.body.triangles)
            for (s, sequence) in variant.sequences.enumerated() {
                let frames = Array(Swift.stride(from: 0, to: sequence.frameCount, by: stride))
                var start = 0
                while start < frames.count {
                    guard shouldContinue() else { return nil }
                    let slice = Array(frames[start..<min(start + chunk, frames.count)])
                    let measured = DisjointWrites<Result<Frame, Error>?>(count: slice.count, initial: nil)
                    DispatchQueue.concurrentPerform(iterations: slice.count) { k in
                        measured[k] = Result { try measure(variant, topology: topology, sequence: sequence,
                                                           into: Frame(variant: v, sequence: s, frame: slice[k])) }
                    }
                    for k in slice.indices {
                        let f = try measured[k]!.get()
                        result.frames += 1; result.samples += f.samples; result.failedSamples += f.failedSamples
                        result.minimumSignedDistance = min(result.minimumSignedDistance, f.minimumSignedDistance)
                        report(f)
                    }
                    start += chunk
                }
            }
        }
        return result
    }

    static let barycentric: [SIMD3<Float>] = [[1,0,0],[0,1,0],[0,0,1],[0.5,0.5,0],[0,0.5,0.5],[0.5,0,0.5],[1.0/3,1.0/3,1.0/3]]

    private static func measure(_ variant: ClothProject, topology: TriangleContactTopology, sequence: PoseSequence, into frame: Frame) throws -> Frame {
        var result = frame
        let clearance = Self().requiredClearance
        let transform = Kinematics.modelTransforms(skeleton: variant.skeleton, sequence: sequence, frame: frame.frame)
        let matrices = Kinematics.skinningMatrices(skeleton: variant.skeleton, model: transform)
        let body = Kinematics.skin(variant.body.vertices, skin: variant.body.skin, matrices: matrices)
        let cloth = Kinematics.skin(variant.garment.vertices, skin: variant.garment.skin, matrices: matrices)
        let surface = TriangleContactSearch(topology: topology, positions: body)
        // Neighbouring samples hit neighbouring body triangles: the last hit seeds the search bound. The closest point is
        // exact either way; only a tie between equally near triangles could resolve differently.
        var hint: Int?
        for t in variant.garment.triangles {
            let a = cloth[Int(t.x)], b = cloth[Int(t.y)], c = cloth[Int(t.z)]
            for w in barycentric {
                let p = a * w.x + b * w.y + c * w.z
                guard let hit = surface.nearest(p, hint: hint) else { throw ClothProjectError.invalid("empty body contact surface") }
                hint = hit.triangle
                let signed = simd_dot(p - hit.point, hit.normal)
                guard signed.isFinite else { throw ClothProjectError.invalid("non-finite body contact") }
                result.samples += 1; result.minimumSignedDistance = min(result.minimumSignedDistance, signed)
                if signed < clearance { result.failedSamples += 1 }
            }
        }
        return result
    }
}
