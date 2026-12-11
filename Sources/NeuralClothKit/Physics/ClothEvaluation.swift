import Foundation
import simd

/// Mean energy per frame of the garment over every frame of every sequence, for plain skinning
/// and for skinning after the trained model's displacement. The comparison the CLI's `evaluate`
/// prints and the app's results card shows. Inertia is averaged only over frames with two predecessors.
public struct ClothEvaluation: Sendable, Equatable {
    public var skinned: ClothEnergy.Terms
    public var neural: ClothEnergy.Terms
    public var frames: Int

    public struct Comparison: Sendable, Equatable {
        public var skinned: ClothEnergy.Terms
        public var neural: ClothEnergy.Terms
    }
    public struct SequenceResult: Sendable, Equatable {
        public var name: String
        public var isValidation: Bool
        public var frames: Int
        public var skinned: ClothEnergy.Terms
        public var neural: ClothEnergy.Terms
    }
    public var sequences: [SequenceResult] = []
    public var validation: Comparison?

    private struct Accumulator {
        var skinned = ClothEnergy.Terms(), neural = ClothEnergy.Terms()
        var frames = 0, inertiaFrames = 0

        mutating func add(_ a: ClothEnergy.Terms, _ b: ClothEnergy.Terms, hasInertia: Bool) {
            skinned.accumulate(a); neural.accumulate(b)
            frames += 1
            if hasInertia { inertiaFrames += 1 }
        }

        mutating func merge(_ other: Self) {
            skinned.accumulate(other.skinned); neural.accumulate(other.neural)
            frames += other.frames; inertiaFrames += other.inertiaFrames
        }

        var mean: Comparison {
            func average(_ terms: ClothEnergy.Terms) -> ClothEnergy.Terms {
                var result = terms.scaled(1 / Double(max(frames, 1)))
                result.inertia = terms.inertia / Double(max(inertiaFrames, 1))
                return result
            }
            return Comparison(skinned: average(skinned), neural: average(neural))
        }
    }

    public static func evaluate(project: ClothProject, model: NeuralClothModel,
                                shouldContinue: () -> Bool = { true }) throws -> ClothEvaluation {
        try model.checkCompatible(with: project)
        try project.validate()
        let validationNames = Set(project.training.validationSequences ?? [])
        var sums = Array(repeating: Accumulator(), count: project.sequences.count)
        // Each motion is measured on all bodies when the model accepts shape inputs.
        for variant in model.header.shapeSize > 0 ? project.variants : [project] {
            let rest = ClothRest(project: variant)
            let topology = TriangleContactTopology(rest: variant.body.vertices, triangles: variant.body.triangles)
            let layout = try ClothFeatureLayout(model: model.header, skeleton: variant.skeleton)
            let shape = Kinematics.shapeFeatures(skeleton: variant.skeleton, body: variant.body, joints: layout.shapeJoints)
            for (index, seq) in variant.sequences.enumerated() {
                let gravity = seq.gravity ?? variant.material.gravity
                var measured = variant; measured.material.gravity = gravity
                let dt = 1 / seq.framesPerSecond
                var state: [Float] = []
                var previousBase: [SIMD3<Float>]?, olderBase: [SIMD3<Float>]?
                var previousNeural: [SIMD3<Float>]?, olderNeural: [SIMD3<Float>]?
                for f in 0..<seq.frameCount {
                    guard shouldContinue() else { break }
                    let matrices = Kinematics.skinningMatrices(skeleton: variant.skeleton, model: Kinematics.modelTransforms(skeleton: variant.skeleton, sequence: seq, frame: f))
                    let base = Kinematics.skin(variant.garment.vertices, skin: variant.garment.skin, matrices: matrices)
                    let body = Kinematics.skin(variant.body.vertices, skin: variant.body.skin, matrices: matrices)
                    let surface = TriangleContactSearch(topology: topology, positions: body)
                    let input = layout.features(sequence: seq, frame: f, skeleton: variant.skeleton, gravity: gravity, shape: shape)
                    let (w, next) = model.step(features: input, state: state)
                    state = next
                    let displaced = zip(variant.garment.vertices, model.displacement(weights: w)).map { $0 + $1 }
                    let posed = Kinematics.skin(displaced, skin: variant.garment.skin, matrices: matrices)
                    let contacts = base.map { surface.nearest($0)! }
                    let points = contacts.map(\.point), pointNormals = contacts.map(\.normal)
                    let neuralContacts = zip(posed, contacts).map { point, base in
                        guard point.x.isFinite, point.y.isFinite, point.z.isFinite else { return base }
                        return surface.nearest(point, hint: base.triangle) ?? base
                    }
                    let pins = variant.pinned.isEmpty ? nil : variant.pinned.map { base[Int($0)] }
                    let baseHistory = if let previousBase, let olderBase { (previousBase, olderBase) } else { nil as ([SIMD3<Float>], [SIMD3<Float>])? }
                    let neuralHistory = if let previousNeural, let olderNeural { (previousNeural, olderNeural) } else { nil as ([SIMD3<Float>], [SIMD3<Float>])? }
                    let a = ClothEnergy.evaluate(project: measured, rest: rest, positions: base, previousPositions: baseHistory,
                                                 timeStep: dt, bodyPoints: points, bodyNormals: pointNormals, pinTargets: pins)
                    let b = ClothEnergy.evaluate(project: measured, rest: rest, positions: posed, previousPositions: neuralHistory,
                                                 timeStep: dt, bodyPoints: neuralContacts.map(\.point),
                                                 bodyNormals: neuralContacts.map(\.normal), pinTargets: pins)
                    sums[index].add(a, b, hasInertia: baseHistory != nil)
                    olderBase = previousBase; previousBase = base
                    olderNeural = previousNeural; previousNeural = posed
                }
            }
        }
        var all = Accumulator(), heldOut = Accumulator()
        let sequences = zip(project.sequences, sums).map { sequence, sum in
            let isValidation = validationNames.contains(sequence.name)
            all.merge(sum)
            if isValidation { heldOut.merge(sum) }
            let mean = sum.mean
            return SequenceResult(name: sequence.name, isValidation: isValidation, frames: sum.frames,
                                  skinned: mean.skinned, neural: mean.neural)
        }
        let mean = all.mean
        return ClothEvaluation(skinned: mean.skinned, neural: mean.neural, frames: all.frames, sequences: sequences,
                               validation: validationNames.isEmpty ? nil : heldOut.mean)
    }
}

extension ClothEnergy.Terms {
    mutating func accumulate(_ b: ClothEnergy.Terms) {
        membrane += b.membrane; bending += b.bending; gravity += b.gravity; collision += b.collision
        inertia += b.inertia; pinning += b.pinning
    }
    func scaled(_ s: Double) -> ClothEnergy.Terms {
        var t = self
        t.membrane *= s; t.bending *= s; t.gravity *= s; t.collision *= s
        t.inertia *= s; t.pinning *= s
        return t
    }
}
