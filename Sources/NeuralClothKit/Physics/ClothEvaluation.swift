import Foundation
import simd

/// Mean energy per frame of the garment over every frame of every sequence, for plain skinning
/// and for skinning after the trained model's displacement. The comparison the CLI's `evaluate`
/// prints and the app's results card shows.
public struct ClothEvaluation: Sendable, Equatable {
    public var skinned: ClothEnergy.Terms
    public var neural: ClothEnergy.Terms
    public var frames: Int

    public static func evaluate(project: ClothProject, model: NeuralClothModel,
                                shouldContinue: () -> Bool = { true }) throws -> ClothEvaluation {
        guard model.header.garmentVertices == project.garment.vertices.count else {
            throw ClothProjectError.invalid("the model was trained for a different garment")
        }
        if model.header.schema == "neural-cloth-model/2", model.header.topologyIdentity != ClothProvenance.topology(project.garment) {
            throw ClothProjectError.invalid("model topology identity differs from garment")
        }
        let drivers = try model.header.driverJoints.map { name in
            guard let j = project.skeleton.names.firstIndex(of: name) else { throw ClothProjectError.invalid("driver joint \(name) is missing") }
            return j
        }
        let rest = ClothRest(project: project)
        var skinned = ClothEnergy.Terms(), neural = ClothEnergy.Terms(), frames = 0
        for seq in project.sequences {
            var state: [Float] = []
            for f in 0..<seq.frameCount {
                guard shouldContinue() else { break }
                let matrices = Kinematics.skinningMatrices(skeleton: project.skeleton, model: Kinematics.modelTransforms(skeleton: project.skeleton, sequence: seq, frame: f))
                let base = Kinematics.skin(project.garment.vertices, skin: project.garment.skin, matrices: matrices)
                let body = Kinematics.skin(project.body.vertices, skin: project.body.skin, matrices: matrices)
                let surface = TriangleContactSearch(positions: body, triangles: project.body.triangles)
                let (w, next) = model.step(features: Kinematics.features(skeleton: project.skeleton, sequence: seq, frame: f, drivers: drivers, gravity: model.header.schema == "neural-cloth-model/2" ? project.material.gravity : nil), state: state)
                state = next
                let displaced = zip(project.garment.vertices, model.displacement(weights: w)).map { $0 + $1 }
                let posed = Kinematics.skin(displaced, skin: project.garment.skin, matrices: matrices)
                let contacts = base.map { surface.nearest($0)! }
                let points = contacts.map(\.point), pointNormals = contacts.map(\.normal)
                let neuralContacts = posed.map { surface.nearest($0)! }
                skinned.accumulate(ClothEnergy.evaluate(project: project, rest: rest, positions: base, bodyPoints: points, bodyNormals: pointNormals))
                neural.accumulate(ClothEnergy.evaluate(project: project, rest: rest, positions: posed, bodyPoints: neuralContacts.map(\.point), bodyNormals: neuralContacts.map(\.normal)))
                frames += 1
            }
        }
        let n = Double(max(frames, 1))
        return ClothEvaluation(skinned: skinned.scaled(1 / n), neural: neural.scaled(1 / n), frames: frames)
    }
}

extension ClothEnergy.Terms {
    mutating func accumulate(_ b: ClothEnergy.Terms) {
        membrane += b.membrane; bending += b.bending; gravity += b.gravity; collision += b.collision
    }
    func scaled(_ s: Double) -> ClothEnergy.Terms {
        var t = self
        t.membrane *= s; t.bending *= s; t.gravity *= s; t.collision *= s
        return t
    }
}
