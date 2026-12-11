import simd
import Testing
@testable import NeuralClothKit

struct ClothEvaluationTests {
    @Test func inertiaMatchesHandComputation() throws {
        var project = tinyTrainingProject()
        let fps: Float = 16, dt = 1 / fps, acceleration: Float = 2
        let rotation = simd_quatf(ix: 0, iy: 0, iz: 0, r: 1)
        project.sequences = [PoseSequence(name: "Accelerate", framesPerSecond: fps,
            rotations: .init(repeating: rotation, count: project.skeleton.count * 3),
            rootTranslations: [.zero, [0.5 * acceleration * dt * dt, 0, 0], [2 * acceleration * dt * dt, 0, 0]])]
        let model = try randomModel(for: project, dynamics: false)
        let measured = try ClothEvaluation.evaluate(project: project, model: model)
        let mass = project.garmentVertexMass().reduce(0, +)
        let expected = Double(0.5 * mass * acceleration * acceleration * dt * dt)
        #expect(abs(measured.skinned.inertia - expected) <= expected * 1e-4)
        #expect(measured.neural.inertia > 0)
    }

    @Test func pinningCountsPinnedVertices() throws {
        var project = tinyTrainingProject()
        project.pinned = [0, 1, 2]
        let model = try randomModel(for: project)
        let pinned = try ClothEvaluation.evaluate(project: project, model: model)
        #expect(pinned.skinned.pinning == 0)
        #expect(pinned.neural.pinning > 0)
        project.pinned = []
        let free = try ClothEvaluation.evaluate(project: project, model: model)
        #expect(free.neural.pinning == 0)
        #expect(abs(pinned.neural.total - free.neural.total - pinned.neural.pinning) < 1e-10)
    }

    @Test func validationAggregatesHeldOut() throws {
        var project = tinyTrainingProject()
        var heldOut = project.sequences[0]
        heldOut.name = "Held out"
        heldOut.rootTranslations = heldOut.rootTranslations.map { $0 + SIMD3(0, 0.2, 0) }
        project.sequences.append(heldOut)
        project.training.validationSequences = [heldOut.name]
        let result = try ClothEvaluation.evaluate(project: project, model: randomModel(for: project))
        let validation = try #require(result.validation)
        let sequence = try #require(result.sequences.first { $0.isValidation })
        #expect(sequence.name == heldOut.name)
        #expect(sequence.frames == heldOut.frameCount)
        #expect(result.frames == 2 * heldOut.frameCount)
        #expect(validation.skinned == sequence.skinned && validation.neural == sequence.neural)
        #expect(validation.skinned.gravity != result.skinned.gravity)
    }
}
