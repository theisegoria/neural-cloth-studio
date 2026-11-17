import Foundation
@testable import NeuralClothKit
import Testing

/// A project small enough that a handful of MPSGraph steps costs milliseconds.
func tinyTrainingProject(staticSteps: Int = 3, dynamicSteps: Int = 3) -> ClothProject {
    var project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
    project.training.basisSize = 4; project.training.staticHidden = [8]; project.training.dynamicHidden = 8
    project.training.batchSize = 2; project.training.window = 3
    project.training.staticSteps = staticSteps; project.training.dynamicSteps = dynamicSteps
    return project
}

func temporaryURL(_ name: String) -> URL {
    FileManager.default.temporaryDirectory.appendingPathComponent("ncs-\(UUID().uuidString)-\(name)")
}

@Suite(.serialized) struct CheckpointTests {
    /// Stop after `stopAfter` steps with a checkpoint, resume in a fresh trainer, and the concatenated loss trajectory and
    /// the final model equal an uninterrupted run's. MPSGraph runs the same kernels on the same inputs, so equality is exact.
    @Test(arguments: [2, 4]) func resumedRunMatchesUninterrupted(stopAfter: Int) throws {
        let project = tinyTrainingProject()
        var straight: [TrainingProgress] = []
        let reference = try NeuralClothTrainer(project: project).train(reportInterval: 1, progress: { straight.append($0) })

        let url = temporaryURL("run.nclothcheckpoint")
        defer { try? FileManager.default.removeItem(at: url) }
        var interrupted: [TrainingProgress] = [], calls = 0
        _ = try NeuralClothTrainer(project: project).train(reportInterval: 1, progress: { interrupted.append($0) },
                                                          shouldContinue: { calls += 1; return calls <= stopAfter }, checkpointURL: url)
        #expect(interrupted.count == stopAfter)
        let saved = try NeuralClothCheckpoint(contentsOf: url)
        #expect(saved.header.completedSteps == stopAfter)
        #expect(saved.header.reports == interrupted)

        var resumed: [TrainingProgress] = []
        let model = try NeuralClothTrainer(project: project).train(reportInterval: 1, progress: { resumed.append($0) },
                                                                  checkpointURL: url, resumeFrom: url)
        let joined = interrupted + resumed
        #expect(joined.count == straight.count)
        for (a, b) in zip(joined, straight) {
            #expect(a.phase == b.phase && a.step == b.step)
            #expect(a.loss == b.loss && a.membrane == b.membrane && a.inertia == b.inertia)
        }
        #expect(model.staticLayers == reference.staticLayers && model.basis == reference.basis)
        #expect(model.gru == reference.gru && model.dynamicOutput == reference.dynamicOutput)
        #expect(try NeuralClothCheckpoint(contentsOf: url).header.completedSteps == 6)
    }

    @Test func checkpointRoundTripsAndRefusesDamage() throws {
        let trainer = try NeuralClothTrainer(project: tinyTrainingProject())
        let c = try trainer.checkpoint()
        #expect(c.header.phase == .statics && c.header.step == 0)
        #expect(c.tensor(named: "basis")?.count == 4 * 3 * tinyTrainingProject().garment.vertices.count)
        #expect(c.tensor(named: "basis.m") != nil && c.tensor(named: "d.beta2Power") == [0.999])
        let data = try c.encoded()
        #expect(try NeuralClothCheckpoint(data: data) == c)
        #expect(throws: ClothProjectError.self) { try NeuralClothCheckpoint(data: data.dropLast(4)) }
        #expect(throws: ClothProjectError.self) { try NeuralClothCheckpoint(data: data + Data([0])) }
    }

    /// A checkpoint only resumes on the network it was saved from.
    @Test func checkpointRefusesAnotherNetwork() throws {
        let saved = try NeuralClothTrainer(project: tinyTrainingProject()).checkpoint()
        var other = tinyTrainingProject(); other.training.basisSize = 5
        #expect(throws: ClothProjectError.self) { try NeuralClothTrainer(project: other).restore(saved) }
    }
}
