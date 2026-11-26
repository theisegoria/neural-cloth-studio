import Foundation
@testable import NeuralClothKit
import Testing

/// The CPU dry run (`neural-cloth train --dry-run N`): no GPU, no MPSGraph.
@Suite struct DryRunTests {
    @Test func initialParametersFollowTheTrainersOrder() {
        let project = tinyTrainingProject()
        let initial = NeuralClothInitialParameters(training: project.training, featureSize: 15, vertices: project.garment.vertices.count)
        #expect(initial.all.map(\.name) == ["static0.W", "static0.b", "static1.W", "static1.b", "basis",
                                            "gru.Wz", "gru.bz", "gru.Uz", "gru.Wr", "gru.br", "gru.Ur", "gru.Wn", "gru.bn", "gru.Un", "head.W", "head.b"])
        #expect(initial.values("static0.W").count == 15 * 8 && initial.values("basis").count == 4 * 3 * project.garment.vertices.count)
        #expect(initial.values("head.W").allSatisfy { $0 == 0 } && initial.values("static0.b").allSatisfy { $0 == 0 })
        let again = NeuralClothInitialParameters(training: project.training, featureSize: 15, vertices: project.garment.vertices.count)
        #expect(again.all == initial.all)
    }

    @Test func dryRunStepsTheInputsAndExportsTheStepZeroModel() throws {
        let project = tinyTrainingProject()
        let (report, model) = try NeuralClothDryRun.run(project: project, batches: 3)
        #expect(report.batchSeconds.count == 3 && report.measuredFrames == 3 * project.training.batchSize * project.training.window)
        #expect(report.garmentVertices == project.garment.vertices.count && report.featureSize == model.header.featureSize)
        #expect(report.feedBytesPerStep > 0 && report.trainableParameters > 0)
        #expect(report.skinned["total"]!.isFinite && report.initial["total"]!.isFinite)
        // The basis starts at 1e-4, so the step-0 garment is the skinned garment to within a small fraction.
        #expect(abs(report.initial["total"]! - report.skinned["total"]!) <= 0.05 * abs(report.skinned["total"]!) + 1e-6)
        #expect(model.header.name.hasSuffix(NeuralClothDryRun.modelNameSuffix))
        #expect(model.header.topologyIdentity == ClothProvenance.topology(project.garment))
        #expect(model.header.trainingSHA256 == (try ClothProvenance.training(project)))
        #expect(model.header.materialSHA256 == (try ClothProvenance.digest(project.material)))
        #expect(model.header.hasDynamics == (project.training.dynamicSteps > 0))
        let decoded = try NeuralClothModel(data: try model.encoded())
        #expect(decoded == model)
        // Evaluate accepts it as a model of this project.
        _ = try ClothEvaluation.evaluate(project: project, model: model)
    }

    @Test func dryRunIsDeterministic() throws {
        let project = tinyTrainingProject()
        let a = try NeuralClothDryRun.run(project: project, batches: 2), b = try NeuralClothDryRun.run(project: project, batches: 2)
        #expect(try a.model.encoded() == b.model.encoded())
        #expect(a.report.skinned == b.report.skinned && a.report.initial == b.report.initial)
    }

    @Test func dryRunRefusesZeroBatches() {
        #expect(throws: ClothProjectError.self) { try NeuralClothDryRun.run(project: tinyTrainingProject(), batches: 0) }
    }
}

/// Needs the GPU (MPSGraph): the dry run's model is exactly the trainer's step-0 export, apart from its name.
@Suite struct DryRunGPUTests {
    @Test func dryRunModelIsTheTrainersStepZero() throws {
        let project = tinyTrainingProject()
        var trainer = try NeuralClothTrainer(project: project).exportModel(includeDynamics: true)
        let (_, model) = try NeuralClothDryRun.run(project: project, batches: 1)
        trainer.header.name = model.header.name
        #expect(trainer == model)
    }
}
