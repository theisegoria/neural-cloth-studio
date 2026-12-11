import Foundation
import Testing
@testable import NeuralClothKit

@Suite(.serialized) struct OptimiserTests {
    @Test func defaultsAreUnchanged() throws {
        var project = tinyTrainingProject()
        let implicit = try NeuralClothTrainer(project: project).train()
        project.training.learningRateSchedule = .init(kind: .constant)
        let explicit = try NeuralClothTrainer(project: project).train()
        #expect(try implicit.encoded() == explicit.encoded())
    }

    @Test func cosineEndsAtFinalScale() throws {
        var project = tinyTrainingProject()
        project.training.learningRateSchedule = .init(kind: .cosine, finalScale: 0.2)
        var reports: [TrainingProgress] = []
        _ = try NeuralClothTrainer(project: project).train(reportInterval: 1, progress: { reports.append($0) })
        for phase: TrainingPhase in [.statics, .dynamics] {
            let rows = reports.filter { $0.phase == phase }
            #expect(rows.first?.learningRate == project.training.learningRate)
            #expect(rows.last?.learningRate == project.training.learningRate * 0.2)
        }
    }

    @Test func clippingBoundsTheUpdate() throws {
        var project = tinyTrainingProject(staticSteps: 20, dynamicSteps: 0)
        project.training.weights.collision = 10_000
        project.training.gradientClipNorm = 1
        var reports: [TrainingProgress] = []
        _ = try NeuralClothTrainer(project: project).train(reportInterval: 1, progress: { reports.append($0) })
        #expect(reports.count == 20)
        #expect(reports.allSatisfy { $0.loss.isFinite && $0.gradientNorm?.isFinite == true })
        #expect(reports.contains { ($0.gradientNorm ?? 0) > 1 })
    }

    @Test func burnInResumesExactly() throws {
        var project = tinyTrainingProject()
        project.training.burnInFrames = 4
        let reference = try NeuralClothTrainer(project: project).train()
        let url = temporaryURL("burnin.nclothcheckpoint")
        defer { try? FileManager.default.removeItem(at: url) }
        var step = 0
        _ = try NeuralClothTrainer(project: project).train(shouldContinue: { step += 1; return step <= 4 }, checkpointURL: url)
        let resumed = try NeuralClothTrainer(project: project).train(checkpointURL: nil, resumeFrom: url)
        #expect(resumed == reference)
    }
}
