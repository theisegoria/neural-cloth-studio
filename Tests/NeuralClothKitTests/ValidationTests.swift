import Foundation
@testable import NeuralClothKit
import Testing

@Suite struct ValidationTests {
    /// The tiny project with a second, held-out copy of its motion played backwards.
    func heldOutProject() -> ClothProject {
        var project = tinyTrainingProject(staticSteps: 2, dynamicSteps: 1)
        var held = project.sequences[0]; held.name = "held out"
        let joints = project.skeleton.count
        held.rotations = (0..<held.frameCount).reversed().flatMap { f in held.rotations[(f * joints)..<((f + 1) * joints)] }
        project.sequences.append(held)
        project.training.validationSequences = ["held out"]
        return project
    }

    /// Older project.json files have no validation field, and a configuration without one encodes exactly as before.
    @Test func validationFieldIsOptionalInJSON() throws {
        let plain = try JSONEncoder().encode(TrainingConfiguration())
        #expect(!String(decoding: plain, as: UTF8.self).contains("validationSequences"))
        #expect(try JSONDecoder().decode(TrainingConfiguration.self, from: plain).validationSequences == nil)
        var held = TrainingConfiguration(); held.validationSequences = ["a"]
        #expect(try JSONDecoder().decode(TrainingConfiguration.self, from: try JSONEncoder().encode(held)) == held)
    }

    @Test func projectFilesKeepTheValidationSet() throws {
        let project = heldOutProject()
        let url = temporaryURL("held.nclothproject")
        defer { try? FileManager.default.removeItem(at: url) }
        try project.save(to: url)
        #expect(try ClothProject.load(from: url).training.validationSequences == ["held out"])
    }

    @Test func trainingBatchesNeverDrawHeldOutSequences() throws {
        let data = try TrainingDataset(project: heldOutProject())
        #expect(data.trainingSequences == [0] && data.validationSequences == [1])
        for _ in 0..<20 { #expect(data.sampleWindows(batch: 4, window: 3).allSatisfy { $0.sequence == 0 }) }
        let held = data.validationWindows(batch: 4, window: 3, count: 2)
        #expect(held.count == 2 && held.joined().allSatisfy { $0.sequence == 1 })
        #expect(held == data.validationWindows(batch: 4, window: 3, count: 2))
    }

    @Test func unknownValidationSequenceIsRefused() {
        var project = tinyTrainingProject(); project.training.validationSequences = ["missing"]
        #expect(throws: ClothProjectError.self) { try TrainingDataset(project: project) }
        project.training.validationSequences = [project.sequences[0].name]
        #expect(throws: ClothProjectError.self) { try TrainingDataset(project: project) }
    }

    /// Reports carry a finite validation energy with a held-out set, and none without.
    @Test func progressReportsValidationEnergy() throws {
        var reports: [TrainingProgress] = []
        _ = try NeuralClothTrainer(project: heldOutProject()).train(reportInterval: 1, progress: { reports.append($0) })
        #expect(reports.count == 3 && reports.allSatisfy { $0.validation?.isFinite == true })
        var plain: [TrainingProgress] = []
        _ = try NeuralClothTrainer(project: tinyTrainingProject(staticSteps: 1, dynamicSteps: 0)).train(progress: { plain.append($0) })
        #expect(plain.count == 1 && plain[0].validation == nil)
    }
}
