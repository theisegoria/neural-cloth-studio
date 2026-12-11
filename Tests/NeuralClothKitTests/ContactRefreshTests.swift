import Foundation
import Testing
@testable import NeuralClothKit

@Suite(.serialized) struct ContactRefreshTests {
    @Test func offIsUnchanged() throws {
        var project = tinyTrainingProject()
        let omitted = try NeuralClothTrainer(project: project).train()
        project.training.contactRefreshInterval = 0
        let off = try NeuralClothTrainer(project: project).train()
        #expect(try off.encoded() == omitted.encoded())
    }

    @Test(arguments: [49, 50, 51]) func resumeIsExactWithRefresh(stopAfter: Int) throws {
        var project = tinyTrainingProject(staticSteps: 51, dynamicSteps: 2)
        project.training.contactRefreshInterval = 50
        let reference = try NeuralClothTrainer(project: project).train()
        let url = temporaryURL("contacts.nclothcheckpoint")
        defer { try? FileManager.default.removeItem(at: url) }
        var step = 0
        _ = try NeuralClothTrainer(project: project).train(shouldContinue: { step += 1; return step <= stopAfter },
                                                          checkpointURL: url)
        let saved = try NeuralClothCheckpoint(contentsOf: url)
        #expect(saved.header.contactGeneration == (stopAfter == 49 ? 0 : stopAfter == 50 ? 1 : 2))
        #expect(saved.tensor(named: "contact.basis") != nil)
        let resumed = try NeuralClothTrainer(project: project).train(checkpointURL: nil, resumeFrom: url)
        #expect(resumed == reference)
    }

    @Test func refreshMovesContactsWhenDisplaced() throws {
        var project = tinyTrainingProject()
        project.pinned = [0, 1, 2]
        let dataset = try TrainingDataset(project: project)
        let ids = dataset.sampleWindows(batch: 1, window: 3)
        let before = dataset.inputs(for: ids)
        var model = try NeuralClothDryRun.run(project: project, batches: 1).model
        let last = model.staticLayers.removeLast()
        model.staticLayers.append(DenseLayer(inputs: last.inputs, outputs: last.outputs, weights: .init(repeating: 0, count: last.weights.count),
                                             bias: [1] + .init(repeating: 0, count: last.outputs - 1)))
        model.basis = .init(repeating: 0, count: model.basis.count)
        for v in project.garment.vertices.indices { model.basis[3 * v] = 0.05 }
        dataset.setContactSource(model, generation: 1)
        let updated = dataset.inputs(for: ids)
        #expect(updated.map(\.bodyPoints) != before.map(\.bodyPoints))
        #expect(updated.map(\.pinTargets) == before.map(\.pinTargets))
    }
}

extension ContactRefreshTests {
    @Test func flaredGarmentContactEnergy() throws {
        var project = tinyTrainingProject(staticSteps: 125, dynamicSteps: 0)
        project.name = "Flared test garment"
        project.garment.vertices = project.garment.vertices.map { p in
            let flare = 1 + 6 * max(0, p.x - 0.25)
            return [p.x, p.y * flare, p.z * flare]
        }
        let reference = try NeuralClothTrainer(project: project).train()
        let off = try ClothEvaluation.evaluate(project: project, model: reference).neural.collision
        project.training.contactRefreshInterval = 50
        let refreshed = try NeuralClothTrainer(project: project).train()
        let on = try ClothEvaluation.evaluate(project: project, model: refreshed).neural.collision
        #expect(on <= off, "Collision after refresh: \(on) J, skinned contacts: \(off) J")
    }
}
