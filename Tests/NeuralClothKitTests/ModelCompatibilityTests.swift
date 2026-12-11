import Testing
@testable import NeuralClothKit

struct ModelCompatibilityTests {
    @Test func equalVertexCountDoesNotAdmitAnotherGarment() throws {
        var project = tinyTrainingProject()
        let model = try NeuralClothDryRun.run(project: project, batches: 1).model
        try model.checkCompatible(with: project)
        project.garment.vertices[0].x += 0.001
        #expect(model.compatibility(with: project) == [.topology])
        #expect(throws: ClothProjectError.self) { try GLTFExporter.export(project: project, model: model) }
        #expect(throws: ClothProjectError.self) { try USDExporter.usda(project: project, model: model) }
        #expect(throws: ClothProjectError.self) { try ClothEvaluation.evaluate(project: project, model: model) }
    }

    @Test func missingDriverIsNamed() throws {
        var project = tinyTrainingProject()
        let model = try NeuralClothDryRun.run(project: project, batches: 1).model
        let driver = try #require(model.header.driverJoints.first)
        let index = try #require(project.skeleton.names.firstIndex(of: driver))
        project.skeleton.names[index] += "-renamed"
        #expect(model.compatibility(with: project).contains(.missingDriver(driver)))
    }
}
