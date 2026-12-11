import Foundation
import Testing
@testable import NeuralClothKit

extension ModelTests {
    @Test func v4RoundTripsAndV3Unchanged() throws {
        var project = tinyTrainingProject()
        let implicit = try NeuralClothDryRun.run(project: project, batches: 1).model
        project.training.rootFeatures = .local
        let explicit = try NeuralClothDryRun.run(project: project, batches: 1).model
        #expect(implicit.header.version == 3 && implicit.header.rootFeatures == nil)
        #expect(try implicit.encoded() == explicit.encoded())
        project.training.rootFeatures = .headingFree
        let headingFree = try NeuralClothDryRun.run(project: project, batches: 1).model
        #expect(headingFree.header.version == 4 && headingFree.header.rootHeadingFree)
        #expect(try NeuralClothModel(data: headingFree.encoded()) == headingFree)
        #expect(try headingFree.migrated() == headingFree)
    }

    @Test func headerFramesPerSecondIsDeterministicForMixedRates() throws {
        var project = tinyTrainingProject(dynamicSteps: 0)
        var first = project.sequences[0]
        first.framesPerSecond = 24
        first.name = "First"
        project.sequences.insert(first, at: 0)
        let a = try NeuralClothDryRun.run(project: project, batches: 1).model
        let b = try NeuralClothTrainer(project: project).exportModel(includeDynamics: false)
        #expect(a.header.framesPerSecond == 24 && b.header.framesPerSecond == 24)
        // The dry run labels its model, so compare equal assembly paths separately.
        #expect(try a.encoded() == NeuralClothDryRun.run(project: project, batches: 1).model.encoded())
        #expect(try b.encoded() == NeuralClothTrainer(project: project).exportModel(includeDynamics: false).encoded())
    }

    @Test func overflowingHeaderIsRefused() throws {
        var model = try randomModel(for: tinyTrainingProject())
        model.header.staticHidden[0] = Int.max
        #expect(throws: ClothProjectError.self) { try NeuralClothModel(data: model.encoded()) }

        var checkpoint = try NeuralClothTrainer(project: tinyTrainingProject()).checkpoint()
        let bytes = try checkpoint.encoded()
        checkpoint.header.tensors[0].shape = [Int.max, 2]
        let header = try NeuralClothCheckpoint.encoder().encode(checkpoint.header)
        let oldLength = bytes.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 8, as: UInt32.self))) }
        var length = UInt32(header.count).littleEndian
        var corrupt = Data(bytes.prefix(8))
        withUnsafeBytes(of: &length) { corrupt.append(contentsOf: $0) }
        corrupt.append(header)
        corrupt.append(bytes[(12 + oldLength)...])
        #expect(throws: ClothProjectError.self) { try NeuralClothCheckpoint(data: corrupt) }
    }

    @Test func bundledDemoMatchesAndImprovesCloth() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
        let modelFile = root.appendingPathComponent("Sources/NeuralClothStudio/Resources/DemoSleeve.nclothmodel")
        let model = try NeuralClothModel(data: Data(contentsOf: modelFile))
        let project = DemoProject.make()
        try model.checkCompatible(with: project)
        let evaluation = try ClothEvaluation.evaluate(project: project, model: model)
        #expect(evaluation.neural.total < evaluation.skinned.total)
    }
}
