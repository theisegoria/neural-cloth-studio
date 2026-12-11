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
}
