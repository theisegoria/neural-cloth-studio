import Foundation
import MetalPerformanceShadersGraph
import simd
import Testing
@testable import NeuralClothKit

func foldedHingeProject() -> ClothProject {
    var project = tinyTrainingProject()
    let angle: Float = 3.1
    project.garment = SurfaceMesh(
        vertices: [[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0], [0, -0.1 * cos(angle), -0.1 * sin(angle)]],
        triangles: [[0, 1, 2], [1, 0, 3]],
        skin: Skin(joints: .init(repeating: .zero, count: 4), weights: .init(repeating: [1, 0, 0, 0], count: 4)))
    project.pinned = []
    return project
}

extension EnergyTests {
    @Test func bendingWrapsAcrossPi() {
        let project = foldedHingeProject(), rest = ClothRest(project: project)
        var posed = project.garment.vertices
        posed[3].z *= -1
        #expect(abs(abs(rest.restAngle[0]) - 3.1) < 1e-6)
        let expected = Double(project.material.bendingStiffness * rest.hingeWeight[0] * pow(2 * Float.pi - 6.2, 2))
        let measured = ClothEnergy.evaluate(project: project, rest: rest, positions: posed).bending
        #expect(abs(measured - expected) < 1e-8)
    }
}

extension EnergyParityTests {
    @Test func foldedHingeMatchesCPU() throws { try compare(foldedHingeProject(), dynamic: false) }
}

extension ProjectTests {
    @Test func collinearGarmentTriangleIsRefused() {
        var project = foldedHingeProject()
        project.garment.vertices[2] = [0.2, 0, 0]
        #expect(throws: ClothProjectError.invalid("garment triangle 0 has no area")) { try project.validate() }
    }
}

extension TrainingInputTests {
    @Test func degenerateBodyFaceGivesFiniteNormals() throws {
        let surface = TriangleContactSearch(positions: [[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0]],
                                            triangles: [[0, 1, 2], [0, 1, 3]])
        for query: SIMD3<Float> in [[0, 0, 0.1], [0.5, 0, 0.1], [1.5, 0, 0.1]] {
            let hit = try #require(surface.nearest(query))
            #expect(hit.normal.x.isFinite && hit.normal.y.isFinite && hit.normal.z.isFinite)
            #expect(hit.point.x.isFinite && hit.point.y.isFinite && hit.point.z.isFinite)
        }
    }
}

extension GLTFTests {
    @Test func importDropsDegenerateTriangles() throws {
        var project = tinyTrainingProject()
        let start = UInt32(project.body.vertices.count)
        project.body.vertices += [[2, 0, 0], [3, 0, 0], [4, 0, 0]]
        project.body.skin.joints += .init(repeating: .zero, count: 3)
        project.body.skin.weights += .init(repeating: [1, 0, 0, 0], count: 3)
        project.body.triangles.append([start, start + 1, start + 2])
        let imported = try importBack(GLTFExporter.export(project: project, model: nil))
        #expect(imported.notes.contains("1 degenerate body triangles were removed."))
        #expect(imported.project.body.triangles.count == project.body.triangles.count - 1)
    }
}

extension CheckpointTests {
    @Test func nonFiniteAtStepThreeKeepsThePriorCheckpoint() throws {
        let trainer = try NeuralClothTrainer(project: tinyTrainingProject(staticSteps: 20, dynamicSteps: 0))
        let basis = try #require(trainer.basis)
        let replacement = trainer.graph.placeholder(shape: basis.shape.ns, dataType: .float32, name: nil)
        let assign = trainer.graph.assign(basis.value, tensor: replacement, name: nil)
        let values = [Float](repeating: .nan, count: basis.shape.reduce(1, *))
        let input = MPSGraphTensorData(device: trainer.graphDevice, data: values.withUnsafeBytes { Data($0) },
                                       shape: basis.shape.ns, dataType: .float32)
        let url = temporaryURL("prior.nclothcheckpoint")
        defer { try? FileManager.default.removeItem(at: url) }
        var steps = 0
        do {
            _ = try trainer.train(reportInterval: 1000, shouldContinue: {
                steps += 1
                if steps == 3 {
                    _ = trainer.graph.run(with: trainer.queue, feeds: [replacement: input], targetTensors: [], targetOperations: [assign])
                }
                return true
            }, checkpointURL: url, checkpointInterval: 1)
            Issue.record("Expected a failure at step 3")
        } catch NeuralClothTrainingError.nonFinite(let step, let checkpoint, _) {
            #expect(step == 3)
            #expect(checkpoint == url)
        }
        #expect(try NeuralClothCheckpoint(contentsOf: url).header.step == 2)
    }

    @Test func nonFiniteStopsAtTheStep() throws {
        var project = tinyTrainingProject(staticSteps: 20, dynamicSteps: 0)
        project.material.collisionMargin = 10
        project.material.collisionStiffness = .greatestFiniteMagnitude
        let checkpoint = temporaryURL("nonfinite.nclothcheckpoint")
        defer { try? FileManager.default.removeItem(at: checkpoint) }
        let trainer = try NeuralClothTrainer(project: project)
        do {
            _ = try trainer.train(reportInterval: 1000, checkpointURL: checkpoint, checkpointInterval: 1)
            Issue.record("Expected the first loss to overflow")
        } catch NeuralClothTrainingError.nonFinite(let step, let saved, _) {
            #expect(step == 1)
            #expect(saved == nil)
        }
        #expect(!FileManager.default.fileExists(atPath: checkpoint.path))
    }
}
