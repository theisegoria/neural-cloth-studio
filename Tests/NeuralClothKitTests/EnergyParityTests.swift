import Foundation
import simd
import Testing
@testable import NeuralClothKit

@Suite(.serialized) struct EnergyParityTests {
    func compare(_ project: ClothProject, dynamic: Bool) throws {
        let trainer = try NeuralClothTrainer(project: project)
        let ids = trainer.dataset.sampleWindows(batch: project.training.batchSize, window: project.training.window)
        let gpu = try trainer.energyTerms(ids: ids, dynamic: dynamic)
        let model = try trainer.exportModel(includeDynamics: dynamic)
        let frames = trainer.dataset.inputs(for: ids), window = project.training.window
        var totals = [Double](repeating: 0, count: 6), state: [Float] = [], positions: [[SIMD3<Float>]] = []
        func vectors(_ x: [Float]) -> [SIMD3<Float>] {
            stride(from: 0, to: x.count, by: 3).map { SIMD3(x[$0], x[$0 + 1], x[$0 + 2]) }
        }
        for (i, id) in ids.enumerated() {
            if i % window == 0 { state = []; positions = [] }
            let frame = frames[i]
            var variant = trainer.dataset.variants[id.shape]
            variant.material.gravity = vectors(frame.gravity)[0]
            let weights: [Float]
            if dynamic {
                let step = model.step(features: frame.features, state: state)
                weights = step.weights; state = step.state
            } else { weights = model.staticWeights(frame.features) }
            let local = zip(variant.garment.vertices, model.displacement(weights: weights)).map(+)
            let m = frame.blendedSkin
            let posed = local.enumerated().map { v, x in
                let o = 12 * v
                return SIMD3(m[o] * x.x + m[o+1] * x.y + m[o+2] * x.z + m[o+3],
                             m[o+4] * x.x + m[o+5] * x.y + m[o+6] * x.z + m[o+7],
                             m[o+8] * x.x + m[o+9] * x.y + m[o+10] * x.z + m[o+11])
            }
            let previous = dynamic && positions.count >= 2 ? (positions[positions.count-1], positions[positions.count-2]) : nil
            let cpu = ClothEnergy.evaluate(project: variant, rest: trainer.dataset.rests[id.shape], positions: posed,
                previousPositions: previous, timeStep: trainer.timeStep, bodyPoints: vectors(frame.bodyPoints),
                bodyNormals: vectors(frame.bodyNormals), pinTargets: variant.pinned.isEmpty ? nil : vectors(frame.pinTargets))
            let values = [cpu.membrane, cpu.bending, cpu.gravity, cpu.collision, cpu.inertia, cpu.pinning]
            for j in totals.indices { totals[j] += values[j] }
            positions.append(posed)
        }
        for j in totals.indices {
            let count = j == 4 ? project.training.batchSize * max(window - 2, 1) : ids.count
            let cpu = totals[j] / Double(count)
            #expect(abs(Double(gpu[j]) - cpu) <= max(1e-6, abs(cpu) * 1e-4), "term \(j): GPU \(gpu[j]), CPU \(cpu)")
        }
        if dynamic { #expect(gpu[4] > 0) }
        #expect(throws: ClothProjectError.self) { try trainer.energyTerms(ids: [], dynamic: false) }
    }
    @Test func staticTermsMatchCPU() throws { try compare(tinyTrainingProject(), dynamic: false) }
    @Test func dynamicTermsIncludeInertia() throws { try compare(tinyTrainingProject(), dynamic: true) }
    @Test func pinnedAndGradedProjectsMatch() throws {
        var pinned = tinyTrainingProject(); pinned.pinned = [0, 1, 2, 3]
        try compare(pinned, dynamic: true)
        var graded = DemoProject.make(segments: 4, rings: 6, seconds: 1, shapes: 2)
        graded.training = pinned.training; graded.training.shapeJoints = graded.skeleton.names
        try compare(graded, dynamic: true)
    }
}
