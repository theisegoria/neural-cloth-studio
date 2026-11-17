import Foundation
@testable import NeuralClothKit
import simd
import Testing

@Suite struct TrainingInputTests {
    /// The demo sleeve sits 12 mm outside the arm, so every contact normal must point from the arm towards it and the
    /// skinned sleeve must carry no collision energy. Inward normals made training pull the sleeve inside the arm.
    @Test func demoContactNormalsPointOutOfTheArm() {
        let project = DemoProject.make(segments: 12, rings: 10, seconds: 1)
        let p = project.variants[0]
        let model = Kinematics.modelTransforms(skeleton: p.skeleton, sequence: p.sequences[0], frame: 0)
        let matrices = Kinematics.skinningMatrices(skeleton: p.skeleton, model: model)
        let body = Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices)
        let garment = Kinematics.skin(p.garment.vertices, skin: p.garment.skin, matrices: matrices)
        let search = TriangleContactSearch(positions: body, triangles: p.body.triangles)
        let contacts = garment.map { search.nearest($0)! }
        for (x, c) in zip(garment, contacts) { #expect(simd_dot(c.normal, x - c.point) > 0.005) }
        let terms = ClothEnergy.evaluate(project: p, rest: ClothRest(project: p), positions: garment,
                                         bodyPoints: contacts.map(\.point), bodyNormals: contacts.map(\.normal))
        #expect(terms.collision == 0)
    }

    /// Refitting a rest-pose BVH gives the same closest points and contact normals as building one per frame.
    @Test func refitContactMatchesRebuiltContact() {
        let project = DemoProject.make(segments: 12, rings: 10, seconds: 1, shapes: 1)
        for p in project.variants {
            let topology = TriangleContactTopology(rest: p.body.vertices, triangles: p.body.triangles)
            for frame in [0, 7, 19] {
                let model = Kinematics.modelTransforms(skeleton: p.skeleton, sequence: p.sequences[0], frame: frame)
                let matrices = Kinematics.skinningMatrices(skeleton: p.skeleton, model: model)
                let body = Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices)
                let rebuilt = TriangleContactSearch(positions: body, triangles: p.body.triangles)
                let refit = TriangleContactSearch(topology: topology, positions: body)
                let garment = Kinematics.skin(p.garment.vertices, skin: p.garment.skin, matrices: matrices)
                var probes = garment
                for (i, x) in garment.enumerated() { probes.append(x + SIMD3(Float(i % 7) - 3, Float(i % 5) - 2, Float(i % 3) - 1) * 0.01) }
                for (i, x) in probes.enumerated() {
                    // The refit tree alone, then seeded with the true nearest triangle, a far one and an invalid one.
                    let a = rebuilt.nearest(x)!
                    for hint in [nil, a.triangle, (37 * i) % p.body.triangles.count, -1] {
                        let b = refit.nearest(x, hint: hint)!
                        #expect(abs(simd_distance(x, a.point) - simd_distance(x, b.point)) <= 1e-6)
                        #expect(simd_distance(a.point, b.point) <= 1e-5 || a.triangle != b.triangle)
                        #expect(simd_dot(a.normal, b.normal) > 0.9999 || a.triangle != b.triangle)
                    }
                }
            }
        }
    }

    /// A body whose UV-seam duplicates stop coinciding when posed must weld per frame, exactly as a rebuild does.
    @Test func refitFallsBackWhenWeldedVerticesSeparate() {
        let rest: [SIMD3<Float>] = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]
        let triangles: [SIMD3<UInt32>] = [[0, 1, 2], [3, 4, 2]]
        let topology = TriangleContactTopology(rest: rest, triangles: triangles)
        var posed = rest; posed[3] = [1.2, 0, 0.1]
        let rebuilt = TriangleContactSearch(positions: posed, triangles: triangles)
        let refit = TriangleContactSearch(topology: topology, positions: posed)
        for x: SIMD3<Float> in [[1.05, -0.2, 0.3], [0.9, 0.1, -0.4], [1.3, 0.5, 0.2]] {
            let a = rebuilt.nearest(x)!, b = refit.nearest(x)!
            #expect(simd_distance(a.point, b.point) <= 1e-6 && simd_dot(a.normal, b.normal) > 0.9999)
        }
    }

    /// Prefetched batches are the batches the synchronous path would have drawn, in the same order.
    @Test func prefetchKeepsTheSampleSequence() throws {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1, shapes: 1)
        let a = try TrainingDataset(project: project), b = try TrainingDataset(project: project)
        let prefetch = TrainingBatchPrefetch(dataset: b, batch: 2, window: 4)
        for _ in 0..<5 {
            let ids = a.sampleWindows(batch: 2, window: 4), expected = a.inputs(for: ids)
            let got = prefetch.next()
            #expect(got.ids == ids)
            #expect(zip(got.frames, expected).allSatisfy { $0.bodyPoints == $1.bodyPoints && $0.features == $1.features && $0.blendedSkin == $1.blendedSkin })
        }
    }

    /// CPU cost of training inputs on a real project. Opt-in: NCS_BENCH_PROJECT=/path/to/garment.nclothproject.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["NCS_BENCH_PROJECT"] != nil))
    func trainingInputTiming() throws {
        let url = URL(fileURLWithPath: ProcessInfo.processInfo.environment["NCS_BENCH_PROJECT"]!)
        let project = try ClothProject.load(from: url)
        let data = try TrainingDataset(project: project, cacheBytes: 0)
        let batch = project.training.batchSize, window = project.training.window
        var ids = data.sampleWindows(batch: batch, window: window)
        let clock = ContinuousClock()
        let first = clock.measure { _ = data.inputs(for: ids) }
        var total = Duration.zero
        for _ in 0..<3 { ids = data.sampleWindows(batch: batch, window: window); total += clock.measure { _ = data.inputs(for: ids) } }
        let p = project.variants[0]
        let model = Kinematics.modelTransforms(skeleton: p.skeleton, sequence: p.sequences[0], frame: 0)
        let matrices = Kinematics.skinningMatrices(skeleton: p.skeleton, model: model)
        var body: [SIMD3<Float>] = []
        let skinning = clock.measure { body = Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices) }
        let rebuild = clock.measure { _ = TriangleContactSearch(positions: body, triangles: p.body.triangles) }
        let topology = TriangleContactTopology(rest: p.body.vertices, triangles: p.body.triangles)
        var search: TriangleContactSearch?
        let refit = clock.measure { search = TriangleContactSearch(topology: topology, positions: body) }
        let garment = Kinematics.skin(p.garment.vertices, skin: p.garment.skin, matrices: matrices)
        let queries = clock.measure { for x in garment { _ = search!.nearest(x) } }
        print("""
        training inputs: \(p.body.vertices.count) body vertices, \(p.body.triangles.count) triangles, \(garment.count) garment vertices, \
        \(batch * window) frames per step
          batch inputs: first \(first), mean of 3 \(total / 3)
          one frame on one core: body skinning \(skinning), contact rebuild \(rebuild), contact refit \(refit), \(garment.count) queries \(queries)
        """)
    }
}
