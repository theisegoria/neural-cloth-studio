import Foundation
@testable import NeuralClothKit
import simd
import Testing

@Suite struct WindingTests {
    static func flipped(_ t: [SIMD3<UInt32>]) -> [SIMD3<UInt32>] { t.map { SIMD3($0.x, $0.z, $0.y) } }

    /// The demo arm is wound outward (since the 17 November fix): orienting it changes nothing.
    @Test func outwardBodyIsLeftAlone() {
        let p = DemoProject.make(segments: 12, rings: 10, seconds: 1)
        let (triangles, report) = MeshWinding.oriented(p.body.triangles, positions: p.body.vertices)
        #expect(triangles == p.body.triangles)
        #expect(report.isClean && report.components == 1 && report.boundaryEdges > 0 && report.nonManifoldEdges == 0)
    }

    /// An inside-out body (every face inward, the demo's old bug) is turned back exactly.
    @Test func insideOutBodyIsTurnedOut() {
        let p = DemoProject.make(segments: 12, rings: 10, seconds: 1)
        let (triangles, report) = MeshWinding.oriented(Self.flipped(p.body.triangles), positions: p.body.vertices)
        #expect(triangles == p.body.triangles)
        #expect(report.invertedComponents == 1 && report.invertedTriangles == p.body.triangles.count)
    }

    /// A few faces wound against their neighbours are flipped to match; the rest stay.
    @Test func inconsistentFacesAreMadeToAgree() {
        let p = DemoProject.make(segments: 12, rings: 10, seconds: 1)
        var mixed = p.body.triangles
        for i in [3, 40, 41, 77] { mixed[i] = SIMD3(mixed[i].x, mixed[i].z, mixed[i].y) }
        let (triangles, report) = MeshWinding.oriented(mixed, positions: p.body.vertices)
        #expect(triangles == p.body.triangles)
        #expect(report.flippedTriangles == 4 && report.inconsistentComponents == 1 && report.invertedComponents == 0)
    }

    /// The garment keeps its own outside: only disagreeing faces flip, never the whole sleeve.
    @Test func garmentIsNeverTurnedInsideOut() {
        let p = DemoProject.make(segments: 12, rings: 10, seconds: 1)
        let inverted = Self.flipped(p.garment.triangles)
        let (triangles, report) = MeshWinding.oriented(inverted, positions: p.garment.vertices, outward: false)
        #expect(triangles == inverted && report.isClean)
    }

    /// Two separate closed boxes, one inside out: each piece is judged on its own.
    @Test func piecesAreOrientedSeparately() {
        func box(_ offset: SIMD3<Float>, base: UInt32) -> ([SIMD3<Float>], [SIMD3<UInt32>]) {
            let v: [SIMD3<Float>] = [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]].map { $0 + offset }
            let t: [SIMD3<UInt32>] = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[2,3,7],[2,7,6],[1,2,6],[1,6,5],[0,4,7],[0,7,3]]
            return (v, t.map { $0 &+ base })
        }
        let a = box(.zero, base: 0), b = box([3, 0, 0], base: 8)
        let (out, report) = MeshWinding.oriented(a.1 + Self.flipped(b.1), positions: a.0 + b.0)
        #expect(out == a.1 + b.1)
        #expect(report.components == 2 && report.invertedComponents == 1 && report.boundaryEdges == 0)
    }

    /// Regression for the collapsed-sleeve bug: importing a scene whose body is wound inward gives a body wound outward,
    /// with a note, so contact normals point out of the arm and the skinned sleeve sits outside it.
    @Test func importTurnsAnInsideOutBodyOutward() throws {
        var project = DemoProject.make(segments: 12, rings: 10, seconds: 1)
        project.body.triangles = Self.flipped(project.body.triangles)
        let doc = try GLTFDocument(data: try GLTFExporter.export(project: project, model: nil), baseURL: nil)
        let summary = try GLTFImporter.summary(doc)
        let result = try GLTFImporter.importProject(doc, options: GLTFImportOptions(body: try #require(summary.suggestedBody),
                                                                                     garment: try #require(summary.suggestedGarment)))
        #expect(result.notes.contains { $0.contains("inside out") })
        #expect(result.project.body.triangles == DemoProject.make(segments: 12, rings: 10, seconds: 1).body.triangles)
        let p = result.project
        let matrices = Kinematics.skinningMatrices(skeleton: p.skeleton, model: Kinematics.modelTransforms(skeleton: p.skeleton, sequence: p.sequences[0], frame: 0))
        let body = Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices)
        let garment = Kinematics.skin(p.garment.vertices, skin: p.garment.skin, matrices: matrices)
        let search = TriangleContactSearch(positions: body, triangles: p.body.triangles)
        for x in garment { let c = try #require(search.nearest(x)); #expect(simd_dot(c.normal, x - c.point) > 0) }
    }
}

@Suite struct GarmentCheckTests {
    @Test func demoIsReadyToTrain() {
        let check = GarmentCheck.run(DemoProject.make(segments: 8, rings: 8, seconds: 1), batches: 1)
        #expect(check.canTrain)
        #expect(!check.issues.contains { $0.severity != .info })
        #expect(check.dryRun?.measuredFrames ?? 0 > 0)
    }

    @Test func insideOutBodyIsAnErrorWithAFix() throws {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        project.body.triangles = WindingTests.flipped(project.body.triangles)
        let check = GarmentCheck.run(project, batches: 0)
        let issue = try #require(check.issues.first { $0.id == "body-winding" })
        #expect(issue.severity == .error && issue.fix == .orientBody && !check.canTrain)
        let fixed = project.applying(.orientBody)
        #expect(fixed.body.triangles == DemoProject.make(segments: 8, rings: 8, seconds: 1).body.triangles)
        #expect(GarmentCheck.run(fixed, batches: 0).canTrain)
    }

    /// A scene exported in centimetres is a warning that says how to export in metres.
    @Test func centimetreSceneIsAScaleWarning() throws {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        project.body.vertices = project.body.vertices.map { $0 * 100 }
        project.garment.vertices = project.garment.vertices.map { $0 * 100 }
        let issue = try #require(GarmentCheck.run(project, batches: 0).issues.first { $0.id == "scale" })
        #expect(issue.severity == .warning && issue.remedy.contains("metres"))
    }

    @Test func garmentAwayFromTheBodyIsAnError() {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        project.garment.vertices = project.garment.vertices.map { $0 + SIMD3(0, 5, 0) }
        #expect(GarmentCheck.run(project, batches: 0).issues.contains { $0.id == "placement" && $0.severity == .error })
    }

    @Test func nonManifoldGarmentEdgesAreAWarning() throws {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        // A fin: a third triangle on an edge two triangles already share.
        var uses: [SIMD2<UInt32>: Int] = [:]
        for t in project.garment.triangles { for (a, b) in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] { uses[SIMD2(min(a, b), max(a, b)), default: 0] += 1 } }
        let edge = try #require(uses.first { $0.value == 2 }?.key)
        project.garment.vertices.append(project.garment.vertices[Int(edge.x)] + SIMD3(0, 0.01, 0.01))
        project.garment.skin.joints.append(project.garment.skin.joints[Int(edge.x)])
        project.garment.skin.weights.append(project.garment.skin.weights[Int(edge.x)])
        project.garment.triangles.append(SIMD3(edge.x, edge.y, UInt32(project.garment.vertices.count - 1)))
        let check = GarmentCheck.run(project, batches: 0)
        #expect(check.garmentWinding.nonManifoldEdges == 1)
        #expect(check.issues.contains { $0.id == "non-manifold" && $0.severity == .warning })
    }

    @Test func shortMotionIsAnErrorWithARemedy() {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        project.training.window = 64
        let check = GarmentCheck.run(project, batches: 1)
        #expect(!check.canTrain)
        #expect(check.issues.contains { $0.severity == .error && !$0.remedy.isEmpty })
    }
}

@Suite struct QualificationTests {
    /// The per-frame report merges to the whole-project result, in order, and frames come back for every body.
    @Test func perFrameReportMergesToTheWholeResult() throws {
        let project = DemoProject.make(segments: 12, rings: 10, seconds: 1, shapes: 1)
        var frames: [ClothInputQualification.Frame] = []
        let merged = try #require(try ClothInputQualification.evaluate(project, frameStride: 3, chunk: 4) { frames.append($0) })
        let whole = try ClothInputQualification.evaluate(project, frameStride: 3)
        #expect(merged.samples == whole.samples && merged.failedSamples == whole.failedSamples && merged.frames == whole.frames)
        #expect(merged.minimumSignedDistance == whole.minimumSignedDistance)
        #expect(frames.count == whole.frames && Set(frames.map(\.variant)) == [0, 1])
        #expect(frames.map(\.frame) == frames.sorted { ($0.variant, $0.sequence, $0.frame) < ($1.variant, $1.sequence, $1.frame) }.map(\.frame))
        #expect(frames.reduce(0) { $0 + $1.samples } == whole.samples)
    }

    /// Seeding each query with the previous hit finds the same closest points as an unseeded search.
    @Test func seededQueriesMatchUnseeded() throws {
        let project = DemoProject.make(segments: 12, rings: 10, seconds: 1)
        let whole = try ClothInputQualification.evaluate(project, frameStride: 5)
        var reference = ClothInputQualification()
        let topology = TriangleContactTopology(rest: project.body.vertices, triangles: project.body.triangles)
        for f in stride(from: 0, to: project.sequences[0].frameCount, by: 5) {
            let m = Kinematics.skinningMatrices(skeleton: project.skeleton, model: Kinematics.modelTransforms(skeleton: project.skeleton, sequence: project.sequences[0], frame: f))
            let surface = TriangleContactSearch(topology: topology, positions: Kinematics.skin(project.body.vertices, skin: project.body.skin, matrices: m))
            let cloth = Kinematics.skin(project.garment.vertices, skin: project.garment.skin, matrices: m)
            for t in project.garment.triangles {
                for w in ClothInputQualification.barycentric {
                    let p = cloth[Int(t.x)] * w.x + cloth[Int(t.y)] * w.y + cloth[Int(t.z)] * w.z
                    let hit = try #require(surface.nearest(p))
                    let d = simd_dot(p - hit.point, hit.normal)
                    reference.samples += 1; reference.minimumSignedDistance = min(reference.minimumSignedDistance, d)
                    if d < reference.requiredClearance { reference.failedSamples += 1 }
                }
            }
        }
        #expect(whole.samples == reference.samples && whole.failedSamples == reference.failedSamples)
        #expect(whole.minimumSignedDistance == reference.minimumSignedDistance)
    }

    @Test func stoppingReturnsNil() throws {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        var calls = 0
        let result = try ClothInputQualification.evaluate(project, chunk: 2, shouldContinue: { calls += 1; return calls < 3 }) { _ in }
        #expect(result == nil)
    }
}

@Suite struct ViewportGeometryTests {
    @Test func rayPicksTheNearestTriangle() throws {
        let positions: [SIMD3<Float>] = [[-1, -1, 0], [1, -1, 0], [0, 1, 0], [-1, -1, -1], [1, -1, -1], [0, 1, -1]]
        let triangles: [SIMD3<UInt32>] = [[3, 4, 5], [0, 1, 2]]
        let hit = try #require(ViewportGeometry.pick(ViewportRay(origin: [0, 0, 5], direction: [0, 0, -1]), positions: positions, triangles: triangles))
        #expect(hit.triangle == 1 && abs(hit.distance - 5) < 1e-5)
        #expect(abs(hit.barycentric.sum() - 1) < 1e-5)
        #expect(ViewportGeometry.pick(ViewportRay(origin: [5, 5, 5], direction: [0, 0, -1]), positions: positions, triangles: triangles) == nil)
    }

    @Test func cameraRayAndProjectionAreInverse() throws {
        var camera = OrbitCamera()
        camera.frame(min: [-0.5, 0, -0.2], max: [0.5, 1.8, 0.2])
        for ortho in [false, true] {
            camera.orthographic = ortho
            let size = SIMD2<Float>(1200, 800), point = SIMD2<Float>(300, 520)
            let ray = camera.ray(at: point, viewSize: size)
            let back = try #require(camera.project(ray.at(2), viewSize: size))
            #expect(simd_distance(back, point) < 0.05)
        }
    }

    /// The demo sleeve is an open tube: two boundary loops, one per cuff, each a closed ring.
    @Test func sleeveHasTwoCuffLoops() {
        let p = DemoProject.make(segments: 12, rings: 10, seconds: 1)
        let loops = ViewportGeometry.boundaryLoops(triangles: p.garment.triangles)
        #expect(loops.count == 2)
        #expect(loops.allSatisfy { $0.count == loops[0].count && $0.count >= 8 })
    }

    @Test func mirrorMapPairsLeftAndRight() {
        let rest: [SIMD3<Float>] = [[-0.2, 1, 0], [0.2, 1, 0], [0, 1.5, 0], [0.5, 0, 0]]
        let map = ViewportGeometry.mirrorMap(rest, tolerance: 0.001)
        #expect(map[0] == 1 && map[1] == 0 && map[2] == 2 && map[3] == nil)
        var pins = Set<UInt32>()
        ViewportGeometry.apply([0], to: &pins, erase: false, mirror: map)
        #expect(pins == [0, 1])
    }

    /// The viewport's posing matches the library's evaluation path for a model (same inputs, same garment).
    @Test func viewportBodyPosesLikeTheModelRunsIt() throws {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let model = try randomModel(for: project)
        let figure = ViewportBody(project, shape: nil, model: model)
        var state: [Float] = []
        let posed = figure.pose(sequence: 0, frame: 7, model: model, state: &state)
        #expect(posed.garment.count == project.garment.vertices.count && state.count == model.header.dynamicHidden)
        let plain = figure.pose(sequence: 0, frame: 7, model: nil, state: &state)
        #expect(zip(posed.garment, plain.garment).contains { simd_distance($0, $1) > 0 })
        #expect(posed.body == plain.body)
    }
}

@Suite struct ModelEncodingTests {
    /// The header's JSON keys are sorted, so one model always encodes to the same bytes (it didn't always: the
    /// unsorted encoder made `dryRunIsDeterministic` fail now and then).
    @Test func encodingIsByteStable() throws {
        let model = try randomModel(for: DemoProject.make(segments: 6, rings: 6, seconds: 1))
        let first = try model.encoded()
        for _ in 0..<50 { #expect(try model.encoded() == first) }
        #expect(try NeuralClothModel(data: first) == model)
    }
}
