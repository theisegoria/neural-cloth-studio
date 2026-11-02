import Foundation
@testable import NeuralClothKit
import simd
import Testing

@Suite struct ProjectTests {
    @Test func demoProjectIsValidAndRoundTrips() throws {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        try project.validate()
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("demo-\(UUID().uuidString).nclothproject")
        defer { try? FileManager.default.removeItem(at: url) }
        try project.save(to: url)
        #expect(try ClothProject.load(from: url) == project)
    }

    @Test func truncatedArrayIsRefused() throws {
        let project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("bad-\(UUID().uuidString).nclothproject")
        defer { try? FileManager.default.removeItem(at: url) }
        try project.save(to: url)
        let file = url.appendingPathComponent("garment.vertices.f32")
        try Data(try Data(contentsOf: file).dropLast(4)).write(to: file)
        #expect(throws: ClothProjectError.self) { try ClothProject.load(from: url) }
    }
}

@Suite struct EnergyTests {
    /// The rest garment, unposed, has zero membrane and bending energy.
    @Test func restStateIsUnstrained() {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let rest = ClothRest(project: project)
        let e = ClothEnergy.evaluate(project: project, rest: rest, positions: project.garment.vertices)
        #expect(abs(e.membrane) < 1e-9)
        #expect(abs(e.bending) < 1e-9)
    }

    /// Uniform stretch by s gives the analytic plane-stress StVK energy per area.
    @Test func uniformStretchMatchesAnalyticMembrane() {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let rest = ClothRest(project: project)
        let s: Float = 1.1
        let e = ClothEnergy.evaluate(project: project, rest: rest, positions: project.garment.vertices.map { $0 * s })
        let (lambda, mu) = project.material.lame
        let strain = 0.5 * (Double(s * s) - 1)                   // E = strain * I (2x2)
        let psi = Double(mu) * 2 * strain * strain + 0.5 * Double(lambda) * (2 * strain) * (2 * strain)
        let area = rest.restArea.reduce(0.0) { $0 + Double($1) }
        #expect(abs(e.membrane - psi * area) / (psi * area) < 1e-3)
    }

    /// Lifting the garment by h raises gravity potential by total mass * g * h.
    @Test func gravityPotential() {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let rest = ClothRest(project: project)
        let base = ClothEnergy.evaluate(project: project, rest: rest, positions: project.garment.vertices).gravity
        let lifted = ClothEnergy.evaluate(project: project, rest: rest, positions: project.garment.vertices.map { $0 + SIMD3(0, 0.1, 0) }).gravity
        let mass = rest.vertexMass.reduce(0.0) { $0 + Double($1) }
        #expect(abs((lifted - base) - mass * 9.81 * 0.1) < 1e-4)
    }
}

@Suite struct ModelTests {
    @Test func modelFileRoundTripsAndInfers() throws {
        let k = 4, v = 10, f = 18
        func layer(_ i: Int, _ o: Int) -> DenseLayer {
            DenseLayer(inputs: i, outputs: o, weights: (0..<(i * o)).map { Float($0 % 7) * 0.01 }, bias: (0..<o).map { Float($0) * 0.001 })
        }
        var header = NeuralClothModelHeader(name: "t", garmentVertices: v, basisSize: k, driverJoints: ["a", "b"], featureSize: f,
                                            featureMean: .init(repeating: 0, count: f), featureScale: .init(repeating: 1, count: f),
                                            staticHidden: [8], dynamicHidden: 6, framesPerSecond: 30, hasDynamics: true)
        header.schema = "neural-cloth-model/1"
        let gru = GRUCell(inputs: f, hidden: 6, wz: layer(f, 6), wr: layer(f, 6), wn: layer(f, 6),
                          uz: DenseLayer(inputs: 6, outputs: 6, weights: .init(repeating: 0.02, count: 36), bias: .init(repeating: 0, count: 6)),
                          ur: DenseLayer(inputs: 6, outputs: 6, weights: .init(repeating: 0.02, count: 36), bias: .init(repeating: 0, count: 6)),
                          un: DenseLayer(inputs: 6, outputs: 6, weights: .init(repeating: 0.02, count: 36), bias: .init(repeating: 0, count: 6)))
        let model = NeuralClothModel(header: header, staticLayers: [layer(f, 8), layer(8, k)], gru: gru, dynamicOutput: layer(6, k),
                                     basis: (0..<(k * 3 * v)).map { Float($0) * 1e-4 })
        let decoded = try NeuralClothModel(data: try model.encoded())
        #expect(decoded == model)
        let x = (0..<f).map { Float($0) * 0.1 }
        let (w, state) = decoded.step(features: x, state: [])
        #expect(w.count == k && state.count == 6 && w.allSatisfy(\.isFinite))
        #expect(decoded.displacement(weights: w).count == v)
    }
}

@Suite struct GravityContactTests {
    @Test func interiorContactUsesTriangle() {
        let search = TriangleContactSearch(positions: [[0,0,0],[10,0,0],[0,10,0]],triangles: [[0,1,2]])
        let hit = search.nearest([3,3,-0.01])!
        #expect(simd_distance(hit.point,[3,3,0]) < 1e-6)
        #expect(hit.normal == SIMD3<Float>(0,0,1))
        #expect(simd_dot(SIMD3<Float>(3,3,-0.01)-hit.point,hit.normal) < 0)
    }
    @Test func gravityFeatureParity() {
        let p = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        var seq = p.sequences[0]
        seq.rotations[0] = simd_quatf(angle: .pi/2, axis: [0,0,1])
        let f = Kinematics.features(skeleton:p.skeleton,sequence:seq,frame:0,drivers:[0],gravity:[0,-9.81,0])
        #expect(f.count == 15)
        #expect(abs(f[12]+9.81)<1e-5 && abs(f[13])<1e-5)
        let zero = Kinematics.features(skeleton:p.skeleton,sequence:seq,frame:0,drivers:[0],gravity:.zero)
        #expect(Array(zero.suffix(3)) == [0,0,0])
    }
}

@Suite struct BodyShapeTests {
    private func model(version: Int, featureSize f: Int, joints: [String] = []) -> NeuralClothModel {
        let k = 3, v = 4, h = 5
        func layer(_ i: Int, _ o: Int) -> DenseLayer {
            DenseLayer(inputs: i, outputs: o, weights: (0..<(i * o)).map { Float(($0 * 7) % 11) * 0.03 - 0.1 }, bias: (0..<o).map { Float($0) * 0.01 })
        }
        func square() -> DenseLayer { DenseLayer(inputs: h, outputs: h, weights: (0..<(h * h)).map { Float($0 % 3) * 0.02 }, bias: .init(repeating: 0, count: h)) }
        var header = NeuralClothModelHeader(name: "t", garmentVertices: v, basisSize: k, driverJoints: ["a"], featureSize: f,
                                            featureMean: .init(repeating: 0.1, count: f), featureScale: .init(repeating: 2, count: f),
                                            staticHidden: [6], dynamicHidden: h, framesPerSecond: 30, hasDynamics: true)
        header.schema = "neural-cloth-model/\(version)"; header.featureRootJoint = "a"
        header.topologyIdentity = String(repeating: "a", count: 16); header.materialSHA256 = String(repeating: "b", count: 64); header.trainingSHA256 = String(repeating: "c", count: 64)
        if version == 3 { header.shapeJoints = joints; header.shapeSpaceSHA256 = ClothProvenance.noShapes }
        return NeuralClothModel(header: header, staticLayers: [layer(f, 6), layer(6, k)],
                                gru: GRUCell(inputs: f, hidden: h, wz: layer(f, h), wr: layer(f, h), wn: layer(f, h), uz: square(), ur: square(), un: square()),
                                dynamicOutput: layer(h, k), basis: (0..<(k * 3 * v)).map { Float($0) * 1e-3 })
    }

    /// A cylinder of radius 0.04 about a 0.3 m bone gives exactly those numbers.
    @Test func shapeFeaturesMeasureTheBone() {
        let p = DemoProject.make(segments: 24, rings: 16, seconds: 1, shapes: 1)
        let f = p.shapeFeatures()
        #expect(f.count == 2)
        #expect(abs(f[0] - 0.3) < 1e-5)
        #expect(abs(f[1] - 0.04) < 1e-4)
        let thick = p.variants[1].shapeFeatures()
        #expect(abs(thick[1] - 0.05) < 1e-4)
    }

    @Test func shapesAndGravityRoundTrip() throws {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1, shapes: 2)
        project.sequences[0].gravity = [0, 0, 0]
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("shape-\(UUID().uuidString).nclothproject")
        defer { try? FileManager.default.removeItem(at: url) }
        try project.save(to: url)
        let back = try ClothProject.load(from: url)
        #expect(back == project)
        #expect(back.sequences[0].gravity == SIMD3<Float>(0, 0, 0))
        #expect(back.variants.count == 3)
    }

    @Test func schemaOneProjectStillLoads() throws {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("one-\(UUID().uuidString).nclothproject")
        defer { try? FileManager.default.removeItem(at: url) }
        try project.save(to: url)
        let file = url.appendingPathComponent("project.json")
        let text = try String(contentsOf: file, encoding: .utf8).replacingOccurrences(of: "neural-cloth-project\\/2", with: "neural-cloth-project\\/1")
        #expect(text.contains("project\\/1"))
        try text.write(to: file, atomically: true, encoding: .utf8)
        #expect(try ClothProject.load(from: url) == project)
    }

    @Test func shapeWithoutJointsIsRefused() {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1, shapes: 1)
        project.training.shapeJoints = nil
        #expect(throws: ClothProjectError.self) { try project.validate() }
    }

    /// Different shapes must reach the network and the skinned targets.
    @Test func datasetFramesCarryShapeAndGravity() throws {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1, shapes: 1)
        project.sequences[0].gravity = [0, -1.62, 0]
        let data = try TrainingDataset(project: project)
        let frames = data.inputs(for: [.init(sequence: 0, frame: 3, shape: 0), .init(sequence: 0, frame: 3, shape: 1)])
        #expect(data.featureSize == 6 * project.training.driverJoints.count + 9 + 2)
        #expect(frames[0].features.count == data.featureSize)
        #expect(abs(frames[1].features.last! - frames[0].features.last! - 0.01) < 1e-4)
        #expect(frames[0].gravity == [0, -1.62, 0])
        #expect(frames[0].blendedSkin == frames[1].blendedSkin)
        #expect(frames[0].bodyPoints != frames[1].bodyPoints)
        #expect(data.rests[1].restArea.reduce(0, +) > data.rests[0].restArea.reduce(0, +))
    }

    /// The graph validates its tensor shapes on construction. No GPU work runs here.
    @Test func gradedTrainerGraphBuilds() throws {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1, shapes: 2)
        project.training.batchSize = 2; project.training.window = 4
        let trainer = try NeuralClothTrainer(project: project)
        #expect(trainer.graded)
        let model = NeuralClothModelHeader(name: "", garmentVertices: 0, basisSize: 0, driverJoints: [], featureSize: 0, featureMean: [], featureScale: [], staticHidden: [], dynamicHidden: 0, framesPerSecond: 0, hasDynamics: false)
        #expect(model.version == 3)
    }

    @Test func modelV3RoundTrips() throws {
        let m = model(version: 3, featureSize: 15 + 4, joints: ["x", "y"])
        let back = try NeuralClothModel(data: try m.encoded())
        #expect(back == m)
        #expect(back.header.shapeSize == 4)
    }

    @Test func modelV3RefusesWrongFeatureSize() throws {
        let m = model(version: 3, featureSize: 15, joints: ["x"])
        #expect(throws: ClothProjectError.self) { try NeuralClothModel(data: try m.encoded()) }
    }

    /// Migration changes the format, not the behaviour: the output ignores the new inputs, and basis is untouched.
    @Test func migrationPreservesOutputForAnyShape() throws {
        let old = try NeuralClothModel(data: try model(version: 2, featureSize: 15).encoded())
        let migrated = try old.migrated(shapeJoints: ["x", "y"])
        #expect(migrated.header.version == 3 && migrated.header.featureSize == 19)
        let decoded = try NeuralClothModel(data: try migrated.encoded())
        let x = (0..<15).map { Float($0) * 0.13 - 0.5 }
        var (oldState, newState) = ([Float](), [Float]())
        for step in 0..<4 {
            let a = old.step(features: x, state: oldState), b = decoded.step(features: x + [Float(step), 0.3, -2, 7], state: newState)
            for (u, v) in zip(a.weights, b.weights) { #expect(abs(u - v) < 1e-6) }
            oldState = a.state; newState = b.state
        }
        #expect(decoded.basis == old.basis)
    }

    /// Conditioning moves scale from weights to basis vectors: displacement stays, and weights fall under the limit.
    @Test func conditioningBoundsWeightsAndKeepsDisplacement() throws {
        let m = try NeuralClothModel(data: try model(version: 2, featureSize: 15).encoded())
        let x = (0..<15).map { Float($0) * 0.13 - 0.5 }
        let peaks = m.step(features: x, state: []).weights.map(abs), limit = peaks.max()! / 8
        let bounded = m.conditioned(peaks: peaks, limit: limit)
        let (a, b) = (m.step(features: x, state: []), bounded.step(features: x, state: []))
        for w in b.weights { #expect(abs(w) <= limit * 1.0001) }
        for (u, v) in zip(m.displacement(weights: a.weights), bounded.displacement(weights: b.weights)) {
            #expect(simd_length(u - v) <= 1e-4 * max(simd_length(u), 1e-3))
        }
        #expect(m.conditioned(peaks: peaks, limit: peaks.max()! * 2) == m)
    }

    @Test func modelV1CannotMigrate() throws {
        var m = model(version: 2, featureSize: 15); m.header.schema = "neural-cloth-model/1"
        #expect(throws: ClothProjectError.self) { try m.migrated() }
    }
}
