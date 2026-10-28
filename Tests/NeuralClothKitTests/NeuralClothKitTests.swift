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
        let header = NeuralClothModelHeader(name: "t", garmentVertices: v, basisSize: k, driverJoints: ["a", "b"], featureSize: f,
                                            featureMean: .init(repeating: 0, count: f), featureScale: .init(repeating: 1, count: f),
                                            staticHidden: [8], dynamicHidden: 6, framesPerSecond: 30, hasDynamics: true)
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
