import Foundation
@testable import NeuralClothKit
import simd
import Testing

@Suite struct GLTFTests {
    /// Posed garment and body positions for every frame, for comparing two projects that
    /// should describe the same motion even if their skeletons are built differently.
    func posed(_ p: ClothProject) -> [[SIMD3<Float>]] {
        p.sequences.flatMap { seq in
            (0..<seq.frameCount).flatMap { f -> [[SIMD3<Float>]] in
                let m = Kinematics.skinningMatrices(skeleton: p.skeleton, model: Kinematics.modelTransforms(skeleton: p.skeleton, sequence: seq, frame: f))
                return [Kinematics.skin(p.garment.vertices, skin: p.garment.skin, matrices: m), Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: m)]
            }
        }
    }
    func maxDistance(_ a: [[SIMD3<Float>]], _ b: [[SIMD3<Float>]]) -> Float {
        zip(a, b).map { zip($0, $1).map(simd_distance).max() ?? 0 }.max() ?? .infinity
    }
    func importBack(_ data: Data) throws -> GLTFImportResult {
        let doc = try GLTFDocument(data: data, baseURL: nil)
        let summary = try GLTFImporter.summary(doc)
        return try GLTFImporter.importProject(doc, options: GLTFImportOptions(body: try #require(summary.suggestedBody),
                                                                               garment: try #require(summary.suggestedGarment)))
    }

    @Test func demoRoundTripsThroughGLB() throws {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let result = try importBack(try GLTFExporter.export(project: project, model: nil))
        let p = result.project
        #expect(p.skeleton.names == project.skeleton.names)
        #expect(p.skeleton.parents == project.skeleton.parents)
        #expect(p.garment.triangles == project.garment.triangles)
        #expect(p.body.triangles == project.body.triangles)
        #expect(p.pinned == project.pinned)
        #expect(p.sequences.map(\.frameCount) == project.sequences.map(\.frameCount))
        #expect(Set(p.training.driverJoints) == ["shoulder", "elbow"])
        #expect(maxDistance(posed(p), posed(project)) < 1e-5)
    }

    @Test func summaryListsMeshesAndClips() throws {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let summary = try GLTFImporter.summary(try GLTFDocument(data: try GLTFExporter.export(project: project, model: nil), baseURL: nil))
        #expect(summary.objects.map(\.name) == ["Body", "Demo sleeve"])
        #expect(summary.objects.allSatisfy { $0.isSkinned && $0.vertexCount == 72 })
        #expect(summary.clips.count == 1 && summary.clips[0].name == "elbow flexion")
        #expect(abs(summary.clips[0].duration - 29.0 / 30) < 1e-5)
    }

    /// An unskinned garment in the rest pose gets weights from the body surface.
    @Test func unskinnedGarmentGetsTransferredWeights() throws {
        let project = DemoProject.make(segments: 12, rings: 8, seconds: 1)
        let data = try GLTFExporter.export(project: project, model: nil, includeBody: true, skinGarment: false)
        let result = try importBack(data)
        #expect(result.notes.contains { $0.contains("transferred") })
        let original = project.garment.skin, transferred = result.project.garment.skin
        var error: Float = 0
        for v in original.joints.indices {
            // Weight on the elbow joint, wherever it sits in the four slots.
            func elbow(_ s: Skin) -> Float { (0..<4).reduce(0) { $0 + (s.joints[v][$1] == 1 ? s.weights[v][$1] : 0) } }
            error = max(error, abs(elbow(original) - elbow(transferred)))
        }
        #expect(error < 0.15)
        #expect(maxDistance(posed(result.project), posed(project)) < 0.02)
    }

    /// A static, unweighted root bone is removed and the moving joint below it becomes the
    /// training root, keeping its animated translation.
    @Test func staticRootBoneIsCollapsedAndTranslationsSurvive() throws {
        let demo = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let n = demo.skeleton.count + 1
        var restLocal = [DemoProject.translation(SIMD3(0, 1, 0))] + demo.skeleton.restLocal
        restLocal[1] = DemoProject.translation(SIMD3(0.1, 0, 0))
        func shift(_ m: SurfaceMesh) -> SurfaceMesh {
            var m = m
            m.vertices = m.vertices.map { $0 + SIMD3(0.1, 1, 0) }
            m.skin.joints = m.skin.joints.map { $0 &+ 1 }
            return m
        }
        let seq = demo.sequences[0]
        var rotations: [simd_quatf] = [], translations: [SIMD3<Float>] = []
        for f in 0..<seq.frameCount {
            rotations.append(simd_quatf(ix: 0, iy: 0, iz: 0, r: 1))
            translations.append(SIMD3(0, 1, 0))
            for j in 0..<demo.skeleton.count {
                rotations.append(seq.rotation(frame: f, joint: j, jointCount: demo.skeleton.count))
                translations.append(j == 0 ? SIMD3(0.1, 0.05 * sin(Float(f) * 0.3), 0) : SIMD3(0.3, 0, 0))
            }
        }
        var training = demo.training; training.driverJoints = ["shoulder", "elbow"]
        // Inverse binds for the shifted meshes: joint world rest is root(0,1,0) * local.
        var model = [simd_float4x4](repeating: matrix_identity_float4x4, count: n)
        for j in 0..<n { model[j] = j == 0 ? restLocal[0] : model[j - 1] * restLocal[j] }
        let rig = Skeleton(names: ["root"] + demo.skeleton.names, parents: [-1, 0, 1], restLocal: restLocal, inverseBind: model.map(\.inverse))
        let project = ClothProject(name: "Sleeve", skeleton: rig, body: shift(demo.body), garment: shift(demo.garment), pinned: demo.pinned,
                                   material: demo.material, training: training,
                                   sequences: [PoseSequence(name: "walk", framesPerSecond: 30, rotations: rotations,
                                                            rootTranslations: (0..<seq.frameCount).map { _ in SIMD3(0, 1, 0) }, translations: translations)])
        try project.validate()
        let result = try importBack(try GLTFExporter.export(project: project, model: nil))
        #expect(result.project.skeleton.names == ["shoulder", "elbow"])
        #expect(result.notes.contains { $0.contains("root") })
        let roots = result.project.sequences[0].rootTranslations
        #expect((roots.map(\.y).max() ?? 0) - (roots.map(\.y).min() ?? 0) > 0.05)
        #expect(maxDistance(posed(result.project), posed(project)) < 1e-4)
    }

    @Test func bakedModelBecomesMorphTargets() throws {
        let project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        let k = 3, v = project.garment.vertices.count, f = 18
        func layer(_ i: Int, _ o: Int) -> DenseLayer {
            DenseLayer(inputs: i, outputs: o, weights: (0..<(i * o)).map { Float($0 % 5) * 0.02 - 0.03 }, bias: (0..<o).map { Float($0) * 0.01 })
        }
        let header = NeuralClothModelHeader(schema: "neural-cloth-model/1", name: "t", garmentVertices: v, basisSize: k, driverJoints: ["shoulder", "elbow"], featureSize: f,
                                            featureMean: .init(repeating: 0, count: f), featureScale: .init(repeating: 1, count: f),
                                            staticHidden: [8], dynamicHidden: 0, framesPerSecond: 30, hasDynamics: false)
        let model = NeuralClothModel(header: header, staticLayers: [layer(f, 8), layer(8, k)], gru: nil, dynamicOutput: nil,
                                     basis: (0..<(k * 3 * v)).map { sin(Float($0)) * 0.01 })
        let doc = try GLTFDocument(data: try GLTFExporter.export(project: project, model: model), baseURL: nil)
        let garment = try #require(doc.meshes.first { $0.name == project.name })
        let targets = try #require(garment.primitives[0].targets)
        #expect(targets.count == k)
        #expect(try doc.floats(targets[1]["POSITION"]!) == Array(model.basis[3 * v ..< 6 * v]))
        let anim = doc.animations[0]
        let channel = try #require(anim.channels.first { $0.target.path == "weights" })
        let weights = try doc.floats(anim.samplers[channel.sampler].output)
        let seq = project.sequences[0]
        #expect(weights.count == seq.frameCount * k)
        let expected = model.step(features: Kinematics.features(skeleton: project.skeleton, sequence: seq, frame: 5, drivers: [0, 1]), state: []).weights
        #expect(Array(weights[5 * k ..< 6 * k]) == expected)
    }

    @Test func malformedFilesAreRefused() throws {
        #expect(throws: GLTFError.self) { try GLTFDocument(data: Data((0..<64).map { UInt8($0) }), baseURL: nil) }
        let glb = try GLTFExporter.export(project: DemoProject.make(segments: 4, rings: 6, seconds: 1), model: nil)
        #expect(throws: GLTFError.self) { try GLTFDocument(data: glb.prefix(40), baseURL: nil) }
        // A valid container whose accessor points past the end of the buffer.
        var doc = try GLTFDocument(data: glb, baseURL: nil)
        doc.buffers[0] = doc.buffers[0].prefix(16)
        #expect(throws: GLTFError.self) { try GLTFImporter.importProject(doc, options: GLTFImportOptions(body: 2, garment: 3)) }
    }

    @Test func translationsRoundTripThroughProjectFiles() throws {
        var project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        let n = project.skeleton.count, frames = project.sequences[0].frameCount
        project.sequences[0].translations = (0..<(frames * n)).map { SIMD3(Float($0) * 0.001, 0, 0) }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("t-\(UUID().uuidString).nclothproject")
        defer { try? FileManager.default.removeItem(at: url) }
        try project.save(to: url)
        #expect(try ClothProject.load(from: url) == project)
    }
}
