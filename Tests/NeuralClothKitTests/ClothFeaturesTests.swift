import Foundation
import simd
import Testing
@testable import NeuralClothKit

struct ClothFeaturesTests {
    @Test func layoutMatchesKinematics() {
        let project = DemoProject.make(shapes: 2)
        let layout = ClothFeatureLayout(training: project.training, skeleton: project.skeleton)
        let shape = project.shapeFeatures()
        for seq in project.sequences {
            for frame in 0..<seq.frameCount {
                let gravity = seq.gravity ?? project.material.gravity
                let actual = layout.features(sequence: seq, frame: frame, skeleton: project.skeleton, gravity: gravity, shape: shape)
                let expected = Kinematics.features(skeleton: project.skeleton, sequence: seq, frame: frame,
                                                   drivers: layout.drivers, gravity: gravity) + shape
                #expect(actual == expected && actual.count == layout.size)
            }
        }
    }

    @Test func streamMatchesSequenceFeatures() {
        let project = DemoProject.make(shapes: 2)
        let layout = ClothFeatureLayout(training: project.training, skeleton: project.skeleton)
        for seq in project.sequences {
            let gravity = seq.gravity ?? project.material.gravity
            let shape = project.shapeFeatures()
            var stream = ClothFeatureStream(layout: layout, framesPerSecond: seq.framesPerSecond)
            for _ in 0..<2 {
                stream.reset()
                for frame in 0..<seq.frameCount {
                    let rotations = layout.drivers.map { seq.rotation(frame: frame, joint: $0, jointCount: project.skeleton.count) }
                    let root = seq.rotation(frame: frame, joint: 0, jointCount: project.skeleton.count)
                    let actual = stream.push(driverRotations: rotations, rootRotation: root, rootTranslation: seq.rootTranslations[frame],
                                             gravity: gravity, shape: shape)
                    #expect(actual == layout.features(sequence: seq, frame: frame, skeleton: project.skeleton, gravity: gravity, shape: shape))
                }
            }
        }
    }
}

extension RuntimeExportTests {
    @Test(arguments: [1, 3, 4]) func generatedFeatureBuildersMatchKinematics(version: Int) throws {
        let legacy = version == 1
        var project = tinyTrainingProject()
        project.training.shapeJoints = legacy ? nil : project.skeleton.names
        // Nonzero root acceleration exercises the first-frame padding and reset paths.
        for f in 0..<project.sequences[0].frameCount {
            project.sequences[0].rootTranslations[f] = SIMD3(Float(f * f) / 16384, -Float(f) / 8192, Float(f % 3) / 32768)
        }
        var second = project.sequences[0]
        second.name = "Second gravity"
        second.gravity = [0.25, -6, 0.5]
        project.sequences.append(second)
        if version == 4 {
            project.training.rootFeatures = .headingFree
            let heading = simd_quatf(angle: 0.65, axis: SIMD3(0, 1, 0))
            for f in 0..<project.sequences[0].frameCount {
                project.sequences[0].rotations[f * project.skeleton.count] = heading * project.sequences[0].rotations[f * project.skeleton.count]
            }
        }
        var model = try NeuralClothDryRun.run(project: project, batches: 1).model
        if legacy {
            model.header.schema = "neural-cloth-model/1"
            model.header.shapeJoints = nil
            model.header.shapeSpaceSHA256 = nil
            model.header.featureSize -= 3
            model.header.featureMean.removeLast(3)
            model.header.featureScale.removeLast(3)
            let layer = model.staticLayers[0]
            let size = model.header.featureSize
            let weights = (0..<layer.outputs).flatMap { row in layer.weights[(row * layer.inputs)..<(row * layer.inputs + size)] }
            model.staticLayers[0] = DenseLayer(inputs: size, outputs: layer.outputs, weights: weights, bias: layer.bias)
            model.header.hasDynamics = false
            model.gru = nil
            model.dynamicOutput = nil
        }
        let layout = try ClothFeatureLayout(model: model.header, skeleton: project.skeleton)
        let shape = project.shapeFeatures()
        var rows: [Float] = [], expected: [Float] = []
        let folder = temporaryURL("features")
        defer { try? FileManager.default.removeItem(at: folder) }
        let files = try NeuralClothRuntimeExport.write(to: folder, model: ("model.nclothmodel", model.encoded()))
        for seq in project.sequences {
            let gravity = seq.gravity ?? project.material.gravity
            for frame in 0..<seq.frameCount {
                if frame == 0 { rows.append(1) } else { rows.append(0) }
                let joints = layout.drivers + [0]
                for joint in joints {
                    let q = seq.rotation(frame: frame, joint: joint, jointCount: project.skeleton.count).vector
                    rows += [q.x, q.y, q.z, q.w]
                }
                let root = seq.rootTranslations[frame]
                rows += [root.x, root.y, root.z, gravity.x, gravity.y, gravity.z] + shape
                expected += layout.features(sequence: seq, frame: frame, skeleton: project.skeleton, gravity: gravity, shape: shape)
            }
        }
        let damaged = folder.appendingPathComponent("oversized.nclothmodel")
        var oversized = model
        oversized.header.garmentVertices = Int.max
        try oversized.encoded().write(to: damaged)
        let input = folder.appendingPathComponent("input.f32")
        try rows.withUnsafeBytes { Data($0) }.write(to: input)
        let c = folder.appendingPathComponent("features.c")
        let swift = folder.appendingPathComponent("main.swift")
        try Data(Self.featuresC.utf8).write(to: c)
        try Data(Self.featuresSwift.utf8).write(to: swift)
        for (tool, args, name) in [
            ("/usr/bin/cc", ["-std=c99", "-Wall", "-Wextra", "-pedantic", "-Werror", "-O2", files.cSource.path, c.path, "-lm"], "c"),
            ("/usr/bin/swiftc", ["-O", files.swift.path, swift.path], "swift"),
        ] {
            let binary = folder.appendingPathComponent(name)
            let output = folder.appendingPathComponent(name + ".f32")
            let build = try #require(try runTool(tool, args + ["-o", binary.path]))
            try #require(build.status == 0, "\(build.output)")
            let run = try #require(try runTool(binary.path, [files.model!.path, input.path, output.path]))
            try #require(run.status == 0, "\(run.output)")
            if version == 3 {
                let refused = try #require(try runTool(binary.path, [damaged.path, input.path, output.path + ".bad"]))
                #expect(refused.status != 0)
            }
            let actual = try Data(contentsOf: output).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            #expect(actual.count == expected.count)
            let worst = zip(actual, expected).map { abs($0 - $1) }.max() ?? .infinity
            #expect(worst <= 1e-6, "\(name) largest difference \(worst)")
        }
    }

    private static let featuresC = #"""
    #include "neural_cloth_runtime.h"
    #include <stdio.h>
    #include <string.h>
    int main(int argc, char **argv) {
        ncr_model *m;
        if (argc != 4 || ncr_load_file(argv[1], &m) != NCR_OK) return 2;
        FILE *in = fopen(argv[2], "rb"), *out = fopen(argv[3], "wb");
        if (!in || !out) return 3;
        if (strcmp(ncr_driver_name(m, 0), "shoulder") || ncr_driver_name(m, -1)) return 4;
        int q = 4 * ncr_driver_count(m), f = ncr_feature_size(m), size = q + 11 + ncr_shape_input_size(m);
        float row[size], features[f];
        ncr_feature_state state;
        ncr_features_reset(&state);
        while (fread(row, sizeof(float), (size_t)size, in) == (size_t)size) {
            if (row[0]) ncr_features_reset(&state);
            ncr_features(m, &state, row + 1, row + 1 + q, row + 5 + q, row + 8 + q, row + 11 + q, features);
            if (fwrite(features, sizeof(float), (size_t)f, out) != (size_t)f) return 5;
        }
        fclose(in); fclose(out); ncr_free(m);
        return 0;
    }
    """#

    private static let featuresSwift = #"""
    import Foundation
    let args = CommandLine.arguments
    let model: NeuralClothRuntime
    do { model = try NeuralClothRuntime(contentsOf: URL(fileURLWithPath: args[1])) }
    catch { exit(2) }
    let bytes = try Data(contentsOf: URL(fileURLWithPath: args[2]))
    let rows = bytes.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    var stream = NeuralClothFeatures(model: model), features: [Float] = []
    let q = stream.driverJoints.count * 4, size = q + 11 + 2 * stream.shapeJoints.count
    for start in stride(from: 0, to: rows.count, by: size) {
        if rows[start] != 0 { stream.reset() }
        func quat(_ i: Int) -> SIMD4<Float> { SIMD4(rows[i], rows[i+1], rows[i+2], rows[i+3]) }
        func xyz(_ i: Int) -> SIMD3<Float> { SIMD3(rows[i], rows[i+1], rows[i+2]) }
        let root = start + 1 + q
        features += stream.push(driverRotations: stride(from: start+1, to: root, by: 4).map(quat),
                                rootRotation: quat(root), rootTranslation: xyz(root+4), gravity: xyz(root+7),
                                shape: Array(rows[(root+10)..<(start+size)]))
    }
    try features.withUnsafeBytes { Data($0) }.write(to: URL(fileURLWithPath: args[3]))
    """#
}

extension ClothFeaturesTests {
    @Test func headingFreeIgnoresYaw() {
        let project = tinyTrainingProject()
        let rig = project.skeleton
        var initial = project.sequences[0]
        let horizontal = simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(1, 0, 0))
        initial.rotations[0] = horizontal
        var rotated = initial
        let yaw = simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(0, 1, 0))
        rotated.rootTranslations = initial.rootTranslations.map(yaw.act)
        for f in 0..<initial.frameCount {
            rotated.rotations[f * rig.count] = yaw * initial.rotations[f * rig.count]
            let a = Kinematics.features(skeleton: rig, sequence: initial, frame: f, drivers: [0, 1], gravity: project.material.gravity, rootHeadingFree: true)
            let b = Kinematics.features(skeleton: rig, sequence: rotated, frame: f, drivers: [0, 1], gravity: project.material.gravity, rootHeadingFree: true)
            #expect(zip(a, b).allSatisfy { abs($0 - $1) < 1e-5 })
        }
        #expect(Kinematics.features(skeleton: rig, sequence: initial, frame: 0, drivers: [0, 1]) !=
                Kinematics.features(skeleton: rig, sequence: rotated, frame: 0, drivers: [0, 1]))
    }
}
