import Foundation
@testable import NeuralClothKit
import Testing

/// A v3 model with random weights for `project` (gravity feature, no shapes): what training would export, without the GPU.
func randomModel(for project: ClothProject, basis k: Int = 5, hidden h: Int = 10, staticHidden: [Int] = [16, 12],
                 dynamics: Bool = true, seed: UInt64 = 7) throws -> NeuralClothModel {
    var random = SplitMix64(seed: seed)
    let f = 6 * project.training.driverJoints.count + 9, v = project.garment.vertices.count
    func values(_ n: Int, _ scale: Float) -> [Float] { (0..<n).map { _ in random.normal() * scale } }
    func layer(_ i: Int, _ o: Int, bias: Bool = true) -> DenseLayer {
        DenseLayer(inputs: i, outputs: o, weights: values(i * o, (2 / Float(i)).squareRoot()), bias: bias ? values(o, 0.1) : .init(repeating: 0, count: o))
    }
    var header = NeuralClothModelHeader(name: project.name, garmentVertices: v, basisSize: k, driverJoints: project.training.driverJoints,
                                        featureSize: f, featureMean: values(f, 0.3), featureScale: values(f, 0.2).map { 1 + abs($0) },
                                        staticHidden: staticHidden, dynamicHidden: h, framesPerSecond: 30, hasDynamics: dynamics)
    header.shapeJoints = []; header.shapeSpaceSHA256 = ClothProvenance.noShapes
    header.featureRootJoint = project.skeleton.names[0]; header.topologyIdentity = ClothProvenance.topology(project.garment)
    header.materialSHA256 = try ClothProvenance.digest(project.material); header.trainingSHA256 = try ClothProvenance.training(project)
    var layers: [DenseLayer] = [], inputs = f
    for o in staticHidden + [k] { layers.append(layer(inputs, o)); inputs = o }
    let gru = dynamics ? GRUCell(inputs: f, hidden: h, wz: layer(f, h), wr: layer(f, h), wn: layer(f, h),
                                 uz: layer(h, h, bias: false), ur: layer(h, h, bias: false), un: layer(h, h, bias: false)) : nil
    let model = NeuralClothModel(header: header, staticLayers: layers, gru: gru, dynamicOutput: dynamics ? layer(h, k) : nil, basis: values(k * 3 * v, 0.01))
    return try NeuralClothModel(data: try model.encoded())      // exactly what a file holds
}

/// Runs a command; nil when the tool is missing or fails to start.
@discardableResult
func runTool(_ path: String, _ arguments: [String], in directory: URL? = nil) throws -> (status: Int32, output: String)? {
    guard FileManager.default.isExecutableFile(atPath: path) else { return nil }
    let process = Process(), pipe = Pipe()
    process.executableURL = URL(fileURLWithPath: path); process.arguments = arguments
    process.currentDirectoryURL = directory
    process.standardOutput = pipe; process.standardError = pipe
    do { try process.run() } catch { return nil }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    return (process.terminationStatus, String(decoding: data, as: UTF8.self))
}

@Suite struct RuntimeExportTests {
    static let harnessC = #"""
    #include "neural_cloth_runtime.h"
    #include <stdio.h>
    #include <stdlib.h>
    int main(int argc, char **argv) {
        ncr_model *m;
        int f, k, h, v, frames, t;
        FILE *in, *out;
        float *x, *s, *w, *d;
        if (argc != 5 || ncr_load_file(argv[1], &m) != NCR_OK) return 2;
        f = ncr_feature_size(m); k = ncr_basis_size(m); h = ncr_state_size(m); v = ncr_vertex_count(m); frames = atoi(argv[3]);
        in = fopen(argv[2], "rb"); out = fopen(argv[4], "wb");
        if (!in || !out) return 3;
        x = malloc(sizeof(float) * f); s = calloc((size_t)h + 1, sizeof(float)); w = malloc(sizeof(float) * k); d = malloc(sizeof(float) * 3 * v);
        for (t = 0; t < frames; t++) {
            if (fread(x, sizeof(float), (size_t)f, in) != (size_t)f) return 4;
            ncr_step(m, x, h ? s : NULL, w); ncr_displacement(m, w, d);
            fwrite(w, sizeof(float), (size_t)k, out); fwrite(d, sizeof(float), (size_t)(3 * v), out);
        }
        fclose(in); fclose(out); ncr_free(m); free(x); free(s); free(w); free(d);
        return 0;
    }
    """#
    static let harnessSwift = #"""
    import Foundation
    let a = CommandLine.arguments
    let model = try NeuralClothRuntime(contentsOf: URL(fileURLWithPath: a[1]))
    let input = try Data(contentsOf: URL(fileURLWithPath: a[2])), f = model.header.featureSize
    let all = input.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    var state: [Float] = [], out: [Float] = []
    for t in 0..<Int(a[3])! {
        let (w, next) = model.step(features: Array(all[(t * f)..<((t + 1) * f)]), state: state)
        state = next; out += w; out += model.displacement(weights: w)
    }
    try out.withUnsafeBytes { Data($0) }.write(to: URL(fileURLWithPath: a[4]))
    """#

    /// Features of every demo frame, and the Swift model's weights and displacement for them, frame after frame.
    func reference(_ model: NeuralClothModel, _ project: ClothProject) -> (features: [Float], frames: Int, expected: [Float]) {
        let seq = project.sequences[0]
        var features: [Float] = [], expected: [Float] = [], state: [Float] = []
        for frame in 0..<seq.frameCount {
            let x = Kinematics.features(skeleton: project.skeleton, sequence: seq, frame: frame, drivers: [0, 1], gravity: project.material.gravity)
            let (w, next) = model.step(features: x, state: state)
            state = next; features += x; expected += w
            expected += model.displacement(weights: w).flatMap { [$0.x, $0.y, $0.z] }
        }
        return (features, seq.frameCount, expected)
    }

    func compare(_ output: URL, _ expected: [Float]) throws {
        let got = try Data(contentsOf: output).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        #expect(got.count == expected.count)
        let worst = zip(got, expected).map { abs($0 - $1) }.max() ?? .infinity
        #expect(worst <= 1e-5, "largest difference \(worst)")
    }

    /// Both the generated C and the generated Swift, compiled for real, reproduce `NeuralClothModel` within 1e-5, for a
    /// basis narrower and wider than the GRU and for a static-only model.
    @Test(arguments: [(5, 10, true), (12, 6, true), (4, 8, false)])
    func generatedRuntimesMatchTheModel(k: Int, h: Int, dynamics: Bool) throws {
        let project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        let model = try randomModel(for: project, basis: k, hidden: h, dynamics: dynamics)
        let directory = temporaryURL("runtime")
        defer { try? FileManager.default.removeItem(at: directory) }
        let files = try NeuralClothRuntimeExport.write(to: directory, model: ("demo.nclothmodel", try model.encoded()))
        #expect(throws: ClothProjectError.self) { try NeuralClothRuntimeExport.write(to: directory) }      // never overwrites
        let (features, frames, expected) = reference(model, project)
        let input = directory.appendingPathComponent("features.f32")
        try features.withUnsafeBytes { Data($0) }.write(to: input)

        try Data(Self.harnessC.utf8).write(to: directory.appendingPathComponent("harness.c"))
        if let build = try runTool("/usr/bin/cc", ["-std=c99", "-Wall", "-Wextra", "-pedantic", "-Werror", "-O2",
                                                    files.cSource.path, directory.appendingPathComponent("harness.c").path, "-lm",
                                                    "-o", directory.appendingPathComponent("harness-c").path]) {
            #expect(build.status == 0, "\(build.output)")
            let output = directory.appendingPathComponent("c.f32")
            let run = try runTool(directory.appendingPathComponent("harness-c").path, [files.model!.path, input.path, "\(frames)", output.path])
            #expect(run?.status == 0)
            try compare(output, expected)
        }

        let swiftc = ["/usr/bin/swiftc", "/Library/Developer/CommandLineTools/usr/bin/swiftc"].first { FileManager.default.isExecutableFile(atPath: $0) }
        try Data(Self.harnessSwift.utf8).write(to: directory.appendingPathComponent("main.swift"))
        if let swiftc, let build = try runTool(swiftc, ["-O", files.swift.path, directory.appendingPathComponent("main.swift").path,
                                                        "-o", directory.appendingPathComponent("harness-swift").path]) {
            #expect(build.status == 0, "\(build.output)")
            let output = directory.appendingPathComponent("swift.f32")
            let run = try runTool(directory.appendingPathComponent("harness-swift").path, [files.model!.path, input.path, "\(frames)", output.path])
            #expect(run?.status == 0, "\(run?.output ?? "")")
            try compare(output, expected)
        }
    }
}
