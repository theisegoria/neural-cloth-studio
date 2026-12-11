import Foundation
import Metal
import MetalPerformanceShadersGraph
@testable import NeuralClothKit
import simd
import Testing

/// CPU-side timings of the training input path, checkpoint I/O, qualification and the generated C runtime, on the
/// sample shirt. They print `PERF <name> wall <ms> cpu <ms>` lines and check that the results are unchanged; they assert
/// no speed, since other work shares the machine. Run them alone with `swift test --filter PerformanceTests`.
/// Nothing here touches the GPU.
@Suite(.serialized) struct PerformanceTests {
    static let shirtURL = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().appendingPathComponent("Samples/Shirt.glb")

    static func shirt() throws -> ClothProject {
        let summary = try GLTFImporter.inspect(shirtURL)
        return try GLTFImporter.importProject(from: shirtURL, options: GLTFImportOptions(body: try #require(summary.suggestedBody),
                                                                                        garment: try #require(summary.suggestedGarment))).project
    }

    /// Wall-clock and process CPU time (all threads) of `body`, in milliseconds.
    @discardableResult
    static func time<T>(_ name: String, repeat count: Int = 1, _ body: () throws -> T) rethrows -> (wall: Double, cpu: Double, value: T) {
        func cpu() -> Double { var t = timespec(); clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return Double(t.tv_sec) * 1e3 + Double(t.tv_nsec) / 1e6 }
        let c0 = cpu(), w0 = Date()
        var value = try body()
        for _ in 1..<max(count, 1) { value = try body() }
        let wall = Date().timeIntervalSince(w0) * 1e3 / Double(max(count, 1)), used = (cpu() - c0) / Double(max(count, 1))
        print("PERF \(name) wall \(String(format: "%.3f", wall)) ms cpu \(String(format: "%.3f", used)) ms")
        return (wall, used, value)
    }

    @Test func datasetAndBatchPreparation() throws {
        let project = try Self.shirt()
        print("PERF shirt garment \(project.garment.vertices.count) vertices, body \(project.body.vertices.count) vertices, \(project.body.triangles.count) body triangles")
        let dataset = try Self.time("dataset.build") { try TrainingDataset(project: project) }.value
        let c = project.training
        // Fresh windows every time, so nothing comes from the frame cache.
        let ids = (0..<4).map { _ in dataset.sampleWindows(batch: c.batchSize, window: c.window) }
        var k = 0
        let frames = Self.time("dataset.batch(128 frames, uncached)", repeat: 4) { () -> [FrameInputs] in
            defer { k += 1 }
            return dataset.inputs(for: ids[k])
        }.value
        #expect(frames.count == c.batchSize * c.window)
        #expect(frames.allSatisfy { $0.bodyPoints.allSatisfy(\.isFinite) && $0.bodyNormals.allSatisfy(\.isFinite) })
    }

    /// What `NeuralClothTrainer.feeds` built on the training thread before the packer: flattened, normalised arrays,
    /// then a Data copy for each graph input.
    static func flattenedFeeds(_ frames: [FrameInputs], _ dataset: TrainingDataset) -> [Data] {
        [frames.flatMap { dataset.normalise($0.features) }, frames.flatMap(\.blendedSkin), frames.flatMap(\.bodyPoints),
         frames.flatMap(\.bodyNormals), frames.flatMap(\.gravity), frames.flatMap(\.pinTargets)].map { $0.withUnsafeBytes { Data($0) } }
    }

    @Test func feedPacking() throws {
        let project = try Self.shirt()
        let dataset = try TrainingDataset(project: project)
        let c = project.training
        let frames = dataset.inputs(for: dataset.sampleWindows(batch: c.batchSize, window: c.window))
        let old = Self.time("feeds.flatten (training thread, before)", repeat: 8) { Self.flattenedFeeds(frames, dataset) }.value
        #expect(old.reduce(0) { $0 + $1.count } > 0)
        // After: the trainer packs each batch straight into shared buffers on the prefetch queue. Building the trainer
        // makes the graph and its buffers; nothing runs on the GPU here.
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        var training = project; training.training.dynamicSteps = 0
        let trainer = try NeuralClothTrainer(project: training)
        let ids = (0..<frames.count).map { _ in TrainingDataset.FrameID(sequence: 0, frame: 0) }
        let pack = Self.time("feeds.pack (prefetch queue, after)", repeat: 8) { trainer.packFeeds(ids: ids, frames: frames) }.value
        // The packed buffers hold exactly the flattened values.
        let tensors = [trainer.features, trainer.skin, trainer.bodyPoints, trainer.bodyNormals, trainer.gravityInput]
        for (tensor, expected) in zip(tensors, old) {
            let data = try #require(pack.feeds[tensor])
            var got = Data(count: expected.count)
            got.withUnsafeMutableBytes { data.mpsndarray().readBytes($0.baseAddress!, strideBytes: nil) }
            #expect(got == expected)
        }
    }

    @Test func checkpointEncodeAndDecode() throws {
        let project = try Self.shirt()
        let initial = NeuralClothInitialParameters(training: project.training, featureSize: 6 * project.training.driverJoints.count + 9,
                                                   vertices: project.garment.vertices.count)
        // Parameters and both Adam moments, as the trainer saves them, with a long run's reports.
        let tensors = initial.all.flatMap { [$0, $0, $0] }
        let report = TrainingProgress(phase: .statics, step: 25, phaseSteps: 20_000, loss: 1.5, membrane: 0.4, bending: 0.1, gravity: 0.2,
                                      collision: 0.7, inertia: 0, pinning: 0, stepsPerSecond: 40)
        let header = NeuralClothCheckpoint.Header(projectName: project.name, topologyIdentity: "t", trainingSHA256: "s", training: project.training,
                                                  phase: .statics, step: 20_000, samplerState: "1f", featureMean: [0], featureScale: [1],
                                                  tensors: tensors.enumerated().map { .init(name: "\($0.offset)", shape: $0.element.shape) },
                                                  reports: Array(repeating: report, count: 1_600), savedAt: "now")
        let checkpoint = NeuralClothCheckpoint(header: header, tensors: tensors.map(\.values))
        print("PERF checkpoint \(tensors.reduce(0) { $0 + $1.values.count }) floats")
        let data = try Self.time("checkpoint.encode", repeat: 4) { try checkpoint.encoded() }.value
        let back = try Self.time("checkpoint.decode", repeat: 4) { try NeuralClothCheckpoint(data: data) }.value
        #expect(back == checkpoint)
    }

    @Test func qualificationPerFrame() throws {
        var project = try Self.shirt()
        project.sequences = [project.sequences[0]]
        let stride = 4
        let whole = try Self.time("qualification.library(stride 4)") { try ClothInputQualification.evaluate(project, frameStride: stride) }.value
        print("PERF qualification result samples \(whole.samples) failed \(whole.failedSamples) minimum \(whole.minimumSignedDistance)")
        // What the app's Qualify sheet did before: each frame qualified on a one-frame copy of the motion.
        let n = project.skeleton.count, seq = project.sequences[0]
        let merged = try Self.time("qualification.app-per-frame(stride 4, before)") { () -> ClothInputQualification in
            var merged = ClothInputQualification()
            for f in Swift.stride(from: 0, to: seq.frameCount, by: stride) {
                let r = Array(seq.rotations[(f * n)..<((f + 1) * n)])
                let t = seq.translations.isEmpty ? [] : Array(seq.translations[(f * n)..<((f + 1) * n)])
                var one = project
                one.sequences = [PoseSequence(name: seq.name, framesPerSecond: seq.framesPerSecond, rotations: r + r + r,
                                              rootTranslations: Array(repeating: seq.rootTranslations[f], count: 3),
                                              translations: t.isEmpty ? [] : t + t + t, gravity: seq.gravity)]
                let q = try ClothInputQualification.evaluate(one, frameStride: 3)
                merged.frames += q.frames; merged.samples += q.samples; merged.failedSamples += q.failedSamples
                merged.minimumSignedDistance = min(merged.minimumSignedDistance, q.minimumSignedDistance)
            }
            return merged
        }.value
        #expect(merged.samples == whole.samples && merged.failedSamples == whole.failedSamples)
        #expect(merged.minimumSignedDistance == whole.minimumSignedDistance)
    }

    static let timingHarnessC = #"""
    #include "neural_cloth_runtime.h"
    #include <stdio.h>
    #include <stdlib.h>
    #include <time.h>
    static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e9 + t.tv_nsec; }
    int main(int argc, char **argv) {
        ncr_model *m; int f, k, h, v, t, frames = 400; double a, b, step = 0, disp = 0, check = 0;
        float *x, *s, *w, *d;
        if (argc != 2 || ncr_load_file(argv[1], &m) != NCR_OK) return 2;
        f = ncr_feature_size(m); k = ncr_basis_size(m); h = ncr_state_size(m); v = ncr_vertex_count(m);
        x = malloc(sizeof(float) * f); s = calloc((size_t)h + 1, sizeof(float)); w = malloc(sizeof(float) * k); d = malloc(sizeof(float) * 3 * v);
        for (t = 0; t < frames; t++) {
            int i; for (i = 0; i < f; i++) x[i] = (float)((i * 7 + t) % 13) * 0.1f;
            a = now(); ncr_step(m, x, h ? s : NULL, w); b = now(); step += b - a;
            ncr_displacement(m, w, d); disp += now() - b;
            check += d[(t * 31) % (3 * v)];
        }
        printf("%.1f %.1f %g\n", step / frames, disp / frames, check);
        ncr_free(m); free(x); free(s); free(w); free(d);
        return 0;
    }
    """#

    @Test func generatedCRuntimeInference() throws {
        let project = try Self.shirt()
        let model = try randomModel(for: project, basis: 64, hidden: 128, staticHidden: [256, 256], dynamics: true)
        let directory = temporaryURL("runtime-timing")
        defer { try? FileManager.default.removeItem(at: directory) }
        let files = try NeuralClothRuntimeExport.write(to: directory, model: ("shirt.nclothmodel", try model.encoded()))
        try Data(Self.timingHarnessC.utf8).write(to: directory.appendingPathComponent("timing.c"))
        guard let build = try runTool("/usr/bin/cc", ["-std=c99", "-O2", files.cSource.path, directory.appendingPathComponent("timing.c").path,
                                                      "-lm", "-o", directory.appendingPathComponent("timing").path]) else { return }
        #expect(build.status == 0, "\(build.output)")
        let run = try #require(try runTool(directory.appendingPathComponent("timing").path, [files.model!.path]))
        #expect(run.status == 0)
        let parts = run.output.split(separator: " ")
        print("PERF c-runtime(K 64, V \(project.garment.vertices.count), MLP 256x256, GRU 128) step \(parts[0]) ns disp \(parts[1]) ns per frame (checksum \(parts[2].trimmingCharacters(in: .whitespacesAndNewlines)))")
    }
}

extension PerformanceTests {
    @Test func optionalTrainingInputCosts() throws {
        var project = try Self.shirt()
        project.training.dynamicSteps = 0
        project.training.batchSize = 4
        let dataset = try TrainingDataset(project: project)
        let ids = dataset.sampleWindows(batch: 4, window: project.training.window)
        let snapshot = try randomModel(for: project, basis: project.training.basisSize,
                                       staticHidden: project.training.staticHidden, dynamics: false)
        var generation = 0
        func timeContacts(_ name: String, source: NeuralClothModel?) -> [FrameInputs] {
            Self.time(name, repeat: 3) {
                generation += 1
                dataset.setContactSource(source, generation: generation)
                return dataset.inputs(for: ids)
            }.value
        }
        let base = timeContacts("contacts.skinned (32 frames)", source: nil)
        let refreshed = timeContacts("contacts.predicted (32 frames)", source: snapshot)
        #expect(refreshed.count == base.count)
        guard MTLCreateSystemDefaultDevice() != nil else { return }
        let plainTrainer = try NeuralClothTrainer(project: project)
        project.training.burnInFrames = 4
        let burnInTrainer = try NeuralClothTrainer(project: project)
        Self.time("feeds.pack (32 frames, no burn-in)", repeat: 8) { plainTrainer.packFeeds(ids: ids, frames: base) }
        Self.time("feeds.pack (32 frames, 4 burn-in per window)", repeat: 8) { burnInTrainer.packFeeds(ids: ids, frames: base) }
    }
}
