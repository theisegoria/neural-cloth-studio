import Foundation
import NeuralClothKit
import simd

// neural-cloth: command-line training for Neural Cloth Studio projects.
//   neural-cloth demo <out.nclothproject>                  write the demo sleeve project
//   neural-cloth inspect <project>                         validate and summarise a project
//   neural-cloth train <project> -o <model.nclothmodel>    train (Ctrl-C stops and saves)
//       [--static-steps N] [--dynamic-steps N] [--batch N] [--window N] [--lr X] [--basis K] [--report N]
//       [--checkpoint FILE] [--checkpoint-interval N] [--resume FILE] [--validate NAME,NAME]
//       [--dry-run N]  CPU only: prepare N real batches, measure their energy, write the untrained step-0 network
//   neural-cloth evaluate <project> <model>                energy of the trained garment vs plain skinning
//   neural-cloth scene <scene.glb>                         list a glTF file's meshes and animations
//   neural-cloth import <scene.glb> -o <out.nclothproject> build a project from a glTF scene
//       [--body NAME] [--garment NAME] [--clips A,B] [--fps N] [--name NAME]
//   neural-cloth export-gltf <project> [model] -o <out.glb> the rig, body and garment (+ baked model) as glTF
//   neural-cloth export-usd <project> [model] -o <out.usda|out.usdz>  the same as UsdSkel text USD or a USDZ package
//   neural-cloth export-runtime <model> -o <dir>           reference Swift and C99 inference sources next to the model
//   neural-cloth mcp [--root DIR]                          stdio MCP server (no training) confined to DIR

let usage = """
usage: neural-cloth demo <out.nclothproject> [--shapes N]
       neural-cloth inspect <project.nclothproject>
       neural-cloth qualify <project.nclothproject> [-o receipt.json] [--stride N]
       neural-cloth train <project.nclothproject> -o <model.nclothmodel> [--static-steps N] [--dynamic-steps N] [--contact-refresh N]
                          [--lr-schedule cosine] [--clip N] [--burn-in N] [--root-features heading-free]
                          [--batch N] [--window N] [--lr X] [--basis K] [--report N]
                          [--checkpoint FILE] [--checkpoint-interval N] [--resume FILE] [--validate NAME,NAME]
                          [--dry-run N]   (no GPU: N batches through the CPU input path, step-0 model written to -o)
       neural-cloth check <project.nclothproject> [--batches N]
       neural-cloth evaluate <project.nclothproject> <model.nclothmodel>
       neural-cloth migrate <model.nclothmodel> -o <out.nclothmodel> [--shape-joints a,b,c]
       neural-cloth scene <scene.glb|scene.gltf>
       neural-cloth import <scene.glb|scene.gltf> -o <out.nclothproject> [--body NAME] [--garment NAME]
                           [--clips NAME,NAME] [--fps N] [--name NAME]
       neural-cloth export-gltf <project.nclothproject> [model.nclothmodel] -o <out.glb> [--body yes|no]
       neural-cloth export-usd <project.nclothproject> [model.nclothmodel] -o <out.usda|out.usdz> [--body yes|no]
       neural-cloth export-runtime <model.nclothmodel> -o <dir>
       neural-cloth mcp [--root DIR]
"""

struct Arguments {
    var positional: [String] = [], options: [String: String] = [:]
    init(_ raw: ArraySlice<String>) throws {
        var it = raw.makeIterator()
        while let a = it.next() {
            if a.hasPrefix("-") {
                guard let value = it.next() else { throw CLIError("option \(a) needs a value") }
                options[a] = value
            } else { positional.append(a) }
        }
    }
    func int(_ key: String) throws -> Int? {
        guard let s = options[key] else { return nil }
        guard let v = Int(s) else { throw CLIError("\(key) expects an integer") }; return v
    }
    func float(_ key: String) throws -> Float? {
        guard let s = options[key] else { return nil }
        guard let v = Float(s) else { throw CLIError("\(key) expects a number") }; return v
    }
}
struct CLIError: Error, CustomStringConvertible { let description: String; init(_ s: String) { description = s } }

/// Set by SIGINT; polled by the training loop.
final class StopFlag: @unchecked Sendable {
    private let lock = NSLock(); private var stopped = false
    var isStopped: Bool { lock.withLock { stopped } }
    func stop() { lock.withLock { stopped = true } }
}

func url(_ path: String) -> URL { URL(fileURLWithPath: (path as NSString).expandingTildeInPath) }

func inspect(_ project: ClothProject) {
    let rest = ClothRest(project: project)
    let mass = rest.vertexMass.reduce(0, +)
    print("""
    \(project.name)
      skeleton    \(project.skeleton.count) joints; drivers \(project.training.driverJoints.joined(separator: ", "))
      body        \(project.body.vertices.count) vertices, \(project.body.triangles.count) triangles
      garment     \(project.garment.vertices.count) vertices, \(project.garment.triangles.count) triangles, \(rest.hinges.count) hinges, \(project.pinned.count) pinned, \(String(format: "%.3f", mass)) kg
      body shapes \(project.shapes.count) beyond the base body; shape inputs \(project.shapeInputSize)
      sequences   \(project.sequences.map { "\($0.name) (\($0.frameCount) frames @ \($0.framesPerSecond) fps)" }.joined(separator: "; "))
      network     K=\(project.training.basisSize), static \(project.training.staticHidden), GRU \(project.training.dynamicHidden), window \(project.training.window), batch \(project.training.batchSize)
    """)
}

/// Mean per-frame energy of the garment over every frame: plain skinning vs the model.
func evaluate(_ project: ClothProject, _ model: NeuralClothModel) throws {
    let e = try ClothEvaluation.evaluate(project: project, model: model)
    func row(_ name: String, _ a: Double, _ b: Double) { print(String(format: "  %-10@ %14.6f %14.6f", name as NSString, a, b)) }
    print("mean energy per frame over \(e.frames) frames (J)      skinned        trained")
    row("membrane", e.skinned.membrane, e.neural.membrane); row("bending", e.skinned.bending, e.neural.bending)
    row("gravity", e.skinned.gravity, e.neural.gravity); row("collision", e.skinned.collision, e.neural.collision)
    row("inertia", e.skinned.inertia, e.neural.inertia)
    row("pinning", e.skinned.pinning, e.neural.pinning)
    row("total", e.skinned.total, e.neural.total)
    print("sequence totals (J)                     skinned        trained")
    for sequence in e.sequences {
        let label = sequence.isValidation ? "\(sequence.name) (held out)" : sequence.name
        row(label, sequence.skinned.total, sequence.neural.total)
    }
    if let validation = e.validation {
        row("held-out", validation.skinned.total, validation.neural.total)
    }
}

/// A mesh object chosen by name (exact, then case-insensitive) or node number.
func object(_ query: String, in summary: GLTFSceneSummary) throws -> Int {
    if let o = summary.objects.first(where: { $0.name == query }) ?? summary.objects.first(where: { $0.name.lowercased() == query.lowercased() }) { return o.id }
    if let i = Int(query), summary.objects.contains(where: { $0.id == i }) { return i }
    throw CLIError("no mesh named \(query); run `neural-cloth scene` to list them")
}

func describe(_ summary: GLTFSceneSummary) {
    print("meshes:")
    for o in summary.objects {
        let role = o.id == summary.suggestedBody ? "  <- body" : o.id == summary.suggestedGarment ? "  <- garment" : ""
        let name = o.name.padding(toLength: max(28, o.name.count), withPad: " ", startingAt: 0)
        print("  \(name) \(String(format: "%8d vertices %8d triangles", o.vertexCount, o.triangleCount))  \(o.isSkinned ? "skinned" : "unskinned")\(role)")
    }
    print("animations:")
    for c in summary.clips { print("  \(c.name.padding(toLength: max(28, c.name.count), withPad: " ", startingAt: 0)) \(String(format: "%6.2f s", c.duration))") }
    if summary.clips.isEmpty { print("  (none)") }
}

func run() throws {
    let all = CommandLine.arguments
    guard all.count >= 2 else { print(usage); return }
    let args = try Arguments(all.dropFirst(2))
    switch all[1] {
    case "demo":
        guard let out = args.positional.first else { throw CLIError(usage) }
        try DemoProject.make(shapes: try args.int("--shapes") ?? 0).save(to: url(out)); print("wrote \(out)")
    case "inspect":
        guard let path = args.positional.first else { throw CLIError(usage) }
        inspect(try ClothProject.load(from: url(path)))
    case "qualify":
        guard let path = args.positional.first else { throw CLIError(usage) }
        let report = try ClothInputQualification.evaluate(ClothProject.load(from: url(path)), frameStride: try args.int("--stride") ?? 1)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        if let output = args.options["-o"] { try data.write(to: url(output), options: .atomic) }
        print(String(decoding: data, as: UTF8.self))
        guard report.passed else { throw CLIError("input contact qualification failed") }
    case "train":
        guard let path = args.positional.first, let output = args.options["-o"] ?? args.options["--output"] else { throw CLIError(usage) }
        var project = try ClothProject.load(from: url(path))
        if let v = try args.int("--static-steps") { project.training.staticSteps = v }
        if let v = try args.int("--dynamic-steps") { project.training.dynamicSteps = v }
        if let v = try args.int("--batch") { project.training.batchSize = v }
        if let v = try args.int("--window") { project.training.window = v }
        if let v = try args.int("--basis") { project.training.basisSize = v }
        if let mode = args.options["--root-features"] {
            switch mode {
            case "local": project.training.rootFeatures = .local
            case "heading-free": project.training.rootFeatures = .headingFree
            default: throw CLIError("--root-features must be local or heading-free")
            }
        }
        if let schedule = args.options["--lr-schedule"] {
            guard let kind = LearningRateSchedule.Kind(rawValue: schedule) else { throw CLIError("--lr-schedule must be constant or cosine") }
            project.training.learningRateSchedule = .init(kind: kind)
        }
        if let clip = try args.float("--clip") { project.training.gradientClipNorm = clip }
        if let burnIn = try args.int("--burn-in") { project.training.burnInFrames = burnIn }
        if let refresh = try args.int("--contact-refresh") { project.training.contactRefreshInterval = refresh }
        if let v = try args.float("--lr") { project.training.learningRate = v }
        if let names = args.options["--validate"] { project.training.validationSequences = names.split(separator: ",").map(String.init) }
        try project.validate()
        inspect(project)
        if let batches = try args.int("--dry-run") {
            // Everything but the GPU optimisation: MPSGraph runs only on a Metal device, so this proves the project
            // loads, its training inputs step and its model exports, without touching the GPU.
            let (report, model) = try NeuralClothDryRun.run(project: project, batches: batches)
            try model.encoded().write(to: url(output), options: .atomic)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            print("wrote \(output): the UNTRAINED step-0 network, in the trained model format")
            return
        }
        let stop = StopFlag()
        signal(SIGINT, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: DispatchQueue(label: "neural-cloth.signals"))
        source.setEventHandler {
            if stop.isStopped || source.data > 1 {
                signal(SIGINT, SIG_DFL)
                _exit(130)
            }
            stop.stop()
            FileHandle.standardError.write(Data("\nstopping after this step... (press Ctrl-C again to quit now)\n".utf8))
        }
        source.resume()
        defer { source.cancel(); signal(SIGINT, SIG_DFL) }
        let trainer = try NeuralClothTrainer(project: project)
        let started = Date()
        let checkpoint = args.options["--checkpoint"].map(url), resume = args.options["--resume"].map(url)
        let interval = checkpoint == nil ? 0 : try args.int("--checkpoint-interval") ?? 1000
        if let resume {
            let saved = try NeuralClothCheckpoint(contentsOf: resume)
            print("resuming \(saved.header.phase.rawValue) phase after step \(saved.header.step) (\(saved.header.completedSteps) of \(saved.header.totalSteps) steps)")
        }
        let model = try trainer.train(reportInterval: try args.int("--report") ?? 50, progress: { p in
            print(String(format: "%@ %6d/%-6d loss %12.6f | membrane %10.6f bending %10.6f gravity %10.6f collision %10.6f inertia %10.6f | %6.1f steps/s",
                         p.phase.rawValue as NSString, p.step, p.phaseSteps, p.loss, p.membrane, p.bending, p.gravity, p.collision, p.inertia, p.stepsPerSecond)
                  + (p.validation.map { String(format: " | validation %12.6f", $0) } ?? ""))
            fflush(nil)
        }, shouldContinue: { !stop.isStopped }, checkpointURL: checkpoint,
           checkpointInterval: interval, resumeFrom: resume)
        if let checkpoint { print("checkpoint \(checkpoint.path)") }
        try model.encoded().write(to: url(output), options: .atomic)
        print(String(format: "wrote %@ (%.0f s)", output as NSString, Date().timeIntervalSince(started)))
    case "check":
        guard args.positional.count == 1 else { throw CLIError(usage) }
        let batches = try args.int("--batches") ?? 2
        guard batches >= 0 else { throw CLIError("--batches must be non-negative") }
        let project = try ClothProject.load(from: url(args.positional[0]))
        let check = GarmentCheck.run(project, batches: batches)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        print(String(decoding: try encoder.encode(check), as: UTF8.self))
        if !check.canTrain { exit(1) }
    case "evaluate":
        guard args.positional.count == 2 else { throw CLIError(usage) }
        try evaluate(try ClothProject.load(from: url(args.positional[0])), try NeuralClothModel(data: try Data(contentsOf: url(args.positional[1]))))
    case "migrate":
        guard let path = args.positional.first, let output = args.options["-o"] ?? args.options["--output"] else { throw CLIError(usage) }
        let joints = args.options["--shape-joints"].map { $0.split(separator: ",").map(String.init) } ?? []
        let model = try NeuralClothModel(data: try Data(contentsOf: url(path))).migrated(shapeJoints: joints)
        try model.encoded().write(to: url(output), options: .atomic)
        print("wrote \(output) (schema \(model.header.schema), \(model.header.shapeSize) shape inputs)")
    case "scene":
        guard let path = args.positional.first else { throw CLIError(usage) }
        describe(try GLTFImporter.inspect(url(path)))
    case "import":
        guard let path = args.positional.first, let output = args.options["-o"] ?? args.options["--output"] else { throw CLIError(usage) }
        let summary = try GLTFImporter.inspect(url(path))
        guard let body = try args.options["--body"].map({ try object($0, in: summary) }) ?? summary.suggestedBody else {
            throw CLIError("no skinned body mesh found; name one with --body")
        }
        guard let garment = try args.options["--garment"].map({ try object($0, in: summary) }) ?? summary.suggestedGarment else {
            throw CLIError("no garment mesh found; name one with --garment")
        }
        let clips = try args.options["--clips"].map { list in
            try list.split(separator: ",").map { name in
                guard let c = summary.clips.first(where: { $0.name == String(name) }) else { throw CLIError("no animation named \(name)") }
                return c.id
            }
        }
        let result = try GLTFImporter.importProject(from: url(path), options: GLTFImportOptions(
            body: body, garment: garment, clips: clips, framesPerSecond: try args.float("--fps") ?? 30, name: args.options["--name"]))
        for note in result.notes { print("note: \(note)") }
        try result.project.save(to: url(output))
        inspect(result.project)
        print("wrote \(output)")
    case "export-gltf":
        guard let path = args.positional.first, let output = args.options["-o"] ?? args.options["--output"] else { throw CLIError(usage) }
        let project = try ClothProject.load(from: url(path))
        let model = try args.positional.dropFirst().first.map { try NeuralClothModel(data: try Data(contentsOf: url($0))) }
        let data = try GLTFExporter.export(project: project, model: model, includeBody: args.options["--body"] != "no")
        try data.write(to: url(output), options: .atomic)
        print("wrote \(output) (\(project.sequences.count) animations\(model.map { ", \($0.header.basisSize) morph targets" } ?? ""))")
    case "export-usd":
        guard let path = args.positional.first, let output = args.options["-o"] ?? args.options["--output"] else { throw CLIError(usage) }
        let project = try ClothProject.load(from: url(path))
        let model = try args.positional.dropFirst().first.map { try NeuralClothModel(data: try Data(contentsOf: url($0))) }
        let data = try USDExporter.export(project: project, model: model, includeBody: args.options["--body"] != "no",
                                          packaged: url(output).pathExtension.lowercased() == "usdz")
        try data.write(to: url(output), options: .atomic)
        print("wrote \(output) (\(project.sequences.count) animations\(model.map { ", \($0.header.basisSize) blend shapes" } ?? ""))")
    case "export-runtime":
        guard let path = args.positional.first, let output = args.options["-o"] ?? args.options["--output"] else { throw CLIError(usage) }
        let source = url(path), directory = url(output)
        // The model goes along unless the sources are written next to it already.
        let alongside = source.deletingLastPathComponent().standardizedFileURL == directory.standardizedFileURL
        let files = try NeuralClothRuntimeExport.write(to: directory, model: alongside ? nil : (source.lastPathComponent, try Data(contentsOf: source)))
        if alongside { _ = try NeuralClothModel(data: try Data(contentsOf: source)) }
        for f in [files.swift, files.cHeader, files.cSource] + (files.model.map { [$0] } ?? []) { print("wrote \(f.path)") }
    case "mcp":
        let root = url(args.options["--root"] ?? FileManager.default.currentDirectoryPath)
        try NeuralClothMCPServer(root: root).serve(input: .standardInput, output: .standardOutput)
    default:
        print(usage)
    }
}

do { try run() } catch { FileHandle.standardError.write("neural-cloth: \(error)\n".data(using: .utf8)!); exit(1) }
