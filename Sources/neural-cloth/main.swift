import Foundation
import NeuralClothKit
import simd

// neural-cloth: command-line training for Neural Cloth Studio projects.
//   neural-cloth demo <out.nclothproject>                  write the demo sleeve project
//   neural-cloth inspect <project>                         validate and summarise a project
//   neural-cloth train <project> -o <model.nclothmodel>    train (Ctrl-C stops and saves)
//       [--static-steps N] [--dynamic-steps N] [--batch N] [--window N] [--lr X] [--basis K] [--report N]
//   neural-cloth evaluate <project> <model>                energy of the trained garment vs plain skinning

let usage = """
usage: neural-cloth demo <out.nclothproject>
       neural-cloth inspect <project.nclothproject>
       neural-cloth train <project.nclothproject> -o <model.nclothmodel> [--static-steps N] [--dynamic-steps N]
                          [--batch N] [--window N] [--lr X] [--basis K] [--report N]
       neural-cloth evaluate <project.nclothproject> <model.nclothmodel>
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
      sequences   \(project.sequences.map { "\($0.name) (\($0.frameCount) frames @ \($0.framesPerSecond) fps)" }.joined(separator: "; "))
      network     K=\(project.training.basisSize), static \(project.training.staticHidden), GRU \(project.training.dynamicHidden), window \(project.training.window), batch \(project.training.batchSize)
    """)
}

/// Mean per-frame energy of the garment over every frame: plain skinning vs the model.
func evaluate(_ project: ClothProject, _ model: NeuralClothModel) throws {
    guard model.header.garmentVertices == project.garment.vertices.count else { throw CLIError("model and project garments differ") }
    let rest = ClothRest(project: project)
    let drivers = model.header.driverJoints.map { project.skeleton.names.firstIndex(of: $0)! }
    var baseline = ClothEnergy.Terms(), trained = ClothEnergy.Terms(), frames = 0
    for seq in project.sequences {
        var state: [Float] = []
        for f in 0..<seq.frameCount {
            let matrices = Kinematics.skinningMatrices(skeleton: project.skeleton, model: Kinematics.modelTransforms(skeleton: project.skeleton, sequence: seq, frame: f))
            let base = Kinematics.skin(project.garment.vertices, skin: project.garment.skin, matrices: matrices)
            let body = Kinematics.skin(project.body.vertices, skin: project.body.skin, matrices: matrices)
            let normals = Kinematics.vertexNormals(body, triangles: project.body.triangles)
            let grid = NearestPointGrid(points: body, cellSize: 0.02)
            let nearest = base.map { grid.nearest(to: $0) }
            let (w, next) = model.step(features: Kinematics.features(skeleton: project.skeleton, sequence: seq, frame: f, drivers: drivers), state: state)
            state = next
            let displaced = zip(project.garment.vertices, model.displacement(weights: w)).map { $0 + $1 }
            let posed = Kinematics.skin(displaced, skin: project.garment.skin, matrices: matrices)
            for (out, positions) in [(0, base), (1, posed)] {
                let e = ClothEnergy.evaluate(project: project, rest: rest, positions: positions,
                                             bodyPoints: nearest.map { body[$0] }, bodyNormals: nearest.map { normals[$0] })
                if out == 0 { add(&baseline, e) } else { add(&trained, e) }
            }
            frames += 1
        }
    }
    func add(_ a: inout ClothEnergy.Terms, _ b: ClothEnergy.Terms) {
        a.membrane += b.membrane; a.bending += b.bending; a.gravity += b.gravity; a.collision += b.collision
    }
    let n = Double(frames)
    func row(_ name: String, _ a: Double, _ b: Double) { print(String(format: "  %-10@ %14.6f %14.6f", name as NSString, a / n, b / n)) }
    print("mean energy per frame over \(frames) frames (J)      skinned        trained")
    row("membrane", baseline.membrane, trained.membrane); row("bending", baseline.bending, trained.bending)
    row("gravity", baseline.gravity, trained.gravity); row("collision", baseline.collision, trained.collision)
    row("total", baseline.total, trained.total)
}

func run() throws {
    let all = CommandLine.arguments
    guard all.count >= 2 else { print(usage); return }
    let args = try Arguments(all.dropFirst(2))
    switch all[1] {
    case "demo":
        guard let out = args.positional.first else { throw CLIError(usage) }
        try DemoProject.make().save(to: url(out)); print("wrote \(out)")
    case "inspect":
        guard let path = args.positional.first else { throw CLIError(usage) }
        inspect(try ClothProject.load(from: url(path)))
    case "train":
        guard let path = args.positional.first, let output = args.options["-o"] ?? args.options["--output"] else { throw CLIError(usage) }
        var project = try ClothProject.load(from: url(path))
        if let v = try args.int("--static-steps") { project.training.staticSteps = v }
        if let v = try args.int("--dynamic-steps") { project.training.dynamicSteps = v }
        if let v = try args.int("--batch") { project.training.batchSize = v }
        if let v = try args.int("--window") { project.training.window = v }
        if let v = try args.int("--basis") { project.training.basisSize = v }
        if let v = try args.float("--lr") { project.training.learningRate = v }
        try project.validate()
        inspect(project)
        let stop = StopFlag()
        signal(SIGINT, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        source.setEventHandler { print("\nstopping after this step..."); stop.stop() }
        source.resume()
        let trainer = try NeuralClothTrainer(project: project)
        let started = Date()
        let model = try trainer.train(reportInterval: try args.int("--report") ?? 50, progress: { p in
            print(String(format: "%@ %6d/%-6d loss %12.6f | membrane %10.6f bending %10.6f gravity %10.6f collision %10.6f inertia %10.6f | %6.1f steps/s",
                         p.phase.rawValue as NSString, p.step, p.phaseSteps, p.loss, p.membrane, p.bending, p.gravity, p.collision, p.inertia, p.stepsPerSecond))
        }, shouldContinue: { !stop.isStopped })
        try model.encoded().write(to: url(output), options: .atomic)
        print(String(format: "wrote %@ (%.0f s)", output as NSString, Date().timeIntervalSince(started)))
    case "evaluate":
        guard args.positional.count == 2 else { throw CLIError(usage) }
        try evaluate(try ClothProject.load(from: url(args.positional[0])), try NeuralClothModel(data: try Data(contentsOf: url(args.positional[1]))))
    default:
        print(usage)
    }
}

do { try run() } catch { FileHandle.standardError.write("neural-cloth: \(error)\n".data(using: .utf8)!); exit(1) }
