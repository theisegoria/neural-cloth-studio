import Foundation

/// A Model Context Protocol server over stdio (JSON-RPC 2.0, one message per line, protocol 2025-06-18) exposing the
/// library's CPU tools: scene, import, inspect, qualify, evaluate, export_gltf, export_usd, export_runtime and
/// train_status. Training is deliberately absent: it takes the GPU for hours, which an agent should not start unseen.
///
/// Every path is resolved against `root` (symlinks included) and refused outside it. Outputs must be new paths: the
/// server never replaces or deletes a file.
public final class NeuralClothMCPServer: Sendable {
    public static let protocolVersion = "2025-06-18"
    public static let serverVersion = "2.0.0"
    public let root: URL

    public init(root: URL) throws {
        let resolved = root.standardizedFileURL.resolvingSymlinksInPath()
        var directory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: resolved.path, isDirectory: &directory), directory.boolValue else {
            throw ClothProjectError.io("MCP root \(root.path) is not a directory")
        }
        self.root = resolved
    }

    // MARK: Transport

    /// Reads newline-delimited JSON-RPC messages until end of input, answering each request on `output`.
    public func serve(input: FileHandle, output: FileHandle) throws {
        var buffer = Data()
        while true {
            let chunk = input.availableData
            if chunk.isEmpty { break }
            buffer.append(chunk)
            while let newline = buffer.firstIndex(of: 0x0A) {
                let line = buffer[buffer.startIndex..<newline]
                buffer = Data(buffer[(newline + 1)...])
                if let reply = respond(to: Data(line)) { try output.write(contentsOf: reply + Data([0x0A])) }
            }
        }
        if !buffer.isEmpty, let reply = respond(to: buffer) { try output.write(contentsOf: reply + Data([0x0A])) }
    }

    /// One raw message in, its serialized reply out (nil for notifications and blank lines).
    public func respond(to line: Data) -> Data? {
        guard !line.allSatisfy({ $0 == 0x20 || $0 == 0x0D || $0 == 0x09 }) else { return nil }
        guard let object = try? JSONSerialization.jsonObject(with: line) else {
            return Self.serialize(Self.error(id: NSNull(), code: -32700, message: "Parse error"))
        }
        if let batch = object as? [Any] {             // older clients may batch; answer each request in one array
            let replies = batch.compactMap { ($0 as? [String: Any]).flatMap(handle) }
            return replies.isEmpty ? nil : Self.serialize(replies)
        }
        guard let message = object as? [String: Any] else {
            return Self.serialize(Self.error(id: NSNull(), code: -32600, message: "Invalid Request"))
        }
        return handle(message).flatMap { Self.serialize($0) }
    }

    static func serialize(_ object: Any) -> Data? {
        try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
    }
    static func sanitize(_ result: [String: Any]) -> [String: Any] {
        var nonFinite: [String] = []
        func visit(_ value: Any, at path: String) -> Any {
            if let object = value as? [String: Any] {
                var output: [String: Any] = [:]
                for key in object.keys.sorted() {
                    output[key] = visit(object[key]!, at: path.isEmpty ? key : "\(path).\(key)")
                }
                return output
            }
            if let values = value as? [Any] {
                return values.enumerated().map { visit($0.element, at: "\(path)[\($0.offset)]") }
            }
            if let number = value as? NSNumber, !number.doubleValue.isFinite {
                nonFinite.append(path)
                return NSNull()
            }
            return value
        }
        var output = visit(result, at: "") as! [String: Any]
        if !nonFinite.isEmpty { output["nonFinite"] = nonFinite }
        return output
    }

    static func error(id: Any, code: Int, message: String) -> [String: Any] {
        ["jsonrpc": "2.0", "id": id, "error": ["code": code, "message": message]]
    }

    /// Dispatches one message. Requests get a result or an error; notifications (no id) get nothing.
    public func handle(_ message: [String: Any]) -> [String: Any]? {
        let id = message["id"]
        guard message["jsonrpc"] as? String == "2.0", let method = message["method"] as? String else {
            return id.map { Self.error(id: $0, code: -32600, message: "Invalid Request") }
        }
        guard let id else { return nil }                   // notifications/initialized, cancelled, ...
        let params = message["params"] as? [String: Any] ?? [:]
        func result(_ value: [String: Any]) -> [String: Any] { ["jsonrpc": "2.0", "id": id, "result": value] }
        switch method {
        case "initialize":
            return result([
                "protocolVersion": Self.protocolVersion,
                "capabilities": ["tools": ["listChanged": false]],
                "serverInfo": ["name": "neural-cloth", "title": "Neural Cloth Studio", "version": Self.serverVersion],
                "instructions": "Neural cloth project tools. Paths are relative to \(root.path) and confined to it; outputs must be new files. Training is not available here.",
            ])
        case "ping": return result([:])
        case "tools/list": return result(["tools": Self.tools.map(\.description)])
        case "tools/call":
            guard let name = params["name"] as? String, let tool = Self.tools.first(where: { $0.name == name }) else {
                return Self.error(id: id, code: -32602, message: "Unknown tool: \(params["name"] ?? "")")
            }
            let arguments = params["arguments"] as? [String: Any] ?? [:]
            do {
                let value = Self.sanitize(try tool.run(self, Arguments(values: arguments)))
                guard JSONSerialization.isValidJSONObject(value) else { throw ToolError("Tool returned an invalid JSON result") }
                let bytes = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
                let text = String(decoding: bytes, as: UTF8.self)
                return result(["content": [["type": "text", "text": text]], "structuredContent": value, "isError": false])
            } catch {
                // Tool failures are results the model can read and act on, not protocol errors.
                return result(["content": [["type": "text", "text": "\(error)"]], "isError": true])
            }
        default:
            return Self.error(id: id, code: -32601, message: "Method not found: \(method)")
        }
    }

    // MARK: Paths

    struct ToolError: Error, CustomStringConvertible { let description: String; init(_ s: String) { description = s } }

    /// `path` (relative to the root, or absolute) as a URL inside the root, symlinks resolved.
    func resolve(_ path: String) throws -> URL {
        let base = path.hasPrefix("/") ? URL(fileURLWithPath: path) : root.appendingPathComponent(path)
        let url = base.standardizedFileURL
        // Resolve symlinks through the deepest existing ancestor, so a new file cannot escape through a linked folder.
        var existing = url, tail: [String] = []
        while !FileManager.default.fileExists(atPath: existing.path), existing.path != "/" {
            tail.insert(existing.lastPathComponent, at: 0); existing = existing.deletingLastPathComponent()
        }
        var resolved = existing.resolvingSymlinksInPath()
        for component in tail { resolved.appendPathComponent(component) }
        let inside = resolved.path == root.path || resolved.path.hasPrefix(root.path.hasSuffix("/") ? root.path : root.path + "/")
        guard inside else { throw ToolError("\(path) is outside the server root \(root.path)") }
        return resolved
    }
    func input(_ path: String) throws -> URL {
        let url = try resolve(path)
        guard FileManager.default.fileExists(atPath: url.path) else { throw ToolError("\(path) does not exist") }
        return url
    }
    /// A new path whose folder exists inside the root. Never an existing file: the server does not overwrite.
    func output(_ path: String) throws -> URL {
        let url = try resolve(path)
        guard !FileManager.default.fileExists(atPath: url.path) else { throw ToolError("\(path) already exists; choose a new path (the server never overwrites)") }
        var directory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.deletingLastPathComponent().path, isDirectory: &directory), directory.boolValue else {
            throw ToolError("the folder of \(path) does not exist")
        }
        return url
    }
    func relative(_ url: URL) -> String {
        url.path == root.path ? "." : url.path.hasPrefix(root.path + "/") ? String(url.path.dropFirst(root.path.count + 1)) : url.path
    }
    func write(_ data: Data, to url: URL) throws { try data.write(to: url, options: .withoutOverwriting) }

    // MARK: Tools

    struct Arguments {
        let values: [String: Any]
        func string(_ key: String) throws -> String {
            guard let s = values[key] as? String, !s.isEmpty else { throw ToolError("missing string argument \(key)") }
            return s
        }
        func optionalString(_ key: String) -> String? { (values[key] as? String).flatMap { $0.isEmpty ? nil : $0 } }
        func int(_ key: String) -> Int? { (values[key] as? NSNumber)?.intValue }
        func double(_ key: String) -> Double? { (values[key] as? NSNumber)?.doubleValue }
        func bool(_ key: String) -> Bool? { (values[key] as? NSNumber)?.boolValue }
    }

    struct Tool: Sendable {
        let name: String, title: String, summary: String
        let properties: [String: [String: String]], required: [String]
        let readOnly: Bool
        let run: @Sendable (NeuralClothMCPServer, Arguments) throws -> [String: Any]
        var description: [String: Any] {
            ["name": name, "title": title, "description": summary,
             "inputSchema": ["type": "object", "properties": properties, "required": required, "additionalProperties": false] as [String: Any],
             "annotations": ["readOnlyHint": readOnly, "destructiveHint": false, "idempotentHint": readOnly, "openWorldHint": false]]
        }
    }

    static func path(_ about: String) -> [String: String] { ["type": "string", "description": about] }

    static let tools: [Tool] = [
        Tool(name: "scene", title: "List a glTF scene", summary: "Meshes (vertices, triangles, skinned) and animation clips of a .glb/.gltf file, with the suggested body and garment.",
             properties: ["path": path("glTF file")], required: ["path"], readOnly: true) { server, a in
            let s = try GLTFImporter.inspect(try server.input(try a.string("path")))
            return ["meshes": s.objects.map { ["node": $0.id, "name": $0.name, "vertices": $0.vertexCount, "triangles": $0.triangleCount, "skinned": $0.isSkinned] as [String: Any] },
                    "clips": s.clips.map { ["index": $0.id, "name": $0.name, "duration": Double($0.duration)] as [String: Any] },
                    "suggestedBody": s.suggestedBody ?? NSNull(), "suggestedGarment": s.suggestedGarment ?? NSNull()]
        },
        Tool(name: "import", title: "Import a glTF scene", summary: "Builds a new .nclothproject from a glTF scene: a skinned body, a garment and animation clips.",
             properties: ["path": path("glTF file"), "output": path("new .nclothproject folder"),
                          "body": path("body mesh name or node number (default: suggested)"), "garment": path("garment mesh name or node number (default: suggested)"),
                          "clips": ["type": "string", "description": "comma-separated clip names (default: all)"],
                          "fps": ["type": "number", "description": "sampling rate, default 30"], "name": path("project name")],
             required: ["path", "output"], readOnly: false) { server, a in
            let source = try server.input(try a.string("path")), destination = try server.output(try a.string("output"))
            let summary = try GLTFImporter.inspect(source)
            func object(_ query: String?, _ fallback: Int?, _ role: String) throws -> Int {
                guard let query else { guard let fallback else { throw ToolError("no \(role) mesh found; name one") }; return fallback }
                if let o = summary.objects.first(where: { $0.name == query || $0.name.lowercased() == query.lowercased() }) { return o.id }
                if let i = Int(query), summary.objects.contains(where: { $0.id == i }) { return i }
                throw ToolError("no mesh named \(query)")
            }
            let clips = try a.optionalString("clips").map { list in
                try list.split(separator: ",").map { name in
                    guard let c = summary.clips.first(where: { $0.name == String(name) }) else { throw ToolError("no animation named \(name)") }
                    return c.id
                }
            }
            let result = try GLTFImporter.importProject(from: source, options: GLTFImportOptions(
                body: try object(a.optionalString("body"), summary.suggestedBody, "body"), garment: try object(a.optionalString("garment"), summary.suggestedGarment, "garment"),
                clips: clips, framesPerSecond: Float(a.double("fps") ?? 30), name: a.optionalString("name")))
            try result.project.save(to: destination)
            return ["wrote": server.relative(destination), "notes": result.notes, "project": describe(result.project)]
        },
        Tool(name: "inspect", title: "Inspect a project", summary: "Validates a .nclothproject and summarises its rig, meshes, sequences and training settings.",
             properties: ["project": path(".nclothproject folder")], required: ["project"], readOnly: true) { server, a in
            describe(try ClothProject.load(from: try server.input(try a.string("project"))))
        },
        Tool(name: "qualify", title: "Qualify input contact", summary: "Samples every garment triangle against the body over the clips; passes when the skinned garment clears the body everywhere.",
             properties: ["project": path(".nclothproject folder"), "stride": ["type": "integer", "description": "frame stride, default 1"],
                          "output": path("optional new receipt .json")], required: ["project"], readOnly: false) { server, a in
            let project = try ClothProject.load(from: try server.input(try a.string("project")))
            let destination = try a.optionalString("output").map(server.output)
            let report = try ClothInputQualification.evaluate(project, frameStride: a.int("stride") ?? 1)
            let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(report)
            if let destination { try server.write(data, to: destination) }
            var value = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
            value["passed"] = report.passed
            if let destination { value["wrote"] = server.relative(destination) }
            return value
        },
        Tool(name: "check_garment", title: "Check a garment", summary: "Validate the garment, body and motions before training. Runs on the CPU.",
             properties: ["project": path(".nclothproject folder"),
                          "batches": ["type": "integer", "description": "CPU dry-run batches (default 2, 0 skips the dry run)"]],
             required: ["project"], readOnly: true) { server, a in
            let batches = a.int("batches") ?? 2
            guard batches >= 0 else { throw ToolError("batches must be non-negative") }
            let project = try ClothProject.load(from: try server.input(try a.string("project")))
            let data = try JSONEncoder().encode(GarmentCheck.run(project, batches: batches))
            guard let report = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw ToolError("Garment check did not return a JSON object")
            }
            return report
        },
        Tool(name: "evaluate", title: "Evaluate a model", summary: "Mean energy per frame of the garment over every frame, plain skinning against the trained model (J).",
             properties: ["project": path(".nclothproject folder"), "model": path(".nclothmodel file")], required: ["project", "model"], readOnly: true) { server, a in
            let project = try ClothProject.load(from: try server.input(try a.string("project")))
            let model = try NeuralClothModel(data: try Data(contentsOf: try server.input(try a.string("model"))))
            let e = try ClothEvaluation.evaluate(project: project, model: model)
            func terms(_ t: ClothEnergy.Terms) -> [String: Any] {
                ["membrane": t.membrane, "bending": t.bending, "gravity": t.gravity, "collision": t.collision,
                 "inertia": t.inertia, "pinning": t.pinning, "total": t.total]
            }
            let sequences: [[String: Any]] = e.sequences.map {
                ["name": $0.name, "isValidation": $0.isValidation, "frames": $0.frames,
                 "skinned": terms($0.skinned), "trained": terms($0.neural)]
            }
            var result: [String: Any] = ["frames": e.frames, "skinned": terms(e.skinned),
                                         "trained": terms(e.neural), "sequences": sequences]
            if let validation = e.validation {
                result["validation"] = ["skinned": terms(validation.skinned), "trained": terms(validation.neural)]
            }
            return result
        },
        Tool(name: "export_gltf", title: "Export glTF", summary: "Writes the rig, body and garment, plus a model baked as morph targets and weight tracks, to a new .glb.",
             properties: ["project": path(".nclothproject folder"), "model": path("optional .nclothmodel"), "output": path("new .glb file"),
                          "body": ["type": "boolean", "description": "include the body mesh, default true"]], required: ["project", "output"], readOnly: false) { server, a in
            let project = try ClothProject.load(from: try server.input(try a.string("project")))
            let model = try a.optionalString("model").map { try NeuralClothModel(data: try Data(contentsOf: try server.input($0))) }
            let destination = try server.output(try a.string("output"))
            try server.write(try GLTFExporter.export(project: project, model: model, includeBody: a.bool("body") ?? true), to: destination)
            return ["wrote": server.relative(destination), "animations": project.sequences.count, "morphTargets": model?.header.basisSize ?? 0]
        },
        Tool(name: "export_usd", title: "Export USD", summary: "Writes the same content as UsdSkel text USD (.usda) or a USDZ package (.usdz), by the output's extension.",
             properties: ["project": path(".nclothproject folder"), "model": path("optional .nclothmodel"), "output": path("new .usda or .usdz file"),
                          "body": ["type": "boolean", "description": "include the body mesh, default true"]], required: ["project", "output"], readOnly: false) { server, a in
            let project = try ClothProject.load(from: try server.input(try a.string("project")))
            let model = try a.optionalString("model").map { try NeuralClothModel(data: try Data(contentsOf: try server.input($0))) }
            let destination = try server.output(try a.string("output"))
            let packaged = destination.pathExtension.lowercased() == "usdz"
            guard packaged || destination.pathExtension.lowercased() == "usda" else { throw ToolError("output must end in .usda or .usdz") }
            try server.write(try USDExporter.export(project: project, model: model, includeBody: a.bool("body") ?? true, packaged: packaged), to: destination)
            return ["wrote": server.relative(destination), "animations": project.sequences.count, "blendShapes": model?.header.basisSize ?? 0]
        },
        Tool(name: "export_runtime", title: "Export reference runtime", summary: "Writes self-contained Swift and C99 inference sources (and a copy of the model) into a folder; existing files are never replaced.",
             properties: ["model": path(".nclothmodel file"), "output": path("folder (created if new)")], required: ["model", "output"], readOnly: false) { server, a in
            let source = try server.input(try a.string("model")), directory = try server.resolve(try a.string("output"))
            let alongside = source.deletingLastPathComponent().path == directory.path
            let data = try Data(contentsOf: source)
            _ = try NeuralClothModel(data: data)
            let files = try NeuralClothRuntimeExport.write(to: directory, model: alongside ? nil : (source.lastPathComponent, data))
            return ["wrote": ([files.swift, files.cHeader, files.cSource] + (files.model.map { [$0] } ?? [])).map(server.relative)]
        },
        Tool(name: "train_status", title: "Training status", summary: "Reads a .nclothcheckpoint: phase, steps done of the total, the latest losses and validation energy.",
             properties: ["checkpoint": path(".nclothcheckpoint file")], required: ["checkpoint"], readOnly: true) { server, a in
            let h = try NeuralClothCheckpoint(contentsOf: try server.input(try a.string("checkpoint"))).header
            var value: [String: Any] = ["project": h.projectName, "phase": h.phase.rawValue, "phaseStep": h.step,
                                        "completedSteps": h.completedSteps, "totalSteps": h.totalSteps, "staticSteps": h.training.staticSteps,
                                        "dynamicSteps": h.training.dynamicSteps, "savedAt": h.savedAt, "reports": h.reports.count,
                                        "finished": h.completedSteps >= h.totalSteps]
            if let last = h.reports.last {
                var report: [String: Any] = ["phase": last.phase.rawValue, "step": last.step, "loss": Double(last.loss), "membrane": Double(last.membrane),
                                             "bending": Double(last.bending), "gravity": Double(last.gravity), "collision": Double(last.collision),
                                             "inertia": Double(last.inertia), "pinning": Double(last.pinning), "stepsPerSecond": last.stepsPerSecond]
                if let v = last.validation, v.isFinite { report["validation"] = Double(v) }
                value["latest"] = report
            }
            return value
        },
    ]

    static func describe(_ p: ClothProject) -> [String: Any] {
        let rest = ClothRest(project: p)
        return ["name": p.name, "joints": p.skeleton.count, "drivers": p.training.driverJoints,
                "body": ["vertices": p.body.vertices.count, "triangles": p.body.triangles.count],
                "garment": ["vertices": p.garment.vertices.count, "triangles": p.garment.triangles.count, "hinges": rest.hinges.count,
                            "pinned": p.pinned.count, "massKg": Double(rest.vertexMass.reduce(0, +))] as [String: Any],
                "bodyShapes": p.shapes.count,
                "sequences": p.sequences.map { ["name": $0.name, "frames": $0.frameCount, "fps": Double($0.framesPerSecond)] as [String: Any] },
                "validationSequences": p.training.validationSequences ?? [],
                "network": ["basis": p.training.basisSize, "staticHidden": p.training.staticHidden, "dynamicHidden": p.training.dynamicHidden,
                            "window": p.training.window, "batch": p.training.batchSize, "staticSteps": p.training.staticSteps,
                            "dynamicSteps": p.training.dynamicSteps] as [String: Any]]
    }
}
