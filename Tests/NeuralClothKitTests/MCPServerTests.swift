import Foundation
@testable import NeuralClothKit
import Testing

/// Drives the stdio server through real pipes, one JSON-RPC message per line, as an MCP client does.
final class MCPPipeClient: @unchecked Sendable {
    let toServer = Pipe(), fromServer = Pipe()
    private var pending = Data(), nextID = 1
    let finished = DispatchSemaphore(value: 0)

    init(server: NeuralClothMCPServer) {
        let input = toServer.fileHandleForReading, output = fromServer.fileHandleForWriting, done = finished
        Thread.detachNewThread { try? server.serve(input: input, output: output); done.signal() }
    }
    func send(_ message: [String: Any]) throws {
        try toServer.fileHandleForWriting.write(contentsOf: try JSONSerialization.data(withJSONObject: message) + Data([0x0A]))
    }
    func readLine() throws -> [String: Any] {
        while !pending.contains(0x0A) {
            let chunk = fromServer.fileHandleForReading.availableData
            guard !chunk.isEmpty else { throw CocoaError(.fileReadUnknown) }
            pending.append(chunk)
        }
        let newline = pending.firstIndex(of: 0x0A)!
        let line = pending[pending.startIndex..<newline]; pending = Data(pending[(newline + 1)...])
        return try JSONSerialization.jsonObject(with: line) as! [String: Any]
    }
    func request(_ method: String, _ params: [String: Any] = [:]) throws -> [String: Any] {
        let id = nextID; nextID += 1
        try send(["jsonrpc": "2.0", "id": id, "method": method, "params": params])
        let reply = try readLine()
        #expect(reply["id"] as? Int == id)
        return reply
    }
    func call(_ tool: String, _ arguments: [String: Any]) throws -> (result: [String: Any], isError: Bool) {
        let result = try request("tools/call", ["name": tool, "arguments": arguments])["result"] as! [String: Any]
        return (result, result["isError"] as? Bool ?? false)
    }
    func close() { try? toServer.fileHandleForWriting.close(); finished.wait() }
}

@Suite struct MCPServerTests {
    func makeRoot() throws -> URL {
        let root = temporaryURL("mcp-root")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try DemoProject.make(segments: 4, rings: 6, seconds: 1).save(to: root.appendingPathComponent("demo.nclothproject"))
        return root
    }

    @Test func pipeSessionListsAndCallsTools() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let client = MCPPipeClient(server: try NeuralClothMCPServer(root: root))
        defer { client.close() }

        let initialize = try client.request("initialize", ["protocolVersion": "2025-06-18", "capabilities": [:] as [String: Any],
                                                           "clientInfo": ["name": "test", "version": "1"]])
        let info = try #require(initialize["result"] as? [String: Any])
        #expect(info["protocolVersion"] as? String == "2025-06-18")
        #expect((info["capabilities"] as? [String: Any])?["tools"] != nil)
        try client.send(["jsonrpc": "2.0", "method": "notifications/initialized"])        // no reply expected

        let tools = try #require((try client.request("tools/list")["result"] as? [String: Any])?["tools"] as? [[String: Any]])
        #expect(Set(tools.compactMap { $0["name"] as? String }) == ["scene", "import", "inspect", "qualify", "evaluate", "export_gltf",
                                                                    "export_usd", "export_runtime", "train_status", "check_garment"])
        #expect(tools.allSatisfy { ($0["inputSchema"] as? [String: Any])?["type"] as? String == "object" })
        #expect(!tools.contains { ($0["name"] as? String)?.contains("train") == true && $0["name"] as? String != "train_status" })

        let inspect = try client.call("inspect", ["project": "demo.nclothproject"])
        #expect(!inspect.isError)
        let summary = try #require(inspect.result["structuredContent"] as? [String: Any])
        #expect(summary["name"] as? String == "Demo sleeve" && summary["joints"] as? Int == 2)
        #expect(((inspect.result["content"] as? [[String: Any]])?.first?["text"] as? String)?.contains("Demo sleeve") == true)

        let usd = try client.call("export_usd", ["project": "demo.nclothproject", "output": "demo.usdz"])
        #expect(!usd.isError && FileManager.default.fileExists(atPath: root.appendingPathComponent("demo.usdz").path))
        // Never overwrites, never leaves the root.
        let size = try FileManager.default.attributesOfItem(atPath: root.appendingPathComponent("demo.usdz").path)[.size] as? Int
        #expect(try client.call("export_usd", ["project": "demo.nclothproject", "output": "demo.usdz"]).isError)
        #expect(try FileManager.default.attributesOfItem(atPath: root.appendingPathComponent("demo.usdz").path)[.size] as? Int == size)
        #expect(try client.call("export_gltf", ["project": "demo.nclothproject", "output": "../escape.glb"]).isError)
        #expect(try client.call("inspect", ["project": "/etc"]).isError)
        #expect(!FileManager.default.fileExists(atPath: root.deletingLastPathComponent().appendingPathComponent("escape.glb").path))

        // Unknown tools and methods are protocol errors.
        #expect((try client.request("tools/call", ["name": "train", "arguments": [:] as [String: Any]])["error"] as? [String: Any])?["code"] as? Int == -32602)
        #expect((try client.request("resources/list")["error"] as? [String: Any])?["code"] as? Int == -32601)
    }

    /// The remaining tools, called directly (same dispatch as the pipe).
    @Test func exportsAndStatusTools() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let server = try NeuralClothMCPServer(root: root)
        func call(_ tool: String, _ arguments: [String: Any]) -> [String: Any] {
            let reply = server.handle(["jsonrpc": "2.0", "id": "x", "method": "tools/call", "params": ["name": tool, "arguments": arguments]])!
            return reply["result"] as! [String: Any]
        }
        let project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        try randomModel(for: project).encoded().write(to: root.appendingPathComponent("demo.nclothmodel"))

        let runtime = call("export_runtime", ["model": "demo.nclothmodel", "output": "runtime"])
        #expect(runtime["isError"] as? Bool == false)
        #expect(FileManager.default.fileExists(atPath: root.appendingPathComponent("runtime/neural_cloth_runtime.c").path))
        #expect(call("export_runtime", ["model": "demo.nclothmodel", "output": "runtime"])["isError"] as? Bool == true)
        #expect(call("export_gltf", ["project": "demo.nclothproject", "model": "demo.nclothmodel", "output": "demo.glb"])["isError"] as? Bool == false)
        let evaluation = call("evaluate", ["project": "demo.nclothproject", "model": "demo.nclothmodel"])["structuredContent"] as? [String: Any]
        #expect(evaluation?["frames"] as? Int == project.sequences[0].frameCount)

        // A checkpoint written by hand (no GPU): status reads its position and latest report.
        var training = project.training; training.staticSteps = 10; training.dynamicSteps = 5
        let report = TrainingProgress(phase: .dynamics, step: 2, phaseSteps: 5, loss: 1.5, membrane: 1, bending: 0.25, gravity: 0.25,
                                      collision: 0, inertia: 0, pinning: 0, stepsPerSecond: 3, validation: 1.75)
        let checkpoint = NeuralClothCheckpoint(header: .init(projectName: "Demo sleeve", topologyIdentity: ClothProvenance.topology(project.garment),
                                                             trainingSHA256: try ClothProvenance.training(project), training: training,
                                                             phase: .dynamics, step: 2, samplerState: "ff", featureMean: [0], featureScale: [1],
                                                             tensors: [.init(name: "basis", shape: [2])], reports: [report], savedAt: "now"),
                                               tensors: [[1, 2]])
        try checkpoint.write(to: root.appendingPathComponent("run.nclothcheckpoint"))
        let status = try #require(call("train_status", ["checkpoint": "run.nclothcheckpoint"])["structuredContent"] as? [String: Any])
        #expect(status["completedSteps"] as? Int == 12 && status["totalSteps"] as? Int == 15 && status["finished"] as? Bool == false)
        #expect((status["latest"] as? [String: Any])?["validation"] as? Double == 1.75)
    }

    /// A symlink inside the root that points outside it does not open a way out.
    @Test func symlinksCannotEscapeTheRoot() throws {
        let root = try makeRoot(), outside = temporaryURL("outside")
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root); try? FileManager.default.removeItem(at: outside) }
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("link"), withDestinationURL: outside)
        let server = try NeuralClothMCPServer(root: root)
        #expect(throws: (any Error).self) { try server.output("link/escape.glb") }
        #expect(throws: (any Error).self) { try server.resolve("demo.nclothproject/../../x") }
        #expect(try server.output("new.glb").lastPathComponent == "new.glb")
    }
}

extension MCPServerTests {
    @Test func nonFiniteResultsAreNulled() throws {
        let value = NeuralClothMCPServer.sanitize(["a": Double.infinity, "b": [Double.nan, 1]])
        #expect(value["a"] is NSNull)
        let array = try #require(value["b"] as? [Any])
        #expect(array[0] is NSNull && array[1] as? Double == 1)
        #expect(value["nonFinite"] as? [String] == ["a", "b[0]"])
        #expect(JSONSerialization.isValidJSONObject(value))
    }

    @Test func checkGarmentTool() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let client = MCPPipeClient(server: try NeuralClothMCPServer(root: root))
        defer { client.close() }
        let result = try client.call("check_garment", ["project": "demo.nclothproject", "batches": 0])
        #expect(!result.isError)
        let report = try #require(result.result["structuredContent"] as? [String: Any])
        #expect(report["issues"] != nil)
        #expect(report["bodyWinding"] != nil)
    }
}

extension MCPServerTests {
    @Test func evaluateReturnsJSONForNonFiniteEnergy() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let project = try ClothProject.load(from: root.appendingPathComponent("demo.nclothproject"))
        var model = try randomModel(for: project, dynamics: false)
        model.basis = .init(repeating: .greatestFiniteMagnitude, count: model.basis.count)
        try model.encoded().write(to: root.appendingPathComponent("huge.nclothmodel"))
        let client = MCPPipeClient(server: try NeuralClothMCPServer(root: root))
        defer { client.close() }
        let result = try client.call("evaluate", ["project": "demo.nclothproject", "model": "huge.nclothmodel"])
        #expect(!result.isError)
        let data = try #require(result.result["structuredContent"] as? [String: Any])
        #expect((data["trained"] as? [String: Any])?["total"] is NSNull)
        #expect((data["nonFinite"] as? [String])?.contains("trained.total") == true)
    }
}
