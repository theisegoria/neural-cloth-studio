import Darwin
import Foundation
import Testing
@testable import NeuralClothKit

struct CLISignalTests {
    static let binary = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".build/debug/neural-cloth")

    @Test(.enabled(if: FileManager.default.isExecutableFile(atPath: binary.path)))
    func interruptSavesCheckpointAndModel() async throws {
        let directory = temporaryURL("signal")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let project = directory.appendingPathComponent("test.nclothproject")
        let model = directory.appendingPathComponent("test.nclothmodel")
        let checkpoint = directory.appendingPathComponent("test.nclothcheckpoint")
        try tinyTrainingProject().save(to: project)
        let log = directory.appendingPathComponent("stdout")
        FileManager.default.createFile(atPath: log.path, contents: nil)
        let file = try FileHandle(forWritingTo: log)
        defer { try? file.close() }
        let process = Process()
        process.executableURL = Self.binary
        process.arguments = ["train", project.path, "-o", model.path, "--static-steps", "100000",
                             "--dynamic-steps", "0", "--checkpoint", checkpoint.path, "--report", "10"]
        process.standardOutput = file
        try process.run()
        defer { if process.isRunning { process.terminate(); process.waitUntilExit() } }
        let deadline = ContinuousClock.now + .seconds(45)
        while process.isRunning && ContinuousClock.now < deadline {
            if try String(contentsOf: log, encoding: .utf8).contains("steps/s") { break }
            try await Task.sleep(for: .milliseconds(50))
        }
        try #require(try String(contentsOf: log, encoding: .utf8).contains("steps/s"))
        process.interrupt()
        let stopDeadline = ContinuousClock.now + .seconds(10)
        while process.isRunning && ContinuousClock.now < stopDeadline { try await Task.sleep(for: .milliseconds(50)) }
        try #require(!process.isRunning)
        #expect(process.terminationStatus == 0)
        _ = try NeuralClothModel(data: Data(contentsOf: model))
        _ = try NeuralClothCheckpoint(contentsOf: checkpoint)
    }
}
