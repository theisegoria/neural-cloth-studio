import Foundation
@testable import NeuralClothKit
import Testing

@Suite struct USDExportTests {
    /// The demo with a second sequence whose name is not a USD identifier.
    func project() -> ClothProject {
        var p = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        var second = p.sequences[0]; second.name = "2nd take: slow"
        second.rootTranslations = second.rootTranslations.enumerated().map { SIMD3(Float($0.offset) * 0.01, 0, 0) }
        p.sequences.append(second)
        return p
    }

    /// The time-sampled float arrays of the first `attribute` block after `prim`, in order.
    func samples(_ text: String, prim: String, attribute: String) -> [[Float]] {
        let lines = text.components(separatedBy: "\n")
        guard let p = lines.firstIndex(where: { $0.contains(prim) }),
              let a = lines[p...].firstIndex(where: { $0.contains(attribute + ".timeSamples") }) else { return [] }
        return lines[(a + 1)...].prefix { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("}") }.map { line in
            let body = line.split(separator: "[", maxSplits: 1)[1].split(separator: "]")[0]
            return body.split(separator: ",").map { Float($0.trimmingCharacters(in: CharacterSet(charactersIn: " ()")))! }
        }
    }

    @Test func usdaCarriesRigMeshesBasisAndBakedWeights() throws {
        let project = project(), model = try randomModel(for: project)
        let text = try USDExporter.usda(project: project, model: model)
        func count(_ s: String) -> Int { text.components(separatedBy: s).count - 1 }
        #expect(text.hasPrefix("#usda 1.0"))
        #expect(count("def SkelRoot ") == 1 && count("def Skeleton ") == 1 && count("def Mesh ") == 2)
        #expect(count("def BlendShape ") == model.header.basisSize)
        #expect(count("def SkelAnimation ") == 2)
        #expect(text.contains("uniform token[] joints = [\"shoulder\", \"shoulder/elbow\"]"))
        #expect(text.contains("def SkelAnimation \"_2nd_take__slow\"") && text.contains("originalName = \"2nd take: slow\""))
        #expect(text.contains("\"elbow_flexion\" {") && text.contains("\"_2nd_take__slow\" {"))
        // Every sequence's weight track is the model played over it, frame for frame (shortest round-trip text: exact).
        for (seq, prim) in zip(project.sequences, ["\"elbow_flexion\"", "\"_2nd_take__slow\""]) {
            let weights = samples(text, prim: "def SkelAnimation " + prim, attribute: "blendShapeWeights")
            #expect(weights == (try NeuralClothBake.weights(project: project, model: model, sequence: seq)))
            #expect(samples(text, prim: "def SkelAnimation " + prim, attribute: "rotations").count == seq.frameCount)
        }
        // Without a model: the rig and meshes only.
        let plain = try USDExporter.usda(project: project, model: nil, includeBody: false)
        #expect(!plain.contains("BlendShape") && !plain.contains("blendShapeWeights") && !plain.contains("def Mesh \"Body\""))
    }

    /// The baked weights are what the engine computes: gravity feature in, GRU state carried.
    @Test func bakeMatchesSteppingTheModel() throws {
        let project = DemoProject.make(segments: 4, rings: 6, seconds: 1), model = try randomModel(for: project)
        let seq = project.sequences[0], baked = try NeuralClothBake.weights(project: project, model: model, sequence: seq)
        var state: [Float] = []
        for f in 0..<seq.frameCount {
            let (w, next) = model.step(features: Kinematics.features(skeleton: project.skeleton, sequence: seq, frame: f, drivers: [0, 1], gravity: project.material.gravity), state: state)
            state = next
            #expect(baked[f] == w)
        }
    }

    /// The package is a stored zip with the layer first, its data on a 64-byte boundary and a correct CRC.
    @Test func usdzIsAnAlignedStoredZip() throws {
        let project = project(), model = try randomModel(for: project)
        let layer = Data(try USDExporter.usda(project: project, model: model).utf8)
        let zip = try USDExporter.usdz(project: project, model: model)
        func u16(_ at: Int) -> Int { Int(zip[at]) | Int(zip[at + 1]) << 8 }
        func u32(_ at: Int) -> UInt32 { UInt32(u16(at)) | UInt32(u16(at + 2)) << 16 }
        #expect(u32(0) == 0x0403_4B50 && u16(8) == 0)                       // local header, stored
        let nameLength = u16(26), extraLength = u16(28), start = 30 + nameLength + extraLength
        #expect(String(decoding: zip[30..<(30 + nameLength)], as: UTF8.self) == "scene.usda")
        #expect(start % 64 == 0 && Int(u32(18)) == layer.count && Int(u32(22)) == layer.count)
        #expect(zip[start..<(start + layer.count)] == layer)
        #expect(u32(14) == USDZArchive.crc32(layer) && USDZArchive.crc32(Data("123456789".utf8)) == 0xCBF4_3926)
        #expect(u32(zip.count - 22) == 0x0605_4B50)
    }

    /// Pixar's own tools accept both files when installed: usdchecker (including the ARKit rules for the package) and
    /// usdcat reading the package back.
    @Test func usdToolsAcceptTheFiles() throws {
        let project = project(), model = try randomModel(for: project)
        let directory = temporaryURL("usd")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let usda = directory.appendingPathComponent("cloth.usda"), usdz = directory.appendingPathComponent("cloth.usdz")
        try USDExporter.export(project: project, model: model, packaged: false).write(to: usda)
        try USDExporter.export(project: project, model: model, packaged: true).write(to: usdz)
        for (file, arguments) in [(usda, [String]()), (usdz, ["--arkit"])] {
            guard let check = try runTool("/usr/bin/usdchecker", arguments + [file.path]) else { continue }
            #expect(check.status == 0 && check.output.contains("Success") && !check.output.contains("Failed"), "\(check.output)")
        }
        let flat = directory.appendingPathComponent("flat.usda")
        if let cat = try runTool("/usr/bin/usdcat", ["--flatten", usdz.path, "-o", flat.path]) {
            #expect(cat.status == 0, "\(cat.output)")
            let text = try String(contentsOf: flat, encoding: .utf8)
            #expect(text.components(separatedBy: "def BlendShape ").count - 1 == model.header.basisSize)
            #expect(text.contains("SkelAnimation"))
        }
    }
}
