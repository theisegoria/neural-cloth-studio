import CryptoKit
import Foundation
import simd
import Testing
@testable import NeuralClothKit

private func projectWithUVs() -> ClothProject {
    var project = tinyTrainingProject()
    project.garment.cornerUVs = (0..<(3 * project.garment.triangles.count)).map {
        SIMD2(Float($0 % 16) / 16, Float($0 / 16) / 16)
    }
    return project
}

extension ProjectTests {
    @Test func cornerUVsRoundTripThroughProjectFiles() throws {
        let project = projectWithUVs(), url = temporaryURL("uv.nclothproject")
        defer { try? FileManager.default.removeItem(at: url) }
        try project.save(to: url)
        let loaded = try ClothProject.load(from: url)
        #expect(loaded == project)
    }
}

extension GLTFTests {
    @Test func cornerUVsSurviveImportAndExport() throws {
        let project = projectWithUVs()
        let model = try randomModel(for: project)
        let data = try GLTFExporter.export(project: project, model: model)
        let imported = try importBack(data).project
        #expect(imported.garment.cornerUVs == project.garment.cornerUVs)
        #expect(imported.garment.vertices.count == project.garment.vertices.count)
        let doc = try GLTFDocument(data: data, baseURL: nil)
        let mesh = try #require(doc.meshes.first { $0.name == project.name })
        let primitive = try #require(mesh.primitives.first)
        let indices = try doc.uints(try #require(primitive.indices))
        let displacement = try doc.floats(try #require(primitive.targets?.first?["POSITION"]))
        let simulationIndices = project.garment.triangles.flatMap { [$0.x, $0.y, $0.z] }
        #expect(indices.count == simulationIndices.count)
        for (render, simulation) in zip(indices, simulationIndices) {
            let actual = 3 * Int(render), expected = 3 * Int(simulation)
            #expect(displacement[actual..<actual + 3].elementsEqual(model.basis[expected..<expected + 3]))
        }
    }

    @Test func exportWithoutUVsIsUnchanged() throws {
        let data = try GLTFExporter.export(project: DemoProject.make(), model: nil)
        // GLB JSON keys already varied across processes before UV support. Hash canonical JSON and the original BIN chunk.
        let size = data.withUnsafeBytes { Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 12, as: UInt32.self))) }
        let json = try JSONSerialization.jsonObject(with: data[20..<(20 + size)])
        var canonical = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        canonical.append(data[(20 + size)...])
        let digest = SHA256.hash(data: canonical).map { String(format: "%02x", Int($0)) }.joined()
        #expect(digest == "64a59aef9da3413edf8295a2ae4cb0ffb285281421c83db1ebacf063ba209f6d")
    }
}

extension GarmentCheckTests {
    @Test func orientGarmentPermutesUVs() throws {
        var project = projectWithUVs()
        let original = project.garment
        project.garment.triangles[0] = [original.triangles[0].x, original.triangles[0].z, original.triangles[0].y]
        project.garment.cornerUVs?.swapAt(1, 2)
        let repaired = project.applying(.orientGarment)
        #expect(repaired.garment.triangles == original.triangles)
        #expect(repaired.garment.cornerUVs == original.cornerUVs)
    }
}

extension USDExportTests {
    @Test func usdCarriesFaceVaryingST() throws {
        let usd = try USDExporter.usda(project: projectWithUVs(), model: nil)
        #expect(usd.contains("texCoord2f[] primvars:st = ["))
        #expect(usd.contains("interpolation = \"faceVarying\""))
    }
}
