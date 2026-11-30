import AVFoundation
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Metal
import NeuralClothKit
import RealityKit
import UniformTypeIdentifiers

/// Offscreen captures of the viewport: the same scene, camera and display options, rendered by a
/// `RealityRenderer` into a texture. Nothing is grabbed from the screen and no window is needed,
/// so "Export Image…" and "Export Clip…" work at any size while the viewport keeps running.
///
///     try await ViewportCapture.savePNG(studio: studio, state: viewportState, to: url)
///     try await ViewportCapture.saveClip(studio: studio, state: viewportState, motion: .turntable(seconds: 6), to: url)
@MainActor
final class ViewportCapture {
    enum CaptureError: LocalizedError {
        case noDocument, metal, writer(String)
        var errorDescription: String? {
            switch self {
            case .noDocument: "Open a project to capture the viewport."
            case .metal: "The viewport could not be rendered offscreen."
            case .writer(let message): "The clip could not be written: \(message)"
            }
        }
    }

    enum Motion {
        /// The current sequence from its first frame (or `frames`) at its own frame rate; the camera
        /// turns too when the turntable is on.
        case playback(frames: Range<Int>? = nil)
        /// One full turn of the camera around the current frame.
        case turntable(seconds: Double = 6)
    }

    let width: Int, height: Int
    private let renderer: RealityRenderer
    private let scene = ViewportScene()
    private let texture: any MTLTexture
    private let output: RealityRenderer.CameraOutput

    /// A renderer for images of `width` x `height` pixels (rounded up to even sizes for video).
    init(width: Int, height: Int) throws {
        self.width = max(2, width + width % 2); self.height = max(2, height + height % 2)
        guard let device = MTLCreateSystemDefaultDevice() else { throw CaptureError.metal }
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm_srgb, width: self.width, height: self.height, mipmapped: false)
        descriptor.usage = [.renderTarget, .shaderRead, .shaderWrite]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else { throw CaptureError.metal }
        self.texture = texture
        output = try RealityRenderer.CameraOutput(.singleProjection(colorTexture: texture))
        renderer = try RealityRenderer()
        renderer.entities.append(scene.root)
        renderer.activeCamera = scene.camera
        renderer.cameraSettings.colorBackground = .color(CGColor(srgbRed: 0.075, green: 0.08, blue: 0.095, alpha: 1))
        renderer.cameraSettings.antialiasing = .multisample4X
    }

    /// Renders one image. The first render of a scene is repeated once so lighting and shadows settle.
    func render(_ inputs: ViewportInputs, state: ViewportState, camera: OrbitCamera? = nil) async throws -> CGImage {
        scene.update(inputs, state: state, camera: camera, showCursor: false)
        if !warmedUp { try await draw(); warmedUp = true }
        try await draw()
        return try readImage()
    }

    private var warmedUp = false

    private func draw() async throws {
        let renderer = renderer, output = output
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, any Error>) in
            do {
                try renderer.updateAndRender(deltaTime: 1.0 / 60, cameraOutput: output, onComplete: { _ in done.resume() })
            } catch {
                done.resume(throwing: error)
            }
        }
    }

    private func readPixels() -> [UInt8] {
        var pixels = [UInt8](repeating: 0, count: 4 * width * height)
        pixels.withUnsafeMutableBytes { raw in
            texture.getBytes(raw.baseAddress!, bytesPerRow: 4 * width, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
        }
        return pixels
    }

    private func readImage() throws -> CGImage {
        guard let provider = CGDataProvider(data: Data(readPixels()) as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: 4 * width,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                  bitmapInfo: CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { throw CaptureError.metal }
        return image
    }

    // MARK: Files

    static func writePNG(_ image: CGImage, to url: URL) throws {
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw CaptureError.writer("cannot create \(url.lastPathComponent)")
        }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw CaptureError.writer("cannot write \(url.lastPathComponent)") }
    }

    /// The current viewport as an image.
    static func image(studio: StudioModel, state: ViewportState, width: Int = 1920, height: Int = 1080) async throws -> CGImage {
        guard let inputs = ViewportInputs(studio) else { throw CaptureError.noDocument }
        return try await ViewportCapture(width: width, height: height).render(inputs, state: state)
    }

    /// Saves the current viewport as a PNG.
    static func savePNG(studio: StudioModel, state: ViewportState, to url: URL, width: Int = 1920, height: Int = 1080) async throws {
        try writePNG(try await image(studio: studio, state: state, width: width, height: height), to: url)
    }

    /// The frames of a motion: inputs and camera for each, and the frame rate.
    static func schedule(_ motion: Motion, studio: StudioModel, state: ViewportState) throws -> (frames: [(ViewportInputs, OrbitCamera)], fps: Int) {
        guard let base = ViewportInputs(studio) else { throw CaptureError.noDocument }
        let sequence = base.document.project.sequences[base.sequence]
        switch motion {
        case .playback(let range):
            let fps = max(1, Int(sequence.framesPerSecond.rounded()))
            let frames = (range ?? 0..<sequence.frameCount).clamped(to: 0..<sequence.frameCount)
            return (frames.enumerated().map { i, f in
                var inputs = base; inputs.frame = f
                var camera = state.camera
                if state.turntable { camera.yaw += state.turntableSpeed * Float(i) / Float(fps) }
                return (inputs, camera)
            }, fps)
        case .turntable(let seconds):
            let fps = 30, count = max(2, Int((seconds * Double(fps)).rounded()))
            return ((0..<count).map { i in
                var camera = state.camera
                camera.yaw += 2 * .pi * Float(i) / Float(count)
                return (base, camera)
            }, fps)
        }
    }

    /// Saves a motion as numbered PNGs (`frame_0000.png`, ...) in `directory`; returns their URLs.
    @discardableResult
    static func savePNGSequence(studio: StudioModel, state: ViewportState, motion: Motion, to directory: URL,
                                width: Int = 1920, height: Int = 1080, progress: ((Double) -> Void)? = nil) async throws -> [URL] {
        let (frames, _) = try schedule(motion, studio: studio, state: state)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let capture = try ViewportCapture(width: width, height: height)
        var urls: [URL] = []
        for (i, frame) in frames.enumerated() {
            try Task.checkCancellation()
            let url = directory.appendingPathComponent(String(format: "frame_%04d.png", i))
            try writePNG(try await capture.render(frame.0, state: state, camera: frame.1), to: url)
            urls.append(url)
            progress?(Double(i + 1) / Double(frames.count))
        }
        return urls
    }

    /// Saves a motion as a QuickTime movie (HEVC, or H.264 with `hevc: false`).
    static func saveClip(studio: StudioModel, state: ViewportState, motion: Motion, to url: URL,
                         width: Int = 1920, height: Int = 1080, hevc: Bool = true, progress: ((Double) -> Void)? = nil) async throws {
        let (frames, fps) = try schedule(motion, studio: studio, state: state)
        let capture = try ViewportCapture(width: width, height: height)
        try? FileManager.default.removeItem(at: url)
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: hevc ? AVVideoCodecType.hevc : AVVideoCodecType.h264,
            AVVideoWidthKey: capture.width, AVVideoHeightKey: capture.height,
        ])
        guard writer.canAdd(input) else { throw CaptureError.writer("the video input was refused") }
        // The receiver attaches the input; `append` waits until the encoder is ready for more.
        let receiver = writer.inputPixelBufferReceiver(for: input, pixelBufferAttributes: nil)
        var pool: CVPixelBufferPool?
        let attributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: capture.width, kCVPixelBufferHeightKey as String: capture.height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
        ]
        CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
        guard let pool else { throw CaptureError.writer("no pixel buffers") }
        do { try writer.start() } catch { throw CaptureError.writer(writer.error?.localizedDescription ?? "cannot start: \(error)") }
        writer.startSession(atSourceTime: .zero)
        do {
            for (i, frame) in frames.enumerated() {
                try Task.checkCancellation()
                _ = try await capture.render(frame.0, state: state, camera: frame.1)
                var buffer: CVPixelBuffer?
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
                guard let buffer else { throw CaptureError.writer("no pixel buffer") }
                capture.copyPixels(into: buffer)
                // Handed over to the writer: this function never touches the buffer again (the pool recycles it).
                nonisolated(unsafe) let filled = buffer
                do {
                    try await receiver.append(CVReadOnlyPixelBuffer(unsafeBuffer: filled), with: CMTime(value: CMTimeValue(i), timescale: CMTimeScale(fps)))
                } catch {
                    throw CaptureError.writer(writer.error?.localizedDescription ?? "frame \(i) was refused: \(error)")
                }
                progress?(Double(i + 1) / Double(frames.count))
            }
        } catch {
            writer.cancelWriting()
            throw error
        }
        receiver.finish()
        await writer.finishWriting()
        guard writer.status == .completed else { throw CaptureError.writer(writer.error?.localizedDescription ?? "status \(writer.status.rawValue)") }
    }

    private func copyPixels(into buffer: CVPixelBuffer) {
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return }
        texture.getBytes(base, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
    }
}
