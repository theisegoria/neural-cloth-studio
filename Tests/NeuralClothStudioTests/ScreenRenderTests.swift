import AppKit
@testable import NeuralClothKit
@testable import NeuralClothStudio
import SwiftUI
import Testing

/// Renders the key screens offscreen to PNG (light and dark, typical and empty data) so they can be reviewed without
/// opening a window: an `NSHostingView` that is never put in a window, drawn with `cacheDisplay(in:to:)`. The 3D
/// viewport is not drawn (RealityKit needs a window); the chrome, panels, sheets and queue are. Set `NCS_RENDER_SCREENS`
/// to a folder to write them (for example `build/screens`); without it the test only checks that every screen lays out.
func terms(membrane: Double, bending: Double, gravity: Double, collision: Double) -> ClothEnergy.Terms {
    var t = ClothEnergy.Terms(); t.membrane = membrane; t.bending = bending; t.gravity = gravity; t.collision = collision; return t
}

@MainActor @Suite(.serialized) struct ScreenRenderTests {
    init() { _ = NSApplication.shared }        // the app object (icon, appearance); no window is opened

    static let folder: URL? = ProcessInfo.processInfo.environment["NCS_RENDER_SCREENS"].map { URL(fileURLWithPath: $0, isDirectory: true) }

    @discardableResult
    func render<V: View>(_ name: String, _ view: V, size: CGSize, studio: StudioModel, sounds: AppSounds? = nil) throws -> [URL] {
        var written: [URL] = []
        for dark in [false, true] {
            let root = view
                .environment(studio)
                .environment(sounds ?? AppSounds(directory: nil, output: RecordingOutput(), defaults: temporaryDefaults(), systemUISounds: { true }))
                .tint(Theme.accent)
                .environment(\.drawsGlass, false)
                .frame(width: size.width, height: size.height)
                .background(Color(nsColor: .windowBackgroundColor))
                .environment(\.colorScheme, dark ? .dark : .light)
            let png: Data
            if ProcessInfo.processInfo.environment["NCS_RENDER_MODE"] == "image" {
                let renderer = ImageRenderer(content: root)
                renderer.scale = 2
                let image = try #require(renderer.cgImage)
                png = try #require(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
            } else if ProcessInfo.processInfo.environment["NCS_RENDER_MODE"] == "layer" {
                let host = NSHostingView(rootView: root)
                host.wantsLayer = true
                host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
                host.frame = CGRect(origin: .zero, size: size)
                host.layoutSubtreeIfNeeded()
                host.displayIfNeeded()
                CATransaction.flush()
                let rep = try #require(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size.width) * 2, pixelsHigh: Int(size.height) * 2,
                                                        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                                        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
                rep.size = size
                let context = try #require(NSGraphicsContext(bitmapImageRep: rep)).cgContext
                context.scaleBy(x: 2, y: 2)
                host.layer?.render(in: context)
                png = try #require(rep.representation(using: .png, properties: [:]))
            } else {
                let host = NSHostingView(rootView: root)
                host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
                host.frame = CGRect(origin: .zero, size: size)
                host.layoutSubtreeIfNeeded()
                let rep = try #require(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: rep)
                png = try #require(rep.representation(using: .png, properties: [:]))
            }
            #expect(png.count > 1_000)
            if let folder = Self.folder {
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                let url = folder.appendingPathComponent("\(name)-\(dark ? "dark" : "light").png")
                try png.write(to: url); written.append(url)
            }
        }
        return written
    }

    func studio(documents: Bool = true, trained: Bool = false) throws -> StudioModel {
        let studio = StudioModel(defaults: temporaryDefaults(), pruneCheckpoints: false)
        studio.checkpointDirectory = temporaryDirectory("screens")
        if documents {
            var project = DemoProject.make(segments: 16, rings: 12, seconds: 2)
            project.name = "Demo sleeve"
            let model = trained ? try NeuralClothDryRun.run(project: project, batches: 1).model : nil
            studio.add(StudioDocument(url: nil, project: project, model: model, source: "Built-in demo"))
            if trained {
                studio.current?.evaluation = ClothEvaluation(
                    skinned: terms(membrane: 7.0, bending: 0.003, gravity: 0.015, collision: 19_081),
                    neural: terms(membrane: 0.42, bending: 0.25, gravity: 0.015, collision: 7.1), frames: 120)
            }
        }
        return studio
    }

    /// A long training history, as a 40,000-step run reports it.
    func history() -> LossHistory {
        var h = LossHistory()
        for i in 1...1_200 {
            let phase: TrainingPhase = i <= 800 ? .statics : .dynamics
            let x = Float(i)
            h.append(TrainingProgress(phase: phase, step: (phase == .statics ? i : i - 800) * 25, phaseSteps: 20_000,
                                      loss: 30_000 / (x * x) + 7 + sin(x / 9), membrane: 4 / x.squareRoot() + 0.4, bending: 0.25 - 0.1 / x,
                                      gravity: 0.015, collision: 20_000 / (x * x) + 6, inertia: phase == .dynamics ? 0.8 - x / 4000 : 0, pinning: 0,
                                      stepsPerSecond: 48), staticSteps: 20_000)
        }
        return h
    }

    @Test func welcome() throws {
        let empty = try studio(documents: false)
        try render("welcome-default", WelcomeView(), size: CGSize(width: 1100, height: 820), studio: empty)
        empty.noteRecent(URL(fileURLWithPath: NSHomeDirectory() + "/Garments/Jacket.nclothproject"))
        empty.noteRecent(URL(fileURLWithPath: NSHomeDirectory() + "/Garments/Skirt.nclothproject"))
        try render("welcome-recents-minimum", WelcomeView(), size: CGSize(width: 800, height: 680), studio: empty)
    }

    @Test func trainingPanelStates() throws {
        let untrained = try studio()
        try render("panel-untrained", TrainingPanel(expanded: .constant(true)).padding(), size: CGSize(width: 520, height: 300), studio: untrained)
        let trained = try studio(trained: true)
        try render("panel-results", TrainingPanel(expanded: .constant(true)).padding(), size: CGSize(width: 520, height: 320), studio: trained)

        let training = try studio()
        training.update { $0.training.staticSteps = 20_000; $0.training.dynamicSteps = 20_000 }
        let doc = try #require(training.current)
        var job = TrainingJob(documentID: doc.id, name: doc.project.name, baseProject: doc.project, overrides: .init(),
                              appliesToDocument: true, checkpoint: training.newCheckpointURL())
        job.history = history(); job.progress = job.history.entries.last?.progress; job.state = .running
        training.jobs = [job]
        training.runningJob = job.id; training.isTraining = true; training.trainingDocument = doc.id
        training.history = job.history; training.progress = job.progress; training.lastStepsPerSecond = 48
        var waiting = TrainingJob(documentID: doc.id, name: doc.project.name, baseProject: doc.project, overrides: .init(fabric: .denim),
                                  appliesToDocument: false, checkpoint: training.newCheckpointURL())
        waiting.state = .waiting
        training.jobs.append(waiting)
        try render("panel-training", TrainingPanel(expanded: .constant(true)).padding(), size: CGSize(width: 520, height: 420), studio: training)

        training.isTraining = false; training.runningJob = nil; training.trainingDocument = nil
        training.jobs[0].state = .paused
        try render("panel-paused", TrainingPanel(expanded: .constant(true)).padding(), size: CGSize(width: 520, height: 330), studio: training)
    }

    @Test func queueWindow() throws {
        let empty = try studio()
        try render("queue-empty", QueueWindow(), size: CGSize(width: 720, height: 520), studio: empty)
        let studio = try studio(trained: true)
        let doc = try #require(studio.current)
        func job(_ state: TrainingJobState, _ overrides: TrainingOverrides, progress: Int) -> TrainingJob {
            var j = TrainingJob(documentID: doc.id, name: doc.project.name, baseProject: doc.project, overrides: overrides,
                                appliesToDocument: false, checkpoint: studio.newCheckpointURL())
            j.state = state
            if progress > 0 {
                j.progress = TrainingProgress(phase: progress > 20_000 ? .dynamics : .statics, step: progress > 20_000 ? progress - 20_000 : progress,
                                              phaseSteps: 20_000, loss: 8, membrane: 0.5, bending: 0.2, gravity: 0, collision: 7, inertia: 0.3, pinning: 0, stepsPerSecond: 52)
            }
            j.elapsed = 812
            if state == .finished {
                j.model = doc.model
                j.evaluation = ClothEvaluation(skinned: terms(membrane: 7, bending: 0, gravity: 0, collision: 19_081),
                                               neural: terms(membrane: 0.4, bending: 0.2, gravity: 0, collision: 7), frames: 60)
            }
            return j
        }
        studio.jobs = [job(.finished, .init(), progress: 40_000), job(.running, .init(fabric: .denim, basisSize: 96), progress: 26_000),
                       job(.waiting, .init(fabric: .silk), progress: 0), job(.failed("Loss became non-finite at step 3125"), .init(basisSize: 256), progress: 3_100)]
        studio.runningJob = studio.jobs[1].id; studio.isTraining = true; studio.lastStepsPerSecond = 52
        try render("queue-typical", QueueWindow(), size: CGSize(width: 760, height: 540), studio: studio)
        // List rows draw only in a window; the rows themselves, stacked:
        try render("queue-rows", VStack(spacing: 0) { ForEach(studio.jobs) { JobRow(job: $0).padding(.horizontal); Divider() } }.padding(.vertical),
                   size: CGSize(width: 760, height: 300), studio: studio)
    }

    @Test func garmentCheckSheet() async throws {
        let studio = try studio()
        var project = try #require(studio.current?.project)
        project.body.triangles = project.body.triangles.map { SIMD3($0.x, $0.z, $0.y) }       // inside out
        project.body.vertices = project.body.vertices.map { $0 * 100 }                         // and in centimetres
        project.garment.vertices = project.garment.vertices.map { $0 * 100 }
        studio.update { $0 = project }
        studio.checkGarment()
        let run = try #require(studio.currentGarmentCheck)
        try await eventually { run.phase == .finished }
        try render("check-problems", GarmentCheckSheet(), size: CGSize(width: 560, height: 640), studio: studio)

        let clean = try self.studio()
        clean.checkGarment()
        let cleanRun = try #require(clean.currentGarmentCheck)
        try await eventually { cleanRun.phase == .finished }
        try render("check-clean", GarmentCheckSheet(), size: CGSize(width: 560, height: 520), studio: clean)
    }

    @Test func settings() throws {
        try render("settings", SettingsView(), size: CGSize(width: 480, height: 360), studio: try studio(documents: false))
    }

    @Test func inspector() throws {
        try render("inspector", InspectorView(), size: CGSize(width: 320, height: 820), studio: try studio())
    }
}
