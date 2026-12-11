import Foundation
@testable import NeuralClothKit
@testable import NeuralClothStudio
import Testing

/// Records cues instead of playing them. No test ever plays a sound.
@MainActor final class RecordingSounds: SoundPlaying {
    var played: [SoundCue] = []
    func play(_ cue: SoundCue) { played.append(cue) }
}

@MainActor final class RecordingOutput: SoundOutput {
    var played: [(URL, Float)] = []
    func play(_ url: URL, volume: Float) { played.append((url, volume)) }
}

func temporaryDirectory(_ name: String) -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent("ncs-\(name)-\(UUID().uuidString)", isDirectory: true)
    try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    return url
}

func temporaryDefaults() -> UserDefaults {
    let name = "ncs-tests-\(UUID().uuidString)"
    let d = UserDefaults(suiteName: name)!
    d.removePersistentDomain(forName: name)
    return d
}

@MainActor @Suite struct AppSoundsTests {
    /// A sounds folder with files for some cues only.
    func fixture(_ cues: [SoundCue], ext: String = "caf") -> URL {
        let dir = temporaryDirectory("sounds")
        for cue in cues { FileManager.default.createFile(atPath: dir.appendingPathComponent("\(cue.rawValue).\(ext)").path, contents: Data([0])) }
        return dir
    }

    @Test func cuesResolveToBundledFilesOrAreReportedMissing() {
        let dir = fixture([.import, .trainingComplete])
        FileManager.default.createFile(atPath: dir.appendingPathComponent("error.wav").path, contents: Data([0]))
        let sounds = AppSounds(directory: dir, output: RecordingOutput(), defaults: temporaryDefaults(), systemUISounds: { true })
        #expect(sounds.url(for: .import)?.lastPathComponent == "import.caf")
        #expect(sounds.url(for: .error)?.lastPathComponent == "error.wav")
        #expect(sounds.url(for: .queueComplete) == nil)
        #expect(Set(sounds.missingCues) == Set(SoundCue.allCases).subtracting([.import, .trainingComplete, .error]))
        // No folder at all: every cue is missing, and playing one is a silent no-op.
        let none = AppSounds(directory: nil, output: RecordingOutput(), defaults: temporaryDefaults(), systemUISounds: { true })
        #expect(none.missingCues.count == SoundCue.allCases.count)
        none.play(.error)
    }

    /// The cue names the app plays are exactly the file names the sounds folder uses.
    @Test func cueNamesMatchTheBrief() {
        #expect(SoundCue.allCases.map(\.rawValue) == ["import", "trainingStarted", "trainingComplete", "queueComplete", "trainingFailed",
                                                       "qualifyPassed", "qualifyFailed", "exportComplete", "error"])
    }

    @Test func aBurstIsDebounced() {
        var clock = Date(timeIntervalSinceReferenceDate: 0)
        let output = RecordingOutput()
        let sounds = AppSounds(directory: fixture(SoundCue.allCases), output: output, defaults: temporaryDefaults(),
                               systemUISounds: { true }, now: { clock })
        sounds.play(.error); sounds.play(.error)                 // same instant: once
        clock += 0.05; sounds.play(.error)                       // 50 ms later: still inside the window
        sounds.play(.exportComplete)                             // another cue isn't held back
        clock += 0.04; sounds.play(.error)                       // 90 ms after the first: plays
        #expect(output.played.map { $0.0.lastPathComponent } == ["error.caf", "exportComplete.caf", "error.caf"])
    }

    @Test func settingsGatePlayback() {
        var system = true
        let output = RecordingOutput(), defaults = temporaryDefaults()
        var clock = Date(timeIntervalSinceReferenceDate: 0)
        let sounds = AppSounds(directory: fixture(SoundCue.allCases), output: output, defaults: defaults, systemUISounds: { system }, now: { clock })
        func play() { clock += 1; sounds.play(.trainingComplete) }

        play(); #expect(output.played.count == 1)                // default: follows the system, which is on
        #expect(output.played[0].1 == AppSounds.defaultVolume)
        system = false; play(); #expect(output.played.count == 1)   // system UI sounds off: silent
        sounds.isEnabled = true; play(); #expect(output.played.count == 2)   // explicitly on in the app: plays
        sounds.isEnabled = false; system = true; play(); #expect(output.played.count == 2)   // explicitly off: silent
        sounds.isEnabled = true; sounds.volume = 0; play(); #expect(output.played.count == 2)   // volume 0: silent
        sounds.volume = 0.3; play(); #expect(output.played.last?.1 == 0.3)
        #expect(defaults.object(forKey: AppSounds.enabledKey) as? Bool == true)
    }
}

/// A CPU stand-in for the GPU trainer: reports progress, honours stop, writes a checkpoint and returns the dry run's
/// step-0 model for the project.
func fakeRunner(stepTime: Duration = .milliseconds(2), fail: Bool = false) -> TrainingRunner {
    TrainingRunner { project, checkpoint, resumeFrom, progress, shouldContinue in
        if fail { throw ClothProjectError.invalid("the fake trainer failed") }
        let t = project.training, total = t.staticSteps + t.dynamicSteps
        var done = 0
        if let resumeFrom, let data = try? Data(contentsOf: resumeFrom), let n = Int(String(decoding: data, as: UTF8.self)) { done = n }
        while done < total, shouldContinue() {
            done = min(done + 25, total)
            let phase: TrainingPhase = done <= t.staticSteps ? .statics : .dynamics
            progress(TrainingProgress(phase: phase, step: phase == .statics ? done : done - t.staticSteps, phaseSteps: phase == .statics ? t.staticSteps : t.dynamicSteps,
                                      loss: Float(1000 / Double(done)), membrane: 1, bending: 0.1, gravity: 0.2, collision: 3, inertia: 0, pinning: 0, stepsPerSecond: 500))
            Thread.sleep(forTimeInterval: Double(stepTime.components.attoseconds) / 1e18)
        }
        try Data(String(done).utf8).write(to: checkpoint)
        return try NeuralClothDryRun.run(project: project, batches: 1).model
    }
}

@MainActor func eventually(_ timeout: Duration = .seconds(20), _ condition: () -> Bool) async throws {
    let start = ContinuousClock.now
    while !condition() {
        if ContinuousClock.now - start > timeout { Issue.record("timed out"); return }
        try await Task.sleep(for: .milliseconds(10))
    }
}

@MainActor @Suite(.serialized) struct TrainingQueueTests {
    func studio(_ sounds: RecordingSounds, runner: TrainingRunner = fakeRunner()) -> StudioModel {
        let studio = StudioModel(sounds: sounds, defaults: temporaryDefaults(), pruneCheckpoints: false)
        studio.checkpointDirectory = temporaryDirectory("checkpoints")
        studio.trainingRunner = runner
        return studio
    }
    func demo(_ studio: StudioModel, steps: Int = 100) {
        var project = DemoProject.make(segments: 8, rings: 8, seconds: 1)
        project.training.staticSteps = steps; project.training.dynamicSteps = steps
        studio.add(StudioDocument(url: nil, project: project, source: "test"))
    }

    @Test func oneJobPlaysStartedThenComplete() async throws {
        let sounds = RecordingSounds(), studio = studio(sounds)
        demo(studio)
        studio.startTraining()
        try await eventually { !studio.isTraining && studio.jobs.first?.state == .finished }
        #expect(sounds.played == [.trainingStarted, .trainingComplete])
        #expect(studio.current?.model != nil)
        #expect(studio.history.count == 8 && studio.jobs[0].history.lastStep == 200)
    }

    /// Silence rule: a queue of several jobs plays queueComplete once at the end, never a per-job trainingComplete.
    @Test func aQueuePlaysOneCueAtTheEnd() async throws {
        let sounds = RecordingSounds(), studio = studio(sounds)
        demo(studio)
        let id = try #require(studio.selection)
        studio.enqueue(id, overrides: .init(basisSize: 8))
        studio.enqueue(id, overrides: .init(basisSize: 16))
        studio.enqueue(id, overrides: .init(basisSize: 24))
        try await eventually { !studio.isTraining && studio.jobs.allSatisfy { $0.state == .finished } }
        #expect(sounds.played == [.trainingStarted, .queueComplete])
    }

    @Test func failedJobResumesAtHalfLearningRate() async throws {
        let runner = TrainingRunner { _, checkpoint, _, _, _ in
            try Data("25".utf8).write(to: checkpoint)
            throw ClothProjectError.invalid("the fake trainer failed")
        }
        let studio = studio(RecordingSounds(), runner: runner)
        demo(studio)
        studio.startTraining()
        try await eventually { !studio.isTraining && studio.jobs.first?.failed == true }
        let failed = try #require(studio.jobs.first)
        #expect(failed.canResume)
        studio.queuePaused = true
        studio.resume(failed.id, learningRateScale: 0.5)
        let resumed = try #require(studio.jobs.last)
        #expect(resumed.id != failed.id)
        #expect(resumed.state == .waiting)
        #expect(resumed.resumeFrom == failed.checkpoint)
        #expect(resumed.overrides.learningRate == failed.project.training.learningRate / 2)
    }

    @Test func failurePlaysTrainingFailedAndOffersTheCheck() async throws {
        let sounds = RecordingSounds(), studio = studio(sounds, runner: fakeRunner(fail: true))
        demo(studio)
        studio.startTraining()
        try await eventually { !studio.isTraining && studio.errorMessage != nil }
        #expect(sounds.played == [.trainingStarted, .trainingFailed])     // not also the generic error cue
        #expect(studio.errorFix == .checkGarment)
    }

    /// Pause stops at a step and keeps the checkpoint; Resume continues the same job in place to the end.
    @Test func pauseAndResumeContinueTheSameJob() async throws {
        let sounds = RecordingSounds(), studio = studio(sounds, runner: fakeRunner(stepTime: .milliseconds(15)))
        demo(studio, steps: 400)
        studio.startTraining()
        try await eventually { (studio.jobs.first?.stepsDone ?? 0) >= 100 }
        studio.pauseQueue()
        try await eventually { studio.jobs.first?.state == .paused }
        let job = try #require(studio.jobs.first)
        #expect(job.canResume && job.stepsDone < job.totalSteps && studio.queuePaused)
        #expect(studio.queueSummary.paused == 1)
        // Nothing else starts while paused.
        studio.enqueue(job.documentID, overrides: .init(basisSize: 8))
        try await Task.sleep(for: .milliseconds(50))
        #expect(!studio.isTraining)
        studio.resumeQueue()
        try await eventually { !studio.isTraining && studio.jobs.allSatisfy { $0.state == .finished } }
        #expect(studio.jobs.count == 2 && studio.jobs[0].stepsDone == 800)
        #expect(studio.jobs[0].history.lastStep == 800)
        #expect(sounds.played == [.trainingStarted, .queueComplete])
    }

    @Test func cancellingAWaitingJobLeavesTheQueue() async throws {
        let sounds = RecordingSounds(), studio = studio(sounds, runner: fakeRunner(stepTime: .milliseconds(10)))
        demo(studio, steps: 300)
        let id = try #require(studio.selection)
        studio.enqueue(id, overrides: .init())
        studio.enqueue(id, overrides: .init(basisSize: 8))
        studio.cancel(studio.jobs[1].id)
        #expect(studio.jobs[1].state == .cancelled)
        try await eventually { !studio.isTraining }
        #expect(sounds.played == [.trainingStarted, .trainingComplete])
    }

    @Test func noCueWhileAClipRecords() {
        let sounds = RecordingSounds(), studio = studio(sounds)
        studio.isRecordingClip = true
        studio.cue(.exportComplete); studio.errorMessage = "boom"
        #expect(sounds.played.isEmpty)
        studio.isRecordingClip = false
        studio.errorMessage = nil; studio.errorMessage = "boom"
        #expect(sounds.played == [.error])
    }

    @Test func queueSummaryAddsUpTheRemainingTime() {
        let studio = studio(RecordingSounds())
        demo(studio, steps: 1000)
        studio.queuePaused = true                 // hold the jobs so they stay waiting
        let id = studio.selection!
        studio.enqueue(id, overrides: .init()); studio.enqueue(id, overrides: .init())
        #expect(studio.queueSummary.eta == nil)    // no rate measured yet
        studio.lastStepsPerSecond = 100
        let s = studio.queueSummary
        #expect(s.active == 2 && s.stepsTotal == 4000 && s.eta == 40)
    }
}

@MainActor @Suite struct RecentProjectsTests {
    @Test func recentsAreOrderedUniqueAndBounded() {
        let defaults = temporaryDefaults()
        let studio = StudioModel(defaults: defaults, pruneCheckpoints: false)
        let urls = (0..<10).map { URL(fileURLWithPath: "/tmp/p\($0).nclothproject") }
        urls.forEach(studio.noteRecent)
        studio.noteRecent(urls[3])
        #expect(studio.recents.first == urls[3])
        #expect(studio.recents.count == StudioModel.recentsLimit && Set(studio.recents).count == studio.recents.count)
        #expect(defaults.stringArray(forKey: StudioModel.recentsKey)?.first == urls[3].path)
    }

    /// A recent project that has gone is dropped from the list, with an error that says where to look.
    @Test func aMissingRecentIsForgotten() {
        let studio = StudioModel(defaults: temporaryDefaults(), pruneCheckpoints: false)
        let gone = URL(fileURLWithPath: "/tmp/ncs-missing-\(UUID().uuidString).nclothproject")
        studio.noteRecent(gone)
        studio.openProject(gone)
        #expect(studio.recents.isEmpty)
        #expect(studio.errorMessage?.contains("moved") == true)
    }
}

@Suite struct LossHistoryTests {
    func report(_ step: Int, phase: TrainingPhase = .statics, loss: Float) -> TrainingProgress {
        TrainingProgress(phase: phase, step: step, phaseSteps: 20_000, loss: loss, membrane: loss / 2, bending: 0.1, gravity: 0, collision: loss / 3,
                         inertia: phase == .dynamics ? 0.5 : 0, pinning: 0, stepsPerSecond: 40)
    }

    /// A 40,000-step run (1,600 reports) draws a bounded number of points and keeps its spikes and its last value.
    @Test func longRunsAreDecimatedKeepingExtremes() {
        var h = LossHistory()
        for i in 1...1_600 {
            let phase: TrainingPhase = i <= 800 ? .statics : .dynamics
            h.append(report((phase == .statics ? i : i - 800) * 25, phase: phase, loss: i == 777 ? 5_000 : 100 / Float(i)), staticSteps: 20_000)
        }
        let points = h.points(maxPerTerm: 100)
        let total = points.filter { $0.term == .total }
        #expect(total.count <= 201 && total.count > 100)
        #expect(total.contains { $0.value == 5_000 })                       // the spike survives
        #expect(total.last?.step == 40_000)
        #expect(zip(total, total.dropFirst()).allSatisfy { $0.step < $1.step })
        #expect(Set(points.map(\.id)).count == points.count)
        #expect(h.terms.contains(.inertia) && !h.terms.contains(.validation))
    }

    @Test func shortRunsAreDrawnWhole() {
        var h = LossHistory()
        for i in 1...10 { h.append(report(i * 25, loss: Float(i)), staticSteps: 100) }
        #expect(h.points().filter { $0.term == .total }.count == 10)
    }

    /// A resumed run repeats reports from its checkpoint on: they replace, never duplicate.
    @Test func repeatedReportsReplaceTheTail() {
        var h = LossHistory()
        for i in 1...8 { h.append(report(i * 25, loss: 1), staticSteps: 1000) }
        h.append(report(100, loss: 2), staticSteps: 1000)
        #expect(h.count == 4 && h.lastStep == 100)
    }
}

@MainActor struct ModelImportTests {
    @Test func importModelRefusesAnotherGarment() throws {
        var project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        let model = try NeuralClothDryRun.run(project: project, batches: 1).model
        let dir = temporaryDirectory("model-import")
        defer { try? FileManager.default.removeItem(at: dir) }
        let url = dir.appendingPathComponent("other.nclothmodel")
        try model.encoded().write(to: url)
        project.garment.vertices[0].x += 0.001
        let studio = StudioModel(defaults: temporaryDefaults(), pruneCheckpoints: false)
        studio.add(StudioDocument(url: nil, project: project, source: "Test"))
        studio.importModel(url)
        #expect(studio.errorMessage != nil)
        #expect(studio.current?.model == nil)
    }
}

@MainActor struct StudioExportTests {
    @Test func exportUSDWritesAFile() async throws {
        let project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        let sounds = RecordingSounds()
        let studio = StudioModel(sounds: sounds, defaults: temporaryDefaults(), pruneCheckpoints: false)
        studio.add(StudioDocument(url: nil, project: project, source: "Test"))
        let folder = temporaryDirectory("usd")
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appendingPathComponent("demo.usda")
        await studio.exportUSD(to: url)
        #expect(try String(contentsOf: url, encoding: .utf8).hasPrefix("#usda 1.0"))
        let package = folder.appendingPathComponent("demo.usdz")
        await studio.exportUSD(to: package)
        #expect(try Data(contentsOf: package).prefix(4) == Data([0x50, 0x4b, 0x03, 0x04]))
        #expect(sounds.played == [.exportComplete, .exportComplete])
    }

    @Test func exportRuntimeWritesSourcesAndModel() async throws {
        let project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        let model = try NeuralClothDryRun.run(project: project, batches: 1).model
        let sounds = RecordingSounds()
        let studio = StudioModel(sounds: sounds, defaults: temporaryDefaults(), pruneCheckpoints: false)
        studio.add(StudioDocument(url: nil, project: project, model: model, source: "Test"))
        let folder = temporaryDirectory("runtime-success")
        defer { try? FileManager.default.removeItem(at: folder) }
        await studio.exportRuntime(to: folder)
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(Set(names) == [NeuralClothRuntimeExport.swiftFileName, NeuralClothRuntimeExport.cHeaderFileName,
                               NeuralClothRuntimeExport.cSourceFileName, "garment.nclothmodel"])
        let bytes = try Data(contentsOf: folder.appendingPathComponent("garment.nclothmodel"))
        #expect(try NeuralClothModel(data: bytes) == model)
        #expect(sounds.played == [.exportComplete])
    }

    @Test func exportRuntimeRefusesExistingFiles() async throws {
        let project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        let model = try NeuralClothDryRun.run(project: project, batches: 1).model
        let studio = StudioModel(defaults: temporaryDefaults(), pruneCheckpoints: false)
        studio.add(StudioDocument(url: nil, project: project, model: model, source: "Test"))
        let folder = temporaryDirectory("runtime")
        defer { try? FileManager.default.removeItem(at: folder) }
        let file = folder.appendingPathComponent(NeuralClothRuntimeExport.cSourceFileName)
        let existing = Data("existing".utf8)
        try existing.write(to: file)
        await studio.exportRuntime(to: folder)
        #expect(studio.errorMessage?.contains("already exists") == true)
        #expect(try Data(contentsOf: file) == existing)
        #expect(!FileManager.default.fileExists(atPath: folder.appendingPathComponent(NeuralClothRuntimeExport.swiftFileName).path))
    }
}

extension TrainingQueueTests {
    @Test func lastReportIsNeverDropped() async throws {
        let project = DemoProject.make(segments: 4, rings: 6, seconds: 1)
        let model = try NeuralClothDryRun.run(project: project, batches: 1).model
        let runner = TrainingRunner { project, _, _, progress, _ in
            let steps = project.training.dynamicSteps
            progress(.init(phase: .dynamics, step: steps, phaseSteps: steps, loss: 1, membrane: 1,
                           bending: 0, gravity: 0, collision: 0, inertia: 0, pinning: 0, stepsPerSecond: 10))
            return model
        }
        let studio = studio(RecordingSounds(), runner: runner)
        studio.add(StudioDocument(url: nil, project: project, source: "Test"))
        let id = try #require(studio.selection)
        for iteration in 0..<200 {
            studio.enqueue(id, overrides: .init())
            try await eventually { !studio.isTraining }
            try #require(studio.jobs.last?.progress?.step == project.training.dynamicSteps, "Iteration \(iteration)")
            studio.jobs.removeAll()
        }
        try await eventually { !studio.isEvaluatingJob }
    }
}

@MainActor struct GarmentCheckTextTests {
    @Test func everyGarmentCheckIdHasText() {
        for id in GarmentCheck.issueIDs {
            let issue = GarmentCheck.Issue(id: id, severity: .warning, title: "Fallback", detail: "Detail", remedy: "Remedy", fix: nil)
            let text = GarmentCheckText.localized(issue)
            #expect(text.title != issue.title && !text.detail.isEmpty && !text.remedy.isEmpty)
        }
    }
}
