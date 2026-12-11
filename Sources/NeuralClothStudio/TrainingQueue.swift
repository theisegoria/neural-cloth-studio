import Foundation
import NeuralClothKit

/// Settings a queued job changes on its project before training. Nil keeps the project's value.
struct TrainingOverrides: Hashable, Sendable {
    var fabric: FabricPreset?
    var basisSize: Int?
    var staticSteps: Int?
    var dynamicSteps: Int?
    var learningRate: Float?

    var isEmpty: Bool { fabric == nil && basisSize == nil && staticSteps == nil && dynamicSteps == nil && learningRate == nil }

    func apply(to project: inout ClothProject) {
        if let fabric {
            let margin = project.material.collisionMargin, gravity = project.material.gravity
            project.material = fabric.material
            project.material.collisionMargin = margin; project.material.gravity = gravity
        }
        if let basisSize { project.training.basisSize = basisSize }
        if let staticSteps { project.training.staticSteps = staticSteps }
        if let dynamicSteps { project.training.dynamicSteps = dynamicSteps }
        if let learningRate { project.training.learningRate = learningRate }
    }

    /// "Denim · K 96 · 8,000 + 4,000 steps", or "Project settings".
    var summary: String {
        var parts: [String] = []
        if let fabric { parts.append(fabric.title) }
        if let basisSize { parts.append(String(localized: "K \(basisSize)")) }
        if staticSteps != nil || dynamicSteps != nil {
            let s = staticSteps.map { $0.formatted() } ?? "–", d = dynamicSteps.map { $0.formatted() } ?? "–"
            parts.append(String(localized: "\(s) + \(d) steps"))
        }
        if let learningRate { parts.append(String(localized: "lr \(learningRate.formatted(.number.notation(.scientific)))")) }
        return parts.isEmpty ? String(localized: "Project settings") : parts.joined(separator: " · ")
    }
}

enum TrainingJobState: Equatable, Sendable {
    case waiting, running, finished, cancelled
    /// Stopped with Pause: its checkpoint holds the run so far, and Resume continues it in place.
    case paused
    case failed(String)
}

/// One training run in the queue: a snapshot of a project (with overrides applied) and its result.
struct TrainingJob: Identifiable, Sendable {
    let id = UUID()
    let documentID: StudioDocument.ID
    let name: String
    /// The project as it was when queued, before the overrides; the result applies to the document only if it still matches.
    let baseProject: ClothProject
    let overrides: TrainingOverrides
    /// The toolbar's Train: the result becomes the document's model. Other jobs keep their result for comparison.
    let appliesToDocument: Bool
    var state = TrainingJobState.waiting
    var progress: TrainingProgress?
    /// Every progress report of this run, kept across Pause and Resume.
    var history = LossHistory()
    var started: Date?, ended: Date?
    /// Seconds spent training, summed over runs (a paused job's clock stops).
    var elapsed: TimeInterval = 0
    var model: NeuralClothModel?
    var evaluation: ClothEvaluation?
    var evaluationFailed = false
    /// Finished, but not yet measured against plain skinning.
    var awaitingEvaluation: Bool { state == .finished && model != nil && evaluation == nil && !evaluationFailed }
    /// Stopped with Cancel (discard) rather than Stop (keep the model so far).
    var discardOnStop = false
    /// Stopped with Pause: keep the checkpoint and wait for Resume.
    var pauseOnStop = false
    /// The checkpoint this run writes every few hundred steps and at the end; a stopped run resumes from it.
    var checkpoint: URL
    /// The checkpoint this run continues from, when it resumes an earlier one.
    var resumeFrom: URL?
    /// Stopped before its last step, with a checkpoint to continue from.
    var failed: Bool { if case .failed = state { return true }; return false }
    var availableCheckpoint: URL? {
        if FileManager.default.fileExists(atPath: checkpoint.path) { return checkpoint }
        if let resumeFrom, FileManager.default.fileExists(atPath: resumeFrom.path) { return resumeFrom }
        return nil
    }
    var canResume: Bool {
        if failed { return availableCheckpoint != nil }
        return (state == .finished || state == .paused) && stepsDone < totalSteps && availableCheckpoint != nil
    }
    var isActive: Bool { state == .waiting || state == .running || state == .paused }

    var project: ClothProject { var p = baseProject; overrides.apply(to: &p); return p }
    var totalSteps: Int { let t = project.training; return t.staticSteps + t.dynamicSteps }
    var stepsDone: Int {
        guard let p = progress else { return state == .finished ? totalSteps : 0 }
        return min(p.step + (p.phase == .dynamics ? project.training.staticSteps : 0), totalSteps)
    }
    var fraction: Double { min(Double(stepsDone) / Double(max(totalSteps, 1)), 1) }
}

/// Runs one training job on a background thread. The app uses `metal` (MPSGraph on the GPU); tests stand in a CPU fake.
struct TrainingRunner: Sendable {
    typealias Run = @Sendable (_ project: ClothProject, _ checkpoint: URL, _ resumeFrom: URL?,
                               _ progress: @escaping @Sendable (TrainingProgress) -> Void,
                               _ shouldContinue: @escaping @Sendable () -> Bool) throws -> NeuralClothModel
    var run: Run

    static let metal = TrainingRunner { project, checkpoint, resumeFrom, progress, shouldContinue in
        let trainer = try NeuralClothTrainer(project: project)
        return try trainer.train(reportInterval: 25, progress: progress, shouldContinue: shouldContinue,
                                 checkpointURL: checkpoint, checkpointInterval: 500, resumeFrom: resumeFrom)
    }
}

/// The queue at a glance: jobs still to do, overall progress and the time left for all of them.
struct QueueSummary: Equatable {
    var active = 0, paused = 0
    var stepsDone = 0, stepsTotal = 0
    var eta: Double?
    var fraction: Double { Double(stepsDone) / Double(max(stepsTotal, 1)) }
}

extension StudioModel {
    var etaSeconds: Double? {
        guard let job = jobs.first(where: { $0.id == runningJob }) else { return nil }
        return eta(for: job)
    }

    /// Remaining time: measured for the running job, estimated from the last rate for waiting and paused ones.
    func eta(for job: TrainingJob) -> Double? {
        let remaining = Double(max(job.totalSteps - job.stepsDone, 0))
        switch job.state {
        case .running:
            guard let p = job.progress, p.stepsPerSecond > 0 else { return nil }
            return remaining / p.stepsPerSecond
        case .waiting, .paused:
            guard let rate = lastStepsPerSecond, rate > 0 else { return nil }
            return remaining / rate
        default: return nil
        }
    }

    var queueSummary: QueueSummary {
        var s = QueueSummary()
        var eta = 0.0, known = true
        for job in jobs where job.isActive {
            s.active += 1
            if job.state == .paused { s.paused += 1 }
            s.stepsDone += job.stepsDone; s.stepsTotal += job.totalSteps
            if let e = self.eta(for: job) { eta += e } else if job.stepsDone < job.totalSteps { known = false }
        }
        s.eta = s.active > 0 && known ? eta : nil
        return s
    }

    /// The toolbar's Train: a one-job queue entry whose result becomes the current document's model.
    func startTraining() {
        guard let doc = current else { return }
        guard !jobs.contains(where: { $0.documentID == doc.id && $0.appliesToDocument && ($0.state == .waiting || $0.state == .running) }) else { return }
        enqueue(doc.id, overrides: .init(), appliesToDocument: true)
        if isTraining { notes = [String(localized: "Queued \(doc.project.name) after the job that is training now.")] }
    }

    /// Adds a job for an open document and starts it when nothing else is training.
    func enqueue(_ documentID: StudioDocument.ID, overrides: TrainingOverrides, appliesToDocument: Bool = false) {
        guard let doc = documents.first(where: { $0.id == documentID }) else { return }
        jobs.append(TrainingJob(documentID: doc.id, name: doc.project.name, baseProject: doc.project, overrides: overrides,
                                appliesToDocument: appliesToDocument, checkpoint: newCheckpointURL()))
        runNextJob()
    }

    /// Continues a stopped job from its checkpoint as a new queue entry (same project, overrides and target).
    /// A paused job resumes in place instead (`resumeQueue`).
    func resume(_ id: TrainingJob.ID, learningRateScale: Float = 1) {
        guard let job = jobs.first(where: { $0.id == id }), job.canResume, let checkpoint = job.availableCheckpoint else { return }
        if job.state == .paused { resumeQueue(); return }
        var overrides = job.overrides
        if learningRateScale != 1 {
            let rate = job.project.training.learningRate * learningRateScale
            guard rate > 0, rate < 1 else { return }
            overrides.learningRate = rate
        }
        var next = TrainingJob(documentID: job.documentID, name: job.name, baseProject: job.baseProject, overrides: overrides,
                               appliesToDocument: job.appliesToDocument, checkpoint: newCheckpointURL())
        next.resumeFrom = checkpoint
        next.progress = job.progress; next.history = job.history; next.elapsed = job.elapsed
        jobs.append(next)
        runNextJob()
    }

    /// Pause: the running job stops at its next step and writes its checkpoint; nothing else starts until Resume.
    func pauseQueue() {
        guard let i = jobs.firstIndex(where: { $0.id == runningJob }) else { queuePaused = true; return }
        jobs[i].pauseOnStop = true
        queuePaused = true
        stopRequested.stop()
    }

    /// Resume: paused jobs continue from their checkpoints, in their places, and the queue runs again.
    func resumeQueue() {
        queuePaused = false
        for i in jobs.indices where jobs[i].state == .paused {
            jobs[i].state = .waiting
            jobs[i].resumeFrom = jobs[i].checkpoint
            jobs[i].checkpoint = newCheckpointURL()
            jobs[i].pauseOnStop = false
        }
        runNextJob()
    }

    /// Checkpoints live in Application Support; finished queues can leave them behind, so old ones are pruned at launch.
    static var defaultCheckpointDirectory: URL {
        URL.applicationSupportDirectory.appending(path: "Neural Cloth Studio/Checkpoints", directoryHint: .isDirectory)
    }
    func newCheckpointURL() -> URL {
        try? FileManager.default.createDirectory(at: checkpointDirectory, withIntermediateDirectories: true)
        return checkpointDirectory.appending(path: "\(UUID().uuidString).nclothcheckpoint")
    }
    /// Removes checkpoints older than a week.
    static func pruneCheckpoints(in directory: URL = defaultCheckpointDirectory) {
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: [.contentModificationDateKey]) else { return }
        let cutoff = Date.now.addingTimeInterval(-7 * 86_400)
        for f in files where ((try? f.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .now) < cutoff {
            try? fm.removeItem(at: f)
        }
    }

    /// Stop: ends the running job and keeps the model trained so far.
    func stopTraining() { stopRequested.stop() }

    /// Cancel: a waiting or paused job leaves the queue; the running one stops and its result is discarded.
    func cancel(_ id: TrainingJob.ID) {
        guard let i = jobs.firstIndex(where: { $0.id == id }) else { return }
        switch jobs[i].state {
        case .waiting, .paused: jobs[i].state = .cancelled; jobs[i].ended = .now
        case .running: jobs[i].discardOnStop = true; stopRequested.stop()
        default: break
        }
        if !jobs.contains(where: { $0.state == .paused }) && !isTraining { queuePaused = false }
    }

    /// Cancels every job that hasn't finished.
    func cancelAll() {
        for job in jobs where job.isActive { cancel(job.id) }
        queuePaused = false
    }

    func removeJob(_ id: TrainingJob.ID) {
        guard let job = jobs.first(where: { $0.id == id }), job.state != .running else { return }
        jobs.removeAll { $0.id == id }
    }

    func clearFinishedJobs() { jobs.removeAll { !$0.isActive } }

    /// Reorders waiting jobs (offsets into `jobs`); finished and running jobs keep their places.
    func moveJobs(from source: IndexSet, to destination: Int) {
        guard source.allSatisfy({ jobs[safe: $0]?.state == .waiting }) else { return }
        jobs.move(fromOffsets: source, toOffset: destination)
    }

    func moveJob(_ id: TrainingJob.ID, by delta: Int) {
        guard let i = jobs.firstIndex(where: { $0.id == id }), jobs[i].state == .waiting else { return }
        let waiting = jobs.indices.filter { jobs[$0].state == .waiting }
        guard let w = waiting.firstIndex(of: i), let j = waiting[safe: w + delta] else { return }
        jobs.swapAt(i, j)
    }

    /// Opens a finished job's project (with its overrides) and model as a new document.
    func openResult(_ id: TrainingJob.ID) {
        guard let job = jobs.first(where: { $0.id == id }), job.state == .finished, let model = job.model else { return }
        var project = job.project
        if !job.overrides.isEmpty { project.name = "\(job.name) (\(job.overrides.summary))" }
        add(StudioDocument(url: nil, project: project, model: model, evaluation: job.evaluation,
                           source: String(localized: "Training queue"), isEdited: true))
    }

    func runNextJob() {
        guard !isTraining, !queuePaused, let i = jobs.firstIndex(where: { $0.state == .waiting }) else { return }
        let job = jobs[i], project = job.project, id = job.id, checkpoint = job.checkpoint, resumeFrom = job.resumeFrom
        jobs[i].state = .running; jobs[i].started = .now
        runningJob = id; isTraining = true; trainingDocument = job.documentID
        history = job.history; progress = job.progress; errorMessage = nil; trainingStarted = .now
        if queueSession.started == 0 { cue(.trainingStarted) }
        queueSession.started += 1
        let stop = StopBox(); stopRequested = stop
        let runner = trainingRunner
        Task.detached(priority: .userInitiated) {
            do {
                let model = try runner.run(project, checkpoint, resumeFrom, { p in
                    Task { @MainActor in self.record(p, job: id, project: project) }
                }, { !stop.isStopped })
                await MainActor.run { self.finishJob(id, model: model, error: nil) }
            } catch {
                await MainActor.run { self.finishJob(id, model: nil, error: error) }
            }
        }
    }

    private func record(_ p: TrainingProgress, job: TrainingJob.ID, project: ClothProject) {
        guard runningJob == job, let i = jobs.firstIndex(where: { $0.id == job }) else { return }
        progress = p
        if p.stepsPerSecond > 0 { lastStepsPerSecond = p.stepsPerSecond }
        jobs[i].progress = p
        jobs[i].history.append(p, staticSteps: project.training.staticSteps)
        history = jobs[i].history
    }

    func finishJob(_ id: TrainingJob.ID, model: NeuralClothModel?, error: Error?) {
        isTraining = false; trainingDocument = nil; runningJob = nil
        var failed = false
        if let i = jobs.firstIndex(where: { $0.id == id }) {
            jobs[i].ended = .now
            if let started = jobs[i].started { jobs[i].elapsed += Date.now.timeIntervalSince(started) }
            if let error {
                jobs[i].state = .failed("\(error)")
                failed = true
                quietly { errorMessage = String(localized: "Training \(jobs[i].name) failed: \(String(describing: error))") }
                errorFix = .checkGarment
            } else if jobs[i].discardOnStop {
                jobs[i].state = .cancelled
            } else if jobs[i].pauseOnStop, jobs[i].stepsDone < jobs[i].totalSteps {
                jobs[i].state = .paused; jobs[i].model = model
            } else if let model {
                jobs[i].state = .finished; jobs[i].model = model
                if jobs[i].stepsDone >= jobs[i].totalSteps { queueSession.completed += 1 }
                let job = jobs[i]
                if job.appliesToDocument, let d = documents.firstIndex(where: { $0.id == job.documentID }) {
                    if documents[d].project == job.baseProject {
                        documents[d].model = model; documents[d].evaluation = nil; documents[d].isEdited = true; documents[d].revision += 1
                        if selection == job.documentID { showNeural = true }
                    } else {
                        notes = [String(localized: "\(job.name) changed while it trained, so the new model stays in the training queue.")]
                    }
                }
            }
        }
        if failed { cue(.trainingFailed) }
        evaluateJobs()
        runNextJob()
        // The queue has drained: one cue for the whole run, never one per job while others remain.
        if !isTraining, !jobs.contains(where: { $0.state == .waiting || $0.state == .paused }) {
            if queueSession.completed > 0 { cue(queueSession.started > 1 ? .queueComplete : .trainingComplete) }
            queueSession = QueueSession()
        }
    }

    /// Measures finished jobs against plain skinning, one at a time, off the main actor.
    func evaluateJobs() {
        guard !isEvaluatingJob, let i = jobs.firstIndex(where: \.awaitingEvaluation),
              let model = jobs[i].model else { return }
        isEvaluatingJob = true
        let id = jobs[i].id, project = jobs[i].project
        Task {
            let result = try? await Task.detached(priority: .utility) { try ClothEvaluation.evaluate(project: project, model: model) }.value
            isEvaluatingJob = false
            if let j = jobs.firstIndex(where: { $0.id == id }) {
                jobs[j].evaluation = result; jobs[j].evaluationFailed = result == nil
                let job = jobs[j]
                if job.appliesToDocument, let d = documents.firstIndex(where: { $0.id == job.documentID }), documents[d].model == model {
                    documents[d].evaluation = result
                }
            }
            evaluateJobs()
            evaluateCurrent()
        }
    }
}

/// Counts for the queue's sound cues since it was last idle.
struct QueueSession: Equatable {
    var started = 0, completed = 0
}
