import AVFAudio
import Foundation
import Observation

/// The app's UI sound cues. Each plays `Sounds/<raw value>.caf` (or `.wav`) from the app's resources.
enum SoundCue: String, CaseIterable, Sendable {
    case `import`, trainingStarted, trainingComplete, queueComplete, trainingFailed
    case qualifyPassed, qualifyFailed, exportComplete, error
}

/// Plays cues. The app uses `AppSounds`; tests and previews use `SilentSounds` or a recording fake.
@MainActor protocol SoundPlaying: AnyObject {
    func play(_ cue: SoundCue)
}

@MainActor final class SilentSounds: SoundPlaying {
    func play(_ cue: SoundCue) {}
}

/// Turns a resolved file into sound. The live output is `PreparedAudioOutput`; tests record instead.
@MainActor protocol SoundOutput: AnyObject {
    func play(_ url: URL, volume: Float)
}

/// AVAudioPlayer per file, loaded and prepared ahead of time, on the system's default output.
@MainActor final class PreparedAudioOutput: SoundOutput {
    private var players: [URL: AVAudioPlayer] = [:]
    private var failed: Set<URL> = []

    /// Loads and prepares players for `urls`, so the first cue starts without a decode.
    func preload(_ urls: [URL]) { for url in urls { _ = player(url) } }

    func play(_ url: URL, volume: Float) {
        guard let player = player(url) else { return }
        player.volume = volume
        player.currentTime = 0
        player.play()
    }

    private func player(_ url: URL) -> AVAudioPlayer? {
        if let p = players[url] { return p }
        guard !failed.contains(url) else { return nil }
        guard let p = try? AVAudioPlayer(contentsOf: url) else { failed.insert(url); return nil }   // a bad file stays silent
        p.prepareToPlay()
        players[url] = p
        return p
    }
}

/// The app's sound service: resolves each cue to a bundled file, honours the settings and the system's
/// "Play user interface sound effects" preference, and debounces bursts.
///
/// Settings (UserDefaults): `NCSSoundEffects` is absent until the user chooses, which means "follow the system";
/// true or false is the user's explicit choice. `NCSSoundVolume` is 0...1, default 0.6.
@MainActor @Observable final class AppSounds: SoundPlaying {
    static let enabledKey = "NCSSoundEffects", volumeKey = "NCSSoundVolume"
    static let defaultVolume: Float = 0.6
    /// A cue never plays twice within this interval.
    static let debounce: TimeInterval = 0.08
    static let fileExtensions = ["caf", "wav"]

    /// Where cue files live: `<resources>/Sounds`.
    let directory: URL?
    @ObservationIgnored private let output: SoundOutput
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let systemUISounds: () -> Bool
    @ObservationIgnored private let now: () -> Date
    @ObservationIgnored private var lastPlayed: [SoundCue: Date] = [:]
    @ObservationIgnored private var resolved: [SoundCue: URL?] = [:]

    init(directory: URL? = AppSounds.bundledDirectory, output: SoundOutput, defaults: UserDefaults = .standard,
         systemUISounds: @escaping () -> Bool = AppSounds.systemUISoundsEnabled, now: @escaping () -> Date = Date.init) {
        self.directory = directory; self.output = output; self.defaults = defaults
        self.systemUISounds = systemUISounds; self.now = now
    }

    /// The live service, with every bundled cue preloaded.
    static func live() -> AppSounds {
        let output = PreparedAudioOutput()
        let sounds = AppSounds(output: output)
        output.preload(SoundCue.allCases.compactMap(sounds.url(for:)))
        return sounds
    }

    /// `Sounds` in the app's resources; `swift run` falls back to the source tree's `Resources/Sounds`.
    nonisolated static var bundledDirectory: URL? {
        if let url = Bundle.main.resourceURL?.appendingPathComponent("Sounds"), FileManager.default.fileExists(atPath: url.path) { return url }
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Resources/Sounds")
        return FileManager.default.fileExists(atPath: source.path) ? source : nil
    }

    /// The system's "Play user interface sound effects" (on unless turned off in System Settings > Sound).
    nonisolated static func systemUISoundsEnabled() -> Bool {
        let global = UserDefaults.standard.persistentDomain(forName: UserDefaults.globalDomain)
        return (global?["com.apple.sound.uiaudio.enabled"] as? NSNumber)?.boolValue ?? true
    }

    /// The bundled file for a cue, or nil when it is missing (the cue is then silent).
    func url(for cue: SoundCue) -> URL? {
        if let known = resolved[cue] { return known }
        let url = directory.flatMap { dir in
            Self.fileExtensions.lazy.map { dir.appendingPathComponent("\(cue.rawValue).\($0)") }
                .first { FileManager.default.fileExists(atPath: $0.path) }
        }
        resolved[cue] = url
        return url
    }

    /// Cues with no bundled file.
    var missingCues: [SoundCue] { SoundCue.allCases.filter { url(for: $0) == nil } }

    /// The user's explicit choice, or nil while they haven't made one.
    var explicitChoice: Bool? {
        get { access(keyPath: \.explicitChoice); return defaults.object(forKey: Self.enabledKey) as? Bool }
        set { withMutation(keyPath: \.explicitChoice) { defaults.set(newValue, forKey: Self.enabledKey) } }
    }

    /// Whether cues play: the user's choice, or the system's UI sound setting until they choose.
    var isEnabled: Bool {
        get { explicitChoice ?? systemUISounds() }
        set { explicitChoice = newValue }
    }

    var volume: Float {
        get { access(keyPath: \.volume); return (defaults.object(forKey: Self.volumeKey) as? NSNumber)?.floatValue ?? Self.defaultVolume }
        set { withMutation(keyPath: \.volume) { defaults.set(min(max(newValue, 0), 1), forKey: Self.volumeKey) } }
    }

    func play(_ cue: SoundCue) {
        guard isEnabled, volume > 0 else { return }
        let t = now()
        if let last = lastPlayed[cue], t.timeIntervalSince(last) < Self.debounce { return }
        lastPlayed[cue] = t
        guard let url = url(for: cue) else { return }
        output.play(url, volume: volume)
    }
}
