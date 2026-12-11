import AppKit
import Metal
import NeuralClothKit
import SwiftUI

@main
struct NeuralClothStudioApp: App {
    @State private var sounds: AppSounds
    @State private var studio: StudioModel

    init() {
        let sounds = AppSounds.live()
        _sounds = State(initialValue: sounds)
        _studio = State(initialValue: StudioModel(sounds: sounds))
    }

    var body: some Scene {
        Window("Neural Cloth Studio", id: "main") {
            ContentView()
                .environment(studio)
                .tint(Theme.accent)
                .frame(minWidth: 1024, minHeight: 680)
        }
        // Fits a 1440 x 900 screen with the menu bar and Dock.
        .defaultSize(width: 1360, height: 820)
        .commands { StudioCommands(studio: studio) }

        Window("Training Queue", id: StudioWindows.queue) {
            QueueWindow()
                .environment(studio)
                .tint(Theme.accent)
        }
        .defaultSize(width: 760, height: 540)
        .keyboardShortcut("t", modifiers: [.command, .shift])

        Settings {
            SettingsView()
                .environment(sounds)
                .tint(Theme.accent)
        }
    }
}

struct StudioCommands: Commands {
    let studio: StudioModel
    @Environment(\.openWindow) private var openWindow

    var body: some Commands {
        CommandGroup(replacing: .appInfo) {
            Button("About Neural Cloth Studio") { About.show() }
        }
        CommandGroup(replacing: .newItem) {
            Button("Import glTF Scene…") { OpenPanels.importScene(studio) }.keyboardShortcut("i")
            Button("Open…") { OpenPanels.open(studio) }.keyboardShortcut("o")
            Menu("Open Recent") {
                ForEach(studio.recents, id: \.self) { url in Button(url.deletingPathExtension().lastPathComponent) { studio.openProject(url) } }
                if !studio.recents.isEmpty { Divider() }
                Button("Clear Menu") { studio.clearRecents() }.disabled(studio.recents.isEmpty)
            }
            Divider()
            Button("Demo Sleeve") { studio.addDemo() }.keyboardShortcut("n", modifiers: [.command, .shift])
            Button("Sample Shirt") { studio.openSampleShirt() }
        }
        CommandGroup(replacing: .saveItem) {
            Button("Save") { OpenPanels.save(studio) }.keyboardShortcut("s").disabled(studio.current == nil)
            Button("Save As…") { OpenPanels.save(studio, as: true) }.keyboardShortcut("s", modifiers: [.command, .shift]).disabled(studio.current == nil)
            Divider()
            Button("Close Project") { if let id = studio.selection { studio.close(id) } }.disabled(studio.current == nil)
        }
        CommandGroup(replacing: .importExport) {
            Button("Import Model…") { OpenPanels.importModel(studio) }.disabled(studio.current == nil)
            Button("Export Model…") { OpenPanels.exportModel(studio) }.keyboardShortcut("e").disabled(studio.current?.model == nil)
            Button(studio.current?.model == nil ? "Export glTF…" : "Export Baked glTF…") { OpenPanels.exportGLTF(studio) }
                .keyboardShortcut("e", modifiers: [.command, .shift]).disabled(studio.current == nil)
            Button("Export USD…") { OpenPanels.exportUSD(studio) }.disabled(studio.current == nil)
            Button("Export Runtime…") { OpenPanels.exportRuntime(studio) }.disabled(studio.current?.model == nil)
        }
        CommandMenu("Training") {
            Button(studio.isTraining ? "Queue Training" : "Train") { studio.requestTraining() }.keyboardShortcut("r")
                .disabled(studio.current == nil || (studio.isTraining && studio.trainingDocument == studio.selection))
            Button("Check Garment…") { studio.checkGarment() }.keyboardShortcut("k", modifiers: [.command, .shift])
                .disabled(studio.current == nil)
            Divider()
            if studio.queuePaused || studio.jobs.contains(where: { $0.state == .paused }) {
                Button("Resume Training") { studio.resumeQueue() }.keyboardShortcut("p", modifiers: [.command, .option])
            } else {
                Button("Pause Training") { studio.pauseQueue() }.keyboardShortcut("p", modifiers: [.command, .option]).disabled(!studio.isTraining)
            }
            Button("Stop Training") { studio.stopTraining() }.keyboardShortcut(".").disabled(!studio.isTraining)
            Divider()
            Button("Training Queue") { openWindow(id: StudioWindows.queue) }
            Button("Qualify Inputs…") { studio.showQualification = true }.keyboardShortcut("k", modifiers: [.command, .option])
                .disabled(studio.current == nil)
        }
        CommandMenu("Playback") {
            Button(studio.isPlaying ? "Pause" : "Play") { studio.isPlaying.toggle() }.disabled(studio.current == nil)
            Divider()
            Button("Previous Frame") { studio.step(by: -1) }.keyboardShortcut(.leftArrow, modifiers: [.command, .option]).disabled(studio.current == nil)
            Button("Next Frame") { studio.step(by: 1) }.keyboardShortcut(.rightArrow, modifiers: [.command, .option]).disabled(studio.current == nil)
            Button("Next Worst Frame") { studio.jumpToNextWorstFrame() }.keyboardShortcut("g").disabled(studio.currentTimeline == nil)
            Divider()
            Button("Previous Motion") { studio.cycleSequence(by: -1) }.keyboardShortcut("[").disabled((studio.current?.project.sequences.count ?? 0) < 2)
            Button("Next Motion") { studio.cycleSequence(by: 1) }.keyboardShortcut("]").disabled((studio.current?.project.sequences.count ?? 0) < 2)
        }
        CommandGroup(after: .toolbar) {
            Button(studio.showInspector ? "Hide Inspector" : "Show Inspector") { studio.showInspector.toggle() }
                .keyboardShortcut("i", modifiers: [.command, .option])
            Divider()
            Button("Skinned Garment") { studio.showNeural = false }.keyboardShortcut("1").disabled(studio.current == nil)
            Button("Neural Garment") { studio.showNeural = true }.keyboardShortcut("2").disabled(studio.current?.model == nil)
            Button(studio.showBody ? "Hide Body" : "Show Body") { studio.showBody.toggle() }.keyboardShortcut("b")
            Menu("Overlay") {
                ForEach(Array(HeatMap.allCases.enumerated()), id: \.element) { i, heat in
                    Toggle(isOn: Binding(get: { studio.heatMap == heat }, set: { if $0 { studio.heatMap = heat } })) { Text(verbatim: heat.title) }
                        .keyboardShortcut(KeyEquivalent(Character("\(i + 1)")), modifiers: [.command, .option])
                }
            }
            Divider()
        }
        CommandGroup(replacing: .help) {
            Button("Bring Your Own Garment") {
                if let guide = Bundle.main.url(forResource: "BRING_YOUR_OWN_GARMENT", withExtension: "md") { NSWorkspace.shared.open(guide) }
            }
        }
    }
}

enum About {
    @MainActor static func show() {
        let credits = NSMutableAttributedString()
        let body: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 11), .foregroundColor: NSColor.secondaryLabelColor]
        credits.append(NSAttributedString(string: String(localized: "Unsupervised neural cloth for real-time characters, trained on Apple silicon.\n\n"), attributes: body))
        credits.append(NSAttributedString(string: String(localized: "Based on Neural Cloth Simulation (Bertiche, Madadi & Escalera, SIGGRAPH Asia 2022) and SNUG (Santesteban, Otaduy & Casas, CVPR 2022).\n\n"), attributes: body))
        credits.append(NSAttributedString(string: String(localized: "Apache License 2.0."), attributes: body))
        NSApp.orderFrontStandardAboutPanel(options: [.credits: credits])
        NSApp.activate()
    }
}

struct SettingsView: View {
    var body: some View {
        TabView {
            Tab("General", systemImage: "gearshape") { GeneralSettings() }
            Tab("Training", systemImage: "brain") { TrainingSettings() }
            Tab("Sounds", systemImage: "speaker.wave.2") { SoundSettings() }
        }
        .scenePadding()
        .frame(width: 480)
    }
}

private struct GeneralSettings: View {
    @AppStorage("NCSDemoOnLaunch") private var demoOnLaunch = false
    @AppStorage("NCSTrainingPanelExpanded") private var panelExpanded = true

    var body: some View {
        Form {
            Section("Startup") {
                Toggle("Open the demo sleeve at launch", isOn: $demoOnLaunch)
            }
            Section("Workspace") {
                Toggle("Expand the training panel", isOn: $panelExpanded)
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}

private struct TrainingSettings: View {
    @AppStorage(StudioModel.checkBeforeTrainingKey) private var checkFirst = true

    var body: some View {
        Form {
            Section {
                Toggle("Check the garment before training", isOn: $checkFirst)
            } footer: {
                Text("Train first validates the project, the body's winding, the scale and where the garment sits, then prepares real batches on the CPU. Problems stop it before the GPU starts.")
            }
            Section {
                LabeledContent("Training device", value: MTLCreateSystemDefaultDevice()?.name ?? String(localized: "Unavailable"))
            } footer: {
                Text("Training runs on the GPU with Metal Performance Shaders Graph. Jobs write a checkpoint every 500 steps, so Pause and Resume continue exactly.")
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}

private struct SoundSettings: View {
    @Environment(AppSounds.self) private var sounds

    var body: some View {
        @Bindable var sounds = sounds
        Form {
            Section {
                Toggle("Play sound effects", isOn: $sounds.isEnabled)
                LabeledContent("Volume") {
                    HStack(spacing: Theme.Space.small) {
                        Image(systemName: "speaker.fill").foregroundStyle(.secondary).accessibilityHidden(true)
                        Slider(value: Binding(get: { Double(sounds.volume) }, set: { sounds.volume = Float($0) }), in: 0...1)
                            .accessibilityLabel("Sound effects volume")
                            .accessibilityValue(Text(Double(sounds.volume).formatted(.percent.precision(.fractionLength(0)))))
                        Image(systemName: "speaker.wave.3.fill").foregroundStyle(.secondary).accessibilityHidden(true)
                        Button { sounds.volume = AppSounds.defaultVolume } label: { Image(systemName: "arrow.uturn.backward") }
                            .buttonStyle(.borderless)
                            .help("Reset to the default volume")
                            .accessibilityLabel("Reset volume")
                    }
                }
                .disabled(!sounds.isEnabled)
            } footer: {
                Text(sounds.explicitChoice == nil
                     ? "Follows \u{201C}Play user interface sound effects\u{201D} in System Settings until you choose here. Sounds mark finished training, failures, finished checks and exports; they never play while a clip records."
                     : "Sounds mark finished training, failures, finished checks and exports; they never play while a clip records.")
            }
        }
        .formStyle(.grouped)
        .fixedSize(horizontal: false, vertical: true)
    }
}
