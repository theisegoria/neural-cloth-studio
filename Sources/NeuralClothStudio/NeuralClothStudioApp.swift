import AppKit
import Metal
import NeuralClothKit
import SwiftUI

@main
struct NeuralClothStudioApp: App {
    @State private var studio = StudioModel()

    var body: some Scene {
        Window("Neural Cloth Studio", id: "main") {
            ContentView()
                .environment(studio)
                .frame(minWidth: 1100, minHeight: 720)
        }
        .defaultSize(width: 1500, height: 940)
        .commands { StudioCommands(studio: studio) }

        Window("Training Queue", id: StudioWindows.queue) {
            QueueWindow()
                .environment(studio)
        }
        .defaultSize(width: 760, height: 540)
        .keyboardShortcut("t", modifiers: [.command, .shift])

        Settings {
            SettingsView()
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
        }
        CommandMenu("Training") {
            Button(studio.isTraining ? "Queue Training" : "Train") { studio.startTraining() }.keyboardShortcut("r")
                .disabled(studio.current == nil || (studio.isTraining && studio.trainingDocument == studio.selection))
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
        credits.append(NSAttributedString(string: String(localized: "MIT licence."), attributes: body))
        NSApp.orderFrontStandardAboutPanel(options: [.credits: credits])
        NSApp.activate()
    }
}

struct SettingsView: View {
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
            Section {
                LabeledContent("Training device", value: MTLCreateSystemDefaultDevice()?.name ?? String(localized: "Unavailable"))
            } footer: {
                Text("Training runs on the GPU with Metal Performance Shaders Graph.")
            }
        }
        .formStyle(.grouped)
        .frame(width: 440)
        .fixedSize(horizontal: false, vertical: true)
    }
}
