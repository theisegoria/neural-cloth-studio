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

        Settings {
            SettingsView()
        }
    }
}

struct StudioCommands: Commands {
    let studio: StudioModel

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
            Button("Train") { studio.startTraining() }.keyboardShortcut("r").disabled(studio.current == nil || studio.isTraining)
            Button("Stop Training") { studio.stopTraining() }.keyboardShortcut(".").disabled(!studio.isTraining)
        }
        CommandGroup(after: .toolbar) {
            Button(studio.showInspector ? "Hide Inspector" : "Show Inspector") { studio.showInspector.toggle() }
                .keyboardShortcut("i", modifiers: [.command, .option])
            Divider()
            Button("Skinned Garment") { studio.showNeural = false }.keyboardShortcut("1").disabled(studio.current == nil)
            Button("Neural Garment") { studio.showNeural = true }.keyboardShortcut("2").disabled(studio.current?.model == nil)
            Button(studio.showBody ? "Hide Body" : "Show Body") { studio.showBody.toggle() }.keyboardShortcut("b")
            Picker("Overlay", selection: Binding(get: { studio.heatMap }, set: { studio.heatMap = $0 })) {
                ForEach(HeatMap.allCases) { Text($0.title).tag($0) }
            }
            Divider()
        }
        CommandGroup(replacing: .help) {
            Link("Neural Cloth Studio Help", destination: About.repository)
            Link("Bring Your Own Garment", destination: About.repository.appending(path: "blob/main/docs/BRING_YOUR_OWN_GARMENT.md"))
            Divider()
            Link("Report an Issue", destination: About.repository.appending(path: "issues"))
        }
    }
}

enum About {
    static let repository = URL(string: "https://github.com/theisegoria/neural-cloth-studio")!

    @MainActor static func show() {
        let credits = NSMutableAttributedString()
        let body: [NSAttributedString.Key: Any] = [.font: NSFont.systemFont(ofSize: 11), .foregroundColor: NSColor.secondaryLabelColor]
        credits.append(NSAttributedString(string: "Unsupervised neural cloth for real-time characters, trained on Apple silicon.\n\n", attributes: body))
        credits.append(NSAttributedString(string: "Based on Neural Cloth Simulation (Bertiche, Madadi & Escalera, SIGGRAPH Asia 2022) and SNUG (Santesteban, Otaduy & Casas, CVPR 2022).\n\n", attributes: body))
        credits.append(NSAttributedString(string: "Open source under the MIT licence.", attributes: body.merging([.link: repository]) { $1 }))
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
                LabeledContent("Training device", value: MTLCreateSystemDefaultDevice()?.name ?? "Unavailable")
            } footer: {
                Text("Training runs on the GPU with Metal Performance Shaders Graph.")
            }
        }
        .formStyle(.grouped)
        .frame(width: 440)
        .fixedSize(horizontal: false, vertical: true)
    }
}
