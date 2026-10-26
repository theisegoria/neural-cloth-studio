import AppKit
import NeuralClothKit
import SwiftUI
import UniformTypeIdentifiers

@main
struct NeuralClothStudioApp: App {
    @State private var studio = StudioModel()

    var body: some Scene {
        WindowGroup("Neural Cloth Studio") {
            ContentView()
                .environment(studio)
                .frame(minWidth: 1100, minHeight: 720)
        }
        .defaultSize(width: 1440, height: 900)
        .commands {
            CommandGroup(after: .newItem) {
                Button("New Demo Project") { studio.addDemo() }.keyboardShortcut("n", modifiers: [.command, .shift])
                Button("Open Project…") { openProject() }.keyboardShortcut("o")
                Divider()
                Button("Import Model…") { importModel() }.disabled(studio.current == nil)
                Button("Export Model…") { exportModel() }.keyboardShortcut("e").disabled(studio.current?.model == nil)
            }
        }
    }

    @MainActor private func openProject() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = false; panel.allowsMultipleSelection = false
        panel.message = "Choose a .nclothproject folder"
        if panel.runModal() == .OK, let url = panel.url { studio.open(url) }
    }
    @MainActor private func importModel() {
        let panel = NSOpenPanel(); panel.allowedContentTypes = [UTType(filenameExtension: "nclothmodel") ?? .data]
        if panel.runModal() == .OK, let url = panel.url { studio.importModel(url) }
    }
    @MainActor private func exportModel() {
        let panel = NSSavePanel(); panel.nameFieldStringValue = "\(studio.current?.project.name ?? "garment").nclothmodel"
        if panel.runModal() == .OK, let url = panel.url { studio.exportModel(to: url) }
    }
}
