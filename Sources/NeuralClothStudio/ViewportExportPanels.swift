import AppKit
import SwiftUI
import UniformTypeIdentifiers

/// Save panels for the viewport's offscreen image and clip export.
@MainActor enum ViewportExportPanels {
    static func image(_ studio: StudioModel, _ state: ViewportState) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(studio.current?.project.name ?? "Viewport").png"
        panel.allowedContentTypes = [.png]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        Task {
            do { try await ViewportCapture.savePNG(studio: studio, state: state, to: url) }
            catch { studio.errorMessage = "\(error)" }
        }
    }

    static func clip(_ studio: StudioModel, _ state: ViewportState, motion: ViewportCapture.Motion) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(studio.current?.project.name ?? "Viewport").mov"
        panel.allowedContentTypes = [.quickTimeMovie]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        studio.notes = [String(localized: "Rendering the clip…")]
        Task {
            do {
                try await ViewportCapture.saveClip(studio: studio, state: state, motion: motion, to: url)
                studio.notes = [String(localized: "Saved \(url.lastPathComponent).")]
            } catch { studio.errorMessage = "\(error)" }
        }
    }
}
