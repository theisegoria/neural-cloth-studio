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
            do { try await ViewportCapture.savePNG(studio: studio, state: state, to: url); studio.cue(.exportComplete) }
            catch { studio.errorMessage = String(localized: "The image couldn't be saved: \(String(describing: error))") }
        }
    }

    static func clip(_ studio: StudioModel, _ state: ViewportState, motion: ViewportCapture.Motion) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(studio.current?.project.name ?? "Viewport").mov"
        panel.allowedContentTypes = [.quickTimeMovie]
        guard panel.runModal() == .OK, let url = panel.url else { return }
        studio.notes = [String(localized: "Rendering the clip…")]
        studio.isRecordingClip = true          // no UI sounds while a clip records
        Task {
            do {
                try await ViewportCapture.saveClip(studio: studio, state: state, motion: motion, to: url)
                studio.isRecordingClip = false
                studio.notes = [String(localized: "Saved \(url.lastPathComponent).")]
                studio.cue(.exportComplete)
            } catch {
                studio.isRecordingClip = false
                studio.errorMessage = String(localized: "The clip couldn't be saved: \(String(describing: error))")
            }
        }
    }
}
