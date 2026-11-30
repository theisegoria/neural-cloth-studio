import AppKit
import NeuralClothKit
import SwiftUI
import UniformTypeIdentifiers

/// Input qualification: does the skinned garment clear the body in every sampled frame of every
/// motion and body shape? Runs off the main actor with progress; worst frames jump the scrubber.
struct QualificationSheet: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.dismiss) private var dismiss
    @State private var frameStride = 1

    var body: some View {
        let doc = studio.current
        let run = studio.currentQualification
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 14) {
                Image(systemName: "checkmark.shield").font(.system(size: 30, weight: .light)).foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Qualify Inputs").font(.title2.bold())
                    Text("Clearance of the skinned garment over every motion and body shape").foregroundStyle(.secondary)
                }
            }
            .padding([.horizontal, .top], 24).padding(.bottom, 14)

            Form {
                Section {
                    Picker("Frames", selection: $frameStride) {
                        Text("Every frame").tag(1)
                        Text("Every 2nd frame").tag(2)
                        Text("Every 4th frame").tag(4)
                    }
                    .disabled(run?.phase == .running)
                    if let doc {
                        LabeledContent("Bodies", value: (1 + doc.project.shapes.count).formatted())
                        LabeledContent("Motions", value: doc.project.sequences.count.formatted())
                    }
                } footer: {
                    Text("A geometric check of the inputs before training, sampled at seven points per garment triangle: not continuous collision, and not a test of the trained model.")
                }
                if let run { RunSection(run: run, document: doc, dismiss: { dismiss() }) }
            }
            .formStyle(.grouped)
            .scrollContentBackground(.hidden)

            HStack {
                if let run, run.phase == .finished {
                    Button { export(run) } label: { Label("Export Receipt…", systemImage: "square.and.arrow.up") }
                        .help("Save the qualification result as JSON")
                }
                Spacer()
                Button("Close", role: .cancel) { dismiss() }
                    .keyboardShortcut(.cancelAction)
                if run?.phase == .running {
                    Button("Stop") { run?.cancel() }
                        .keyboardShortcut(".", modifiers: .command)
                } else {
                    Button(run == nil ? "Run" : "Run Again") { studio.qualifyCurrent(frameStride: frameStride) }
                        .glassButton(prominent: true)
                        .keyboardShortcut(.defaultAction)
                        .disabled(doc == nil)
                }
            }
            .controlSize(.large)
            .padding(24)
        }
        .frame(minWidth: 520, idealWidth: 600, maxWidth: 760, minHeight: 460, idealHeight: 620)
        .onAppear { if let run { frameStride = run.frameStride } }
    }

    private func export(_ run: QualificationRun) {
        do {
            guard let data = try run.receiptJSON() else { return }
            let panel = NSSavePanel()
            panel.nameFieldStringValue = String(localized: "\(run.projectName) qualification.json")
            panel.allowedContentTypes = [.json]
            if panel.runModal() == .OK, let url = panel.url { try data.write(to: url, options: .atomic); studio.cue(.exportComplete) }
        } catch { studio.errorMessage = String(localized: "The receipt couldn't be saved: \(String(describing: error))") }
    }
}

private struct RunSection: View {
    @Environment(StudioModel.self) private var studio
    let run: QualificationRun
    let document: StudioDocument?
    let dismiss: () -> Void

    var body: some View {
        Section {
            switch run.phase {
            case .running:
                VStack(alignment: .leading, spacing: 6) {
                    ProgressView(value: run.fraction)
                    Text("\(run.done.formatted()) of \(run.total.formatted()) frames").font(.caption).foregroundStyle(.secondary).monospacedDigit()
                }
            case .cancelled:
                Label("Stopped before every frame was checked.", systemImage: "stop.circle").foregroundStyle(.secondary)
            case .failed(let message):
                Label(message, systemImage: "exclamationmark.triangle.fill").foregroundStyle(.orange)
            case .finished:
                summary
            }
            if let document, run.revision != document.revision {
                Label("The project changed after this check. Run it again.", systemImage: "clock.arrow.circlepath").foregroundStyle(.orange)
            }
        } header: {
            Text("Result")
        }
        if !run.frames.isEmpty {
            Section {
                ForEach(run.worst.prefix(12)) { f in
                    Button {
                        studio.jump(sequence: f.sequence, frame: f.frame, shape: f.shape)
                        dismiss()
                    } label: { FrameRow(frame: f, required: run.result?.requiredClearance ?? 0.001) }
                    .buttonStyle(.plain)
                    .help("Show this frame in the viewport")
                }
            } header: {
                Text("Closest frames")
            } footer: {
                Text("Click a frame to show it in the viewport.")
            }
        }
    }

    @ViewBuilder private var summary: some View {
        if let r = run.result {
            HStack(spacing: 12) {
                Image(systemName: r.passed ? "checkmark.seal.fill" : "xmark.octagon.fill")
                    .font(.largeTitle).foregroundStyle(r.passed ? Color.green : Color.red)
                VStack(alignment: .leading, spacing: 2) {
                    Text(r.passed ? "Passed" : "Failed").font(.title3.bold())
                    Text(r.passed ? String(localized: "The garment clears the body in every sampled frame.")
                                  : String(localized: "\(run.failedFrames.formatted()) frames come closer than the required clearance."))
                        .foregroundStyle(.secondary)
                }
            }
            LabeledContent("Closest approach", value: Self.millimetres(r.minimumSignedDistance))
            LabeledContent("Required clearance", value: Self.millimetres(r.requiredClearance))
            LabeledContent("Samples below clearance", value: String(localized: "\(r.failedSamples.formatted()) of \(r.samples.formatted())"))
            LabeledContent("Frames checked", value: r.frames.formatted())
        }
    }

    static func millimetres(_ metres: Float) -> String {
        let mm = (metres * 1000).formatted(.number.precision(.fractionLength(2)))
        return String(localized: "\(mm) mm")
    }
}

private struct FrameRow: View {
    let frame: QualifiedFrame
    let required: Float

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: frame.failedSamples > 0 ? "exclamationmark.triangle.fill" : "checkmark.circle")
                .foregroundStyle(frame.failedSamples > 0 ? Color.orange : Color.secondary)
                .frame(width: 18)
            VStack(alignment: .leading, spacing: 1) {
                Text("\(frame.motion) · frame \(frame.frame + 1)").lineLimit(1)
                Text(verbatim: frame.body).font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer(minLength: 8)
            VStack(alignment: .trailing, spacing: 1) {
                Text(verbatim: RunSection.millimetres(frame.minimumSignedDistance)).monospacedDigit()
                if frame.failedSamples > 0 {
                    Text("\(frame.failedSamples.formatted()) samples below").font(.caption).foregroundStyle(.orange).monospacedDigit()
                }
            }
        }
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
    }
}
