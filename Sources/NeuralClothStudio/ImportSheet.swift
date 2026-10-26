import NeuralClothKit
import SwiftUI

/// Chooses the body, the garment and the motions to import from a glTF scene.
struct ImportSheet: View {
    @Environment(StudioModel.self) private var studio
    @Environment(\.dismiss) private var dismiss
    @State var pending: PendingImport
    @State private var name = ""

    var body: some View {
        let summary = pending.summary
        let garment = summary.objects.first { $0.id == pending.options.garment }
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 14) {
                Image(systemName: "cube.transparent").font(.system(size: 30, weight: .light)).foregroundStyle(.tint)
                VStack(alignment: .leading, spacing: 2) {
                    Text("Import \(pending.url.lastPathComponent)").font(.title2.bold())
                    Text("\(summary.objects.count) meshes · \(summary.clips.count) animations").foregroundStyle(.secondary)
                }
            }
            .padding([.horizontal, .top], 24).padding(.bottom, 8)

            Form {
                Section {
                    Picker("Body", selection: $pending.options.body) {
                        ForEach(summary.objects.filter(\.isSkinned)) { o in
                            Text("\(o.name) — \(o.vertexCount.formatted()) vertices").tag(o.id)
                        }
                    }
                    Picker("Garment", selection: $pending.options.garment) {
                        ForEach(summary.objects.filter { $0.id != pending.options.body }) { o in
                            Text("\(o.name) — \(o.vertexCount.formatted()) vertices").tag(o.id)
                        }
                    }
                } footer: {
                    if let garment, !garment.isSkinned {
                        Label("The garment isn't skinned. Its weights will be transferred from the nearest point on the body.", systemImage: "wand.and.sparkles")
                    } else {
                        Label("The garment follows the body's rig.", systemImage: "checkmark.circle")
                    }
                }
                Section("Animations") {
                    ForEach(summary.clips) { clip in
                        Toggle(isOn: Binding(get: { pending.options.clips?.contains(clip.id) ?? true }, set: { on in
                            var set = Set(pending.options.clips ?? summary.clips.map(\.id))
                            if on { set.insert(clip.id) } else if set.count > 1 { set.remove(clip.id) }
                            pending.options.clips = set.count == summary.clips.count ? nil : set.sorted()
                        })) {
                            LabeledContent(clip.name, value: Duration.seconds(Double(clip.duration)).formatted(.units(allowed: [.seconds], fractionalPart: .show(length: 1))))
                        }
                    }
                    Picker("Sampling", selection: $pending.options.framesPerSecond) {
                        ForEach([24, 25, 30, 60] as [Float], id: \.self) { Text("\(Int($0)) fps").tag($0) }
                    }
                }
                Section {
                    TextField("Project name", text: $name, prompt: Text(garment?.name ?? "Garment"))
                }
            }
            .formStyle(.grouped)
            .scrollContentBackground(.hidden)

            HStack {
                Text("Vertices on UV seams are welded so the cloth can't tear.").font(.caption).foregroundStyle(.secondary)
                Spacer()
                Button("Cancel", role: .cancel) { studio.pendingImport = nil; dismiss() }
                    .keyboardShortcut(.cancelAction)
                Button("Import") {
                    var p = pending
                    p.options.name = name.isEmpty ? nil : name
                    studio.finishImport(p)
                    dismiss()
                }
                .buttonStyle(.glassProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(pending.options.body == pending.options.garment)
            }
            .controlSize(.large)
            .padding(24)
        }
        .frame(width: 560)
        .onChange(of: pending.options.body) { _, body in
            if pending.options.garment == body, let other = summary.objects.first(where: { $0.id != body }) { pending.options.garment = other.id }
        }
    }
}
