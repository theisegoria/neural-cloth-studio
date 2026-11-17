import SwiftUI

/// A compact floating Liquid Glass cluster for the viewport: camera presets and framing, turntable,
/// garment display, compare mode, body shape and the pin-painting tools. It sizes to its content
/// (no fixed widths), so it can sit in any overlay of the workspace.
struct ViewportControls: View {
    @Environment(StudioModel.self) private var studio
    @Bindable var state: ViewportState

    var body: some View {
        GlassEffectContainer(spacing: 8) {
            VStack(alignment: .trailing, spacing: 8) {
                HStack(spacing: 6) {
                    cameraMenu
                    Button { state.turntable.toggle() } label: {
                        Image(systemName: state.turntable ? "rotate.3d.fill" : "rotate.3d")
                    }
                    .help(state.turntable ? "Stop the turntable" : "Turn the camera around the garment")
                    displayMenu
                    compareMenu
                    if let shapes = studio.current?.project.shapes, !shapes.isEmpty { shapeMenu(shapes.map(\.name)) }
                    Button { state.isPainting.toggle() } label: {
                        Image(systemName: state.isPainting ? "pin.fill" : "pin")
                    }
                    .help(state.isPainting ? "Stop painting pins" : "Paint pinned vertices on the garment")
                }
                .buttonStyle(.glass)
                .labelStyle(.iconOnly)
                if state.isPainting { paintTools }
            }
        }
        .controlSize(.regular)
    }

    private var cameraMenu: some View {
        Menu {
            ForEach(ViewportState.CameraPreset.allCases) { preset in
                Button { state.apply(preset) } label: { Label(preset.title, systemImage: preset.symbol) }
            }
            Divider()
            Button("Frame All") { state.frameAll() }
            Button("Frame Pins") { state.frameSelection() }
            Button("Reset Camera") { state.resetCamera() }
            Divider()
            Toggle("Orthographic", isOn: $state.camera.orthographic)
            Toggle("Turntable", isOn: $state.turntable)
        } label: {
            Label("Camera", systemImage: "video")
        }
        .menuIndicator(.hidden)
        .help("Camera views and framing")
    }

    private var displayMenu: some View {
        Menu {
            Picker("Garment Display", selection: $state.display) {
                ForEach(ViewportState.GarmentDisplay.allCases) { Label($0.title, systemImage: $0.symbol).tag($0) }
            }
            .pickerStyle(.inline)
        } label: {
            Label("Display", systemImage: state.display.symbol)
        }
        .menuIndicator(.hidden)
        .help("Shaded, wireframe or both")
    }

    private var compareMenu: some View {
        Menu {
            Picker("Compare", selection: $state.compare) {
                ForEach(ViewportState.CompareMode.allCases) { Label($0.title, systemImage: $0.symbol).tag($0) }
            }
            .pickerStyle(.inline)
        } label: {
            Label("Compare", systemImage: state.compare.symbol)
        }
        .menuIndicator(.hidden)
        .help("Compare plain skinning with the garment: side by side, or as a ghost over it")
    }

    private func shapeMenu(_ names: [String]) -> some View {
        Menu {
            Picker("Body Shape", selection: $state.shapeIndex) {
                Text("Project Body").tag(Int?.none)
                ForEach(names.indices, id: \.self) { Text(names[$0]).tag(Int?.some($0)) }
            }
            .pickerStyle(.inline)
        } label: {
            Label("Body Shape", systemImage: state.shapeIndex == nil ? "figure.stand" : "figure.arms.open")
        }
        .menuIndicator(.hidden)
        .help("Preview the garment on one of the project's body shapes")
    }

    private var paintTools: some View {
        HStack(spacing: 10) {
            Picker("Tool", selection: $state.pinTool) {
                ForEach(ViewportState.PinTool.allCases) { Label($0.title, systemImage: $0.symbol).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelStyle(.iconOnly)
            .fixedSize()
            .help("Brush pins vertices under the cursor; Edge Loop pins a whole open edge (waistband, cuff, collar)")
            Picker("Mode", selection: $state.erase) {
                Label("Add", systemImage: "plus").tag(false)
                Label("Erase", systemImage: "eraser").tag(true)
            }
            .pickerStyle(.segmented)
            .labelStyle(.iconOnly)
            .fixedSize()
            .help("Add or erase pins (hold Option to paint the other way)")
            if state.pinTool == .brush {
                Slider(value: radius, in: 0...1) { Text("Radius") }
                    .frame(minWidth: 60, idealWidth: 110, maxWidth: 160)
                    .help("Brush radius")
                Text(String(format: state.brushRadius < 0.01 ? "%.1f mm" : "%.0f mm", state.brushRadius * 1000))
                    .monospacedDigit()
            }
            Toggle(isOn: $state.mirrorX) { Image(systemName: "arrow.left.and.right.righttriangle.left.righttriangle.right") }
                .toggleStyle(.button)
                .help("Mirror across the garment's centre (x = 0)")
            Menu {
                Button("Pin All Open Edges") { state.pinAllBoundaryLoops(studio) }
                Toggle("Show Pins When Not Painting", isOn: $state.showPins)
                Divider()
                Button("Clear All Pins", role: .destructive) { state.clearPins(studio) }
                    .disabled(studio.current?.project.pinned.isEmpty ?? true)
            } label: {
                Label("Pins", systemImage: "ellipsis")
            }
            .menuIndicator(.hidden)
            .labelStyle(.iconOnly)
            Text("\((state.pendingPins.map(\.count) ?? studio.current?.project.pinned.count) ?? 0) pinned")
                .foregroundStyle(.secondary)
                .monospacedDigit()
        }
        .font(.callout)
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .glassEffect(.regular, in: .capsule)
    }

    /// The slider runs over a logarithmic radius so millimetre brushes stay easy to set.
    private var radius: Binding<Float> {
        let r = ViewportState.brushRadiusRange, span = log(r.upperBound / r.lowerBound)
        return Binding(get: { log(state.brushRadius / r.lowerBound) / span },
                       set: { state.brushRadius = r.lowerBound * exp($0 * span) })
    }
}
