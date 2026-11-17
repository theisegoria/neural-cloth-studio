import Charts
import NeuralClothKit
import SwiftUI

/// A compact strip under the transport bar: total garment energy per frame of the current motion,
/// skinned against neural, with the playhead. Click or drag to seek; the button steps through the
/// worst frames. Computed off the main actor and cached per document revision, motion and shape.
struct EnergyTimelineStrip: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        let timeline = studio.currentTimeline
        HStack(spacing: 10) {
            ZStack {
                if let timeline {
                    TimelineChart(timeline: timeline)
                } else if studio.timelineInFlight != nil {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Measuring energy per frame…").font(.caption).foregroundStyle(.secondary)
                    }
                } else {
                    Text("Energy per frame is unavailable for this motion.").font(.caption).foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, minHeight: 44, maxHeight: 44)
            VStack(alignment: .trailing, spacing: 4) {
                Legend(neural: timeline?.neural != nil)
                Button { studio.jumpToNextWorstFrame() } label: {
                    Label("Next Worst Frame", systemImage: "arrow.forward.to.line")
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.glass)
                .buttonBorderShape(.circle)
                .disabled(timeline == nil)
                .help("Jump to the next frame with the highest garment energy (⌘G)")
                .accessibilityLabel("Next worst frame")
            }
        }
        .padding(.horizontal, 14).padding(.vertical, 8)
        .frame(minWidth: 260, idealWidth: 640, maxWidth: 760)
        .glassEffect(.regular, in: .rect(cornerRadius: 18))
        .task(id: studio.timelineKey) { await studio.loadTimeline() }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Energy timeline")
    }
}

private struct Legend: View {
    let neural: Bool
    var body: some View {
        HStack(spacing: 8) {
            swatch(Color.secondary, "Skinned")
            if neural { swatch(Color.accentColor, "Neural") }
        }
        .font(.caption2)
        .foregroundStyle(.secondary)
    }
    private func swatch(_ color: Color, _ title: LocalizedStringKey) -> some View {
        HStack(spacing: 3) {
            Capsule().fill(color).frame(width: 10, height: 3)
            Text(title)
        }
    }
}

/// The lines only; the playhead is a separate overlay view so playback redraws just the rule.
private struct TimelineChart: View {
    @Environment(StudioModel.self) private var studio
    let timeline: EnergyTimeline

    var body: some View {
        let count = timeline.skinned.count
        Chart {
            ForEach(Array(timeline.skinned.enumerated()), id: \.offset) { i, e in
                LineMark(x: .value("Frame", i), y: .value("Energy (J)", e), series: .value("Garment", "skinned"))
                    .foregroundStyle(Color.secondary)
                    .lineStyle(StrokeStyle(lineWidth: 1.2))
            }
            if let neural = timeline.neural {
                ForEach(Array(neural.enumerated()), id: \.offset) { i, e in
                    LineMark(x: .value("Frame", i), y: .value("Energy (J)", e), series: .value("Garment", "neural"))
                        .foregroundStyle(Color.accentColor)
                        .lineStyle(StrokeStyle(lineWidth: 1.6))
                }
            }
        }
        .chartXScale(domain: 0...max(count - 1, 1))
        .chartXAxis(.hidden)
        .chartYAxis(.hidden)
        .chartLegend(.hidden)
        .chartOverlay { proxy in
            GeometryReader { geometry in
                Playhead(proxy: proxy, plot: proxy.plotFrame.map { geometry[$0] } ?? geometry.frame(in: .local), count: count)
            }
        }
        .accessibilityLabel("Garment energy per frame")
        .accessibilityValue(Text(summary))
    }

    private var summary: String {
        let s = timeline.skinned.reduce(0, +) / Double(max(timeline.skinned.count, 1))
        guard let n = timeline.neural else { return String(localized: "Mean skinned energy \(s.formatted(.number.precision(.significantDigits(3)))) J") }
        let m = n.reduce(0, +) / Double(max(n.count, 1))
        return String(localized: "Mean skinned energy \(s.formatted(.number.precision(.significantDigits(3)))) J, neural \(m.formatted(.number.precision(.significantDigits(3)))) J")
    }
}

private struct Playhead: View {
    @Environment(StudioModel.self) private var studio
    let proxy: ChartProxy
    let plot: CGRect
    let count: Int

    var body: some View {
        let x = (proxy.position(forX: min(studio.frame, max(count - 1, 0))) ?? 0) + plot.minX
        ZStack(alignment: .topLeading) {
            Rectangle().fill(.clear).contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0).onChanged { value in seek(value.location.x) })
            Rectangle().fill(Color.primary.opacity(0.85))
                .frame(width: 1.5, height: plot.height)
                .offset(x: x - 0.75, y: plot.minY)
                .allowsHitTesting(false)
        }
    }

    private func seek(_ location: CGFloat) {
        guard count > 0, let frame: Int = proxy.value(atX: location - plot.minX) else { return }
        studio.isPlaying = false
        studio.frame = min(max(frame, 0), count - 1)
    }
}
