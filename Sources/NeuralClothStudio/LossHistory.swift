import NeuralClothKit
import SwiftUI

/// An energy term the training chart draws.
enum LossTerm: String, CaseIterable, Identifiable, Sendable {
    case total, membrane, bending, collision, inertia, validation
    var id: Self { self }
    var title: String {
        switch self {
        case .total: String(localized: "Total")
        case .membrane: String(localized: "Membrane")
        case .bending: String(localized: "Bending")
        case .collision: String(localized: "Collision")
        case .inertia: String(localized: "Inertia")
        case .validation: String(localized: "Validation")
        }
    }
    var color: Color {
        switch self {
        case .total: Theme.Chart.total
        case .membrane: Theme.Chart.membrane
        case .bending: Theme.Chart.bending
        case .collision: Theme.Chart.collision
        case .inertia: Theme.Chart.inertia
        case .validation: Theme.Chart.validation
        }
    }
    func value(_ p: TrainingProgress) -> Float? {
        switch self {
        case .total: p.loss
        case .membrane: p.membrane
        case .bending: p.bending
        case .collision: p.collision
        case .inertia: p.inertia
        case .validation: p.validation
        }
    }
}

struct LossPoint: Identifiable, Equatable, Sendable {
    /// Unique within one `points` result: term, then position.
    var id: Int
    var step: Int
    var term: LossTerm
    var value: Double
}

/// Every progress report of one training run, with the step counted over both phases. The chart draws
/// `points(maxPerTerm:)`, a bounded decimation that keeps each bucket's lowest and highest value, so a
/// 40,000-step run draws as fast as a short one and spikes don't vanish.
struct LossHistory: Sendable, Equatable {
    struct Entry: Sendable, Equatable { var step: Int; var progress: TrainingProgress }
    private(set) var entries: [Entry] = []

    var isEmpty: Bool { entries.isEmpty }
    var count: Int { entries.count }
    var lastStep: Int? { entries.last?.step }

    /// Adds a report; `staticSteps` offsets the dynamics phase so steps run on across both. A report at or before the
    /// last step (a resumed run repeating its checkpoint's reports) replaces the history from that step on.
    mutating func append(_ p: TrainingProgress, staticSteps: Int) {
        let step = p.step + (p.phase == .dynamics ? staticSteps : 0)
        if let last = entries.last?.step, step <= last { entries.removeAll { $0.step >= step } }
        entries.append(Entry(step: step, progress: p))
    }

    /// The terms present in this run (inertia only once dynamics train, validation only with held-out motions).
    var terms: [LossTerm] {
        LossTerm.allCases.filter { term in
            switch term {
            case .validation: entries.contains { $0.progress.validation != nil }
            case .inertia: entries.contains { $0.progress.phase == .dynamics }
            default: !entries.isEmpty
            }
        }
    }

    /// At most about `2 * maxPerTerm` points per term: the series split into `maxPerTerm` buckets, each kept as its
    /// minimum and maximum in step order. Series of `2 * maxPerTerm` points or fewer come back whole.
    func points(maxPerTerm: Int = 200) -> [LossPoint] {
        var out: [LossPoint] = []
        for (t, term) in terms.enumerated() {
            let series: [(Int, Double)] = entries.compactMap { e in term.value(e.progress).map { (e.step, Double($0)) } }
                .filter { $0.1.isFinite }
            let kept = Self.decimate(series, buckets: max(maxPerTerm, 1))
            out += kept.enumerated().map { LossPoint(id: t * 1_000_000 + $0.offset, step: $0.element.0, term: term, value: $0.element.1) }
        }
        return out
    }

    static func decimate(_ series: [(Int, Double)], buckets: Int) -> [(Int, Double)] {
        guard series.count > 2 * buckets else { return series }
        var out: [(Int, Double)] = []
        out.reserveCapacity(2 * buckets)
        for b in 0..<buckets {
            let lo = b * series.count / buckets, hi = (b + 1) * series.count / buckets
            guard lo < hi else { continue }
            var minI = lo, maxI = lo
            for i in lo..<hi {
                if series[i].1 < series[minI].1 { minI = i }
                if series[i].1 > series[maxI].1 { maxI = i }
            }
            if minI == maxI { out.append(series[minI]) }
            else { out.append(series[min(minI, maxI)]); out.append(series[max(minI, maxI)]) }
        }
        // Keep the latest value exactly, so the chart's end matches the panel's numbers.
        if let last = series.last, out.last?.0 != last.0 { out.append(last) }
        return out
    }
}
