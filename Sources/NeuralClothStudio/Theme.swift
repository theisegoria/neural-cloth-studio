import AppKit
import SwiftUI

/// Design tokens: one place for spacing (8 pt grid), corner radii, the palette and motion. Views use these
/// rather than literal numbers or colours.
enum Theme {
    /// Spacing on an 8 pt grid (with a 4 pt half step for tight pairs).
    enum Space {
        static let hairline: CGFloat = 2
        static let tight: CGFloat = 4
        static let small: CGFloat = 8
        static let medium: CGFloat = 12
        static let regular: CGFloat = 16
        static let large: CGFloat = 24
        static let extraLarge: CGFloat = 32
        static let huge: CGFloat = 48
    }

    enum Radius {
        static let small: CGFloat = 8
        static let control: CGFloat = 14
        static let card: CGFloat = 22
        static let panel: CGFloat = 26
    }

    /// Fixed sizes that recur.
    enum Size {
        static let rowIcon: CGFloat = 28
        static let sheetIcon: CGFloat = 30
        static let transportButton: CGFloat = 22
        static let chartHeight: CGFloat = 168
        static let trainingPanelWidth: CGFloat = 460
        static let sheetWidth: CGFloat = 560
    }

    /// Deep indigo: the app's accent, lifted in dark appearance so it keeps its contrast.
    static let accent = Color(nsColor: NSColor(name: "NCSAccent") { appearance in
        appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
            ? NSColor(srgbRed: 0.53, green: 0.50, blue: 1.00, alpha: 1)
            : NSColor(srgbRed: 0.29, green: 0.25, blue: 0.78, alpha: 1)
    })
    /// The studio backdrop behind the viewport and the welcome screen (always dark: it frames a 3D stage).
    static let backdropTop = Color(red: 0.13, green: 0.13, blue: 0.22)
    static let backdropBottom = Color(red: 0.04, green: 0.04, blue: 0.07)

    /// Status colours, always paired with a symbol so nothing is told by colour alone.
    static let good = Color.green
    static let caution = Color.orange
    static let bad = Color.red

    /// Energy terms, the same everywhere they are charted.
    enum Chart {
        static let total = Color.primary
        static let membrane = Color.teal
        static let bending = Color.purple
        static let collision = Color.red
        static let inertia = Color.orange
        static let validation = Color.green
        static let pose = Color.teal
        static let dynamics = Color.orange
    }

    enum Motion {
        static let standard = Animation.smooth(duration: 0.3)
        static let quick = Animation.snappy(duration: 0.2)
    }
}

extension View {
    /// The 3D stage (viewport and welcome backdrop) is always dark, so what floats on it uses the dark appearance in
    /// both system appearances: white text and glass that reads over the stage.
    func onStage() -> some View { environment(\.colorScheme, .dark) }

    /// `animation` unless Reduce Motion is on.
    func themeAnimation<V: Equatable>(_ animation: Animation = Theme.Motion.standard, value: V) -> some View {
        modifier(ReducedMotionAnimation(animation: animation, value: value))
    }
}

private struct ReducedMotionAnimation<V: Equatable>: ViewModifier {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let animation: Animation, value: V
    func body(content: Content) -> some View { content.animation(reduceMotion ? nil : animation, value: value) }
}

/// `withAnimation` that honours Reduce Motion.
@MainActor func withThemeAnimation<R>(_ animation: Animation = Theme.Motion.standard, _ body: () throws -> R) rethrows -> R {
    if NSWorkspace.shared.accessibilityDisplayShouldReduceMotion { return try body() }
    return try withAnimation(animation, body)
}

// MARK: Liquid Glass, with a flat fallback

extension EnvironmentValues {
    /// False only for offscreen renders (tests): Liquid Glass draws nothing outside a window, so surfaces and
    /// buttons fall back to flat fills there. The app always draws glass.
    @Entry var drawsGlass = true
}

extension View {
    /// A Liquid Glass control surface (floating panels, the transport, cards on the backdrop).
    func glassSurface<S: Shape>(_ shape: S, clear: Bool = false, interactive: Bool = false) -> some View {
        modifier(GlassSurface(shape: shape, clear: clear, interactive: interactive))
    }

    /// `.glass`, or `.glassProminent` for the screen's primary action.
    func glassButton(prominent: Bool = false) -> some View { modifier(GlassButton(prominent: prominent)) }
}

private struct GlassSurface<S: Shape>: ViewModifier {
    @Environment(\.drawsGlass) private var drawsGlass
    @Environment(\.colorScheme) private var colorScheme
    let shape: S, clear: Bool, interactive: Bool

    func body(content: Content) -> some View {
        if drawsGlass {
            content.glassEffect(clear ? .clear : interactive ? .regular.interactive() : .regular, in: shape)
        } else {
            content
                .background(colorScheme == .dark ? Color.white.opacity(clear ? 0.04 : 0.10) : Color.white.opacity(clear ? 0.35 : 0.82), in: shape)
                .overlay(shape.stroke(Color.primary.opacity(0.12), lineWidth: 1))
        }
    }
}

private struct GlassButton: ViewModifier {
    @Environment(\.drawsGlass) private var drawsGlass
    let prominent: Bool

    func body(content: Content) -> some View {
        switch (drawsGlass, prominent) {
        case (true, true): content.buttonStyle(.glassProminent)
        case (true, false): content.buttonStyle(.glass)
        case (false, true): content.buttonStyle(.borderedProminent)
        case (false, false): content.buttonStyle(.bordered)
        }
    }
}
