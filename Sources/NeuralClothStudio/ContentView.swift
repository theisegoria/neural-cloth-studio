import AppKit
import NeuralClothKit
import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @Environment(StudioModel.self) private var studio
    @State private var dropTargeted = false

    var body: some View {
        @Bindable var studio = studio
        NavigationSplitView {
            Sidebar()
                .navigationSplitViewColumnWidth(min: 230, ideal: 260, max: 340)
        } detail: {
            if studio.current != nil { Workspace() } else { WelcomeView() }
        }
        .sheet(item: $studio.pendingImport) { pending in ImportSheet(pending: pending) }
        .alert("Something Went Wrong", isPresented: Binding(get: { studio.errorMessage != nil }, set: { if !$0 { studio.errorMessage = nil } })) {
            if let fix = studio.errorFix {
                Button(fix.title) { ErrorFixes.apply(fix, studio: studio) }
            }
            Button("OK", role: .cancel) {}
        } message: { Text(verbatim: studio.errorMessage ?? "") }
        .dropDestination(for: URL.self) { urls, _ in
            urls.forEach(studio.open)
            return !urls.isEmpty
        } isTargeted: { dropTargeted = $0 }
        .overlay {
            if dropTargeted {
                RoundedRectangle(cornerRadius: 22, style: .continuous)
                    .strokeBorder(Color.accentColor, style: StrokeStyle(lineWidth: 3, dash: [10, 7]))
                    .padding(10)
                    .allowsHitTesting(false)
            }
        }
        .onOpenURL { studio.open($0) }
        .task { LaunchOptions.apply(to: studio) }
    }
}

/// Scriptable launch for demos, screenshots and UI tests, for example
///   open "Neural Cloth Studio.app" --args -NCSDemoOnLaunch YES -NCSTrainOnLaunch YES
enum LaunchOptions {
    @MainActor static func apply(to studio: StudioModel) {
        let d = UserDefaults.standard
        switch d.string(forKey: "NCSAppearance") {
        case "dark": NSApp.appearance = NSAppearance(named: .darkAqua)
        case "light": NSApp.appearance = NSAppearance(named: .aqua)
        default: break
        }
        guard studio.documents.isEmpty else { return }
        if d.bool(forKey: "NCSSampleShirtOnLaunch"), let url = StudioResources.sampleShirt { studio.importDirectly(url) }
        if d.bool(forKey: "NCSDemoOnLaunch") { studio.addDemo() }
        if d.object(forKey: "NCSInspector") != nil { studio.showInspector = d.bool(forKey: "NCSInspector") }
        if let heat = d.string(forKey: "NCSHeatMap").flatMap(HeatMap.init(rawValue:)) { studio.heatMap = heat }
        if d.object(forKey: "NCSNeural") != nil { studio.showNeural = d.bool(forKey: "NCSNeural") }
        if d.object(forKey: "NCSFrame") != nil { studio.isPlaying = false; studio.frame = d.integer(forKey: "NCSFrame") }
        if d.bool(forKey: "NCSShortTraining") {
            studio.update { $0.training.staticSteps = 600; $0.training.dynamicSteps = 300 }
        }
        if d.bool(forKey: "NCSTrainOnLaunch"), studio.current != nil {
            studio.current?.model = nil
            studio.startTraining()
        }
    }
}

// MARK: Sidebar

struct Sidebar: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        @Bindable var studio = studio
        List(selection: Binding(get: { studio.selection }, set: { studio.select($0) })) {
            if !studio.documents.isEmpty {
                Section("Projects") {
                    ForEach(studio.documents) { doc in
                        ProjectRow(document: doc)
                            .tag(doc.id)
                            .contextMenu {
                                Button("Close Project", role: .destructive) { studio.close(doc.id) }
                                Button("Add to Training Queue") { studio.enqueue(doc.id, overrides: .init()) }
                            }
                    }
                }
            }
            Section("Samples") {
                SampleRow(title: String(localized: "Demo Sleeve"), detail: String(localized: "Two-bone arm · pre-trained"), symbol: "hand.wave") { studio.addDemo() }
                SampleRow(title: String(localized: "Sample Shirt"), detail: String(localized: "Mannequin in a T-shirt · 2 motions"), symbol: "tshirt") { studio.openSampleShirt() }
            }
            if !studio.recents.isEmpty {
                Section("Recent") {
                    ForEach(studio.recents, id: \.self) { url in
                        SampleRow(title: url.deletingPathExtension().lastPathComponent, detail: url.deletingLastPathComponent().path(percentEncoded: false)
                                    .replacingOccurrences(of: NSHomeDirectory(), with: "~"), symbol: "clock") { studio.openProject(url) }
                    }
                }
            }
        }
        .safeAreaInset(edge: .bottom) {
            GlassEffectContainer(spacing: 8) {
                HStack(spacing: 8) {
                    Button { OpenPanels.importScene(studio) } label: {
                        Label("Import glTF", systemImage: "square.and.arrow.down").frame(maxWidth: .infinity)
                    }
                    .glassButton(prominent: true)
                    Button { OpenPanels.open(studio) } label: { Image(systemName: "folder") }
                        .glassButton()
                        .help("Open a project, scene or model (⌘O)")
                        .accessibilityLabel("Open")
                }
                .controlSize(.large)
            }
            .padding(12)
        }
    }
}

struct ProjectRow: View {
    @Environment(StudioModel.self) private var studio
    let document: StudioDocument

    var body: some View {
        HStack(spacing: 10) {
            ZStack {
                if studio.isTraining && studio.trainingDocument == document.id {
                    ProgressView(value: trainingFraction).progressViewStyle(.circular).controlSize(.small)
                } else {
                    Image(systemName: document.model == nil ? "tshirt" : "tshirt.fill")
                        .font(.title3).foregroundStyle(document.model == nil ? AnyShapeStyle(.secondary) : AnyShapeStyle(.tint))
                }
            }
            .frame(width: 28)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 4) {
                    Text(verbatim: document.project.name).font(.headline).lineLimit(1)
                    if document.isEdited {
                        Circle().fill(.secondary).frame(width: 5, height: 5).help("Unsaved changes").accessibilityLabel("Unsaved changes")
                    }
                }
                Text("\(document.project.garment.vertices.count.formatted()) vertices · \(status)")
                    .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .padding(.vertical, 3)
    }

    private var status: String {
        if studio.isTraining && studio.trainingDocument == document.id { return String(localized: "training") }
        if studio.jobs.contains(where: { $0.documentID == document.id && $0.state == .waiting }) { return String(localized: "queued") }
        return document.model == nil ? String(localized: "untrained") : String(localized: "trained")
    }
    private var trainingFraction: Double {
        studio.jobs.first { $0.id == studio.runningJob }?.fraction ?? 0
    }
}

struct SampleRow: View {
    let title: String, detail: String, symbol: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                Image(systemName: symbol).font(.title3).foregroundStyle(.secondary).frame(width: 28)
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: title).lineLimit(1)
                    Text(verbatim: detail).font(.caption).foregroundStyle(.secondary).lineLimit(1).truncationMode(.middle)
                }
                Spacer(minLength: 0)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .padding(.vertical, 2)
    }
}

// MARK: Welcome

struct WelcomeView: View {
    @Environment(StudioModel.self) private var studio

    var body: some View {
        ZStack {
            StudioBackdrop()
            ScrollView {
                VStack(spacing: 30) {
                    VStack(spacing: 12) {
                        Image(nsImage: NSApp.applicationIconImage)
                            .resizable().frame(width: 112, height: 112)
                            .shadow(color: .black.opacity(0.35), radius: 18, y: 10)
                        Text("Neural Cloth Studio")
                            .font(.system(size: 38, weight: .bold))
                            .foregroundStyle(.white)
                        Text("Teach a garment to wrinkle, fold and sway with its wearer.\nTrained on your Mac from physics alone, with no simulation data.")
                            .font(.title3).multilineTextAlignment(.center).foregroundStyle(.white.opacity(0.72))
                    }

                    DropZone()

                    HStack(spacing: 14) {
                        Step(number: 1, title: "Import", detail: "A skinned body, a garment and animation from Blender, Maya or any glTF exporter.", symbol: "square.and.arrow.down")
                        Step(number: 2, title: "Train", detail: "Unsupervised physics losses on the GPU: stretch, bending, gravity, collisions and inertia.", symbol: "brain")
                        Step(number: 3, title: "Ship", detail: "K blend shapes plus a tiny network, or a baked glTF any engine can play.", symbol: "shippingbox")
                    }
                    .frame(maxWidth: 820)

                    if !studio.recents.isEmpty { RecentProjectsCard().frame(maxWidth: 820) }

                    HStack(spacing: 14) {
                        SampleCard(id: "Demo Sleeve", title: "Demo Sleeve", detail: "A two-bone arm in a loose sleeve. Pre-trained, so you can compare at once.",
                                   symbol: "hand.wave") { studio.addDemo() }
                        SampleCard(id: "Sample Shirt", title: "Sample Shirt", detail: "A mannequin in a T-shirt with two motions, imported from glTF.",
                                   symbol: "tshirt") { studio.openSampleShirt() }
                    }
                    .frame(maxWidth: 820)
                }
                .padding(.horizontal, 40).padding(.vertical, 56)
                .frame(maxWidth: .infinity)
            }
            .scrollIndicators(.hidden)
            .onStage()
            if studio.isImporting { ProgressView("Reading scene…").padding(24).glassSurface(.rect(cornerRadius: Theme.Radius.card)) }
        }
        .navigationTitle("Welcome")
    }
}

/// The deep studio gradient behind the viewport and the welcome screen, extended under the sidebar.
struct StudioBackdrop: View {
    var body: some View {
        RadialGradient(colors: [Color(red: 0.17, green: 0.19, blue: 0.24), Color(red: 0.05, green: 0.06, blue: 0.08)],
                       center: .init(x: 0.5, y: 0.42), startRadius: 40, endRadius: 900)
            .ignoresSafeArea()
            .backgroundExtensionEffect()
    }
}

struct DropZone: View {
    @Environment(StudioModel.self) private var studio
    var body: some View {
        VStack(spacing: 14) {
            Image(systemName: "cube.transparent").font(.system(size: 34, weight: .light)).foregroundStyle(.white.opacity(0.85))
            Text("Drop a glTF scene or a project here").font(.title3.weight(.semibold)).foregroundStyle(.white)
            Text(".glb or .gltf with a skinned body, a garment and animation · .nclothproject")
                .font(.callout).foregroundStyle(.white.opacity(0.6))
            GlassEffectContainer(spacing: 10) {
                HStack(spacing: 10) {
                    Button { OpenPanels.importScene(studio) } label: { Label("Import glTF…", systemImage: "square.and.arrow.down") }
                        .glassButton(prominent: true)
                    Button { OpenPanels.open(studio) } label: { Label("Open Project…", systemImage: "folder") }
                        .glassButton()
                }
                .controlSize(.extraLarge)
            }
            .padding(.top, 4)
        }
        .padding(.vertical, 30).padding(.horizontal, 40)
        .frame(maxWidth: 820)
        .background {
            RoundedRectangle(cornerRadius: 28, style: .continuous)
                .strokeBorder(.white.opacity(0.22), style: StrokeStyle(lineWidth: 1.5, dash: [8, 6]))
        }
        .glassSurface(.rect(cornerRadius: 28), clear: true)
    }
}

struct Step: View {
    let number: Int, title: LocalizedStringKey, detail: LocalizedStringKey, symbol: String
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Image(systemName: symbol).font(.title2).foregroundStyle(.tint)
                Spacer()
                Text(verbatim: "\(number)").font(.caption.weight(.bold)).foregroundStyle(.white.opacity(0.5))
            }
            Text(title).font(.headline).foregroundStyle(.white)
            Text(detail).font(.callout).foregroundStyle(.white.opacity(0.66)).fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(18)
        .frame(maxWidth: .infinity, minHeight: 150, alignment: .topLeading)
        .glassSurface(.rect(cornerRadius: 22))
    }
}

struct SampleCard: View {
    /// Stable, unlocalized name for UI tests.
    let id: String
    let title: LocalizedStringKey, detail: LocalizedStringKey, symbol: String
    let action: () -> Void
    var body: some View {
        Button(action: action) {
            HStack(alignment: .top, spacing: 14) {
                Image(systemName: symbol).font(.system(size: 26)).foregroundStyle(.tint).frame(width: 36)
                VStack(alignment: .leading, spacing: 4) {
                    Text(title).font(.headline).foregroundStyle(.white)
                    Text(detail).font(.callout).foregroundStyle(.white.opacity(0.66)).multilineTextAlignment(.leading)
                }
                Spacer(minLength: 0)
                Image(systemName: "arrow.right.circle.fill").font(.title2).foregroundStyle(.white.opacity(0.5))
            }
            .padding(18)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect(cornerRadius: 22))
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .accessibilityIdentifier("sample-card-\(id)")
        .glassSurface(.rect(cornerRadius: 22), interactive: true)
    }
}

/// Recent projects on the welcome screen: the quickest way back to work.
struct RecentProjectsCard: View {
    @Environment(StudioModel.self) private var studio
    var body: some View {
        VStack(alignment: .leading, spacing: Theme.Space.small) {
            HStack {
                Label("Recent Projects", systemImage: "clock").font(.headline).foregroundStyle(.white)
                Spacer()
                Button("Clear") { studio.clearRecents() }.buttonStyle(.link).foregroundStyle(.white.opacity(0.7))
                    .help("Forget the recent projects (the files stay where they are)")
            }
            ForEach(studio.recents.prefix(5), id: \.self) { url in
                Button { studio.openProject(url) } label: {
                    HStack(spacing: Theme.Space.medium) {
                        Image(systemName: "folder.fill").foregroundStyle(.tint).frame(width: Theme.Size.rowIcon)
                        VStack(alignment: .leading, spacing: Theme.Space.hairline) {
                            Text(verbatim: url.deletingPathExtension().lastPathComponent).foregroundStyle(.white)
                            Text(verbatim: url.deletingLastPathComponent().path(percentEncoded: false).replacingOccurrences(of: NSHomeDirectory(), with: "~"))
                                .font(.caption).foregroundStyle(.white.opacity(0.6)).lineLimit(1).truncationMode(.middle)
                        }
                        Spacer(minLength: 0)
                        Image(systemName: "arrow.right.circle.fill").foregroundStyle(.white.opacity(0.45))
                    }
                    .padding(.vertical, Theme.Space.tight)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(Text("Open \(url.deletingPathExtension().lastPathComponent)"))
            }
        }
        .padding(Theme.Space.regular + Theme.Space.tight)
        .glassSurface(.rect(cornerRadius: Theme.Radius.card))
    }
}

/// What the error alert's fix buttons do.
@MainActor enum ErrorFixes {
    static func apply(_ fix: ErrorFix, studio: StudioModel) {
        switch fix {
        case .openGarmentGuide:
            if let guide = Bundle.main.url(forResource: "BRING_YOUR_OWN_GARMENT", withExtension: "md") { NSWorkspace.shared.open(guide) }
        case .checkGarment:
            studio.checkGarment()
        }
    }
}

// MARK: Panels

@MainActor enum OpenPanels {
    static func open(_ studio: StudioModel) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true; panel.canChooseFiles = true; panel.allowsMultipleSelection = true
        panel.treatsFilePackagesAsDirectories = false
        panel.message = String(localized: "Choose a .nclothproject, a .glb or .gltf scene, or a .nclothmodel")
        if panel.runModal() == .OK { panel.urls.forEach(studio.open) }
    }
    static func importScene(_ studio: StudioModel) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = ["glb", "gltf"].compactMap { UTType(filenameExtension: $0) }
        panel.message = String(localized: "Choose a glTF scene with a skinned body, a garment and animation")
        if panel.runModal() == .OK, let url = panel.url { studio.beginImport(url) }
    }
    static func importModel(_ studio: StudioModel) {
        let panel = NSOpenPanel(); panel.allowedContentTypes = [UTType(filenameExtension: "nclothmodel") ?? .data]
        if panel.runModal() == .OK, let url = panel.url { studio.importModel(url) }
    }
    static func save(_ studio: StudioModel, as forceNew: Bool = false) {
        guard let doc = studio.current else { return }
        if !forceNew, doc.url != nil { studio.save(); return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(doc.project.name).\(ClothProjectFormat.fileExtension)"
        panel.message = String(localized: "Projects are folders holding the meshes, motion and any trained model")
        if panel.runModal() == .OK, var url = panel.url {
            if url.pathExtension != ClothProjectFormat.fileExtension { url.appendPathExtension(ClothProjectFormat.fileExtension) }
            studio.save(to: url)
        }
    }
    static func exportModel(_ studio: StudioModel) {
        let panel = NSSavePanel(); panel.nameFieldStringValue = "\(studio.current?.project.name ?? String(localized: "garment")).nclothmodel"
        if panel.runModal() == .OK, let url = panel.url { studio.exportModel(to: url) }
    }
    static func exportUSD(_ studio: StudioModel) {
        guard let doc = studio.current else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(doc.project.name).usda"
        panel.allowedContentTypes = ["usda", "usdz"].compactMap { UTType(filenameExtension: $0) }
        if panel.runModal() == .OK, let url = panel.url { Task { await studio.exportUSD(to: url) } }
    }

    static func exportRuntime(_ studio: StudioModel) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url { Task { await studio.exportRuntime(to: url) } }
    }

    static func exportGLTF(_ studio: StudioModel) {
        guard let doc = studio.current else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = doc.model == nil ? "\(doc.project.name).glb" : String(localized: "\(doc.project.name) (neural).glb")
        panel.allowedContentTypes = [UTType(filenameExtension: "glb") ?? .data]
        panel.message = doc.model == nil ? String(localized: "The rig, body and garment with their animations")
            : String(localized: "The rig, body and garment, with the trained cloth baked as morph targets")
        if panel.runModal() == .OK, let url = panel.url { studio.exportGLTF(to: url, baked: doc.model != nil) }
    }
}
