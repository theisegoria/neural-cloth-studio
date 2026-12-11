import Foundation
import simd

/// The checks to run before training, each with what is wrong, why it matters and how to fix it: project validation,
/// body and garment winding, non-manifold garment edges, scale, where the garment sits, and a CPU dry run
/// (`NeuralClothDryRun`) through the trainer's own input path. Nothing here needs the GPU.
public struct GarmentCheck: Sendable, Equatable, Codable {
    public enum Severity: String, Sendable, Codable, Comparable {
        case error, warning, info
        private var rank: Int { switch self { case .error: 0; case .warning: 1; case .info: 2 } }
        public static func < (a: Severity, b: Severity) -> Bool { a.rank < b.rank }
    }
    /// A change `ClothProject.applying(_:)` can make for the user.
    public enum Fix: String, Sendable, Codable {
        /// Wind the body consistently and outward, so contact normals point out of it.
        case orientBody
        /// Wind the garment consistently (never turning it inside out).
        case orientGarment
    }
    public struct Issue: Sendable, Equatable, Codable, Identifiable {
        /// Stable code: "invalid", "body-winding", "garment-winding", "non-manifold", "scale", "placement", "dry-run", ...
        public var id: String
        public var severity: Severity
        public var title: String
        public var detail: String
        /// What to do about it, in words.
        public var remedy: String
        public var fix: Fix?
        private var measuredValues: [String: Double]?
        public var values: [String: Double] {
            get { measuredValues ?? [:] }
            set { measuredValues = newValue }
        }

        private enum CodingKeys: String, CodingKey { case id, severity, title, detail, remedy, fix, measuredValues = "values" }
        public init(id: String, severity: Severity, title: String, detail: String, remedy: String,
                    fix: Fix?, values: [String: Double] = [:]) {
            self.id = id; self.severity = severity; self.title = title
            self.detail = detail; self.remedy = remedy; self.fix = fix
            self.measuredValues = values.isEmpty ? nil : values
        }
    }

    public static let issueIDs = ["invalid", "body-winding", "body-orientable", "garment-winding",
                                  "non-manifold", "scale", "placement", "deep-contact", "dry-run", "body-degenerate"]
    public var issues: [Issue] = []
    public var bodyWinding = MeshWinding.Report()
    public var garmentWinding = MeshWinding.Report()
    /// Nil when the project failed before the dry run could start.
    public var dryRun: NeuralClothDryRun.Report?

    /// No errors: training can start (warnings are worth reading first).
    public var canTrain: Bool { !issues.contains { $0.severity == .error } }
    public var worst: Severity? { issues.map(\.severity).min() }

    /// Runs every check. `batches` is the dry run's batch count; 0 skips the dry run.
    public static func run(_ project: ClothProject, batches: Int = 2) -> GarmentCheck {
        var check = GarmentCheck()
        func add(_ id: String, _ severity: Severity, _ title: String, _ detail: String, _ remedy: String, fix: Fix? = nil, values: [String: Double] = [:]) {
            check.issues.append(Issue(id: id, severity: severity, title: title, detail: detail, remedy: remedy, fix: fix, values: values))
        }
        do { try project.validate() } catch {
            add("invalid", .error, "The project is incomplete", "\(error)",
                "Re-import the scene with a skinned body, a garment and at least one animation, then check the inspector's settings.")
            return check
        }

        check.bodyWinding = MeshWinding.oriented(project.body.triangles, positions: project.body.vertices).report
        let degenerate = project.body.degenerateTriangles().count
        if degenerate > 0 {
            add("body-degenerate", .warning, "Some body triangles have no area",
                "\(degenerate) body triangles cannot supply reliable collision normals.",
                "Remove degenerate faces in the source mesh and re-import the body.", values: ["count": Double(degenerate)])
        }
        let body = check.bodyWinding
        if body.invertedTriangles * 2 > body.triangles {
            add("body-winding", .error, "The body is inside out",
                "\(body.invertedTriangles.formatted()) of \(body.triangles.formatted()) body triangles face inward. Collision normals follow the body's faces, so training would pull the garment inside the body.",
                "Fix Winding turns the body's faces outward. In Blender: Mesh > Normals > Recalculate Outside, then export again.", fix: .orientBody, values: ["inverted": Double(body.invertedTriangles), "triangles": Double(body.triangles)])
        } else if body.flippedTriangles > 0 {
            add("body-winding", .error, "Some body faces point inward",
                "\(body.flippedTriangles.formatted()) body triangles face the wrong way. The garment would be pushed into the body wherever it touches them.",
                "Fix Winding turns them outward. In Blender: Mesh > Normals > Recalculate Outside, then export again.", fix: .orientBody, values: ["flipped": Double(body.flippedTriangles)])
        }
        if body.nonOrientableComponents > 0 {
            add("body-orientable", .warning, "Part of the body can't be wound consistently",
                "\(body.nonOrientableComponents) body piece(s) are twisted strips with no inside or outside, so their contact normals are unreliable.",
                "Rebuild that part of the body as a closed surface or a simple open sheet.", values: ["count": Double(body.nonOrientableComponents)])
        }

        check.garmentWinding = MeshWinding.oriented(project.garment.triangles, positions: project.garment.vertices, outward: false).report
        if check.garmentWinding.flippedTriangles > 0 {
            add("garment-winding", .info, "The garment's faces disagree",
                "\(check.garmentWinding.flippedTriangles.formatted()) garment triangles are wound against their neighbours. Training doesn't mind, but the garment shades with dark patches.",
                "Fix Winding makes them agree. In Blender: Mesh > Normals > Recalculate Outside.", fix: .orientGarment, values: ["count": Double(check.garmentWinding.flippedTriangles)])
        }
        if check.garmentWinding.nonManifoldEdges > 0 {
            add("non-manifold", .warning, "The garment has non-manifold edges",
                "\(check.garmentWinding.nonManifoldEdges.formatted()) garment edges are shared by more than two triangles. Bending can't be measured across them, so the cloth may crease or tear there.",
                "In Blender: Select > Select All by Trait > Non Manifold, then split or remove the extra faces and export again.",
                values: ["count": Double(check.garmentWinding.nonManifoldEdges)])
        }

        if let issue = scaleIssue(project) { check.issues.append(issue) }
        if let issue = placementIssue(project) { check.issues.append(issue) }

        if batches > 0 {
            do {
                let report = try NeuralClothDryRun.run(project: project, batches: batches).report
                check.dryRun = report
                if let skinned = report.skinned["collision"], let total = report.skinned["total"], total > 0, skinned > 0.5 * total, skinned > 1 {
                    add("deep-contact", .info, "The skinned garment cuts into the body",
                        "Plain skinning puts much of the garment inside the body (collision is \(Int((100 * skinned / total).rounded()))% of its energy). Training pushes it out, which is what it is for.",
                        "Nothing to do unless it is extreme: the Body Contact overlay shows where.", values: ["percent": (100 * skinned / total).rounded()])
                }
            } catch {
                add("dry-run", .error, "The training inputs can't be prepared", "\(error)", remedy(for: error))
            }
        }
        check.issues.sort { $0.severity < $1.severity }
        return check
    }

    static func remedy(for error: Error) -> String {
        let text = "\(error)"
        if text.contains("training window") { return "Lower the window in the inspector's Network settings, or import longer animations." }
        if error as? NeuralClothTrainingError != nil { return "Import every motion at one frame rate, or set dynamics steps to zero." }
        if text.contains("validation") { return "Change the held-out motions in the inspector, or import more motions." }
        return "Check the project in the inspector, or re-import the scene."
    }

    /// The body's height (its largest extent), when it is implausible for metres: a scene exported in centimetres is a
    /// hundred times too large, and energies, gravity and the collision margin are all in metres.
    public static func scaleIssue(_ project: ClothProject) -> Issue? {
        guard let extent = extent(project.body.vertices) else { return nil }
        let size = max(extent.x, extent.y, extent.z)
        let shown = size.formatted(.number.precision(.significantDigits(3)))
        if size > 4 {
            return Issue(id: "scale", severity: .warning, title: "The body is \(shown) m tall",
                         detail: "Projects are in metres. A scene exported in centimetres is 100 times too large, so gravity, stretch and the collision margin are all wrong for it.",
                         remedy: "Export in metres: in Blender, apply the scale (Object > Apply > Scale) with the scene's unit scale at 1.0, then import again.", fix: nil, values: ["size": Double(size)])
        }
        if size < 0.1 {
            return Issue(id: "scale", severity: .warning, title: "The body is only \(shown) m tall",
                         detail: "Projects are in metres. A scene exported in another unit (or scaled down) makes the garment far too stiff and the collision margin far too thick.",
                         remedy: "Export in metres with the scale applied, then import again.", fix: nil, values: ["size": Double(size)])
        }
        return nil
    }

    /// The garment's rest bounds should overlap the body's: one modelled elsewhere in the scene can't be worn.
    static func placementIssue(_ project: ClothProject) -> Issue? {
        guard let b = bounds(project.body.vertices), let g = bounds(project.garment.vertices) else { return nil }
        let overlaps = all(g.lo .<= b.hi) && all(b.lo .<= g.hi)
        guard !overlaps else { return nil }
        return Issue(id: "placement", severity: .error, title: "The garment isn't on the body",
                     detail: "At rest the garment's bounds don't meet the body's, so it can't be worn: every frame would measure a garment in empty space.",
                     remedy: "Export the garment in place on the character in its rest (bind) pose, with transforms applied.", fix: nil)
    }

    static func bounds(_ p: [SIMD3<Float>]) -> (lo: SIMD3<Float>, hi: SIMD3<Float>)? {
        guard let first = p.first else { return nil }
        return p.reduce((first, first)) { (simd_min($0.0, $1), simd_max($0.1, $1)) }
    }
    static func extent(_ p: [SIMD3<Float>]) -> SIMD3<Float>? { bounds(p).map { $0.hi - $0.lo } }
}

extension ClothProject {
    /// The project with one of `GarmentCheck`'s fixes applied. The garment's topology identity changes with
    /// `orientGarment` (its triangles change), so a model trained before no longer matches.
    public func applying(_ fix: GarmentCheck.Fix) -> ClothProject {
        var p = self
        switch fix {
        case .orientBody:
            p.body.triangles = MeshWinding.oriented(body.triangles, positions: body.vertices).triangles
        case .orientGarment:
            let oriented = MeshWinding.orientedWithFlips(garment.triangles, positions: garment.vertices, outward: false)
            p.garment.triangles = oriented.triangles
            if var uv = garment.cornerUVs {
                for t in oriented.flipped.indices where oriented.flipped[t] { uv.swapAt(t * 3 + 1, t * 3 + 2) }
                p.garment.cornerUVs = uv
            }
        }
        return p
    }
}
