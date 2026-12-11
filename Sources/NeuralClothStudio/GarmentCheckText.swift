import Foundation
import NeuralClothKit

struct GarmentCheckText {
    let title: String
    let detail: String
    let remedy: String

    static func localized(_ issue: GarmentCheck.Issue) -> Self {
        func number(_ key: String) -> String {
            (issue.values[key] ?? 0).formatted(.number.precision(.significantDigits(1...6)))
        }
        let count = number("count"), inverted = number("inverted"), flipped = number("flipped")
        let triangles = number("triangles"), size = number("size"), percent = number("percent")
        return switch issue.id {
        case "invalid":
            Self(title: String(localized: "The project is incomplete"),
                 detail: String(localized: "The project failed validation. \(issue.detail)"),
                 remedy: String(localized: "Re-import the skinned body, garment, and motions, then check the inspector."))
        case "body-winding" where issue.values["inverted"] != nil:
            Self(title: String(localized: "The body is inside out"),
                 detail: String(localized: "\(inverted) of \(triangles) body triangles face inward and can pull the garment into the body."),
                 remedy: String(localized: "Use Fix Winding or recalculate outside normals in Blender and export again."))
        case "body-winding":
            Self(title: String(localized: "Some body faces point inward"),
                 detail: String(localized: "\(flipped) body triangles face the wrong way and can push the garment into the body."),
                 remedy: String(localized: "Use Fix Winding or recalculate outside normals in Blender and export again."))
        case "body-orientable":
            Self(title: String(localized: "Part of the body can't be wound consistently"),
                 detail: String(localized: "\(count) body pieces have unreliable contact normals."),
                 remedy: String(localized: "Rebuild those pieces as closed surfaces or simple open sheets."))
        case "garment-winding":
            Self(title: String(localized: "The garment's faces disagree"),
                 detail: String(localized: "\(count) garment triangles face against their neighbours and can cause dark patches."),
                 remedy: String(localized: "Use Fix Winding to align neighbouring faces."))
        case "non-manifold":
            Self(title: String(localized: "The garment has non-manifold edges"),
                 detail: String(localized: "\(count) edges have more than two faces, so bending cannot be measured across them."),
                 remedy: String(localized: "Select non-manifold geometry in Blender, then split or remove the extra faces and export again."))
        case "scale" where (issue.values["size"] ?? 1) > 4:
            Self(title: String(localized: "The body is \(size) m tall"),
                 detail: String(localized: "The project uses metres. Centimetre-scale input makes the simulated body one hundred times too large."),
                 remedy: String(localized: "Apply scale in Blender with unit scale set to 1.0 and export in metres."))
        case "scale":
            Self(title: String(localized: "The body is only \(size) m tall"),
                 detail: String(localized: "A body drawn at this scale makes the cloth too stiff and the collision margin too thick."),
                 remedy: String(localized: "Apply the scale and export in metres."))
        case "placement":
            Self(title: String(localized: "The garment isn't on the body"),
                 detail: String(localized: "The garment and body do not overlap in the rest pose."),
                 remedy: String(localized: "Apply transforms and export the garment on the character in its bind pose."))
        case "deep-contact":
            Self(title: String(localized: "The skinned garment cuts into the body"),
                 detail: String(localized: "Collision accounts for \(percent)% of the skinned garment’s energy."),
                 remedy: String(localized: "Use the Body Contact overlay to see where the garment penetrates."))
        case "dry-run":
            Self(title: String(localized: "The training inputs can't be prepared"),
                 detail: String(localized: "The CPU dry run failed. \(issue.detail)"),
                 remedy: String(localized: "Check the training window, the motion frame rates, and the held-out motions in the inspector."))
        case "body-degenerate":
            Self(title: String(localized: "Some body triangles have no area"),
                 detail: String(localized: "\(count) body triangles cannot supply reliable contact normals."),
                 remedy: String(localized: "Remove degenerate faces in the source mesh and re-import the body."))
        default:
            Self(title: issue.title, detail: issue.detail, remedy: issue.remedy)
        }
    }

    static func localized(_ note: ImportNote) -> String {
        let count = (note.values["count"] ?? 0).formatted(.number.precision(.fractionLength(0)))
        let names = note.names.joined(separator: ", ")
        let size = (note.values["size"] ?? 0).formatted(.number.precision(.significantDigits(3)))
        let isBody = note.id.hasPrefix("body-")
        let mesh = isBody ? String(localized: "Body") : String(localized: "Garment")
        switch note.id {
        case "root-group": return String(localized: "The \(count) rig roots were grouped under a new root joint.")
        case "scale-animation": return String(localized: "Joints keep their rest scale. Scale animation was omitted.")
        case "outside-rig": return String(localized: "Animation outside the rig was omitted.")
        case "four-influences": return String(localized: "Each vertex uses its first four joint influences.")
        case "transferred-weights": return String(localized: "Garment skin weights were transferred from the nearest body surface.")
        case "static-root": return String(localized: "Unweighted static root joints were removed: \(names).")
        case "missing-uv": return String(localized: "Unwrap the garment in your 3D editor and export it again to use textures.")
        case "scale": return String(localized: "Body height is \(size) m. Apply the scale and export in metres.")
        case "body-inverted", "garment-inverted": return String(localized: "\(mesh): reversed \(count) inside-out pieces.")
        case "body-inconsistent", "garment-inconsistent": return String(localized: "\(mesh): aligned \(count) triangles with their neighbours.")
        case "body-non-orientable", "garment-non-orientable": return String(localized: "\(mesh): \(count) pieces have inconsistent winding. Check the source mesh.")
        case "body-unweighted", "garment-unweighted": return String(localized: "\(mesh): \(count) unweighted vertices now follow the root joint.")
        case "body-degenerate", "garment-degenerate": return String(localized: "\(mesh): removed \(count) degenerate triangles.")
        case "pinned": return String(localized: "Pinned \(count) garment vertices from the _PIN attribute.")
        default: return note.text
        }
    }
}
