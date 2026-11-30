import simd

/// One body the viewport can pose: the project's own body or one of its shapes, with the shape
/// input a shape-aware model expects. Built once per document and shape, not per frame.
public struct ViewportBody {
    /// The project on this body (as `ClothProject.variants` builds it, for a single shape).
    public var project: ClothProject
    /// Shape features for the model, or nil when the model has no shape input. Empty with a
    /// shape-aware model means a shape joint is missing, and the neural garment is unavailable.
    public var shapeInput: [Float]?

    /// `shape` indexes `project.shapes`; nil or out of range is the project's own body.
    public init(_ base: ClothProject, shape: Int?, model: NeuralClothModel?) {
        var v = base; v.shapes = []
        if let shape, base.shapes.indices.contains(shape) {
            let s = base.shapes[shape]
            v.body.vertices = zip(base.body.vertices, s.bodyDeltas).map { $0 + $1 }
            v.garment.vertices = zip(base.garment.vertices, s.garmentDeltas).map { $0 + $1 }
            v.skeleton.restLocal = s.restLocal; v.skeleton.inverseBind = s.inverseBind
            v.skeleton.translationOffsets = zip(s.restLocal, base.skeleton.restLocal).map { a, b in
                SIMD3(a.columns.3.x - b.columns.3.x, a.columns.3.y - b.columns.3.y, a.columns.3.z - b.columns.3.z)
            }
        }
        project = v
        if let model, model.header.shapeSize > 0 {
            let joints = (model.header.shapeJoints ?? []).compactMap { v.skeleton.names.firstIndex(of: $0) }
            shapeInput = joints.count == (model.header.shapeJoints ?? []).count
                ? Kinematics.shapeFeatures(skeleton: v.skeleton, body: v.body, joints: joints) : []
        } else {
            shapeInput = nil
        }
    }

    /// Posed body and garment at a frame. With a model, the garment rest is displaced by the network
    /// first; its inputs match `ClothEvaluation` (gravity for provenance models, then shape features).
    public func pose(sequence: Int, frame: Int, model: NeuralClothModel?, state: inout [Float]) -> (body: [SIMD3<Float>], garment: [SIMD3<Float>]) {
        let p = project, seq = p.sequences[sequence]
        let frame = min(max(frame, 0), max(seq.frameCount - 1, 0))
        let matrices = Kinematics.skinningMatrices(skeleton: p.skeleton, model: Kinematics.modelTransforms(skeleton: p.skeleton, sequence: seq, frame: frame))
        var garmentRest = p.garment.vertices
        if let model, model.header.garmentVertices == garmentRest.count, shapeInput.map({ !$0.isEmpty }) ?? true {
            let drivers = model.header.driverJoints.compactMap { p.skeleton.names.firstIndex(of: $0) }
            if drivers.count == model.header.driverJoints.count {
                let gravity: SIMD3<Float>? = model.header.hasProvenance ? (seq.gravity ?? p.material.gravity) : nil
                let input = Kinematics.features(skeleton: p.skeleton, sequence: seq, frame: frame, drivers: drivers, gravity: gravity) + (shapeInput ?? [])
                let (w, next) = model.step(features: input, state: state)
                state = next
                garmentRest = zip(garmentRest, model.displacement(weights: w)).map { $0 + $1 }
            }
        }
        return (Kinematics.skin(p.body.vertices, skin: p.body.skin, matrices: matrices),
                Kinematics.skin(garmentRest, skin: p.garment.skin, matrices: matrices))
    }
}
