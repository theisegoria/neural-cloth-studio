import Foundation
import simd

// A training project: one garment worn by one skinned body, the body's pose sequences
// and the cloth material. Stored as a directory `Name.nclothproject/` with `project.json`
// plus little-endian binary arrays (see README "File formats"). Units: metres, kilograms,
// seconds; +Y up.

/// Physical cloth parameters (plane-stress Saint Venant-Kirchhoff membrane, discrete-shell bending).
public struct ClothMaterial: Codable, Sendable, Equatable {
    /// Mass per area, kg/m^2 (cotton twill ~0.24, denim ~0.4, nylon ~0.1).
    public var arealDensity: Float = 0.24
    /// Membrane stiffness E*t, N/m (Young's modulus times thickness).
    public var stretchStiffness: Float = 5_000
    /// Poisson ratio in [0, 0.5).
    public var poissonRatio: Float = 0.3
    /// Bending stiffness, N*m (discrete-shell dihedral energy).
    public var bendingStiffness: Float = 2e-5
    /// Collision layer thickness against the body, m.
    public var collisionMargin: Float = 0.003
    /// Cubic collision penalty stiffness, J/m^3.
    public var collisionStiffness: Float = 5e6
    public var gravity: SIMD3<Float> = [0, -9.81, 0]

    public init() {}
    /// Plane-stress Lame parameters (N/m).
    public var lame: (lambda: Float, mu: Float) {
        let nu = poissonRatio
        return (stretchStiffness * nu / (1 - nu * nu), stretchStiffness / (2 * (1 + nu)))
    }
    public func validate() throws {
        guard arealDensity > 0, stretchStiffness > 0, poissonRatio >= 0, poissonRatio < 0.5, bendingStiffness >= 0,
              collisionMargin >= 0, collisionStiffness >= 0, gravity.x.isFinite, gravity.y.isFinite, gravity.z.isFinite
        else { throw ClothProjectError.invalid("material parameters out of range") }
    }
}

/// Network and optimisation settings.
public enum RootFeatures: String, Codable, Sendable { case local, headingFree }

public struct TrainingConfiguration: Codable, Sendable, Equatable {
    /// Joints whose local rotations drive the garment (6D rotation features each).
    public var driverJoints: [String] = []
    public var rootFeatures: RootFeatures? = nil
    /// Learned basis size K (blend shapes the engine applies as morph targets).
    public var basisSize: Int = 64
    public var staticHidden: [Int] = [256, 256]
    public var dynamicHidden: Int = 128
    /// Pose window length for the dynamic (GRU) branch and the inertia loss.
    public var window: Int = 8
    public var batchSize: Int = 16
    public var learningRate: Float = 1e-3
    public var learningRateSchedule: LearningRateSchedule? = nil
    public var gradientClipNorm: Float? = nil
    public var burnInFrames: Int? = nil
    public var staticSteps: Int = 20_000
    public var dynamicSteps: Int = 20_000
    public var seed: UInt64 = 1
    /// Joints measured for the body-shape input: bone length and mean radius each. Empty or nil: no shape input.
    public var shapeJoints: [String]? = nil
    /// Pose sequences (by name) held out of training batches and the feature normalisation; their energy is reported as
    /// the validation energy. Nil or empty: none (absent from older project.json files, and omitted when nil so the
    /// training digest of a project without it is unchanged).
    public var validationSequences: [String]? = nil
    /// Static steps between contact refreshes. Nil and zero keep the skinned contact planes.
    public var contactRefreshInterval: Int? = nil
    /// Loss weights (dimensionless multipliers on the physical energies).
    public var weights = LossWeights()
    public init() {}
    public func validate(jointNames: Set<String>) throws {
        guard !driverJoints.isEmpty, Set(driverJoints).count == driverJoints.count,
              driverJoints.allSatisfy(jointNames.contains) else {
            throw ClothProjectError.invalid("driver joints must be unique skeleton joints")
        }
        guard Set(shapeJoints ?? []).count == (shapeJoints ?? []).count, (shapeJoints ?? []).allSatisfy(jointNames.contains) else {
            throw ClothProjectError.invalid("shape joints must be unique skeleton joints")
        }
        if let schedule = learningRateSchedule, !(schedule.finalScale > 0 && schedule.finalScale <= 1) {
            throw ClothProjectError.invalid("learning-rate final scale must be in (0, 1]")
        }
        if let gradientClipNorm, !gradientClipNorm.isFinite || gradientClipNorm <= 0 {
            throw ClothProjectError.invalid("gradient clip norm must be finite and positive")
        }
        if let burnInFrames, !(0...32).contains(burnInFrames) {
            throw ClothProjectError.invalid("burn-in must be between 0 and 32 frames")
        }
        if let contactRefreshInterval, contactRefreshInterval != 0 && contactRefreshInterval < 50 {
            throw ClothProjectError.invalid("contact refresh interval must be zero or at least 50 steps")
        }
        guard (1...512).contains(basisSize), !staticHidden.isEmpty, staticHidden.allSatisfy({ (8...2048).contains($0) }),
              (8...1024).contains(dynamicHidden), (3...64).contains(window), (1...256).contains(batchSize),
              learningRate > 0, learningRate < 1, staticSteps >= 0, dynamicSteps >= 0 else {
            throw ClothProjectError.invalid("training configuration out of range")
        }
    }
}

public struct LearningRateSchedule: Codable, Sendable, Equatable {
    public enum Kind: String, Codable, Sendable { case constant, cosine }
    public var kind: Kind
    public var finalScale: Float
    public init(kind: Kind, finalScale: Float = 0.1) {
        self.kind = kind; self.finalScale = finalScale
    }
}

public struct LossWeights: Codable, Sendable, Equatable {
    public var membrane: Float = 1, bending: Float = 1, gravity: Float = 1, collision: Float = 1, inertia: Float = 1, pinning: Float = 1
    public init() {}
}

public struct Skeleton: Sendable, Equatable {
    public var names: [String]
    /// Parent index, -1 for the root. Parents precede children.
    public var parents: [Int32]
    /// Rest local transform of each joint relative to its parent (column-major).
    public var restLocal: [simd_float4x4]
    /// Inverse bind matrix of each joint (mesh space -> joint space at bind).
    public var inverseBind: [simd_float4x4]
    public init(names: [String], parents: [Int32], restLocal: [simd_float4x4], inverseBind: [simd_float4x4]) {
        self.names = names; self.parents = parents; self.restLocal = restLocal; self.inverseBind = inverseBind
    }
    public var count: Int { names.count }
    /// Added to animated local translations, so a clip authored on the base skeleton plays on a shaped one.
    public var translationOffsets: [SIMD3<Float>] = []
    public func validate() throws {
        let n = names.count
        guard n > 0, n <= 65_536, parents.count == n, restLocal.count == n, inverseBind.count == n,
              Set(names).count == n else { throw ClothProjectError.invalid("skeleton arrays disagree or names repeat") }
        for (i, p) in parents.enumerated() where p >= Int32(i) || p < -1 {
            throw ClothProjectError.invalid("joint \(names[i]) has parent \(p): parents must precede children")
        }
    }
}

/// Four influences per vertex, weights summing to one.
public struct Skin: Sendable, Equatable {
    public var joints: [SIMD4<UInt16>]
    public var weights: [SIMD4<Float>]
    public init(joints: [SIMD4<UInt16>], weights: [SIMD4<Float>]) { self.joints = joints; self.weights = weights }
    public func validate(vertexCount: Int, jointCount: Int) throws {
        guard joints.count == vertexCount, weights.count == vertexCount else { throw ClothProjectError.invalid("skin size mismatch") }
        for i in 0..<vertexCount {
            let w = weights[i], j = joints[i]
            guard w.min() >= 0, abs(w.sum() - 1) < 1e-3, (0..<4).allSatisfy({ w[$0] == 0 || Int(j[$0]) < jointCount }) else {
                throw ClothProjectError.invalid("vertex \(i) has invalid skin weights or joints")
            }
        }
    }
}

public struct SurfaceMesh: Sendable, Equatable {
    public var vertices: [SIMD3<Float>]
    public var triangles: [SIMD3<UInt32>]
    public var skin: Skin
    public var cornerUVs: [SIMD2<Float>]?
    public init(vertices: [SIMD3<Float>], triangles: [SIMD3<UInt32>], skin: Skin, cornerUVs: [SIMD2<Float>]? = nil) {
        self.vertices = vertices; self.triangles = triangles; self.skin = skin; self.cornerUVs = cornerUVs
    }
    static func hasNoArea(_ t: SIMD3<UInt32>, positions: [SIMD3<Float>], relative: Float = 1e-6) -> Bool {
        let a = positions[Int(t.x)], b = positions[Int(t.y)], c = positions[Int(t.z)]
        let scale = max(simd_length_squared(b-a), simd_length_squared(c-b), simd_length_squared(a-c))
        let area = simd_length(simd_cross(b-a, c-a))
        return !area.isFinite || area <= max(1e-14, relative * scale)
    }

    public func degenerateTriangles(relative: Float = 1e-6) -> [Int] {
        triangles.indices.filter { Self.hasNoArea(triangles[$0], positions: vertices, relative: relative) }
    }

    public func validate(jointCount: Int, name: String) throws {
        guard !vertices.isEmpty, !triangles.isEmpty, vertices.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw ClothProjectError.invalid("\(name) mesh is empty or not finite")
        }
        let n = UInt32(vertices.count)
        for (i, t) in triangles.enumerated() where t.x >= n || t.y >= n || t.z >= n || t.x == t.y || t.y == t.z || t.x == t.z {
            throw ClothProjectError.invalid("\(name) triangle \(i) is out of range or degenerate")
        }
        if name == "garment", let i = degenerateTriangles().first {
            throw ClothProjectError.invalid("garment triangle \(i) has no area")
        }
        if let cornerUVs, cornerUVs.count != triangles.count * 3 || !cornerUVs.allSatisfy({ $0.x.isFinite && $0.y.isFinite }) {
            throw ClothProjectError.invalid("\(name) corner UVs must contain three finite UV pairs per triangle")
        }
        try skin.validate(vertexCount: vertices.count, jointCount: jointCount)
    }
}

/// A sampled body motion: joint local rotations per frame plus the root translation.
public struct PoseSequence: Sendable, Equatable {
    public var name: String
    public var framesPerSecond: Float
    /// frames x joints, joint-local rotation (replaces the rest local rotation).
    public var rotations: [simd_quatf]
    /// Root translation per frame, model space.
    public var rootTranslations: [SIMD3<Float>]
    /// Optional frames x joints local translations for rigs that animate joints other than the
    /// root (for example a pelvis under a static root bone). Empty: every non-root joint keeps
    /// its rest translation. The root's entries are ignored in favour of `rootTranslations`.
    public var translations: [SIMD3<Float>]
    /// Gravity for this sequence, m/s^2. Nil uses the material's. A corpus repeats motions under different gravity.
    public var gravity: SIMD3<Float>?
    public var frameCount: Int { rootTranslations.count }
    public init(name: String, framesPerSecond: Float, rotations: [simd_quatf], rootTranslations: [SIMD3<Float>],
                translations: [SIMD3<Float>] = [], gravity: SIMD3<Float>? = nil) {
        self.name = name; self.framesPerSecond = framesPerSecond; self.rotations = rotations; self.rootTranslations = rootTranslations
        self.translations = translations; self.gravity = gravity
    }
    public func rotation(frame: Int, joint: Int, jointCount: Int) -> simd_quatf { rotations[frame * jointCount + joint] }
    public func validate(jointCount: Int) throws {
        guard framesPerSecond > 0, framesPerSecond <= 1000, frameCount >= 3, rotations.count == frameCount * jointCount else {
            throw ClothProjectError.invalid("pose sequence \(name) needs >= 3 frames and frames x joints rotations")
        }
        guard translations.isEmpty || translations.count == frameCount * jointCount,
              (translations + rootTranslations).allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw ClothProjectError.invalid("pose sequence \(name) translations must be finite, frames x joints when present")
        }
        for q in rotations where !(abs(simd_length(q.vector) - 1) < 1e-3) {
            throw ClothProjectError.invalid("pose sequence \(name) has a non-unit rotation")
        }
    }
}

/// One body shape on the shared topology: the shaped body and skeleton, and the garment refitted to that body.
public struct BodyShape: Sendable, Equatable {
    public var name: String
    public var bodyDeltas: [SIMD3<Float>]
    public var garmentDeltas: [SIMD3<Float>]
    public var restLocal: [simd_float4x4]
    public var inverseBind: [simd_float4x4]
    public init(name: String, bodyDeltas: [SIMD3<Float>], garmentDeltas: [SIMD3<Float>], restLocal: [simd_float4x4], inverseBind: [simd_float4x4]) {
        self.name = name; self.bodyDeltas = bodyDeltas; self.garmentDeltas = garmentDeltas; self.restLocal = restLocal; self.inverseBind = inverseBind
    }
}

public struct ClothProject: Sendable, Equatable {
    public var name: String
    public var skeleton: Skeleton
    public var body: SurfaceMesh
    public var garment: SurfaceMesh
    /// Garment vertices that follow the body exactly (waistband, collar). Optional.
    public var pinned: [UInt32]
    public var material: ClothMaterial
    public var training: TrainingConfiguration
    public var sequences: [PoseSequence]
    /// Extra body shapes. The project's own body is always trained too.
    public var shapes: [BodyShape] = []

    public init(name: String, skeleton: Skeleton, body: SurfaceMesh, garment: SurfaceMesh, pinned: [UInt32] = [],
                material: ClothMaterial = .init(), training: TrainingConfiguration = .init(), sequences: [PoseSequence], shapes: [BodyShape] = []) {
        self.name = name; self.skeleton = skeleton; self.body = body; self.garment = garment; self.pinned = pinned
        self.material = material; self.training = training; self.sequences = sequences; self.shapes = shapes
    }

    public var shapeInputSize: Int { 2 * (training.shapeJoints ?? []).count }

    /// The project's own body followed by each shape, as plain projects with no further shapes.
    public var variants: [ClothProject] {
        var base = self; base.shapes = []
        return [base] + shapes.map { shape in
            var v = base
            v.body.vertices = zip(body.vertices, shape.bodyDeltas).map { $0 + $1 }
            v.garment.vertices = zip(garment.vertices, shape.garmentDeltas).map { $0 + $1 }
            v.skeleton.restLocal = shape.restLocal; v.skeleton.inverseBind = shape.inverseBind
            v.skeleton.translationOffsets = zip(shape.restLocal, skeleton.restLocal).map { a, b in SIMD3(a.columns.3.x - b.columns.3.x, a.columns.3.y - b.columns.3.y, a.columns.3.z - b.columns.3.z) }
            return v
        }
    }

    public func shapeFeatures() -> [Float] {
        let joints = (training.shapeJoints ?? []).map { name in skeleton.names.firstIndex(of: name)! }
        return Kinematics.shapeFeatures(skeleton: skeleton, body: body, joints: joints)
    }

    public func validate() throws {
        try skeleton.validate()
        try body.validate(jointCount: skeleton.count, name: "body")
        try garment.validate(jointCount: skeleton.count, name: "garment")
        try material.validate()
        try training.validate(jointNames: Set(skeleton.names))
        guard !sequences.isEmpty else { throw ClothProjectError.invalid("a project needs at least one pose sequence") }
        for s in sequences {
            try s.validate(jointCount: skeleton.count)
            if let g = s.gravity, !(g.x.isFinite && g.y.isFinite && g.z.isFinite) { throw ClothProjectError.invalid("sequence \(s.name) gravity must be finite") }
        }
        guard shapes.isEmpty || shapeInputSize > 0 else { throw ClothProjectError.invalid("body shapes need training.shapeJoints") }
        for s in shapes {
            guard s.bodyDeltas.count == body.vertices.count, s.garmentDeltas.count == garment.vertices.count,
                  s.restLocal.count == skeleton.count, s.inverseBind.count == skeleton.count,
                  (s.bodyDeltas + s.garmentDeltas).allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
                throw ClothProjectError.invalid("shape \(s.name) arrays disagree with the project or are not finite")
            }
            var shaped = garment
            shaped.vertices = zip(garment.vertices, s.garmentDeltas).map(+)
            if let i = shaped.degenerateTriangles().first {
                throw ClothProjectError.invalid("shape \(s.name) garment triangle \(i) has no area")
            }
        }
        guard pinned.allSatisfy({ Int($0) < garment.vertices.count }), Set(pinned).count == pinned.count else {
            throw ClothProjectError.invalid("pinned vertices out of range or repeated")
        }
    }

    /// Lumped per-vertex garment mass, kg (one third of each adjacent triangle's area times density).
    public func garmentVertexMass() -> [Float] {
        var mass = [Float](repeating: 0, count: garment.vertices.count)
        for t in garment.triangles {
            let a = garment.vertices[Int(t.x)], b = garment.vertices[Int(t.y)], c = garment.vertices[Int(t.z)]
            let area = 0.5 * simd_length(simd_cross(b - a, c - a)) * material.arealDensity / 3
            mass[Int(t.x)] += area; mass[Int(t.y)] += area; mass[Int(t.z)] += area
        }
        return mass
    }
}

public enum ClothProjectError: Error, CustomStringConvertible, Equatable {
    case invalid(String)
    case io(String)
    public var description: String {
        switch self { case .invalid(let s): "Invalid project: \(s)"; case .io(let s): "Project I/O: \(s)" }
    }
}
