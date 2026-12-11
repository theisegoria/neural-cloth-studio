import Foundation
import simd

/// The ordered input contract shared by training, playback and live inference.
public struct ClothFeatureLayout: Sendable, Equatable {
    public let drivers: [Int]
    public let takesGravity: Bool
    public let rootHeadingFree: Bool
    public let shapeJoints: [Int]
    public var size: Int { 6 * drivers.count + 6 + (takesGravity ? 3 : 0) + 2 * shapeJoints.count }

    public init(model: NeuralClothModelHeader, skeleton: Skeleton) throws {
        func resolve(_ names: [String], kind: String) throws -> [Int] {
            try names.map { name in
                guard let j = skeleton.names.firstIndex(of: name) else {
                    throw ClothProjectError.invalid("\(kind) joint \(name) is missing from the rig")
                }
                return j
            }
        }
        drivers = try resolve(model.driverJoints, kind: "driver")
        shapeJoints = try resolve(model.shapeJoints ?? [], kind: "shape")
        takesGravity = model.hasProvenance
        rootHeadingFree = model.rootHeadingFree
        guard size == model.featureSize else { throw ClothProjectError.invalid("model feature size does not match its joints") }
    }

    public init(training: TrainingConfiguration, skeleton: Skeleton) {
        drivers = training.driverJoints.map { skeleton.names.firstIndex(of: $0)! }
        shapeJoints = (training.shapeJoints ?? []).map { skeleton.names.firstIndex(of: $0)! }
        takesGravity = true
        rootHeadingFree = training.rootFeatures == .headingFree
    }

    public func features(sequence: PoseSequence, frame: Int, skeleton: Skeleton, gravity: SIMD3<Float>, shape: [Float]) -> [Float] {
        Kinematics.features(skeleton: skeleton, sequence: sequence, frame: frame, drivers: drivers,
                            gravity: takesGravity ? gravity : nil, rootHeadingFree: rootHeadingFree) + shape
    }
}

/// Push at the model's fixed training rate. Reset alongside recurrent state at a motion discontinuity.
public struct ClothFeatureStream: Sendable {
    public let layout: ClothFeatureLayout
    public let framesPerSecond: Float
    private var previous: SIMD3<Float>?
    private var previous2: SIMD3<Float>?
    public init(layout: ClothFeatureLayout, framesPerSecond: Float) {
        precondition(framesPerSecond.isFinite && framesPerSecond > 0)
        self.layout = layout; self.framesPerSecond = framesPerSecond
    }
    public mutating func reset() { previous = nil; previous2 = nil }
    public mutating func push(driverRotations: [simd_quatf], rootRotation: simd_quatf,
                              rootTranslation: SIMD3<Float>, gravity: SIMD3<Float>, shape: [Float]) -> [Float] {
        precondition(driverRotations.count == layout.drivers.count && shape.count == 2 * layout.shapeJoints.count)
        let p1 = previous ?? rootTranslation, p2 = previous2 ?? p1
        let result = Kinematics.features(driverRotations: driverRotations,
            headingFreeDriverIndex: layout.rootHeadingFree ? layout.drivers.firstIndex(of: 0) : nil, rootRotation: rootRotation,
            translation: rootTranslation, previous: p1, previous2: p2, framesPerSecond: framesPerSecond,
            gravity: layout.takesGravity ? gravity : nil) + shape
        previous2 = p1; previous = rootTranslation
        return result
    }
}
