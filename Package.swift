// swift-tools-version: 6.2
// Neural Cloth Studio: train neural cloth (pose -> wrinkle blend weights over a learned
// basis) with unsupervised physics losses on Apple silicon. No third-party dependencies:
// MetalPerformanceShadersGraph for training, Accelerate for CPU math, SwiftUI for the app.
import PackageDescription

let package = Package(
    name: "NeuralClothStudio",
    platforms: [.macOS("27.0")],
    products: [
        .library(name: "NeuralClothKit", targets: ["NeuralClothKit"]),
        .executable(name: "neural-cloth", targets: ["neural-cloth"]),
        .executable(name: "NeuralClothStudio", targets: ["NeuralClothStudio"]),
    ],
    targets: [
        .target(name: "NeuralClothKit", swiftSettings: [.swiftLanguageMode(.v6)]),
        .executableTarget(name: "neural-cloth", dependencies: ["NeuralClothKit"], swiftSettings: [.swiftLanguageMode(.v6)]),
        .executableTarget(name: "NeuralClothStudio", dependencies: ["NeuralClothKit"], exclude: ["Resources"],
                          swiftSettings: [.swiftLanguageMode(.v6)]),
        .testTarget(name: "NeuralClothKitTests", dependencies: ["NeuralClothKit"], swiftSettings: [.swiftLanguageMode(.v6)]),
        // The app's models (queue, sounds, history) and offscreen renders of its screens; no window opens.
        .testTarget(name: "NeuralClothStudioTests", dependencies: ["NeuralClothStudio", "NeuralClothKit"], swiftSettings: [.swiftLanguageMode(.v6)]),
    ]
)
