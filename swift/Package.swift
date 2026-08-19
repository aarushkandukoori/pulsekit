// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "PulseKit",
    platforms: [.macOS(.v14), .iOS(.v17)],
    products: [
        .library(name: "PulseKit", targets: ["PulseKit"]),
        .executable(name: "pulse-demo", targets: ["pulse-demo"]),
        .executable(name: "pulse-bench", targets: ["pulse-bench"]),
    ],
    targets: [
        .target(name: "PulseKit"),
        .executableTarget(
            name: "pulse-demo",
            dependencies: ["PulseKit"],
            resources: [.copy("Resources/demo_strip.csv")]
        ),
        .executableTarget(name: "pulse-bench", dependencies: ["PulseKit"]),
        .testTarget(name: "PulseKitTests", dependencies: ["PulseKit"]),
    ]
)
