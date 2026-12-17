// swift-tools-version: 6.0

import PackageDescription

let package = Package(
    name: "swift-tokenizers",
    platforms: [
        .macOS(.v14), .iOS(.v17), .macCatalyst(.v17), .tvOS(.v17), .watchOS(.v10), .visionOS(.v1),
    ],
    products: [.library(name: "Tokenizers", targets: ["Tokenizers"])],
    targets: [
        .systemLibrary(name: "CTokenizers", path: "bindings/swift/Sources/CTokenizers"),
        .target(
            name: "Tokenizers",
            dependencies: ["CTokenizers"],
            path: "bindings/swift/Sources/Tokenizers"
        ),
        .testTarget(
            name: "TokenizersTests",
            dependencies: ["Tokenizers"],
            path: "bindings/swift/Tests/TokenizersTests"
        ),
    ]
)
