// swift-tools-version: 6.2
import PackageDescription

let package = Package(
  name: "mobile-ios",
  dependencies: [
    .package(url: "https://github.com/FluidInference/FluidAudio.git", from: "0.18.7"),
    .package(url: "https://github.com/argmaxinc/WhisperKit", from: "1.2.0"),
    .package(url: "https://github.com/Neywa-Labs/mlx-audio-swift", from: "0.2.2"),
    .package(url: "https://github.com/huggingface/swift-huggingface", from: "1.0.2"),
    .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
    .package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "3.33.0"),
    .package(url: "https://github.com/apple/ml-stable-diffusion.git", from: "1.1.1"),
  ]
)
