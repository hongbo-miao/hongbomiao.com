// swift-tools-version: 6.2
import PackageDescription

#if TUIST
  import struct ProjectDescription.PackageSettings

  let packageSettings = PackageSettings(
    productTypes: [
      "KokoroSwift": .staticFramework,
      "MisakiSwift": .staticFramework,
      "MLXUtilsLibrary": .staticFramework,
    ]
  )
#endif

let package = Package(
  name: "mobile-ios",
  dependencies: [
    .package(url: "https://github.com/FluidInference/FluidAudio.git", from: "0.18.7"),
    .package(url: "https://github.com/argmaxinc/WhisperKit", from: "1.2.0"),
    .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.13.0"),
    .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
    .package(url: "https://github.com/ml-explore/mlx-swift-lm", from: "3.33.0"),
    .package(url: "https://github.com/mlalma/kokoro-ios", exact: "1.0.10"),
    .package(url: "https://github.com/apple/ml-stable-diffusion.git", from: "1.1.1"),
  ]
)
