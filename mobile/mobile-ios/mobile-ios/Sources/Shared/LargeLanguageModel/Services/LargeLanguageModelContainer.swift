import Foundation
import HuggingFace
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

enum LargeLanguageModelContainer {
  private static let modelContainerTask = Task<ModelContainer, Error> {
    try await #huggingFaceLoadModelContainer(
      configuration: AppConfig.largeLanguageModelRegistryConfiguration
    )
  }

  static func loadLargeLanguageModelContainer() async throws -> ModelContainer {
    try await modelContainerTask.value
  }
}
