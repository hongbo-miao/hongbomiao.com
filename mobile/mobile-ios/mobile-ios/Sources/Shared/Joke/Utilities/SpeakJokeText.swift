import Foundation
import MLX
import MLXAudioTTS
import os

private let logger = Logger(subsystem: "com.hongbomiao.mobile-ios", category: "SpeakJokeText")

@MainActor
func speakJokeText(jokeText: String, voiceStyleName: String) async throws {
  let trimmedJokeText = jokeText.trimmingCharacters(in: .whitespacesAndNewlines)
  guard !trimmedJokeText.isEmpty else {
    logger.info("Empty joke text, skipping TTS")
    return
  }

  // Set GPU memory limit to prevent crashes on devices with limited memory
  logger.info("Set GPU memory limit")
  MLX.GPU.set(memoryLimit: AppConfig.mlxGpuMemoryLimitByteCount)

  logger.info("Loading Kokoro model: \(AppConfig.kokoroModelRepository)")
  let model = try await TTS.loadModel(modelRepo: AppConfig.kokoroModelRepository)

  logger.info("Generating audio...")
  let audio = try await model.generate(
    text: trimmedJokeText,
    voice: voiceStyleName,
    refAudio: nil,
    refText: nil,
    language: nil
  )
  let audioSamples = audio.asArray(Float.self)
  logger.info("Generated \(audioSamples.count) audio samples")

  // Play the generated audio
  let audioPlayer = AudioPlayer()
  logger.info("Starting audio playback with sample rate: \(model.sampleRate)")
  await audioPlayer.playAudio(
    samples: audioSamples,
    sampleRate: Double(model.sampleRate)
  )
  logger.info("Audio playback completed")
}
