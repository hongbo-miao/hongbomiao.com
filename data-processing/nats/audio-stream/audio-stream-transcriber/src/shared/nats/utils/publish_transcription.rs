use anyhow::Result;
use async_nats::header::{HeaderName, HeaderValue};
use async_nats::jetstream;
use tracing::{error, info};

use crate::shared::nats::types::audio_metadata::AudioMetadata;
use crate::shared::nats::utils::build_deterministic_message_id::build_deterministic_message_id;
use crate::shared::transcription::types::transcription_response::TranscriptionResponse;
use crate::transcription_capnp;

pub async fn publish_transcription(
    jetstream_context: &jetstream::Context,
    subject: &str,
    stream_id: &str,
    timestamp_ns: i64,
    transcription_response: &TranscriptionResponse,
    audio_metadata: &AudioMetadata<'_>,
) -> Result<()> {
    let transcription_bytes = {
        let mut message = capnp::message::Builder::new_default();
        {
            let mut transcription =
                message.init_root::<transcription_capnp::transcription::Builder>();
            transcription.set_stream_id(stream_id);
            transcription.set_timestamp_ns(timestamp_ns);
            transcription.set_text(&transcription_response.text);
            transcription.set_language(&transcription_response.language);
            transcription.set_duration_s(transcription_response.duration);
            transcription.set_sample_rate_hz(audio_metadata.sample_rate_hz);
            transcription.set_audio_data(audio_metadata.audio_data);
            transcription.set_audio_format(audio_metadata.audio_format);

            let word_count = transcription_response.words.len() as u32;
            let mut words_builder = transcription.init_words(word_count);
            for (index, transcription_word) in transcription_response.words.iter().enumerate() {
                let mut word_builder = words_builder.reborrow().get(index as u32);
                word_builder.set_word(&transcription_word.word);
                word_builder.set_start_s(transcription_word.start);
                word_builder.set_end_s(transcription_word.end);
                word_builder.set_probability(transcription_word.probability);
            }
        }
        let mut bytes = Vec::new();
        capnp::serialize::write_message(&mut bytes, &message)?;
        bytes
    };

    let message_id = build_deterministic_message_id(stream_id, timestamp_ns);
    let mut headers = async_nats::HeaderMap::new();
    headers.insert(
        HeaderName::from_static("Nats-Msg-Id"),
        HeaderValue::try_from(message_id)?,
    );

    match jetstream_context
        .publish_with_headers(subject.to_string(), headers, transcription_bytes.into())
        .await
    {
        Ok(_acknowledgement) => {
            info!(
                "Published transcription to NATS (subject={subject}, stream_id={stream_id}): {}",
                transcription_response.text
            );
            Ok(())
        }
        Err(error) => {
            error!(
                "Failed to publish transcription to NATS (subject={subject}, stream_id={stream_id}): {error}",
            );
            Err(error.into())
        }
    }
}
