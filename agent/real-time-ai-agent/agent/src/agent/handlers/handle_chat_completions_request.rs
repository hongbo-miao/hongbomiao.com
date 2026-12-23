use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::{StreamExt, stream};
use rig::agent::{Agent, MultiTurnStreamItem};
use rig::streaming::{Item, StreamEvent};
use serde_json::json;

use crate::agent::types::chat_completion_choice::ChatCompletionChoice;
use crate::agent::types::chat_completion_request::ChatCompletionRequest;
use crate::agent::types::chat_completion_response::ChatCompletionResponse;
use crate::agent::types::chat_message::ChatMessage;

fn current_unix_timestamp_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock is before the Unix epoch")
        .as_secs() as i64
}

/// POST /v1/chat/completions
pub async fn handle_chat_completions_request(
    State(agent): State<Arc<Agent>>,
    Json(request): Json<ChatCompletionRequest>,
) -> Response {
    let latest_user_question = request
        .messages
        .iter()
        .rev()
        .find(|message| message.role == "user")
        .map(|message| message.content.clone())
        .unwrap_or_default();

    let completion_id = format!("chatcmpl-{}", current_unix_timestamp_seconds());
    let created = current_unix_timestamp_seconds();

    if request.stream {
        let turn_stream = agent.prompt(latest_user_question).max_turns(10).stream();

        let model_id = request.model.clone();
        let event_stream = turn_stream.flat_map(move |item| {
            let events: Vec<Result<Event, Infallible>> = match item {
                Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Text {
                    text,
                    ..
                }))) => vec![Ok(Event::default().data(
                    json!({
                        "id": completion_id.clone(),
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id.clone(),
                        "choices": [{
                            "index": 0,
                            "delta": { "content": text },
                            "finish_reason": null,
                        }],
                    })
                    .to_string(),
                ))],
                Ok(MultiTurnStreamItem::FinalResponse(_)) => vec![
                    Ok(Event::default().data(
                        json!({
                            "id": completion_id.clone(),
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id.clone(),
                            "choices": [{
                                "index": 0,
                                "delta": {},
                                "finish_reason": "stop",
                            }],
                        })
                        .to_string(),
                    )),
                    Ok(Event::default().data("[DONE]")),
                ],
                Err(error) => vec![Ok(Event::default().data(
                    json!({
                        "id": completion_id.clone(),
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id.clone(),
                        "choices": [{
                            "index": 0,
                            "delta": { "content": format!("Agent error: {error}") },
                            "finish_reason": "stop",
                        }],
                    })
                    .to_string(),
                ))],
                // Tool-call deltas, tool results, reasoning, and per-turn
                // completion-call bookkeeping aren't shown as answer text.
                Ok(_) => vec![],
            };
            stream::iter(events)
        });

        Sse::new(event_stream)
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        let answer = match agent.prompt(latest_user_question).max_turns(10).await {
            Ok(answer) => answer.output(),
            Err(error) => format!("Agent error: {error}"),
        };

        Json(ChatCompletionResponse {
            id: completion_id,
            object: "chat.completion".to_string(),
            created,
            model: request.model,
            choices: vec![ChatCompletionChoice {
                index: 0,
                message: ChatMessage {
                    role: "assistant".to_string(),
                    content: answer,
                },
                finish_reason: "stop".to_string(),
            }],
        })
        .into_response()
    }
}

#[cfg(test)]
mod tests {
    use axum::Router;
    use axum::body::to_bytes;
    use axum::routing::post;
    use rig::AgentBuilder;
    use rig::providers::openai::OpenAIConfig;
    use rig::providers::openai::wire::OPENROUTER;

    use super::*;

    #[tokio::test]
    async fn returns_assistant_text_for_json_and_streaming_requests() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        async fn mock_completion(Json(body): Json<serde_json::Value>) -> Response {
            assert_eq!(body["messages"][0]["content"], "status?");
            if body["stream"] == true {
                let chunk = json!({
                    "id": "1", "model": "test", "created": 1, "object": "chat.completion.chunk",
                    "choices": [{
                        "index": 0,
                        "delta": { "role": "assistant", "content": "online" },
                        "finish_reason": "stop",
                    }],
                });
                (
                    [("content-type", "text/event-stream")],
                    format!("data: {chunk}\n\ndata: [DONE]\n\n"),
                )
                    .into_response()
            } else {
                Json(json!({
                    "id": "1", "model": "test", "created": 1, "object": "chat.completion",
                    "choices": [{
                        "index": 0,
                        "message": { "role": "assistant", "content": "online" },
                        "finish_reason": "stop",
                    }],
                }))
                .into_response()
            }
        }
        let router = Router::new().route("/chat/completions", post(mock_completion));
        let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        let model = OpenAIConfig::with_key(&OPENROUTER, "test")
            .with_base_url(url)
            .client()
            .chat("test");
        let agent = Arc::new(AgentBuilder::new(model).build());
        for stream in [false, true] {
            let request = ChatCompletionRequest {
                model: "test".into(),
                stream,
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: "status?".into(),
                }],
            };
            let response =
                handle_chat_completions_request(State(agent.clone()), Json(request)).await;
            let bytes = to_bytes(response.into_body(), 8192).await.unwrap();
            if stream {
                let text = std::str::from_utf8(&bytes).unwrap();
                assert!(text.contains(r#""content":"online""#), "{text}");
                assert!(text.trim_end().ends_with("[DONE]"), "{text}");
            } else {
                let result: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(result["choices"][0]["message"]["content"], "online");
            }
        }
        server.abort();
    }
}
