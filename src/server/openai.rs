//! OpenAI-compatible surface.
//!
//! We do not reimplement chat formatting: requests are forwarded to
//! `llama-server`, which applies the chat template embedded in the GGUF. That
//! is what lets one code path serve Qwen, Llama, Gemma, DeepSeek, Mistral and
//! Phi correctly — each family's prompt format travels with its weights.

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{Value, json};

use super::error::{ApiError, ApiResult};
use super::AppState;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/embeddings", post(embeddings))
}

/// `GET /v1/models` — installed models in OpenAI's list shape.
async fn list_models(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    let registry = state.registry.read().await;
    let data: Vec<Value> = registry
        .list()
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "object": "model",
                "created": m.added_at,
                "owned_by": m.family,
            })
        })
        .collect();
    Ok(Json(json!({ "object": "list", "data": data })))
}

async fn chat_completions(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> ApiResult<Response> {
    proxy(state, "/v1/chat/completions", body).await
}

async fn completions(State(state): State<AppState>, Json(body): Json<Value>) -> ApiResult<Response> {
    proxy(state, "/v1/completions", body).await
}

async fn embeddings(State(state): State<AppState>, Json(body): Json<Value>) -> ApiResult<Response> {
    proxy(state, "/v1/embeddings", body).await
}

/// Ensure the requested model is loaded, then stream the backend's response
/// straight through. SSE frames are passed along byte-for-byte so token
/// streaming works with any OpenAI client.
async fn proxy(state: AppState, path: &str, body: Value) -> ApiResult<Response> {
    if let Some(requested) = body.get("model").and_then(Value::as_str) {
        state.ensure_loaded(requested).await?;
    } else if state.backend.loaded_model_id().await.is_none() {
        return Err(ApiError::bad_request(
            "no model loaded and no \"model\" field in the request",
        ));
    }

    let streaming = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let upstream = state
        .backend
        .forward(reqwest::Method::POST, path, Some(body))
        .await?;

    let status = StatusCode::from_u16(upstream.status().as_u16())
        .unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

    let mut headers = HeaderMap::new();
    let content_type = upstream
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or(if streaming { "text/event-stream" } else { "application/json" })
        .to_string();
    if let Ok(value) = content_type.parse() {
        headers.insert(header::CONTENT_TYPE, value);
    }
    if streaming {
        // Keep intermediaries (and the browser) from buffering the token stream.
        headers.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
        headers.insert("x-accel-buffering", "no".parse().unwrap());
    }

    let stream = upstream.bytes_stream();
    Ok((status, headers, Body::from_stream(stream)).into_response())
}
