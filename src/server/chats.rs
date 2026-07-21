//! Conversation history API.

use axum::Router;
use axum::extract::{Path, State};
use axum::response::Json;
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};

use super::AppState;
use super::error::{ApiError, ApiResult};

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/chats", get(list).post(create))
        .route("/chats/{id}", get(messages).patch(rename).delete(delete_chat))
        .route("/chats/{id}/messages", post(append))
}

/// `GET /chats` — conversations, most recently used first.
async fn list(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    Ok(Json(json!({ "chats": state.chats.list()? })))
}

#[derive(Debug, Deserialize)]
struct CreateRequest {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

/// `POST /chats` — start a conversation. Untitled ones name themselves from
/// the first message.
async fn create(
    State(state): State<AppState>,
    Json(req): Json<CreateRequest>,
) -> ApiResult<Json<Value>> {
    let title = req.title.unwrap_or_else(|| "New chat".to_string());
    let chat = state.chats.create(&title, req.model.as_deref())?;
    Ok(Json(serde_json::to_value(chat).unwrap_or_else(|_| json!({}))))
}

/// `GET /chats/{id}` — every message in a conversation, in order.
async fn messages(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> ApiResult<Json<Value>> {
    if !state.chats.exists(id)? {
        return Err(ApiError::not_found(format!("no conversation {id}")));
    }
    Ok(Json(json!({ "id": id, "messages": state.chats.messages(id)? })))
}

#[derive(Debug, Deserialize)]
struct AppendRequest {
    role: String,
    content: String,
    /// Model that produced this turn, recorded on the conversation.
    #[serde(default)]
    model: Option<String>,
}

/// `POST /chats/{id}/messages` — append one turn.
///
/// Clients call this after a turn completes rather than llamux recording it
/// mid-stream, which keeps the completions proxy a pure byte pipe.
async fn append(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(req): Json<AppendRequest>,
) -> ApiResult<Json<Value>> {
    if !matches!(req.role.as_str(), "user" | "assistant" | "system") {
        return Err(ApiError::bad_request(format!(
            "role must be user, assistant or system, not '{}'",
            req.role
        )));
    }
    if !state.chats.exists(id)? {
        return Err(ApiError::not_found(format!("no conversation {id}")));
    }
    let message_id = state.chats.append(id, &req.role, &req.content)?;
    if let Some(model) = req.model.as_deref() {
        state.chats.set_model(id, model)?;
    }
    Ok(Json(json!({ "id": message_id })))
}

#[derive(Debug, Deserialize)]
struct RenameRequest {
    title: String,
}

/// `PATCH /chats/{id}` — rename. A manual title is never overwritten later.
async fn rename(
    State(state): State<AppState>,
    Path(id): Path<i64>,
    Json(req): Json<RenameRequest>,
) -> ApiResult<Json<Value>> {
    if !state.chats.rename(id, &req.title)? {
        return Err(ApiError::not_found(format!("no conversation {id}")));
    }
    Ok(Json(json!({ "status": "renamed", "title": req.title })))
}

/// `DELETE /chats/{id}` — remove a conversation and its messages.
async fn delete_chat(
    State(state): State<AppState>,
    Path(id): Path<i64>,
) -> ApiResult<Json<Value>> {
    if !state.chats.delete(id)? {
        return Err(ApiError::not_found(format!("no conversation {id}")));
    }
    Ok(Json(json!({ "status": "deleted", "id": id })))
}
