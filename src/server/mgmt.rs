//! Management API consumed by the web UI and the CLI.

use axum::Router;
use axum::extract::{Path, State};
use axum::response::Json;
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};

use super::AppState;
use super::error::{ApiError, ApiResult};
use crate::backend::LoadOptions;
use crate::model_handler::catalog;
use crate::model_handler::download;

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/status", get(status))
        .route("/models", get(list_models))
        .route("/models/catalog", get(catalog_route))
        .route("/models/pull", get(pull_status).post(pull))
        .route("/models/load", post(load))
        .route("/models/unload", post(unload))
        .route("/models/{id}", axum::routing::delete(delete_model))
}

/// `GET /status` — everything the resource monitor needs in one call.
async fn status(State(state): State<AppState>) -> Json<Value> {
    let system = crate::system::snapshot();
    let backend = state.backend.status().await;
    let model_count = state.registry.read().await.list().len();

    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "system": system,
        "backend": backend,
        // `null` here means llama.cpp is not installed yet; the UI shows a hint.
        "llama_server": state.backend.executable().ok().map(|p| p.display().to_string()),
        "models_dir": state.cfg.models_dir,
        "model_count": model_count,
        "downloads": state.downloads.list(),
    }))
}

/// `GET /models` — installed models with their GGUF-derived metadata.
async fn list_models(State(state): State<AppState>) -> Json<Value> {
    let registry = state.registry.read().await;
    let loaded = state.backend.loaded_model_id().await;
    let models: Vec<Value> = registry
        .list()
        .iter()
        .map(|m| {
            let mut v = serde_json::to_value(m).unwrap_or_else(|_| json!({}));
            if let Some(obj) = v.as_object_mut() {
                obj.insert("loaded".into(), json!(Some(&m.id) == loaded.as_ref()));
            }
            v
        })
        .collect();
    Json(json!({ "models": models, "dir": registry.dir() }))
}

/// `GET /models/catalog` — the curated pull-by-name list.
async fn catalog_route(State(state): State<AppState>) -> Json<Value> {
    let registry = state.registry.read().await;
    let entries: Vec<Value> = catalog::CATALOG
        .iter()
        .map(|e| {
            let installed = registry
                .resolve(e.file.trim_end_matches(".gguf"))
                .is_some();
            let mut v = serde_json::to_value(e).unwrap_or_else(|_| json!({}));
            if let Some(obj) = v.as_object_mut() {
                obj.insert("installed".into(), json!(installed));
            }
            v
        })
        .collect();
    Json(json!({ "catalog": entries }))
}

#[derive(Debug, Deserialize)]
struct PullRequest {
    /// Catalog id or a HuggingFace repo (`owner/name`).
    model: String,
    /// Required when `model` is a bare repo.
    #[serde(default)]
    file: Option<String>,
}

/// `POST /models/pull` — start a download and return immediately; progress is
/// polled from `GET /models/pull`.
async fn pull(
    State(state): State<AppState>,
    Json(req): Json<PullRequest>,
) -> ApiResult<Json<Value>> {
    let spec = download::resolve_spec(&req.model, req.file.as_deref())
        .map_err(|e| ApiError::bad_request(format!("{e:#}")))?;

    if state.downloads.is_active(&spec.file) {
        return Err(ApiError::conflict(format!("{} is already downloading", spec.file)));
    }
    if state.cfg.models_dir.join(&spec.file).exists() {
        return Err(ApiError::conflict(format!("{} is already installed", spec.file)));
    }

    let bg = state.clone();
    let spec_bg = spec.clone();
    tokio::spawn(async move {
        match download::fetch(&bg.client, &spec_bg, &bg.cfg.models_dir, &bg.downloads, |_, _| {}).await {
            Ok(path) => {
                let mut registry = bg.registry.write().await;
                if let Err(err) = registry.add_downloaded(&path, Some(spec_bg.source())) {
                    tracing::error!("registering {}: {err:#}", path.display());
                }
            }
            Err(err) => tracing::error!("pull {} failed: {err:#}", spec_bg.source()),
        }
    });

    Ok(Json(json!({
        "status": "started",
        "repo": spec.repo,
        "file": spec.file,
        "url": spec.url(),
    })))
}

/// `GET /models/pull` — progress for every download this session.
async fn pull_status(State(state): State<AppState>) -> Json<Value> {
    Json(json!({ "downloads": state.downloads.list() }))
}

#[derive(Debug, Deserialize)]
struct LoadRequest {
    model: String,
    #[serde(flatten)]
    options: LoadOptions,
}

/// `POST /models/load` — start (or switch) the backend.
async fn load(
    State(state): State<AppState>,
    Json(req): Json<LoadRequest>,
) -> ApiResult<Json<Value>> {
    let model = state
        .resolve_model(&req.model)
        .await
        .ok_or_else(|| ApiError::not_found(format!("no installed model matches '{}'", req.model)))?;

    let status = state.backend.load(&model, &req.options).await?;
    Ok(Json(serde_json::to_value(status).unwrap_or_else(|_| json!({}))))
}

/// `POST /models/unload` — stop the backend and release its memory.
async fn unload(State(state): State<AppState>) -> ApiResult<Json<Value>> {
    state.backend.unload().await?;
    Ok(Json(json!({ "status": "unloaded" })))
}

/// `DELETE /models/{id}` — remove a GGUF from disk.
async fn delete_model(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<Value>> {
    let model = state
        .resolve_model(&id)
        .await
        .ok_or_else(|| ApiError::not_found(format!("no installed model matches '{id}'")))?;

    if state.backend.loaded_model_id().await.as_deref() == Some(model.id.as_str()) {
        // The file is memory-mapped by the child process; unload first.
        state.backend.unload().await?;
    }

    tokio::fs::remove_file(&model.path)
        .await
        .map_err(|e| ApiError::internal(format!("deleting {}: {e}", model.path.display())))?;
    state.registry.write().await.sync()?;

    Ok(Json(json!({ "status": "deleted", "id": model.id })))
}
