//! HTTP surface: OpenAI-compatible inference, management API, and the web UI.

pub mod chats;
pub mod error;
pub mod mgmt;
pub mod openai;

use std::sync::Arc;

use anyhow::Result;
use axum::Router;
use axum::http::{StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::get;
use tokio::sync::RwLock;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::backend::{Backend, LoadOptions};
use crate::chat::ChatStore;
use crate::config::Config;
use crate::model_handler::download::Downloads;
use crate::model_handler::{ModelEntry, Registry};
use error::{ApiError, ApiResult};

#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<Config>,
    pub backend: Arc<Backend>,
    pub registry: Arc<RwLock<Registry>>,
    pub downloads: Downloads,
    pub chats: Arc<ChatStore>,
    pub client: reqwest::Client,
}

impl AppState {
    pub fn new(
        cfg: Config,
        backend: Arc<Backend>,
        registry: Registry,
        chats: ChatStore,
        client: reqwest::Client,
    ) -> Self {
        Self {
            cfg: Arc::new(cfg),
            backend,
            registry: Arc::new(RwLock::new(registry)),
            downloads: Downloads::default(),
            chats: Arc::new(chats),
            client,
        }
    }

    pub async fn resolve_model(&self, needle: &str) -> Option<ModelEntry> {
        self.registry.read().await.resolve(needle).cloned()
    }

    /// Load `needle` if it is not already the running model. This is what makes
    /// `"model": "..."` in an OpenAI request switch models transparently.
    pub async fn ensure_loaded(&self, needle: &str) -> ApiResult<()> {
        if self.backend.loaded_model_id().await.as_deref() == Some(needle) {
            return Ok(());
        }
        let model = self.resolve_model(needle).await.ok_or_else(|| {
            ApiError::not_found(format!(
                "model '{needle}' is not installed — pull it first (`llamux pull {needle}`)"
            ))
        })?;
        if self.backend.loaded_model_id().await.as_deref() == Some(model.id.as_str()) {
            return Ok(());
        }
        self.backend.load(&model, &LoadOptions::default()).await?;
        Ok(())
    }
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .merge(openai::routes())
        .merge(mgmt::routes())
        .merge(chats::routes())
        .merge(ui_routes())
        // The UI is same-origin, but permissive CORS lets other local tools
        // (and browser-based OpenAI clients) talk to the API too.
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

// ---- Embedded web UI -------------------------------------------------------
//
// Assets are compiled into the binary: one file to ship, and nothing to read
// from disk at runtime.

const INDEX_HTML: &str = include_str!("../../web/index.html");
const APP_CSS: &str = include_str!("../../web/app.css");
const APP_JS: &str = include_str!("../../web/app.js");

fn ui_routes() -> Router<AppState> {
    Router::new()
        .route("/", get(|| async { Html(INDEX_HTML) }))
        .route("/app.css", get(|| async { asset("text/css; charset=utf-8", APP_CSS) }))
        .route("/app.js", get(|| async { asset("text/javascript; charset=utf-8", APP_JS) }))
        .route("/health", get(|| async { StatusCode::OK }))
}

fn asset(content_type: &'static str, body: &'static str) -> Response {
    ([(header::CONTENT_TYPE, content_type)], body).into_response()
}

/// Bind the configured address, with a clearer message than "address in use".
pub async fn bind(addr: &str) -> Result<tokio::net::TcpListener> {
    tokio::net::TcpListener::bind(addr).await.map_err(|e| {
        anyhow::anyhow!("cannot bind {addr}: {e} — is another llamux already running?")
    })
}

/// Bind and serve until Ctrl-C, then shut the backend down cleanly.
pub async fn serve(state: AppState) -> Result<()> {
    let listener = bind(&state.cfg.listen_addr()).await?;
    serve_on(listener, state).await
}

/// Serve on an already-bound listener. Split out so `llamux run` can take an
/// ephemeral port and still exercise the real HTTP path.
pub async fn serve_on(listener: tokio::net::TcpListener, state: AppState) -> Result<()> {
    let backend = state.backend.clone();
    let app = router(state);

    tracing::info!("llamux listening on http://{}", listener.local_addr()?);
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            tracing::info!("shutting down");
        })
        .await?;

    // Don't leave an orphaned llama-server holding several GB of VRAM.
    backend.unload().await?;
    Ok(())
}
