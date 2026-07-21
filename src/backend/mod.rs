//! Lifecycle management for the `llama-server` subprocess.
//!
//! Exactly one backend runs at a time. Loading a different model stops the
//! current process and starts a new one — llama.cpp holds the weights in the
//! child's address space, so this is also how memory is reclaimed.

pub mod guard;
pub mod plan;

use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

use crate::config::Config;
use crate::models::ModelEntry;
use plan::OffloadPlan;

/// Per-load overrides; anything left `None` falls back to the config file.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct LoadOptions {
    pub ctx_size: Option<u32>,
    /// `-ngl`. `None` means auto-detect from free VRAM.
    pub n_gpu_layers: Option<u32>,
    pub threads: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BackendStatus {
    pub running: bool,
    pub model_id: Option<String>,
    pub model_name: Option<String>,
    pub ctx_size: Option<u32>,
    pub offload: Option<OffloadPlan>,
    pub pid: Option<u32>,
    pub uptime_secs: Option<u64>,
    /// Address of the managed llama-server, for debugging.
    pub backend_url: Option<String>,
}

struct Running {
    child: Child,
    model: ModelEntry,
    ctx_size: u32,
    plan: OffloadPlan,
    started_at: Instant,
}

pub struct Backend {
    cfg: Config,
    client: reqwest::Client,
    current: Mutex<Option<Running>>,
}

impl Backend {
    pub fn new(cfg: Config, client: reqwest::Client) -> Self {
        Self { cfg, client, current: Mutex::new(None) }
    }

    /// Locate `llama-server` lazily, so the UI and downloads still work before
    /// llama.cpp is installed — and so installing it mid-session is picked up
    /// without a restart.
    pub fn executable(&self) -> Result<PathBuf> {
        find_llama_server(&self.cfg)
    }

    pub fn base_url(&self) -> String {
        self.cfg.backend_url()
    }

    pub async fn status(&self) -> BackendStatus {
        let guard = self.current.lock().await;
        match guard.as_ref() {
            Some(r) => BackendStatus {
                running: true,
                model_id: Some(r.model.id.clone()),
                model_name: Some(r.model.name.clone()),
                ctx_size: Some(r.ctx_size),
                offload: Some(r.plan.clone()),
                pid: r.child.id(),
                uptime_secs: Some(r.started_at.elapsed().as_secs()),
                backend_url: Some(self.base_url()),
            },
            None => BackendStatus {
                running: false,
                model_id: None,
                model_name: None,
                ctx_size: None,
                offload: None,
                pid: None,
                uptime_secs: None,
                backend_url: None,
            },
        }
    }

    pub async fn loaded_model_id(&self) -> Option<String> {
        self.current.lock().await.as_ref().map(|r| r.model.id.clone())
    }

    /// Start `llama-server` with `model`, replacing any running instance.
    ///
    /// Returns early if the requested model is already loaded with the same
    /// context size, so repeated `/v1/chat/completions` calls are cheap.
    pub async fn load(&self, model: &ModelEntry, opts: &LoadOptions) -> Result<BackendStatus> {
        let free_vram = crate::system::primary_gpu_free_bytes();
        let headroom = self.cfg.backend.vram_headroom_mb * 1024 * 1024;

        // `0` means auto: size the window from the model's trained context and
        // whatever VRAM is going spare.
        let requested = opts.ctx_size.unwrap_or(self.cfg.backend.ctx_size);
        let (ctx_size, ctx_reason) = if requested == 0 {
            plan::auto_ctx(model, free_vram, headroom)
        } else {
            (requested, format!("context {requested} (explicitly configured)"))
        };

        let mut guard = self.current.lock().await;

        if let Some(running) = guard.as_ref()
            && running.model.id == model.id
            && running.ctx_size == ctx_size
        {
            drop(guard);
            return Ok(self.status().await);
        }

        if let Some(mut running) = guard.take() {
            tracing::info!("unloading {}", running.model.id);
            shutdown(&mut running.child).await;
        }

        let manual = opts.n_gpu_layers.or(self.cfg.backend.n_gpu_layers);
        let plan = plan::plan(model, ctx_size, free_vram, headroom, manual);
        tracing::info!("{}: {}, {}", model.id, ctx_reason, plan.reason);

        let exe = self.executable()?;
        // Refuse to start if something already owns the port, so we can never
        // mistake a stranger's health response for our own child's.
        guard::ensure_port_free(&self.cfg.backend.host, self.cfg.backend.port).await?;

        let args = self.build_args(model, ctx_size, plan.n_gpu_layers, opts);
        tracing::debug!("spawning {} {}", exe.display(), args.join(" "));

        let mut cmd = Command::new(&exe);
        cmd.args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        {
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("spawning {}", exe.display()))?;

        // Tie the child's lifetime to ours before anything else can fail.
        guard::tie_to_parent(&child)?;

        let log = Arc::new(Mutex::new(Vec::new()));
        pump_output(&mut child, log.clone());

        if !plan.is_full_offload() && plan.free_vram_bytes.is_some() {
            tracing::warn!(
                "{} does not fit entirely on the GPU; the remaining layers run on the CPU \
                 and generation will be slower",
                model.id
            );
        }

        *guard = Some(Running {
            child,
            model: model.clone(),
            ctx_size,
            plan,
            started_at: Instant::now(),
        });
        drop(guard);

        // Wait for the model to finish loading; a big model off a cold disk can
        // take a couple of minutes.
        match self.await_ready(Duration::from_secs(self.cfg.backend.startup_timeout_secs)).await {
            Ok(()) => {
                tracing::info!("{} ready at {}", model.id, self.base_url());
                Ok(self.status().await)
            }
            Err(err) => {
                let tail = log.lock().await.join("\n");
                // Don't leave a half-dead process holding VRAM.
                if let Some(mut running) = self.current.lock().await.take() {
                    shutdown(&mut running.child).await;
                }
                if tail.is_empty() {
                    Err(err)
                } else {
                    Err(err.context(format!("llama-server output:\n{tail}")))
                }
            }
        }
    }

    pub async fn unload(&self) -> Result<()> {
        let mut guard = self.current.lock().await;
        if let Some(mut running) = guard.take() {
            tracing::info!("unloading {}", running.model.id);
            shutdown(&mut running.child).await;
        }
        Ok(())
    }

    /// Poll the child's `/health` endpoint until it reports ready, the process
    /// exits, or we run out of patience.
    async fn await_ready(&self, timeout: Duration) -> Result<()> {
        let url = format!("{}/health", self.base_url());
        let deadline = Instant::now() + timeout;

        loop {
            {
                let mut guard = self.current.lock().await;
                let Some(running) = guard.as_mut() else {
                    bail!("backend was unloaded while starting");
                };
                if let Some(status) = running.child.try_wait()? {
                    bail!("llama-server exited during startup with {status}");
                }
            }

            if let Ok(resp) = self.client.get(&url).send().await
                && resp.status().is_success()
            {
                return Ok(());
            }

            if Instant::now() >= deadline {
                bail!(
                    "llama-server did not become ready within {}s",
                    timeout.as_secs()
                );
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    fn build_args(
        &self,
        model: &ModelEntry,
        ctx_size: u32,
        n_gpu_layers: u32,
        opts: &LoadOptions,
    ) -> Vec<String> {
        let b = &self.cfg.backend;
        let mut args = vec![
            "--model".into(),
            model.path.display().to_string(),
            "--host".into(),
            b.host.clone(),
            "--port".into(),
            b.port.to_string(),
            "--ctx-size".into(),
            ctx_size.to_string(),
            "--n-gpu-layers".into(),
            n_gpu_layers.to_string(),
            "--parallel".into(),
            b.parallel.max(1).to_string(),
            // We already have the model's own name; llama-server's default
            // alias is the full file path, which looks wrong in API responses.
            "--alias".into(),
            model.id.clone(),
        ];

        if let Some(threads) = opts.threads.or(b.threads) {
            args.push("--threads".into());
            args.push(threads.to_string());
        }
        if b.flash_attn {
            args.push("--flash-attn".into());
            args.push("auto".into());
        }
        args.extend(b.extra_args.iter().cloned());
        args
    }

    /// Forward a request to `llama-server` and hand back the raw response so
    /// the caller can stream it. Used for both SSE and non-streaming replies.
    pub async fn forward(
        &self,
        method: reqwest::Method,
        path: &str,
        body: Option<serde_json::Value>,
    ) -> Result<reqwest::Response> {
        if self.current.lock().await.is_none() {
            bail!("no model is loaded — POST /models/load or pass a model name");
        }
        let url = format!("{}{}", self.base_url(), path);
        let mut req = self.client.request(method, &url);
        if let Some(body) = body {
            req = req.json(&body);
        }
        req.send()
            .await
            .with_context(|| format!("forwarding to {url}"))
    }
}

/// Terminate the child and reap it so its memory is actually released.
async fn shutdown(child: &mut Child) {
    let _ = child.start_kill();
    // `wait` is what frees the OS handle; without it the weights can linger.
    let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
}

/// Drain the child's pipes into the tracing log, keeping the last few lines so
/// a startup failure can be explained to the user.
fn pump_output(child: &mut Child, log: Arc<Mutex<Vec<String>>>) {
    const KEEP_LINES: usize = 40;

    let spawn = |reader: Option<Box<dyn tokio::io::AsyncRead + Unpin + Send>>| {
        let Some(reader) = reader else { return };
        let log = log.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(reader).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::debug!(target: "llama_server", "{line}");
                let mut buf = log.lock().await;
                if buf.len() == KEEP_LINES {
                    buf.remove(0);
                }
                buf.push(line);
            }
        });
    };

    spawn(child.stdout.take().map(|s| Box::new(s) as _));
    spawn(child.stderr.take().map(|s| Box::new(s) as _));
}

/// Locate the `llama-server` executable.
pub fn find_llama_server(cfg: &Config) -> Result<PathBuf> {
    if let Some(path) = &cfg.llama_server_path {
        if path.is_file() {
            return Ok(path.clone());
        }
        bail!(
            "llama_server_path points at {}, which does not exist",
            path.display()
        );
    }

    let exe = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };

    if let Some(found) = which(exe) {
        return Ok(found);
    }
    // Conventional install spots, so a manual llama.cpp unzip just works.
    for dir in candidate_dirs() {
        let candidate = dir.join(exe);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    bail!(
        "could not find `{exe}`.\n\
         Install llama.cpp (https://github.com/ggml-org/llama.cpp/releases), then either\n\
         put it on PATH, drop it next to the llamux binary, or set `llama_server_path`\n\
         in {}.",
        crate::config::default_config_path().display()
    )
}

fn which(exe: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(exe))
        .find(|p| p.is_file())
}

fn candidate_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        dirs.push(parent.to_path_buf());
        dirs.push(parent.join("llama.cpp"));
    }
    if let Some(data) = dirs::data_dir() {
        dirs.push(data.join("llamux").join("llama.cpp"));
    }
    if let Some(home) = dirs::home_dir() {
        dirs.push(home.join("llama.cpp"));
        dirs.push(home.join(".local").join("bin"));
    }
    dirs
}

/// Where a user should unzip a llama.cpp release for auto-discovery.
pub fn preferred_install_dir() -> PathBuf {
    dirs::data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("llamux")
        .join("llama.cpp")
}
