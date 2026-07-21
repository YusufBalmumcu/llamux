//! TOML configuration: load, defaults, and on-disk locations.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Where GGUF files and the model registry live.
    pub models_dir: PathBuf,
    /// Address the orchestrator (API + web UI) binds to.
    pub host: String,
    pub port: u16,
    /// Path to `llama-server`. When absent we look on `PATH` and in a few
    /// conventional install locations.
    pub llama_server_path: Option<PathBuf>,
    /// Open the web UI in the default browser when `llamux serve` starts.
    pub open_browser: bool,
    pub backend: BackendConfig,

    /// Path this config was loaded from. Not part of the file itself.
    #[serde(skip)]
    source: Option<PathBuf>,
}

/// Join `path` onto `base` unless it is already absolute.
fn resolve_against(base: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() { path.to_path_buf() } else { base.join(path) }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BackendConfig {
    /// Loopback address the managed `llama-server` listens on. This is an
    /// implementation detail; clients always talk to the orchestrator.
    pub host: String,
    pub port: u16,
    /// Context window in tokens. `0` (the default) sizes it automatically from
    /// the model's trained context and free VRAM.
    pub ctx_size: u32,
    /// Layers to offload to the GPU. `None` means auto-detect from free VRAM.
    pub n_gpu_layers: Option<u32>,
    /// CPU threads for inference. `None` lets llama.cpp decide.
    pub threads: Option<u32>,
    /// Parallel request slots.
    pub parallel: u32,
    pub flash_attn: bool,
    /// Keep this much VRAM free for the desktop compositor and KV cache growth.
    pub vram_headroom_mb: u64,
    /// How long to wait for `llama-server` to report healthy before giving up.
    pub startup_timeout_secs: u64,
    /// Verbatim extra flags appended to the `llama-server` command line.
    pub extra_args: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            models_dir: default_models_dir(),
            host: "127.0.0.1".to_string(),
            port: 8080,
            llama_server_path: None,
            open_browser: true,
            backend: BackendConfig::default(),
            source: None,
        }
    }
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8081,
            ctx_size: 0,
            n_gpu_layers: None,
            threads: None,
            parallel: 1,
            flash_attn: true,
            vram_headroom_mb: 1024,
            startup_timeout_secs: 180,
            extra_args: Vec::new(),
        }
    }
}

impl Config {
    /// Read the config file, falling back to defaults when it does not exist.
    pub fn load(path: Option<&Path>) -> Result<Self> {
        let path = match path {
            Some(p) => p.to_path_buf(),
            None => default_config_path(),
        };
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("reading config at {}", path.display()))?;
        let mut cfg: Self = toml::from_str(&text)
            .with_context(|| format!("parsing config at {}", path.display()))?;

        // Relative paths are relative to the config file, not the working
        // directory — otherwise a portable install would resolve `models`
        // differently depending on where it was launched from.
        if let Some(base) = path.parent() {
            cfg.models_dir = resolve_against(base, &cfg.models_dir);
            cfg.llama_server_path = cfg
                .llama_server_path
                .as_deref()
                .map(|p| resolve_against(base, p));
        }
        cfg.source = Some(path);
        Ok(cfg)
    }

    /// Where this config was read from, if it came from a file.
    pub fn source(&self) -> Option<&Path> {
        self.source.as_deref()
    }

    /// Write the config out, creating parent directories as needed.
    pub fn save(&self, path: Option<&Path>) -> Result<PathBuf> {
        let path = match path {
            Some(p) => p.to_path_buf(),
            None => default_config_path(),
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let text = toml::to_string_pretty(self)?;
        std::fs::write(&path, text)
            .with_context(|| format!("writing config to {}", path.display()))?;
        Ok(path)
    }

    /// Base URL of the managed `llama-server` instance.
    pub fn backend_url(&self) -> String {
        format!("http://{}:{}", self.backend.host, self.backend.port)
    }

    pub fn listen_addr(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    pub fn ensure_models_dir(&self) -> Result<()> {
        std::fs::create_dir_all(&self.models_dir).with_context(|| {
            format!("creating models dir {}", self.models_dir.display())
        })
    }
}

/// Root of the install: the directory holding the llamux binary.
///
/// llamux is portable only. Config, models and llama.cpp all live beside the
/// executable, so the whole install is one folder you can copy to another
/// machine or a USB stick. Nothing is written to the user profile, and there is
/// no hidden state to explain when something behaves unexpectedly.
///
/// Falls back to the working directory in the rare case the executable's own
/// path cannot be determined.
pub fn root() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

pub fn default_config_path() -> PathBuf {
    root().join("config.toml")
}

pub fn default_models_dir() -> PathBuf {
    root().join("models")
}
