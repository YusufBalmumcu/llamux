//! Command-line interface.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use futures_util::StreamExt;
use serde_json::{Value, json};

use crate::backend::{self, Backend, LoadOptions};
use crate::chat::{ChatStore, export};
use crate::config::Config;
use crate::model_handler::download;
use crate::model_handler::{Registry, catalog};
use crate::server::AppState;
use crate::system::human_bytes;

#[derive(Parser, Debug)]
#[command(
    name = "llamux",
    version,
    about = "Local LLM runtime: llama.cpp behind an OpenAI-compatible API",
    long_about = None
)]
pub struct Cli {
    /// Path to config.toml (defaults to one beside the llamux binary).
    #[arg(long, global = true, value_name = "PATH")]
    pub config: Option<PathBuf>,

    /// Increase log verbosity (repeatable).
    #[arg(short, long, global = true, action = clap::ArgAction::Count)]
    pub verbose: u8,

    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Start the API server and web UI (default).
    Serve {
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        host: Option<String>,
        /// Load this model at startup instead of waiting for a request.
        #[arg(short, long, value_name = "MODEL")]
        model: Option<String>,
        /// Context window in tokens. Omit to size it from the model and VRAM.
        #[arg(long, value_name = "N")]
        ctx_size: Option<u32>,
        /// Don't open the web UI in a browser.
        #[arg(long)]
        no_browser: bool,
    },
    /// Download a model by catalog name or HuggingFace repo.
    Pull {
        /// Catalog id (`qwen2.5-7b-instruct`) or repo (`owner/Name-GGUF`).
        model: String,
        /// GGUF filename; required for repos not in the catalog.
        #[arg(long)]
        file: Option<String>,
    },
    /// List installed models.
    #[command(alias = "ls")]
    List,
    /// Show the curated model catalog.
    Catalog {
        /// Filter by family or id.
        filter: Option<String>,
    },
    /// Stream a completion to the console (one-shot, or interactive if no prompt).
    Run {
        #[arg(short, long, value_name = "MODEL")]
        model: String,
        /// Prompt. Omit for an interactive session.
        prompt: Vec<String>,
        /// Context size for this run.
        #[arg(long)]
        ctx_size: Option<u32>,
        /// Override GPU layer offload.
        #[arg(long, value_name = "N")]
        ngl: Option<u32>,
    },
    /// Export stored conversations as JSONL fine-tuning data.
    Export {
        /// Output file.
        #[arg(short, long, default_value = "training-data.jsonl")]
        out: PathBuf,
        /// Skip conversations with fewer than this many user/assistant pairs.
        #[arg(long, default_value_t = 2)]
        min_turns: usize,
    },
    /// Show detected hardware, config paths, and backend state.
    Status,
    /// Delete an installed model.
    Rm { model: String },
    /// Check that llama-server and the models directory are usable.
    Doctor,
    /// Set up the install folder: write config.toml and create models/.
    Init {
        /// Overwrite an existing config.
        #[arg(long)]
        force: bool,
    },
}

pub async fn run(cli: Cli) -> Result<()> {
    let mut cfg = Config::load(cli.config.as_deref())?;

    match cli.command.unwrap_or(Command::Serve {
        port: None,
        host: None,
        model: None,
        ctx_size: None,
        no_browser: false,
    }) {
        Command::Serve { port, host, model, ctx_size, no_browser } => {
            if let Some(p) = port {
                cfg.port = p;
            }
            if let Some(h) = host {
                cfg.host = h;
            }
            if let Some(n) = ctx_size {
                cfg.backend.ctx_size = n;
            }
            if no_browser {
                cfg.open_browser = false;
            }
            serve(cfg, model).await
        }
        Command::Pull { model, file } => pull(cfg, &model, file.as_deref()).await,
        Command::List => list(cfg),
        Command::Catalog { filter } => {
            show_catalog(filter.as_deref());
            Ok(())
        }
        Command::Run { model, prompt, ctx_size, ngl } => {
            run_completion(cfg, &model, prompt.join(" "), ctx_size, ngl).await
        }
        Command::Export { out, min_turns } => export_training_data(&out, min_turns),
        Command::Status => status(cfg).await,
        Command::Rm { model } => remove(cfg, &model),
        Command::Doctor => doctor(cfg),
        Command::Init { force } => init(cli.config.as_deref(), force),
    }
}

fn http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(concat!("llamux/", env!("CARGO_PKG_VERSION")))
        // Generation can legitimately take minutes; only the connect phase
        // should time out.
        .connect_timeout(std::time::Duration::from_secs(20))
        .build()
        .context("building HTTP client")
}

/// Build the shared application state used by both `serve` and `run`.
fn build_state(cfg: Config) -> Result<AppState> {
    cfg.ensure_models_dir()?;
    let client = http_client()?;
    let registry = Registry::open(&cfg.models_dir)?;
    let chats = ChatStore::open(&crate::config::root().join("chats.db"))?;
    let backend = Arc::new(Backend::new(cfg.clone(), client.clone()));
    Ok(AppState::new(cfg, backend, registry, chats, client))
}

async fn serve(cfg: Config, preload: Option<String>) -> Result<()> {
    let open_browser = cfg.open_browser;
    let url = format!("http://{}:{}", cfg.host, cfg.port);
    let state = build_state(cfg)?;

    {
        let registry = state.registry.read().await;
        if registry.is_empty() {
            println!(
                "No models installed yet. Try:  llamux pull llama-3.2-3b-instruct\n\
                 (see `llamux catalog` for the full list)"
            );
        }
    }

    if let Some(name) = preload {
        let model = state
            .resolve_model(&name)
            .await
            .with_context(|| format!("no installed model matches '{name}'"))?;
        println!("Loading {}...", model.id);
        state.backend.load(&model, &LoadOptions::default()).await?;
    }

    println!("llamux ready:");
    println!("  web UI          {url}");
    println!("  OpenAI endpoint {url}/v1");
    println!("  models dir      {}", state.cfg.models_dir.display());
    if let Err(err) = state.backend.executable() {
        println!("\nwarning: {err}");
        println!("The UI and downloads work, but no model can be loaded until this is fixed.");
    }

    if open_browser {
        open_in_browser(&url);
    }
    crate::server::serve(state).await
}

async fn pull(cfg: Config, model: &str, file: Option<&str>) -> Result<()> {
    cfg.ensure_models_dir()?;
    let spec = download::resolve_spec(model, file)?;
    let dest = cfg.models_dir.join(&spec.file);

    if dest.exists() {
        println!("{} is already installed at {}", spec.file, dest.display());
        return Ok(());
    }

    println!("Pulling {} from {}", spec.file, spec.repo);
    let client = http_client()?;
    let downloads = download::Downloads::default();

    let mut last_line_len = 0usize;
    let path = download::fetch(&client, &spec, &cfg.models_dir, &downloads, |done, total| {
        let line = match total {
            Some(total) if total > 0 => {
                let pct = done as f64 / total as f64 * 100.0;
                format!(
                    "  {:>5.1}%  {} / {}",
                    pct,
                    human_bytes(done),
                    human_bytes(total)
                )
            }
            _ => format!("  {}", human_bytes(done)),
        };
        // Pad so a shrinking line doesn't leave stale characters behind.
        print!("\r{line:<width$}", width = last_line_len.max(line.len()));
        last_line_len = line.len();
        let _ = std::io::stdout().flush();
    })
    .await?;
    println!();

    let mut registry = Registry::open(&cfg.models_dir)?;
    let entry = registry.add_downloaded(&path, Some(spec.source()))?;

    println!("Installed {} ({})", entry.id, human_bytes(entry.size_bytes));
    // Plain ASCII: the Windows console is not reliably UTF-8.
    println!(
        "  family {} | quant {} | {} layers | ctx {} | template {}",
        entry.family, entry.quant, entry.block_count, entry.context_length, entry.chat_template
    );
    println!("\nRun it:  llamux run -m {} \"hello\"", entry.id);
    Ok(())
}

fn list(cfg: Config) -> Result<()> {
    let registry = Registry::open(&cfg.models_dir)?;
    let models = registry.list();

    if models.is_empty() {
        println!("No models in {}", cfg.models_dir.display());
        println!("Pull one with:  llamux pull llama-3.2-3b-instruct");
        return Ok(());
    }

    println!("{:<44} {:<12} {:<10} {:>9} {:>7}", "ID", "FAMILY", "QUANT", "SIZE", "LAYERS");
    for m in models {
        println!(
            "{:<44} {:<12} {:<10} {:>9} {:>7}",
            truncate(&m.id, 44),
            truncate(&m.family, 12),
            truncate(&m.quant, 10),
            human_bytes(m.size_bytes),
            m.block_count
        );
    }
    println!("\n{}", cfg.models_dir.display());
    Ok(())
}

fn show_catalog(filter: Option<&str>) {
    let needle = filter.map(str::to_ascii_lowercase);
    let mut family = "";

    for entry in catalog::CATALOG {
        if let Some(n) = &needle
            && !entry.id.to_ascii_lowercase().contains(n.as_str())
            && !entry.family.to_ascii_lowercase().contains(n.as_str())
        {
            continue;
        }
        if entry.family != family {
            family = entry.family;
            println!("\n{family}");
        }
        println!(
            "  {:<30} {:>6.1} GB  {}",
            entry.id, entry.approx_size_gb, entry.description
        );
    }
    println!("\nPull with:  llamux pull <id>");
    println!("Any other GGUF:  llamux pull <hf-repo> --file <name.gguf>");
}

/// Stream a completion to the console.
///
/// If a `llamux serve` is already running we talk to it; only one process can
/// own the backend port, and a second copy of the same weights would be a
/// waste of VRAM anyway. Otherwise we boot the orchestrator on an ephemeral
/// port and go through our own HTTP API — the same path an OpenAI client hits.
async fn run_completion(
    cfg: Config,
    model: &str,
    prompt: String,
    ctx_size: Option<u32>,
    ngl: Option<u32>,
) -> Result<()> {
    let client = http_client()?;

    if let Some(base) = running_server(&client, &cfg).await {
        eprintln!("Using the llamux already running at {base}\n");
        if ctx_size.is_some() || ngl.is_some() {
            eprintln!(
                "note: --ctx-size and --ngl are ignored when attaching to a running \
                 server; use POST /models/load to change them\n"
            );
        }
        // The server resolves the model name and loads it on demand.
        return chat_loop(&client, &format!("{base}/v1/chat/completions"), model, prompt).await;
    }

    let state = build_state(cfg)?;

    let entry = state
        .resolve_model(model)
        .await
        .with_context(|| format!("no installed model matches '{model}'"))?;

    // Port 0 so this never collides with a `llamux serve` already running.
    let listener = crate::server::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    let server_state = state.clone();
    let server = tokio::spawn(async move { crate::server::serve_on(listener, server_state).await });

    eprintln!("Loading {} ({})...", entry.id, human_bytes(entry.size_bytes));
    let status = state
        .backend
        .load(&entry, &LoadOptions { ctx_size, n_gpu_layers: ngl, threads: None })
        .await?;
    if let Some(plan) = &status.offload {
        eprintln!("{}", plan.reason);
    }
    eprintln!("Orchestrator on http://{addr}\n");

    let url = format!("http://{addr}/v1/chat/completions");
    let result = chat_loop(&client, &url, &entry.id, prompt).await;

    state.backend.unload().await?;
    server.abort();
    result
}

/// Detect a `llamux serve` already listening on the configured address.
async fn running_server(client: &reqwest::Client, cfg: &Config) -> Option<String> {
    let base = format!("http://{}:{}", cfg.host, cfg.port);
    let resp = client
        .get(format!("{base}/status"))
        .timeout(std::time::Duration::from_millis(1500))
        .send()
        .await
        .ok()?;
    // Confirm it is actually llamux and not something else on the port.
    let body: Value = resp.json().await.ok()?;
    body.get("version").is_some().then_some(base)
}

/// One-shot or interactive chat against an orchestrator endpoint.
async fn chat_loop(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    prompt: String,
) -> Result<()> {
    let interactive = prompt.trim().is_empty();
    let mut history: Vec<Value> = Vec::new();

    if interactive {
        eprintln!("Interactive mode — Ctrl-C or an empty line to quit.\n");
    }

    loop {
        let turn = if interactive {
            print!("> ");
            std::io::stdout().flush()?;
            let mut line = String::new();
            if std::io::stdin().read_line(&mut line)? == 0 || line.trim().is_empty() {
                break;
            }
            line.trim().to_string()
        } else {
            prompt.clone()
        };

        history.push(json!({ "role": "user", "content": turn }));
        let reply = stream_chat(client, url, model, &history).await?;
        history.push(json!({ "role": "assistant", "content": reply }));

        if !interactive {
            break;
        }
        println!();
    }
    Ok(())
}

/// Consume an SSE stream from our own endpoint and print deltas as they land.
async fn stream_chat(
    client: &reqwest::Client,
    url: &str,
    model: &str,
    messages: &[Value],
) -> Result<String> {
    let resp = client
        .post(url)
        .json(&json!({ "model": model, "messages": messages, "stream": true }))
        .send()
        .await
        .context("calling the orchestrator")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        bail!("orchestrator returned {status}: {body}");
    }

    let mut stream = resp.bytes_stream();
    let mut buffer = String::new();
    let mut answer = String::new();
    let mut stdout = std::io::stdout();

    while let Some(chunk) = stream.next().await {
        buffer.push_str(&String::from_utf8_lossy(&chunk?));

        // SSE events are separated by a blank line.
        while let Some(split) = buffer.find("\n\n") {
            let event: String = buffer.drain(..split + 2).collect();
            for line in event.lines() {
                let Some(data) = line.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    println!();
                    return Ok(answer);
                }
                let Ok(value) = serde_json::from_str::<Value>(data) else { continue };
                if let Some(delta) = value["choices"][0]["delta"]["content"].as_str() {
                    print!("{delta}");
                    stdout.flush()?;
                    answer.push_str(delta);
                }
            }
        }
    }

    println!();
    Ok(answer)
}

fn export_training_data(out: &std::path::Path, min_turns: usize) -> Result<()> {
    let store = ChatStore::open(&crate::config::root().join("chats.db"))?;
    let (chats, messages) = store.stats()?;
    if chats == 0 {
        bail!("no conversations stored yet — chat in the web UI first");
    }
    println!("{chats} conversation(s), {messages} message(s) stored");

    let summary = export::to_jsonl(&store, out, min_turns)?;
    print!("{}", export::next_steps(out, &summary));
    Ok(())
}

async fn status(cfg: Config) -> Result<()> {
    let snapshot = crate::system::snapshot();
    let registry = Registry::open(&cfg.models_dir)?;

    println!("llamux {}", env!("CARGO_PKG_VERSION"));
    println!("  os            {}", snapshot.os);
    println!("  cpu cores     {}", snapshot.cpu_cores);
    println!(
        "  ram           {} free of {}",
        human_bytes(snapshot.memory.available_bytes),
        human_bytes(snapshot.memory.total_bytes)
    );
    if snapshot.gpus.is_empty() {
        println!("  gpu           none detected (CPU inference)");
    }
    for gpu in &snapshot.gpus {
        match gpu.free_vram_bytes {
            Some(free) => println!(
                "  gpu           {} — {} free of {}",
                gpu.name,
                human_bytes(free),
                human_bytes(gpu.total_vram_bytes)
            ),
            None => println!(
                "  gpu           {} — {} total (live usage unavailable)",
                gpu.name,
                human_bytes(gpu.total_vram_bytes)
            ),
        }
    }
    println!("  models        {} in {}", registry.list().len(), cfg.models_dir.display());
    println!("  install       {}", crate::config::root().display());
    match cfg.source() {
        Some(path) => println!("  config        {}", path.display()),
        None => println!(
            "  config        none yet, using defaults (llamux init writes {})",
            crate::config::default_config_path().display()
        ),
    }

    match backend::find_llama_server(&cfg) {
        Ok(path) => println!("  llama-server  {}", path.display()),
        Err(err) => println!("  llama-server  NOT FOUND ({err})"),
    }

    // Report on a running instance, if any.
    let client = http_client()?;
    let url = format!("http://{}:{}/status", cfg.host, cfg.port);
    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            let body: Value = resp.json().await.unwrap_or(Value::Null);
            match body["backend"]["model_id"].as_str() {
                Some(id) => println!("  server        running, {id} loaded"),
                None => println!("  server        running, no model loaded"),
            }
        }
        _ => println!("  server        not running"),
    }
    Ok(())
}

fn remove(cfg: Config, model: &str) -> Result<()> {
    let mut registry = Registry::open(&cfg.models_dir)?;
    let entry = registry
        .resolve(model)
        .with_context(|| format!("no installed model matches '{model}'"))?
        .clone();

    std::fs::remove_file(&entry.path)
        .with_context(|| format!("deleting {}", entry.path.display()))?;
    registry.sync()?;
    println!("Removed {} ({})", entry.id, human_bytes(entry.size_bytes));
    Ok(())
}

fn doctor(cfg: Config) -> Result<()> {
    let mut problems = 0;

    println!("ok    install folder: {}", crate::config::root().display());
    match cfg.source() {
        Some(path) => println!("ok    config: {}", path.display()),
        None => println!("warn  no config.toml yet — run `llamux init`"),
    }

    match backend::find_llama_server(&cfg) {
        Ok(path) => println!("ok    llama-server: {}", path.display()),
        Err(err) => {
            problems += 1;
            println!("FAIL  {err}");
            println!(
                "      Unzip a llama.cpp release into {} and re-run.",
                backend::preferred_install_dir().display()
            );
        }
    }

    match cfg.ensure_models_dir() {
        Ok(()) => println!("ok    models dir: {}", cfg.models_dir.display()),
        Err(err) => {
            problems += 1;
            println!("FAIL  models dir: {err:#}");
        }
    }

    let gpus = crate::system::gpus();
    if gpus.is_empty() {
        println!("warn  no GPU detected — inference will run on the CPU");
    } else {
        for gpu in gpus {
            println!("ok    gpu: {} ({})", gpu.name, human_bytes(gpu.total_vram_bytes));
        }
    }

    let registry = Registry::open(&cfg.models_dir)?;
    if registry.is_empty() {
        println!("warn  no models installed — try `llamux pull llama-3.2-3b-instruct`");
    } else {
        println!("ok    {} model(s) installed", registry.list().len());
    }

    if problems > 0 {
        bail!("{problems} problem(s) found");
    }
    println!("\nAll good.");
    Ok(())
}

fn init(path: Option<&std::path::Path>, force: bool) -> Result<()> {
    // Always write defaults rather than the loaded config: an install folder is
    // meant to be copyable, so it should not inherit absolute paths or tuning
    // from whatever happens to be configured right now.
    let mut cfg = Config::default();
    // Relative, so the folder resolves wherever it ends up. `Config::load`
    // anchors relative paths to the config file.
    cfg.models_dir = PathBuf::from("models");

    let target =
        path.map(|p| p.to_path_buf()).unwrap_or_else(crate::config::default_config_path);
    if target.exists() && !force {
        bail!("{} already exists (use --force to overwrite)", target.display());
    }
    let written = cfg.save(Some(&target))?;
    let root = written.parent().unwrap_or(std::path::Path::new("."));
    std::fs::create_dir_all(root.join("models"))?;

    println!("Install folder ready at {}\n", root.display());
    println!("  llamux.exe");
    println!("  config.toml");
    println!("  models\\           <- .gguf files go here");
    println!("  llama.cpp\\        <- unzip a llama.cpp release here");
    println!(
        "\nGet llama.cpp from https://github.com/ggml-org/llama.cpp/releases\n\
         The vulkan build travels best: it runs on NVIDIA, AMD and Intel GPUs\n\
         with only the graphics driver, and needs no CUDA toolkit."
    );
    println!("\nThen: llamux pull llama-3.2-3b-instruct");
    Ok(())
}

/// Best-effort browser launch; failure here is never fatal.
fn open_in_browser(url: &str) {
    #[cfg(windows)]
    let result = crate::system::new_command("cmd").args(["/C", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let result = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let result = std::process::Command::new("xdg-open").arg(url).spawn();

    if let Err(err) = result {
        tracing::debug!("could not open browser: {err}");
    }
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max.saturating_sub(1)).collect();
    format!("{head}…")
}
