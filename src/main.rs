//! llamux — a local LLM runtime.
//!
//! The orchestrator owns the HTTP surface (OpenAI-compatible inference plus a
//! management API and web UI) and supervises `llama.cpp`'s `llama-server` as
//! the inference backend. Keeping inference in a child process means model
//! weights never live in our address space, and unloading a model is a process
//! exit rather than a hope that an allocator returns memory to the OS.

mod backend;
mod chat;
mod cli;
mod config;
mod model_handler;
mod server;
mod system;

use anyhow::Result;
use clap::Parser;
use tracing_subscriber::EnvFilter;

fn main() -> Result<()> {
    let cli = cli::Cli::parse();
    init_tracing(cli.verbose);
    install_crypto_provider();

    // We forward bytes rather than compute, so a small pool is plenty. Keeping
    // the idle footprint down leaves RAM for model weights.
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?
        .block_on(cli::run(cli))
}

fn init_tracing(verbosity: u8) {
    let default = match verbosity {
        0 => "llamux=info,tower_http=warn",
        1 => "llamux=debug,tower_http=info",
        _ => "llamux=trace,tower_http=debug",
    };
    let filter =
        EnvFilter::try_from_env("LLAMUX_LOG").unwrap_or_else(|_| EnvFilter::new(default));

    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .compact()
        .init();
}

/// rustls needs a process-wide crypto provider before the first TLS handshake.
/// We link `ring` rather than `aws-lc-rs` so the build needs no cmake or NASM.
fn install_crypto_provider() {
    if rustls::crypto::ring::default_provider().install_default().is_err() {
        tracing::debug!("crypto provider already installed");
    }
}
