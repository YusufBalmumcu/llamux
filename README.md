# llamux

A local LLM runtime that wraps [llama.cpp](https://github.com/ggml-org/llama.cpp)
behind an OpenAI-compatible API, with model management and a web UI.

One small Rust binary. It supervises `llama-server` as a subprocess, proxies
requests to it, and serves a browser UI on localhost — so your RAM goes to model
weights instead of to an Electron shell.

```
llamux pull llama-3.2-3b-instruct
llamux run -m llama-3.2-3b "explain mmap in one paragraph"
llamux serve                       # web UI + OpenAI endpoint on :8080
```

Footprint on Windows x64: a 3.5 MB binary holding ~14 MB resident while idle,
including the web UI. Model weights live in the `llama-server` child process, so
unloading a model returns that memory to the OS rather than to an allocator's
free list.

## Any open-weight model

llamux runs anything in GGUF format — Qwen, Meta Llama, DeepSeek, Google Gemma,
Mistral, Phi and the rest. The OpenAI shape is only the *request* format; the
model is run by llama.cpp.

Crucially, llamux does not hardcode a prompt format. Each family formats
conversations differently, and that format ships inside the GGUF as a chat
template — `llama-server` applies it, so every family works without
per-model configuration. `llamux list` shows `template: gguf-embedded` when a
model carries its own.

The curated catalog (`llamux catalog`) maps friendly names to HuggingFace GGUF
repos so you can pull without hunting for URLs. Anything not in the catalog
works too:

```
llamux pull TheBloke/Some-Model-GGUF --file some-model.Q4_K_M.gguf
```

Or just drop a `.gguf` file into the models directory — it is picked up on the
next `llamux list`.

## Install

1. Build llamux: `cargo build --release` → `target/release/llamux`
2. Install llama.cpp: grab a [release](https://github.com/ggml-org/llama.cpp/releases)
   for your platform and either put `llama-server` on `PATH`, drop it next to
   the llamux binary, or point `llama_server_path` at it in the config.
3. `llamux doctor` verifies both, plus GPU detection and the models directory.

## GPU offload

llamux reads layer count, embedding width and KV-head count straight from the
GGUF header, checks free VRAM (`nvidia-smi`, `rocm-smi`, or the Windows display
registry), and computes `-ngl` — the number of layers to push to the GPU. It
accounts for the KV cache at your chosen context size, including the
grouped-query attention factor that makes an 8B model's cache 4x smaller than a
naive estimate. Override it with `--ngl` or `backend.n_gpu_layers`.

## API

OpenAI-compatible (point any OpenAI client at `http://localhost:8080/v1`):

| Endpoint | Notes |
| --- | --- |
| `POST /v1/chat/completions` | SSE token streaming; `"model"` switches models on the fly |
| `POST /v1/completions` | |
| `POST /v1/embeddings` | |
| `GET /v1/models` | |

Management:

| Endpoint | Notes |
| --- | --- |
| `GET /status` | RAM, VRAM, loaded model, downloads |
| `GET /models` | installed models + GGUF metadata |
| `GET /models/catalog` | curated pull-by-name list |
| `POST /models/pull` | `{"model": "...", "file": "..."}`, progress via `GET /models/pull` |
| `POST /models/load` | `{"model": "...", "ctx_size": 8192, "n_gpu_layers": 33}` |
| `POST /models/unload` | stops the backend, releasing RAM and VRAM |
| `DELETE /models/{id}` | |

## Configuration

TOML, at `%APPDATA%\llamux\config.toml` (Windows) or `~/.config/llamux/config.toml`.
`llamux init` writes one filled with the current defaults.

```toml
models_dir = "C:\\Users\\you\\AppData\\Roaming\\llamux\\models"
host = "127.0.0.1"
port = 8080
open_browser = true
# llama_server_path = "C:\\tools\\llama.cpp\\llama-server.exe"

[backend]
port = 8081
ctx_size = 4096
# n_gpu_layers = 33      # omit to auto-detect from free VRAM
parallel = 1
flash_attn = true
vram_headroom_mb = 1024
startup_timeout_secs = 180
extra_args = []
```

## Layout

| Module | Responsibility |
| --- | --- |
| `server` | HTTP API, SSE proxying, embedded web UI |
| `backend` | `llama-server` lifecycle, GPU offload planning |
| `models` | catalog, HuggingFace downloads, GGUF metadata, registry |
| `config` | TOML config |
| `system` | RAM and VRAM detection |

## Licence

MIT — see [LICENSE](LICENSE).
