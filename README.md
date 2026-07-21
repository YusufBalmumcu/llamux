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

llamux is portable: it resolves everything relative to its own binary and never
touches your user profile. The install folder *is* this repository.

```powershell
cargo build --release
copy target\release\llamux.exe .          # the binary must sit beside its data
```

Then unzip a [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases)
into `llama.cpp\`, and check it:

```powershell
.\llamux.exe doctor
.\llamux.exe pull qwen2.5-3b-instruct
.\llamux.exe
```

The resulting layout — `llamux.exe`, `llama.cpp/`, `models/` and the optional
`config.toml` are all gitignored:

```
llamux/
├── llamux.exe        copied from target/release
├── config.toml       optional; `llamux init` writes one
├── llama.cpp/        unzip a release here
├── models/           .gguf files
└── src/              the code
```

Copy that folder anywhere — another drive, another machine, a USB stick — and it
keeps working. Relative paths in the config resolve against the config file, not
the working directory, so it survives being moved.

For a build you intend to carry around, prefer the **vulkan** llama.cpp release:
33 MB against 179 MB for CUDA, and it runs on NVIDIA, AMD and Intel GPUs with
only the graphics driver. The CUDA build additionally expects the CUDA runtime
DLLs to already be on the target machine.

> `cargo install --path .` is not the way to install llamux — the binary would
> land in `~/.cargo/bin` and look for its models there.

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

Optional. `config.toml` sits beside the binary; without one the defaults below
apply. `llamux init` writes it and creates `models/`.

Relative paths resolve against the config file, so the folder can be moved.

```toml
models_dir = "models"
host = "127.0.0.1"
port = 8080
open_browser = true
# llama_server_path = "llama.cpp/llama-server.exe"   # otherwise auto-discovered

[backend]
port = 8081
ctx_size = 0           # 0 = size from the model's trained window and free VRAM
# n_gpu_layers = 33    # omit to compute from free VRAM
parallel = 1
flash_attn = true
vram_headroom_mb = 1024
startup_timeout_secs = 180
extra_args = []
```

Config is read once at startup — restart llamux after editing it.

## Layout

| Module | Responsibility |
| --- | --- |
| `server` | HTTP API, SSE proxying, embedded web UI |
| `backend` | `llama-server` lifecycle, GPU offload planning, process guards |
| `model_handler` | catalog, HuggingFace downloads, GGUF metadata, registry |
| `config` | TOML config, install-folder paths |
| `system` | RAM and VRAM detection |

`model_handler` is named that way to keep it distinct from `models/`, which
holds the actual GGUF files.

## Licence

MIT — see [LICENSE](LICENSE).
