# models

GGUF model files live here. Everything in this directory except this README is
ignored by git — model files are gigabytes and don't belong in version control.

llamux finds this directory by looking beside its own binary, which is why the
built `llamux.exe` is copied to the repo root rather than run from
`target/release/`.

Two ways to put a model here:

```powershell
.\llamux.exe pull qwen2.5-3b-instruct     # download from the catalog
copy D:\somewhere\model.gguf .\models\    # or just drop a file in
```

Either way `.\llamux.exe list` picks it up — the directory is the source of
truth, and `registry.json` is only a metadata cache built from it.

The code that manages downloads, metadata and this registry is in
`src/model_handler/`, deliberately named so it isn't confused with this folder.
