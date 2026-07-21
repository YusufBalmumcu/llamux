//! Curated catalog of popular open-weight GGUF models.
//!
//! This is a convenience layer only: `llamux pull <id>` resolves a friendly
//! name to a HuggingFace repo + file. Anything not listed here can still be
//! pulled directly with `llamux pull <repo> --file <name.gguf>`, and any GGUF
//! dropped into the models directory is picked up by the registry.

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct CatalogEntry {
    /// Friendly id used on the command line.
    pub id: &'static str,
    pub name: &'static str,
    /// Vendor/family label for grouping in the UI.
    pub family: &'static str,
    pub repo: &'static str,
    pub file: &'static str,
    pub quant: &'static str,
    /// Approximate download size in GB, for the UI before the HEAD request.
    pub approx_size_gb: f32,
    /// Trained context length.
    pub context: u32,
    pub description: &'static str,
}

macro_rules! entry {
    ($id:expr, $name:expr, $family:expr, $repo:expr, $file:expr, $quant:expr, $size:expr, $ctx:expr, $desc:expr) => {
        CatalogEntry {
            id: $id,
            name: $name,
            family: $family,
            repo: $repo,
            file: $file,
            quant: $quant,
            approx_size_gb: $size,
            context: $ctx,
            description: $desc,
        }
    };
}

pub static CATALOG: &[CatalogEntry] = &[
    // ---- Qwen -------------------------------------------------------------
    entry!(
        "qwen2.5-7b-instruct", "Qwen2.5 7B Instruct", "Qwen",
        "bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", 4.7, 32768,
        "Strong general-purpose 7B; good multilingual and coding ability."
    ),
    entry!(
        "qwen2.5-3b-instruct", "Qwen2.5 3B Instruct", "Qwen",
        "bartowski/Qwen2.5-3B-Instruct-GGUF", "Qwen2.5-3B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", 2.0, 32768,
        "Compact Qwen that fits comfortably on 6 GB GPUs."
    ),
    entry!(
        "qwen2.5-coder-7b", "Qwen2.5 Coder 7B Instruct", "Qwen",
        "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF", "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", 4.7, 32768,
        "Code-specialised Qwen2.5; strong fill-in-the-middle support."
    ),
    entry!(
        "qwen3-8b", "Qwen3 8B", "Qwen",
        "unsloth/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf",
        "Q4_K_M", 5.0, 32768,
        "Qwen3 with switchable thinking mode."
    ),
    entry!(
        "qwen3-4b", "Qwen3 4B", "Qwen",
        "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf",
        "Q4_K_M", 2.5, 32768,
        "Small Qwen3; a good default on laptops."
    ),
    // ---- Meta Llama -------------------------------------------------------
    entry!(
        "llama-3.1-8b-instruct", "Llama 3.1 8B Instruct", "Meta Llama",
        "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", 4.9, 131072,
        "Meta's 8B workhorse with a 128K context window."
    ),
    entry!(
        "llama-3.2-3b-instruct", "Llama 3.2 3B Instruct", "Meta Llama",
        "bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", 2.0, 131072,
        "Lightweight Llama tuned for on-device use."
    ),
    entry!(
        "llama-3.2-1b-instruct", "Llama 3.2 1B Instruct", "Meta Llama",
        "bartowski/Llama-3.2-1B-Instruct-GGUF", "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "Q4_K_M", 0.8, 131072,
        "Tiny and fast; useful for smoke-testing an install."
    ),
    // ---- Google Gemma -----------------------------------------------------
    entry!(
        "gemma-3-4b-it", "Gemma 3 4B Instruct", "Google Gemma",
        "unsloth/gemma-3-4b-it-GGUF", "gemma-3-4b-it-Q4_K_M.gguf",
        "Q4_K_M", 2.5, 131072,
        "Google's compact Gemma 3 instruction model."
    ),
    entry!(
        "gemma-3-12b-it", "Gemma 3 12B Instruct", "Google Gemma",
        "unsloth/gemma-3-12b-it-GGUF", "gemma-3-12b-it-Q4_K_M.gguf",
        "Q4_K_M", 7.3, 131072,
        "Larger Gemma 3; wants ~10 GB of VRAM for full offload."
    ),
    entry!(
        "gemma-2-9b-it", "Gemma 2 9B Instruct", "Google Gemma",
        "bartowski/gemma-2-9b-it-GGUF", "gemma-2-9b-it-Q4_K_M.gguf",
        "Q4_K_M", 5.8, 8192,
        "Well-rounded Gemma 2 release; 8K context."
    ),
    // ---- DeepSeek ---------------------------------------------------------
    entry!(
        "deepseek-r1-distill-qwen-7b", "DeepSeek-R1 Distill Qwen 7B", "DeepSeek",
        "bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF", "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf",
        "Q4_K_M", 4.7, 131072,
        "Reasoning distillation; emits <think> blocks before answering."
    ),
    entry!(
        "deepseek-r1-distill-llama-8b", "DeepSeek-R1 Distill Llama 8B", "DeepSeek",
        "bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF", "DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
        "Q4_K_M", 4.9, 131072,
        "R1 reasoning traces on a Llama 3.1 8B base."
    ),
    entry!(
        "deepseek-coder-6.7b-instruct", "DeepSeek Coder 6.7B Instruct", "DeepSeek",
        "TheBloke/deepseek-coder-6.7B-instruct-GGUF", "deepseek-coder-6.7b-instruct.Q4_K_M.gguf",
        "Q4_K_M", 4.1, 16384,
        "Repo-level code completion and instruction following."
    ),
    // ---- Mistral ----------------------------------------------------------
    entry!(
        "mistral-7b-instruct-v0.3", "Mistral 7B Instruct v0.3", "Mistral",
        "bartowski/Mistral-7B-Instruct-v0.3-GGUF", "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "Q4_K_M", 4.4, 32768,
        "Classic Mistral 7B with function-calling tokens."
    ),
    entry!(
        "mistral-nemo-12b", "Mistral Nemo 12B Instruct", "Mistral",
        "bartowski/Mistral-Nemo-Instruct-2407-GGUF", "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf",
        "Q4_K_M", 7.5, 131072,
        "12B joint Mistral/NVIDIA model with a 128K window."
    ),
    // ---- Microsoft Phi ----------------------------------------------------
    entry!(
        "phi-4", "Phi-4 14B", "Microsoft Phi",
        "bartowski/phi-4-GGUF", "phi-4-Q4_K_M.gguf",
        "Q4_K_M", 9.1, 16384,
        "Microsoft's 14B reasoning-focused model."
    ),
    entry!(
        "phi-3.5-mini", "Phi-3.5 Mini Instruct", "Microsoft Phi",
        "bartowski/Phi-3.5-mini-instruct-GGUF", "Phi-3.5-mini-instruct-Q4_K_M.gguf",
        "Q4_K_M", 2.4, 131072,
        "3.8B model punching above its weight on reasoning tasks."
    ),
];

pub fn find(id: &str) -> Option<&'static CatalogEntry> {
    let id = id.to_ascii_lowercase();
    CATALOG.iter().find(|e| e.id.eq_ignore_ascii_case(&id))
}

/// Suggest close matches for an unknown id, for friendlier CLI errors.
pub fn suggestions(id: &str) -> Vec<&'static str> {
    let needle = id.to_ascii_lowercase();
    CATALOG
        .iter()
        .filter(|e| e.id.contains(&needle) || needle.contains(e.family.to_ascii_lowercase().as_str()))
        .map(|e| e.id)
        .take(5)
        .collect()
}
