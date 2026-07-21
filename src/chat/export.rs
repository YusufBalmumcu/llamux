//! Exporting stored conversations as fine-tuning data.
//!
//! llama.cpp cannot train — upstream removed the finetune tools, and the
//! binaries we ship have no `llama-finetune`. Training happens in a separate
//! Python toolchain against the model's original fp16 weights, since a
//! quantised GGUF cannot be trained. What comes back is a LoRA adapter, which
//! `llama-server` *does* load natively via `--lora`.
//!
//! llamux therefore owns both ends and not the middle: it produces the dataset
//! here, and loads the resulting adapter at inference time.
//!
//! The output is JSONL in the conversational format PEFT, Unsloth and axolotl
//! all accept:
//!
//! ```json
//! {"messages":[{"role":"user","content":"..."},{"role":"assistant","content":"..."}]}
//! ```

use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Serialize;

use super::ChatStore;

#[derive(Serialize)]
struct TrainingExample<'a> {
    messages: Vec<TrainingTurn<'a>>,
}

#[derive(Serialize)]
struct TrainingTurn<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ExportSummary {
    pub conversations_written: usize,
    pub conversations_skipped: usize,
    pub turns: usize,
}

/// Write every stored conversation to `dest` as JSONL.
///
/// Conversations shorter than `min_turns` exchanges are skipped: a dataset of
/// one-line greetings teaches nothing and dilutes what little signal there is.
pub fn to_jsonl(store: &ChatStore, dest: &Path, min_turns: usize) -> Result<ExportSummary> {
    let mut file = std::fs::File::create(dest)
        .with_context(|| format!("creating {}", dest.display()))?;

    let mut summary = ExportSummary {
        conversations_written: 0,
        conversations_skipped: 0,
        turns: 0,
    };

    for conversation in store.list()? {
        let messages = store.messages(conversation.id)?;

        // Only complete user→assistant pairs are usable as training examples;
        // a trailing user message with no reply teaches the model nothing.
        let pairs = messages
            .windows(2)
            .filter(|w| w[0].role == "user" && w[1].role == "assistant")
            .count();
        if pairs < min_turns {
            summary.conversations_skipped += 1;
            continue;
        }

        let turns: Vec<TrainingTurn<'_>> = messages
            .iter()
            .filter(|m| m.role == "user" || m.role == "assistant")
            .map(|m| TrainingTurn { role: &m.role, content: &m.content })
            .collect();

        if turns.is_empty() {
            summary.conversations_skipped += 1;
            continue;
        }

        serde_json::to_writer(&mut file, &TrainingExample { messages: turns })?;
        file.write_all(b"\n")?;

        summary.conversations_written += 1;
        summary.turns += pairs;
    }

    file.flush()?;
    Ok(summary)
}

/// Guidance printed after an export.
///
/// Deliberately blunt about the limits: fine-tuning on your own transcripts
/// teaches the model to imitate its own past output, which degrades it rather
/// than improving it, and it teaches style rather than facts.
pub fn next_steps(dest: &Path, summary: &ExportSummary) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Wrote {} conversation(s), {} user/assistant pairs, to {}\n",
        summary.conversations_written,
        summary.turns,
        dest.display()
    ));
    if summary.conversations_skipped > 0 {
        out.push_str(&format!(
            "Skipped {} conversation(s) as too short to be useful.\n",
            summary.conversations_skipped
        ));
    }

    if summary.turns < 200 {
        out.push_str(&format!(
            "\nNote: {} pairs is well below what fine-tuning needs. Expect a few\n\
             hundred at minimum before a LoRA does anything but overfit.\n",
            summary.turns
        ));
    }

    out.push_str(
        "\nllama.cpp cannot train, so the next step runs elsewhere:\n\
         \n\
         1. Get the model's original fp16 weights (the safetensors repo, not the\n\
            GGUF) — a quantised file cannot be trained.\n\
         2. Train a LoRA on this JSONL with PEFT, Unsloth or axolotl.\n\
         3. Convert it: python convert_lora_to_gguf.py <adapter-dir>\n\
         4. Point llamux at it, in config.toml:\n\
         \n\
             [backend]\n\
             extra_args = [\"--lora\", \"adapters/mine.gguf\"]\n\
         \n\
         Worth knowing before you spend the GPU hours: training on your own\n\
         transcripts teaches the model to imitate its own previous replies, which\n\
         degrades quality rather than improving it. Fine-tuning reliably changes\n\
         style and format, not knowledge — for remembering facts about you, a\n\
         system prompt does the job better and instantly.\n",
    );
    out
}
