//! On-disk registry of installed models.
//!
//! The models directory is the source of truth: `sync` walks it for `*.gguf`
//! files, reads GGUF metadata for anything new, and drops entries whose file
//! disappeared. `registry.json` alongside the models caches that metadata plus
//! provenance we cannot recover from the file itself (which HF repo it came
//! from).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use super::gguf::{self, GgufMetadata};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    /// Stable id: the GGUF filename without its extension, lowercased.
    pub id: String,
    /// Display name from GGUF metadata, falling back to the id.
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    /// GGUF architecture, e.g. `qwen2`, `llama`, `gemma3`.
    pub family: String,
    pub quant: String,
    pub context_length: u64,
    /// Transformer blocks; the maximum meaningful `-ngl`.
    pub block_count: u64,
    /// Shape hints used to size the KV cache when planning GPU offload.
    #[serde(default)]
    pub embedding_length: u64,
    #[serde(default)]
    pub head_count: u64,
    #[serde(default)]
    pub head_count_kv: u64,
    /// `gguf-embedded` when the model ships its own chat template.
    pub chat_template: String,
    /// `repo/file` when pulled from HuggingFace.
    pub source: Option<String>,
    pub added_at: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Registry {
    #[serde(default)]
    models: BTreeMap<String, ModelEntry>,
    #[serde(skip)]
    dir: PathBuf,
}

impl Registry {
    fn file(dir: &Path) -> PathBuf {
        dir.join("registry.json")
    }

    /// Load the cached registry and reconcile it against the directory.
    pub fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating models dir {}", dir.display()))?;

        let mut reg = match std::fs::read_to_string(Self::file(dir)) {
            Ok(text) => serde_json::from_str::<Registry>(&text).unwrap_or_default(),
            Err(_) => Registry::default(),
        };
        reg.dir = dir.to_path_buf();
        reg.sync()?;
        Ok(reg)
    }

    /// Reconcile the cache with what is actually on disk.
    pub fn sync(&mut self) -> Result<()> {
        let mut seen = Vec::new();

        for entry in std::fs::read_dir(&self.dir)? {
            let Ok(entry) = entry else { continue };
            let path = entry.path();
            if path.extension().is_none_or(|e| !e.eq_ignore_ascii_case("gguf")) {
                continue;
            }
            // Multi-part GGUFs are loaded via their first shard; skip the rest
            // so they don't show up as separate models.
            let stem = path.file_stem().unwrap_or_default().to_string_lossy();
            if is_non_first_shard(&stem) {
                continue;
            }

            let id = normalise_id(&stem);
            seen.push(id.clone());

            let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
            match self.models.get(&id) {
                // Cache hit and the file is unchanged: keep it, skip the read.
                Some(existing) if existing.size_bytes == size && existing.path == path => continue,
                _ => {}
            }

            let source = self.models.get(&id).and_then(|m| m.source.clone());
            match gguf::read_metadata(&path) {
                Ok(md) => {
                    self.models.insert(id.clone(), entry_from(&id, &path, size, &md, source));
                }
                // A GGUF we cannot read is usually transient — most often the
                // file is mapped by a running llama-server. Dropping it would
                // make an installed model look uninstalled, so register what we
                // know from the filename and let the next sync fill in the rest.
                Err(err) if !self.models.contains_key(&id) => {
                    tracing::warn!(
                        "{} is installed but its metadata could not be read ({err:#}); \
                         listing it with limited detail",
                        path.display()
                    );
                    self.models.insert(
                        id.clone(),
                        entry_from(&id, &path, size, &GgufMetadata::default(), source),
                    );
                }
                Err(err) => {
                    tracing::debug!("keeping cached metadata for {}: {err:#}", path.display());
                }
            }
        }

        self.models.retain(|id, m| seen.contains(id) && m.path.exists());
        self.save()
    }

    /// Register a freshly downloaded file, recording where it came from.
    pub fn add_downloaded(&mut self, path: &Path, source: Option<String>) -> Result<ModelEntry> {
        let stem = path.file_stem().unwrap_or_default().to_string_lossy().to_string();
        let id = normalise_id(&stem);
        let size = std::fs::metadata(path)?.len();
        let md = gguf::read_metadata(path)?;
        let entry = entry_from(&id, path, size, &md, source);
        self.models.insert(id, entry.clone());
        self.save()?;
        Ok(entry)
    }

    /// Persist the cache atomically.
    ///
    /// `fs::write` truncates before writing, so being killed mid-save leaves a
    /// zero-length `registry.json`. Writing to a sibling file and renaming
    /// means a reader sees either the old contents or the new ones.
    pub fn save(&self) -> Result<()> {
        let target = Self::file(&self.dir);
        let tmp = target.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?)?;
        std::fs::rename(&tmp, &target)
            .with_context(|| format!("replacing {}", target.display()))?;
        Ok(())
    }

    pub fn list(&self) -> Vec<&ModelEntry> {
        self.models.values().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Resolve a user-supplied model reference. Accepts the exact id, a
    /// filename, a catalog id, or a unique case-insensitive prefix — so
    /// `-m qwen2.5-7b` finds `qwen2.5-7b-instruct-q4_k_m`.
    pub fn resolve(&self, needle: &str) -> Option<&ModelEntry> {
        let n = normalise_id(needle);
        if let Some(m) = self.models.get(&n) {
            return Some(m);
        }
        // A catalog id maps to a known filename; try that next.
        if let Some(cat) = super::catalog::find(needle) {
            let id = normalise_id(cat.file.trim_end_matches(".gguf"));
            if let Some(m) = self.models.get(&id) {
                return Some(m);
            }
        }
        let mut matches = self.models.values().filter(|m| m.id.contains(&n));
        let first = matches.next()?;
        // Ambiguous prefixes are an error, not a coin flip.
        if matches.next().is_some() { None } else { Some(first) }
    }
}

fn entry_from(
    id: &str,
    path: &Path,
    size: u64,
    md: &GgufMetadata,
    source: Option<String>,
) -> ModelEntry {
    ModelEntry {
        id: id.to_string(),
        name: md.name.clone().unwrap_or_else(|| id.to_string()),
        path: path.to_path_buf(),
        size_bytes: size,
        family: md.family(),
        quant: md.quant.clone().unwrap_or_else(|| "unknown".into()),
        context_length: md.context_length.unwrap_or(0),
        block_count: md.block_count.unwrap_or(0),
        embedding_length: md.embedding_length.unwrap_or(0),
        head_count: md.head_count.unwrap_or(0),
        head_count_kv: md.head_count_kv.or(md.head_count).unwrap_or(0),
        chat_template: md.chat_template_source().to_string(),
        source,
        added_at: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
    }
}

fn normalise_id(s: &str) -> String {
    s.trim().trim_end_matches(".gguf").to_ascii_lowercase()
}

/// True for `...-00002-of-00005` style shards after the first.
fn is_non_first_shard(stem: &str) -> bool {
    let Some(idx) = stem.rfind("-of-") else {
        return false;
    };
    let before = &stem[..idx];
    let Some(dash) = before.rfind('-') else {
        return false;
    };
    match before[dash + 1..].parse::<u32>() {
        Ok(n) => n > 1,
        Err(_) => false,
    }
}
