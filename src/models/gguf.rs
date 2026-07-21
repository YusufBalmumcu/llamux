//! Minimal GGUF metadata reader.
//!
//! We only need the handful of key/value pairs that drive scheduling and the
//! registry (architecture, layer count, trained context, quantisation, presence
//! of an embedded chat template). Everything else — notably the 150k-entry
//! tokenizer arrays — is skipped without allocating, so reading a 5 GB model
//! header costs a few milliseconds.
//!
//! Format reference: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

const MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GgufMetadata {
    /// `general.architecture`, e.g. `qwen2`, `llama`, `gemma3`, `phi3`.
    pub architecture: Option<String>,
    pub name: Option<String>,
    /// Transformer blocks — the ceiling for `-ngl`.
    pub block_count: Option<u64>,
    /// Context length the model was trained for.
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    /// Attention heads, and KV heads under grouped-query attention. Together
    /// with `block_count` these size the KV cache when planning GPU offload.
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    /// Quantisation label derived from `general.file_type`, e.g. `Q4_K_M`.
    pub quant: Option<String>,
    /// Whether the GGUF carries its own chat template. When true,
    /// `llama-server` formats prompts correctly for this family with no
    /// per-family configuration on our side.
    pub has_chat_template: bool,
    pub tensor_count: u64,
    pub file_size: u64,
}

impl GgufMetadata {
    /// Where the prompt format comes from, for display in the registry.
    pub fn chat_template_source(&self) -> &'static str {
        if self.has_chat_template {
            "gguf-embedded"
        } else {
            "llama.cpp-default"
        }
    }

    /// Family label used for grouping in the UI, derived from the GGUF
    /// architecture so it works for any model rather than a fixed list.
    pub fn family(&self) -> String {
        self.architecture.clone().unwrap_or_else(|| "unknown".into())
    }
}

/// Value type tags from the GGUF spec.
mod ty {
    pub const UINT8: u32 = 0;
    pub const INT8: u32 = 1;
    pub const UINT16: u32 = 2;
    pub const INT16: u32 = 3;
    pub const UINT32: u32 = 4;
    pub const INT32: u32 = 5;
    pub const FLOAT32: u32 = 6;
    pub const BOOL: u32 = 7;
    pub const STRING: u32 = 8;
    pub const ARRAY: u32 = 9;
    pub const UINT64: u32 = 10;
    pub const INT64: u32 = 11;
    pub const FLOAT64: u32 = 12;
}

/// Fixed width in bytes for scalar value types, `None` for string/array.
fn scalar_width(t: u32) -> Option<u64> {
    match t {
        ty::UINT8 | ty::INT8 | ty::BOOL => Some(1),
        ty::UINT16 | ty::INT16 => Some(2),
        ty::UINT32 | ty::INT32 | ty::FLOAT32 => Some(4),
        ty::UINT64 | ty::INT64 | ty::FLOAT64 => Some(8),
        _ => None,
    }
}

struct Reader<R> {
    inner: R,
}

impl<R: Read + Seek> Reader<R> {
    fn u32(&mut self) -> Result<u32> {
        let mut b = [0u8; 4];
        self.inner.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64> {
        let mut b = [0u8; 8];
        self.inner.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        if len > 64 * 1024 * 1024 {
            bail!("implausible GGUF string length {len}");
        }
        let mut buf = vec![0u8; len as usize];
        self.inner.read_exact(&mut buf)?;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn skip(&mut self, bytes: u64) -> Result<()> {
        self.inner.seek(SeekFrom::Current(bytes as i64))?;
        Ok(())
    }

    /// Advance past a value of the given type without materialising it.
    fn skip_value(&mut self, t: u32) -> Result<()> {
        if let Some(width) = scalar_width(t) {
            return self.skip(width);
        }
        match t {
            ty::STRING => {
                let len = self.u64()?;
                self.skip(len)
            }
            ty::ARRAY => {
                let elem = self.u32()?;
                let count = self.u64()?;
                match scalar_width(elem) {
                    // Fixed-width elements are one contiguous run.
                    Some(width) => self.skip(width.saturating_mul(count)),
                    // String arrays are length-prefixed per element.
                    None if elem == ty::STRING => {
                        for _ in 0..count {
                            let len = self.u64()?;
                            self.skip(len)?;
                        }
                        Ok(())
                    }
                    _ => bail!("unsupported nested GGUF array element type {elem}"),
                }
            }
            other => bail!("unknown GGUF value type {other}"),
        }
    }

    /// Read a value that is expected to be an unsigned integer of any width.
    fn read_uint(&mut self, t: u32) -> Result<Option<u64>> {
        Ok(match t {
            ty::UINT8 | ty::INT8 => {
                let mut b = [0u8; 1];
                self.inner.read_exact(&mut b)?;
                Some(b[0] as u64)
            }
            ty::UINT16 | ty::INT16 => {
                let mut b = [0u8; 2];
                self.inner.read_exact(&mut b)?;
                Some(u16::from_le_bytes(b) as u64)
            }
            ty::UINT32 | ty::INT32 => Some(self.u32()? as u64),
            ty::UINT64 | ty::INT64 => Some(self.u64()?),
            _ => {
                self.skip_value(t)?;
                None
            }
        })
    }
}

/// Parse the metadata block of a GGUF file.
pub fn read_metadata(path: &Path) -> Result<GgufMetadata> {
    let file = File::open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    let file_size = file.metadata()?.len();
    let mut r = Reader {
        inner: BufReader::with_capacity(64 * 1024, file),
    };

    if r.u32()? != MAGIC {
        bail!("{} is not a GGUF file", path.display());
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version} in {}", path.display());
    }

    let tensor_count = r.u64()?;
    let kv_count = r.u64()?;

    let mut md = GgufMetadata {
        tensor_count,
        file_size,
        ..Default::default()
    };
    // Architecture-prefixed keys (`qwen2.block_count`) are only resolvable once
    // `general.architecture` is known, and key order is not guaranteed — so we
    // stash any `*.block_count` / `*.context_length` we see and resolve after.
    let mut pending_blocks: Vec<(String, u64)> = Vec::new();
    let mut pending_ctx: Vec<(String, u64)> = Vec::new();
    let mut pending_embed: Vec<(String, u64)> = Vec::new();
    let mut pending_heads: Vec<(String, u64)> = Vec::new();
    let mut pending_heads_kv: Vec<(String, u64)> = Vec::new();
    let mut file_type: Option<u64> = None;

    for _ in 0..kv_count {
        let key = r.string()?;
        let vtype = r.u32()?;

        match key.as_str() {
            "general.architecture" if vtype == ty::STRING => {
                md.architecture = Some(r.string()?);
            }
            "general.name" if vtype == ty::STRING => {
                md.name = Some(r.string()?);
            }
            "general.file_type" => {
                file_type = r.read_uint(vtype)?;
            }
            "tokenizer.chat_template" => {
                md.has_chat_template = true;
                r.skip_value(vtype)?;
            }
            _ if key.ends_with(".block_count") => {
                if let Some(v) = r.read_uint(vtype)? {
                    pending_blocks.push((key, v));
                }
            }
            _ if key.ends_with(".context_length") => {
                if let Some(v) = r.read_uint(vtype)? {
                    pending_ctx.push((key, v));
                }
            }
            _ if key.ends_with(".embedding_length") => {
                if let Some(v) = r.read_uint(vtype)? {
                    pending_embed.push((key, v));
                }
            }
            _ if key.ends_with(".attention.head_count") => {
                if let Some(v) = r.read_uint(vtype)? {
                    pending_heads.push((key, v));
                }
            }
            _ if key.ends_with(".attention.head_count_kv") => {
                if let Some(v) = r.read_uint(vtype)? {
                    pending_heads_kv.push((key, v));
                }
            }
            _ => r.skip_value(vtype)?,
        }
    }

    // Prefer the entry matching the declared architecture; otherwise take the
    // only candidate we found.
    let pick = |cands: Vec<(String, u64)>, arch: Option<&String>| -> Option<u64> {
        if let Some(arch) = arch
            && let Some((_, v)) = cands.iter().find(|(k, _)| k.starts_with(&format!("{arch}.")))
        {
            return Some(*v);
        }
        cands.first().map(|(_, v)| *v)
    };
    let arch = md.architecture.clone();
    md.block_count = pick(pending_blocks, arch.as_ref());
    md.context_length = pick(pending_ctx, arch.as_ref());
    md.embedding_length = pick(pending_embed, arch.as_ref());
    md.head_count = pick(pending_heads, arch.as_ref());
    md.head_count_kv = pick(pending_heads_kv, arch.as_ref());
    md.quant = file_type.map(|ft| quant_name(ft as u32).to_string());

    Ok(md)
}

/// `general.file_type` → llama.cpp's `LLAMA_FTYPE_*` label.
fn quant_name(ft: u32) -> &'static str {
    match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        38 => "MXFP4",
        _ => "unknown",
    }
}
