//! Deciding how much of a model to put on the GPU.
//!
//! llama.cpp exposes this as `-ngl` (number of layers offloaded). Too high and
//! the load dies with an out-of-memory error; too low and we leave the GPU
//! idle. We size it from the model's own GGUF metadata plus live free VRAM.

use serde::Serialize;

use crate::models::ModelEntry;

/// Scratch space llama.cpp allocates for compute buffers, independent of the
/// model. Measured empirically across backends; deliberately generous.
const COMPUTE_OVERHEAD_BYTES: u64 = 400 * 1024 * 1024;

/// Non-block tensors (token embeddings, output projection, norms) that stay
/// resident whenever any layer is offloaded, expressed as an equivalent number
/// of extra layers' worth of weights.
const NON_BLOCK_LAYER_EQUIVALENT: u64 = 2;

#[derive(Debug, Clone, Serialize)]
pub struct OffloadPlan {
    pub n_gpu_layers: u32,
    pub total_layers: u32,
    /// Why we picked this number, surfaced in logs and the UI.
    pub reason: String,
    pub estimated_vram_bytes: u64,
    pub free_vram_bytes: Option<u64>,
    pub kv_cache_bytes: u64,
}

impl OffloadPlan {
    pub fn is_full_offload(&self) -> bool {
        self.total_layers > 0 && self.n_gpu_layers >= self.total_layers
    }
}

/// Estimated KV cache size for `ctx` tokens, in bytes (f16 keys and values).
///
/// Grouped-query attention means `head_count_kv` is often far below
/// `head_count`, so using it matters: for Llama 3.1 8B it is the difference
/// between a 4 GB and a 1 GB estimate.
pub fn kv_cache_bytes(model: &ModelEntry, ctx: u32) -> u64 {
    let ctx = ctx as u64;
    if model.block_count == 0 || model.embedding_length == 0 || model.head_count == 0 {
        // Fall back to a rough per-token figure when metadata is incomplete.
        return ctx * 128 * 1024 / 1000 * model.block_count.max(32);
    }
    let head_dim = model.embedding_length / model.head_count;
    let kv_heads = if model.head_count_kv == 0 { model.head_count } else { model.head_count_kv };
    // 2 tensors (K and V) x 2 bytes per f16 element.
    2 * 2 * ctx * model.block_count * kv_heads * head_dim
}

/// Choose `-ngl` for `model` at context size `ctx`.
///
/// `manual` short-circuits the estimate; `free_vram` of `None` means no GPU was
/// detected, in which case we stay on the CPU.
pub fn plan(
    model: &ModelEntry,
    ctx: u32,
    free_vram: Option<u64>,
    headroom_bytes: u64,
    manual: Option<u32>,
) -> OffloadPlan {
    let total_layers = model.block_count as u32;
    let kv = kv_cache_bytes(model, ctx);

    if let Some(n) = manual {
        return OffloadPlan {
            n_gpu_layers: n,
            total_layers,
            reason: format!("manual override: -ngl {n}"),
            estimated_vram_bytes: 0,
            free_vram_bytes: free_vram,
            kv_cache_bytes: kv,
        };
    }

    let Some(free) = free_vram else {
        return OffloadPlan {
            n_gpu_layers: 0,
            total_layers,
            reason: "no GPU detected — running on CPU".into(),
            estimated_vram_bytes: 0,
            free_vram_bytes: None,
            kv_cache_bytes: kv,
        };
    };

    if total_layers == 0 {
        return OffloadPlan {
            n_gpu_layers: 0,
            total_layers,
            reason: "layer count missing from GGUF metadata — running on CPU".into(),
            estimated_vram_bytes: 0,
            free_vram_bytes: Some(free),
            kv_cache_bytes: kv,
        };
    }

    let budget = free
        .saturating_sub(headroom_bytes)
        .saturating_sub(COMPUTE_OVERHEAD_BYTES);

    let per_layer = model.size_bytes / (model.block_count + NON_BLOCK_LAYER_EQUIVALENT);

    // Everything fits: offload all blocks plus the output layer, which is what
    // llama.cpp means by `-ngl n_layer + 1`.
    if budget >= model.size_bytes + kv {
        return OffloadPlan {
            n_gpu_layers: total_layers + 1,
            total_layers,
            reason: format!(
                "full offload: {} of weights + {} KV fits in {} free VRAM",
                crate::system::human_bytes(model.size_bytes),
                crate::system::human_bytes(kv),
                crate::system::human_bytes(free)
            ),
            estimated_vram_bytes: model.size_bytes + kv + COMPUTE_OVERHEAD_BYTES,
            free_vram_bytes: Some(free),
            kv_cache_bytes: kv,
        };
    }

    // Partial offload. The KV cache for offloaded layers also lives on the GPU,
    // so charge each layer for its slice of it.
    let kv_per_layer = kv / model.block_count.max(1);
    let cost_per_layer = (per_layer + kv_per_layer).max(1);
    let layers = (budget / cost_per_layer).min(model.block_count) as u32;

    let reason = if layers == 0 {
        format!(
            "CPU only: {} free VRAM cannot hold a single layer ({} each)",
            crate::system::human_bytes(free),
            crate::system::human_bytes(cost_per_layer)
        )
    } else {
        format!(
            "partial offload: {layers}/{total_layers} layers fit in {} free VRAM",
            crate::system::human_bytes(free)
        )
    };

    OffloadPlan {
        n_gpu_layers: layers,
        total_layers,
        reason,
        estimated_vram_bytes: layers as u64 * cost_per_layer + COMPUTE_OVERHEAD_BYTES,
        free_vram_bytes: Some(free),
        kv_cache_bytes: kv,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(size_gb: f64, blocks: u64, embed: u64, heads: u64, kv_heads: u64) -> ModelEntry {
        ModelEntry {
            id: "test".into(),
            name: "test".into(),
            path: Default::default(),
            size_bytes: (size_gb * 1024.0 * 1024.0 * 1024.0) as u64,
            family: "llama".into(),
            quant: "Q4_K_M".into(),
            context_length: 131072,
            block_count: blocks,
            embedding_length: embed,
            head_count: heads,
            head_count_kv: kv_heads,
            chat_template: "gguf-embedded".into(),
            source: None,
            added_at: 0,
        }
    }

    /// Llama 3.1 8B Q4_K_M on a 16 GB card should go fully on the GPU.
    #[test]
    fn full_offload_when_it_fits() {
        let m = model(4.9, 32, 4096, 32, 8);
        let plan = plan(&m, 4096, Some(15 * 1024 * 1024 * 1024), 1024 * 1024 * 1024, None);
        assert!(plan.is_full_offload(), "{}", plan.reason);
        assert_eq!(plan.n_gpu_layers, 33);
    }

    /// The same model on a 6 GB card must fall back to a partial split rather
    /// than trying — and failing — to load everything.
    #[test]
    fn partial_offload_on_small_card() {
        let m = model(4.9, 32, 4096, 32, 8);
        let plan = plan(&m, 4096, Some(6 * 1024 * 1024 * 1024), 1024 * 1024 * 1024, None);
        assert!(!plan.is_full_offload());
        assert!(plan.n_gpu_layers > 0 && plan.n_gpu_layers < 32, "{}", plan.reason);
    }

    #[test]
    fn no_gpu_means_cpu_only() {
        let m = model(4.9, 32, 4096, 32, 8);
        assert_eq!(plan(&m, 4096, None, 0, None).n_gpu_layers, 0);
    }

    #[test]
    fn manual_override_wins() {
        let m = model(4.9, 32, 4096, 32, 8);
        assert_eq!(plan(&m, 4096, None, 0, Some(12)).n_gpu_layers, 12);
    }

    /// Grouped-query attention should be reflected in the KV estimate: 8 KV
    /// heads must cost a quarter of what 32 would.
    #[test]
    fn gqa_shrinks_kv_cache() {
        let gqa = kv_cache_bytes(&model(4.9, 32, 4096, 32, 8), 4096);
        let mha = kv_cache_bytes(&model(4.9, 32, 4096, 32, 32), 4096);
        assert_eq!(mha / gqa, 4);
    }
}
