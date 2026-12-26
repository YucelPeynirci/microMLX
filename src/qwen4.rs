//! Qwen4-MoE (`qwen4_moe`) forward pass on MLX with:
//! - Per-layer bounded LRFU expert slot caching (`pread` from safetensors, zero disk copies)
//! - Zero-RAM `pread` PLE n-gram hash table lookup
//! - GatedDeltaNet linear attention (`mlx::fast::gated_delta_update`)
//! - Full attention with QSA sparse block indexer and partial RoPE
//! - Low-rank gated HyperConnections (`hc_count = 4`)

use crate::experts::{ExpertLayerSpec, ExpertProjKeys, LayerExpertCache};
use crate::kv_cache::{AttentionCache, LayerCache, LinearCache, ModelCache};
use crate::mlx::{Array, Dtype};
use crate::safetensors::SafetensorsStore;
use serde::Deserialize;
use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::vision::{Qwen4VisionTower, VisionConfig};

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfigFile {
    pub model_type: String,
    pub text_config: TextConfig,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
    #[serde(default = "default_vision_start_id")]
    pub vision_start_token_id: i32,
    #[serde(default = "default_vision_end_id")]
    pub vision_end_token_id: i32,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: i32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: i32,
    #[serde(default)]
    pub quantization: Option<serde_json::Value>,
    #[serde(default)]
    pub quantization_config: Option<serde_json::Value>,
}

fn default_vision_start_id() -> i32 { 248053 }
fn default_vision_end_id() -> i32 { 248054 }
fn default_image_token_id() -> i32 { 248056 }
fn default_video_token_id() -> i32 { 248057 }

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    pub rope_theta: f32,
    #[serde(default = "default_one_f32")]
    pub partial_rotary_factor: f32,
    #[serde(default = "default_mrope_section")]
    pub mrope_section: [usize; 3],
}

fn default_mrope_section() -> [usize; 3] {
    [11, 11, 10]
}

fn default_one_f32() -> f32 {
    1.0
}
fn default_four() -> usize {
    4
}
fn default_eps() -> f32 {
    1e-6
}
fn default_max_pos() -> usize {
    1048576
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    pub rope_parameters: RopeParams,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ple_embed_dim: usize,
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default = "default_four")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_four")]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default)]
    pub output_gate_type: Option<String>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub eos_token_id: serde_json::Value,
}

impl TextConfig {
    #[allow(dead_code)]
    pub fn primary_eos(&self) -> i32 {
        match &self.eos_token_id {
            serde_json::Value::Number(n) => n.as_i64().unwrap_or(248044) as i32,
            serde_json::Value::Array(arr) => arr
                .first()
                .and_then(|v| v.as_i64())
                .unwrap_or(248044) as i32,
            _ => 248044,
        }
    }

    pub fn is_full_attention(&self, layer_idx: usize) -> bool {
        if let Some(t) = self.layer_types.get(layer_idx) {
            t == "full_attention" || t == "indexed_attention"
        } else {
            (layer_idx + 1) % self.full_attention_interval == 0
        }
    }

    pub fn rotary_dim(&self) -> i32 {
        (self.head_dim as f32 * self.rope_parameters.partial_rotary_factor) as i32
    }
}

/// Per-layer quantization spec parsed from `config.json["quantization"]`.
#[derive(Debug, Clone)]
pub struct QuantMap {
    default_group_size: i32,
    default_bits: i32,
    overrides: HashMap<String, (i32, i32)>,
}

impl QuantMap {
    fn from_value(v: Option<&serde_json::Value>) -> Self {
        let mut default_group_size = 64;
        let mut default_bits = 4;
        let mut overrides = HashMap::new();
        if let Some(serde_json::Value::Object(map)) = v {
            if let Some(gs) = map.get("group_size").and_then(|x| x.as_i64()) {
                default_group_size = gs as i32;
            }
            if let Some(b) = map.get("bits").and_then(|x| x.as_i64()) {
                default_bits = b as i32;
            }
            for (k, val) in map {
                if let serde_json::Value::Object(sub) = val {
                    let gs = sub
                        .get("group_size")
                        .and_then(|x| x.as_i64())
                        .map(|x| x as i32)
                        .unwrap_or(default_group_size);
                    let bits = sub
                        .get("bits")
                        .and_then(|x| x.as_i64())
                        .map(|x| x as i32)
                        .unwrap_or(default_bits);
                    overrides.insert(k.clone(), (gs, bits));
                }
            }
        }
        Self {
            default_group_size,
            default_bits,
            overrides,
        }
    }

    fn get(&self, key: &str) -> (i32, i32) {
        self.overrides
            .get(key)
            .copied()
            .unwrap_or((self.default_group_size, self.default_bits))
    }
}

/// Linear layer supporting both quantized affine (3/4/6/8-bit) and dense BF16/F16 weights.
enum Linear {
    Quantized {
        weight: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    },
    Dense {
        weight: Array, // [out, in]
    },
}

impl Linear {
    fn load(store: &SafetensorsStore, qmap: &QuantMap, prefix: &str) -> io::Result<Self> {
        let w_key = format!("{prefix}.weight");
        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        if store.contains(&s_key) {
            let (group_size, bits) = qmap.get(prefix);
            let weight = store.load(&w_key)?;
            let scales = store.load(&s_key)?;
            let biases = store.load(&b_key)?;
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            })
        } else {
            let weight = store.load(&w_key)?;
            Ok(Self::Dense { weight })
        }
    }

    fn forward(&self, x: &Array) -> Array {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => Array::quantized_matmul(x, weight, scales, Some(biases), true, *group_size, *bits),
            Self::Dense { weight } => {
                // x @ weight.T
                let wt = weight.transpose(&[1, 0]);
                x.matmul(&wt)
            }
        }
    }
}

enum Embedding {
    Quantized {
        weight: Array,
        scales: Array,
        biases: Array,
        group_size: i32,
        bits: i32,
    },
    Dense {
        weight: Array,
    },
}

impl Embedding {
    fn load(store: &SafetensorsStore, qmap: &QuantMap, prefix: &str) -> io::Result<Self> {
        let w_key = format!("{prefix}.weight");
        let s_key = format!("{prefix}.scales");
        let b_key = format!("{prefix}.biases");
        if store.contains(&s_key) {
            let (group_size, bits) = qmap.get(prefix);
            Ok(Self::Quantized {
                weight: store.load(&w_key)?,
                scales: store.load(&s_key)?,
                biases: store.load(&b_key)?,
                group_size,
                bits,
            })
        } else {
            Ok(Self::Dense {
                weight: store.load(&w_key)?,
            })
        }
    }

    fn forward(&self, ids: &Array) -> Array {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => {
                let w = weight.take(ids, 0);
                let s = scales.take(ids, 0);
                let b = biases.take(ids, 0);
                Array::dequantize(&w, &s, Some(&b), *group_size, *bits, Dtype::BF16)
            }
            Self::Dense { weight } => weight.take(ids, 0),
        }
    }

    fn as_linear(&self, x: &Array) -> Array {
        match self {
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => Array::quantized_matmul(x, weight, scales, Some(biases), true, *group_size, *bits),
            Self::Dense { weight } => x.matmul(&weight.transpose(&[1, 0])),
        }
    }
}

fn load_norm_weight(store: &SafetensorsStore, key: &str, fold_one: bool) -> io::Result<Array> {
    let w = store.load(key)?;
    if fold_one {
        Ok(w.add_f32(1.0))
    } else {
        Ok(w)
    }
}

fn grouped_rms_norm(x: &Array, weight: &Array, group_size: i32, eps: f32) -> Array {
    let shape = x.shape();
    let last = *shape.last().unwrap();
    let mut gshape = shape[..shape.len() - 1].to_vec();
    gshape.push(last / group_size);
    gshape.push(group_size);
    let normed = Array::fast_rms_norm(&x.reshape(&gshape), None, eps).reshape(&shape);
    normed.mul(weight)
}

struct GatedResidual {
    hc: i32,
    d: i32,
    eps: f32,
    hc_norm: Array,
    mix_down: Linear,
    mix_up: Linear,
    block_inject: Option<Linear>,
}

impl GatedResidual {
    fn load(
        store: &SafetensorsStore,
        qmap: &QuantMap,
        prefix: &str,
        cfg: &TextConfig,
        use_combine: bool,
        fold_one: bool,
    ) -> io::Result<Self> {
        let hc_norm = load_norm_weight(store, &format!("{prefix}.hc_norm.weight"), fold_one)?;
        let mix_down = Linear::load(store, qmap, &format!("{prefix}.input_mix_weight_down"))?;
        let mix_up = Linear::load(store, qmap, &format!("{prefix}.input_mix_weight_up"))?;
        let block_inject = if use_combine {
            Some(Linear::load(
                store,
                qmap,
                &format!("{prefix}.block_inject_weight"),
            )?)
        } else {
            None
        };
        Ok(Self {
            hc: cfg.hc_count as i32,
            d: cfg.hidden_size as i32,
            eps: cfg.rms_norm_eps,
            hc_norm,
            mix_down,
            mix_up,
            block_inject,
        })
    }

    fn forward(&self, hyper: &Array) -> (Array, Option<Array>) {
        let b = hyper.dim(0);
        let s = hyper.dim(1);
        let normed = grouped_rms_norm(hyper, &self.hc_norm, self.d, self.eps);
        let down = self.mix_down.forward(&normed);
        let w = down.mul_f32(1.0 / self.hc as f32).silu();
        let w = self.mix_up.forward(&w).sigmoid().reshape(&[b, s, self.hc, self.d]);
        let mixed = w
            .mul(&normed.reshape(&[b, s, self.hc, self.d]))
            .mean(-2, false);
        let inject = self.block_inject.as_ref().map(|bi| {
            bi.forward(&normed)
                .mul_f32(1.0 / self.hc as f32)
                .sigmoid()
                .mul_f32(2.0)
        });
        (mixed, inject)
    }
}

fn inject_residual(hyper: &Array, x: &Array, inject: &Array) -> Array {
    let b = x.dim(0);
    let s = x.dim(1);
    let hc = inject.dim(2);
    let d = x.dim(2);
    let scaled = x.expand_dims(-2).mul(&inject.expand_dims(-1)).reshape(&[b, s, hc * d]);
    hyper.add(&scaled)
}

struct PleShardMeta {
    w_shard: usize,
    w_offset: u64,
    s_shard: usize,
    s_offset: u64,
    b_shard: usize,
    b_offset: u64,
}

/// Zero-RAM PLE n-gram embedding layer using pre-resolved mmap/pread shard handles.
struct PleLayer {
    store: Arc<SafetensorsStore>,
    shards: Vec<PleShardMeta>,
    shard_rows: usize,
    w_row_bytes: usize,
    s_row_bytes: usize,
    w_cols: i32,
    s_cols: i32,
    w_dtype: Dtype,
    s_dtype: Dtype,
    group_size: i32,
    bits: i32,
    weight_scale: f32,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_heads: usize,
    eos_token_id: i64,
    mults: Vec<i64>,
    sizes: Vec<i64>,
    offsets: Vec<i64>,
    d: i32,
    hc: i32,
    eps: f32,
    short_conv_state_len: i32,
    key_proj: Linear,
    value_proj: Linear,
    norm_key: Array,
    norm_query: Array,
    norm_conv: Array,
    conv1d_weight: Array,
}

impl PleLayer {
    fn load(
        store: Arc<SafetensorsStore>,
        qmap: &QuantMap,
        prefix: &str,
        cfg: &TextConfig,
        fold_one: bool,
    ) -> io::Result<Self> {
        let emb_prefix = format!("{prefix}.ple_embedding");
        let mults_arr = store.load(&format!("{emb_prefix}.layer_multipliers"))?;
        let sizes_arr = store.load(&format!("{emb_prefix}.ngram_heads_vocab_sizes"))?;
        let offsets_arr = store.load(&format!("{emb_prefix}.ngram_heads_offsets"))?;

        let read_i64_vec = |a: &Array| -> Vec<i64> {
            a.to_bytes()
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let mults = read_i64_vec(&mults_arr);
        let sizes = read_i64_vec(&sizes_arr);
        let offsets = read_i64_vec(&offsets_arr);

        let weight_scale = if store.contains(&format!("{emb_prefix}.ngram_embedding.weight_scale")) {
            store
                .load(&format!("{emb_prefix}.ngram_embedding.weight_scale"))?
                .item_f32()
        } else {
            1.0
        };

        let shard_prefix = format!("{emb_prefix}.ngram_embedding.shards");
        let mut shards = Vec::new();
        let mut shard_i = 0usize;
        while let (Some(wm), Some(sm), Some(bm)) = (
            store.meta(&format!("{shard_prefix}.{shard_i}.weight")),
            store.meta(&format!("{shard_prefix}.{shard_i}.scales")),
            store.meta(&format!("{shard_prefix}.{shard_i}.biases")),
        ) {
            shards.push(PleShardMeta {
                w_shard: wm.shard_idx,
                w_offset: wm.file_offset,
                s_shard: sm.shard_idx,
                s_offset: sm.file_offset,
                b_shard: bm.shard_idx,
                b_offset: bm.file_offset,
            });
            shard_i += 1;
        }
        if shards.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "missing PLE shard 0 weight",
            ));
        }
        let s0_w = store.meta(&format!("{shard_prefix}.0.weight")).unwrap();
        let s0_s = store.meta(&format!("{shard_prefix}.0.scales")).unwrap();
        let shard_rows = s0_w.shape[0] as usize;
        let w_row_bytes = s0_w.nbytes / shard_rows;
        let s_row_bytes = s0_s.nbytes / shard_rows;
        let w_cols = s0_w.shape[1];
        let s_cols = s0_s.shape[1];
        let w_dtype = s0_w.dtype;
        let s_dtype = s0_s.dtype;
        let (group_size, bits) = qmap.get(&format!("{shard_prefix}.0"));

        let key_proj = Linear::load(&store, qmap, &format!("{prefix}.key_proj"))?;
        let value_proj = Linear::load(&store, qmap, &format!("{prefix}.value_proj"))?;
        let norm_key = load_norm_weight(&store, &format!("{prefix}.norm_key.weight"), fold_one)?;
        let norm_query = load_norm_weight(&store, &format!("{prefix}.norm_query.weight"), fold_one)?;
        let norm_conv = load_norm_weight(&store, &format!("{prefix}.norm_conv.weight"), fold_one)?;
        let mut conv1d_weight = store.load(&format!("{prefix}.conv1d.weight"))?;
        if conv1d_weight.ndim() == 3 && conv1d_weight.dim(1) == 1 {
            conv1d_weight = conv1d_weight.transpose(&[0, 2, 1]);
        }

        let k = cfg.ple_conv_kernel_size as i32;
        let dilation = cfg.ngram_size as i32;
        let ngram_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;

        Ok(Self {
            store,
            shards,
            shard_rows,
            w_row_bytes,
            s_row_bytes,
            w_cols,
            s_cols,
            w_dtype,
            s_dtype,
            group_size,
            bits,
            weight_scale,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            ngram_heads,
            eos_token_id: cfg.primary_eos() as i64,
            mults,
            sizes,
            offsets,
            d: cfg.hidden_size as i32,
            hc: cfg.hc_count as i32,
            eps: cfg.rms_norm_eps,
            short_conv_state_len: (k - 1) * dilation,
            key_proj,
            value_proj,
            norm_key,
            norm_query,
            norm_conv,
            conv1d_weight,
        })
    }

    fn lookup_embeddings(
        &self,
        ids: &[i32],
        cache: &mut LinearCache,
        save_after_first: Option<&mut LinearCache>,
    ) -> io::Result<Array> {
        let s = ids.len();
        let n = self.ngram_size;
        let eos = self.eos_token_id;

        // Recover previous n-1 tokens from CPU shadow cache (zero GPU-CPU sync).
        let mut prev: Vec<i64> = if let Some(ref p) = cache.ple_ngram_prev_cpu {
            p.iter().map(|&v| v as i64).collect()
        } else if let Some(ref p) = cache.ple_ngram_prev {
            p.to_vec_i32().into_iter().map(|v| v as i64).collect()
        } else {
            vec![eos; n - 1]
        };
        let mut history = Vec::with_capacity(n - 1 + s);
        history.extend_from_slice(&prev);
        for &id in ids {
            history.push(id as i64);
        }
        if let Some(snap) = save_after_first {
            if s >= 2 {
                let first_prev: Vec<i32> = history[1..n].iter().map(|&v| v as i32).collect();
                snap.ple_ngram_prev = Some(Array::from_i32_slice(&first_prev, &[1, (n - 1) as i32]));
                snap.ple_ngram_prev_cpu = Some(first_prev);
            }
        }
        // Save last n-1 tokens into both CPU shadow cache and MLX array (for SSD persistence).
        prev = history[history.len() - (n - 1)..].to_vec();
        let prev_i32: Vec<i32> = prev.iter().map(|&v| v as i32).collect();
        cache.ple_ngram_prev = Some(Array::from_i32_slice(&prev_i32, &[1, (n - 1) as i32]));
        cache.ple_ngram_prev_cpu = Some(prev_i32);

        // Read all (s * ngram_heads) rows via `pread`.
        let total_rows = s * self.ngram_heads;
        let mut w_buf = vec![0u8; total_rows * self.w_row_bytes];
        let mut s_buf = vec![0u8; total_rows * self.s_row_bytes];
        let mut b_buf = vec![0u8; total_rows * self.s_row_bytes];

        for t in 0..s {
            // Build n-gram tokens for position t (older tokens past EOS become EOS).
            let mut toks = vec![0i64; n];
            toks[0] = history[t + n - 1];
            toks[1] = history[t + n - 2];
            for step in 2..n {
                toks[step] = if toks[step - 1] == eos {
                    eos
                } else {
                    history[t + n - 1 - step]
                };
            }

            let mut mixed = toks[0].wrapping_mul(self.mults[0]);
            for step in 1..n {
                mixed ^= toks[step].wrapping_mul(self.mults[step]);
                let lo = (step - 1) * self.heads_per_ngram;
                for h_off in 0..self.heads_per_ngram {
                    let h = lo + h_off;
                    let sz = self.sizes[h];
                    // Python-compatible non-negative modulo (rem_euclid)
                    let local_in_head = mixed.rem_euclid(sz) as usize;
                    let global_row = self.offsets[h] as usize + local_in_head;
                    let shard = global_row / self.shard_rows;
                    let row_in_shard = global_row % self.shard_rows;

                    let dst_idx = t * self.ngram_heads + h;
                    let w_off = dst_idx * self.w_row_bytes;
                    let s_off = dst_idx * self.s_row_bytes;

                    let sm = &self.shards[shard];
                    self.store.copy_bytes(
                        sm.w_shard,
                        sm.w_offset + (row_in_shard * self.w_row_bytes) as u64,
                        &mut w_buf[w_off..w_off + self.w_row_bytes],
                    )?;
                    self.store.copy_bytes(
                        sm.s_shard,
                        sm.s_offset + (row_in_shard * self.s_row_bytes) as u64,
                        &mut s_buf[s_off..s_off + self.s_row_bytes],
                    )?;
                    self.store.copy_bytes(
                        sm.b_shard,
                        sm.b_offset + (row_in_shard * self.s_row_bytes) as u64,
                        &mut b_buf[s_off..s_off + self.s_row_bytes],
                    )?;
                }
            }
        }

        let w_arr = Array::from_bytes(&w_buf, &[total_rows as i32, self.w_cols], self.w_dtype);
        let mut s_arr = Array::from_bytes(&s_buf, &[total_rows as i32, self.s_cols], self.s_dtype);
        let mut b_arr = Array::from_bytes(&b_buf, &[total_rows as i32, self.s_cols], self.s_dtype);
        if (self.weight_scale - 1.0).abs() > 1e-7 {
            s_arr = s_arr.mul_f32(self.weight_scale);
            b_arr = b_arr.mul_f32(self.weight_scale);
        }
        let deq = Array::dequantize(&w_arr, &s_arr, Some(&b_arr), self.group_size, self.bits, Dtype::BF16);
        let head_dim = deq.dim(1);
        Ok(deq.reshape(&[1, s as i32, self.ngram_heads as i32 * head_dim]))
    }

    fn forward(
        &self,
        hidden: &Array,
        ids: &[i32],
        cache: &mut LinearCache,
        mut save_after_first: Option<&mut LinearCache>,
    ) -> io::Result<Array> {
        let b = hidden.dim(0);
        let s = hidden.dim(1);
        let emb = self.lookup_embeddings(ids, cache, save_after_first.as_deref_mut())?;

        let key = grouped_rms_norm(&self.key_proj.forward(&emb), &self.norm_key, self.d, self.eps)
            .reshape(&[b, s, self.hc, self.d]);
        let value = self.value_proj.forward(&emb);
        let query = grouped_rms_norm(hidden, &self.norm_query, self.d, self.eps)
            .reshape(&[b, s, self.hc, self.d]);

        let gate = key
            .mul(&query)
            .sum(-1, true)
            .mul_f32(1.0 / (self.d as f32).sqrt());
        let gate = gate.abs().maximum_f32(1e-6).sqrt().mul(&gate.sign());
        let gated = gate
            .sigmoid()
            .mul(&value.expand_dims(-2))
            .reshape(&[b, s, self.hc * self.d]);

        let conv_in_x = grouped_rms_norm(&gated, &self.norm_conv, self.d, self.eps);
        let n = self.short_conv_state_len;
        let state = match &cache.ple_conv_state {
            Some(st) => st.clone(),
            None => Array::zeros(&[b, n, self.hc * self.d], gated.dtype()),
        };
        let full = Array::concatenate(&[&state, &conv_in_x], 1);
        let full_len = full.dim(1);
        if let Some(snap) = save_after_first {
            if s >= 2 {
                snap.ple_conv_state = Some(
                    full.slice(&[0, full_len - 1 - n, 0], &[b, full_len - 1, self.hc * self.d])
                        .contiguous(),
                );
            }
        }
        cache.ple_conv_state = Some(
            full.slice(&[0, full_len - n, 0], &[b, full_len, self.hc * self.d])
                .contiguous(),
        );
        let conv_out = Array::conv1d(
            &full,
            &self.conv1d_weight,
            1,
            0,
            self.ngram_size as i32,
            self.hc * self.d,
        )
        .silu();

        Ok(gated.add(&conv_out))
    }
}

struct GatedDeltaNet {
    n_k: i32,
    n_v: i32,
    dk: i32,
    dv: i32,
    key_dim: i32,
    conv_dim: i32,
    conv_kernel: i32,
    eps: f32,
    use_sigmoid_gate: bool,
    conv1d_weight: Array,
    in_proj_qkv: Linear,
    in_proj_z: Linear,
    in_proj_b: Linear,
    in_proj_a: Linear,
    dt_bias: Array,
    a_log: Array,
    norm_weight: Array,
    out_proj: Linear,
}

impl GatedDeltaNet {
    fn load(store: &SafetensorsStore, qmap: &QuantMap, prefix: &str, cfg: &TextConfig) -> io::Result<Self> {
        let mut conv1d_weight = store.load(&format!("{prefix}.conv1d.weight"))?;
        if conv1d_weight.ndim() == 3 && conv1d_weight.dim(1) == 1 {
            conv1d_weight = conv1d_weight.transpose(&[0, 2, 1]);
        }
        let n_k = cfg.linear_num_key_heads as i32;
        let n_v = cfg.linear_num_value_heads as i32;
        let dk = cfg.linear_key_head_dim as i32;
        let dv = cfg.linear_value_head_dim as i32;
        let key_dim = dk * n_k;
        let value_dim = dv * n_v;
        let conv_dim = key_dim * 2 + value_dim;
        let use_sigmoid_gate = cfg
            .output_gate_type
            .as_deref()
            .unwrap_or("silu")
            == "sigmoid";

        Ok(Self {
            n_k,
            n_v,
            dk,
            dv,
            key_dim,
            conv_dim,
            conv_kernel: cfg.linear_conv_kernel_dim as i32,
            eps: cfg.rms_norm_eps,
            use_sigmoid_gate,
            conv1d_weight,
            in_proj_qkv: Linear::load(store, qmap, &format!("{prefix}.in_proj_qkv"))?,
            in_proj_z: Linear::load(store, qmap, &format!("{prefix}.in_proj_z"))?,
            in_proj_b: Linear::load(store, qmap, &format!("{prefix}.in_proj_b"))?,
            in_proj_a: Linear::load(store, qmap, &format!("{prefix}.in_proj_a"))?,
            dt_bias: store.load(&format!("{prefix}.dt_bias"))?,
            a_log: store.load(&format!("{prefix}.A_log"))?,
            // linear_attn.norm is NOT folded (+1)
            norm_weight: store.load(&format!("{prefix}.norm.weight"))?,
            out_proj: Linear::load(store, qmap, &format!("{prefix}.out_proj"))?,
        })
    }

    fn forward(
        &self,
        x: &Array,
        cache: &mut LinearCache,
        save_after_first: Option<&mut LinearCache>,
    ) -> Array {
        let b = x.dim(0);
        let s = x.dim(1);
        let mixed_qkv = self.in_proj_qkv.forward(x);
        let z = self.in_proj_z.forward(x).reshape(&[b, s, self.n_v, self.dv]);
        let b_proj = self.in_proj_b.forward(x);
        let a_proj = self.in_proj_a.forward(x);

        let n_keep = self.conv_kernel - 1;
        let conv_state = match &cache.conv_state {
            Some(st) => st.clone(),
            None => Array::zeros(&[b, n_keep, self.conv_dim], x.dtype()),
        };
        let conv_input = Array::concatenate(&[&conv_state, &mixed_qkv], 1);
        let ci_len = conv_input.dim(1);
        let snap_conv = if save_after_first.is_some() && s == 2 {
            Some(
                conv_input
                    .slice(&[0, ci_len - 1 - n_keep, 0], &[b, ci_len - 1, self.conv_dim])
                    .contiguous(),
            )
        } else {
            None
        };
        cache.conv_state = Some(
            conv_input
                .slice(&[0, ci_len - n_keep, 0], &[b, ci_len, self.conv_dim])
                .contiguous(),
        );
        let conv_out = Array::conv1d(&conv_input, &self.conv1d_weight, 1, 0, 1, self.conv_dim).silu();

        let q = conv_out
            .slice(&[0, 0, 0], &[b, s, self.key_dim])
            .reshape(&[b, s, self.n_k, self.dk]);
        let k = conv_out
            .slice(&[0, 0, self.key_dim], &[b, s, 2 * self.key_dim])
            .reshape(&[b, s, self.n_k, self.dk]);
        let v = conv_out
            .slice(&[0, 0, 2 * self.key_dim], &[b, s, self.conv_dim])
            .reshape(&[b, s, self.n_v, self.dv]);

        // normalize_qk: fold dk^-0.5 into q
        let inv_scale = (self.dk as f32).powf(-0.5);
        let inv_sq = inv_scale * inv_scale;
        let rms_eps = 1e-6 * inv_sq;
        let q = Array::fast_rms_norm(&q, None, rms_eps).mul_f32(inv_sq);
        let k = Array::fast_rms_norm(&k, None, rms_eps).mul_f32(inv_scale);

        // g = exp(-exp(A_log.f32) * softplus(a + dt_bias)), beta = sigmoid(b)
        let a_exp = self.a_log.astype(Dtype::F32).exp();
        let sp = a_proj.astype(Dtype::F32).add(&self.dt_bias.astype(Dtype::F32)).softplus();
        let g = a_exp.neg().mul(&sp).exp();
        let beta = b_proj.astype(Dtype::F32).sigmoid();

        let (out, new_state) = if let Some(snap) = save_after_first.filter(|_| s == 2) {
            snap.conv_state = snap_conv;
            let q0 = q.slice(&[0, 0, 0, 0], &[b, 1, self.n_k, self.dk]);
            let k0 = k.slice(&[0, 0, 0, 0], &[b, 1, self.n_k, self.dk]);
            let v0 = v.slice(&[0, 0, 0, 0], &[b, 1, self.n_v, self.dv]);
            let g0 = g.slice(&[0, 0, 0], &[b, 1, self.n_v]);
            let b0 = beta.slice(&[0, 0, 0], &[b, 1, self.n_v]);
            let (out0, st1) = Array::fast_gated_delta_update(
                &q0,
                &k0,
                &v0,
                &g0,
                &b0,
                cache.ssm_state.as_ref(),
            );
            snap.ssm_state = Some(st1.clone());
            let q1 = q.slice(&[0, 1, 0, 0], &[b, 2, self.n_k, self.dk]);
            let k1 = k.slice(&[0, 1, 0, 0], &[b, 2, self.n_k, self.dk]);
            let v1 = v.slice(&[0, 1, 0, 0], &[b, 2, self.n_v, self.dv]);
            let g1 = g.slice(&[0, 1, 0], &[b, 2, self.n_v]);
            let b1 = beta.slice(&[0, 1, 0], &[b, 2, self.n_v]);
            let (out1, st2) = Array::fast_gated_delta_update(&q1, &k1, &v1, &g1, &b1, Some(&st1));
            (Array::concatenate(&[&out0, &out1], 1), st2)
        } else {
            Array::fast_gated_delta_update(
                &q,
                &k,
                &v,
                &g,
                &beta,
                cache.ssm_state.as_ref(),
            )
        };
        cache.ssm_state = Some(new_state);

        // RMSNormGated
        let normed = Array::fast_rms_norm(&out, Some(&self.norm_weight), self.eps);
        let z_f32 = z.astype(Dtype::F32);
        let gate_act = if self.use_sigmoid_gate {
            z_f32.sigmoid()
        } else {
            z_f32.silu()
        };
        let gated = normed
            .mul(&gate_act)
            .astype(x.dtype())
            .reshape(&[b, s, self.n_v * self.dv]);
        self.out_proj.forward(&gated)
    }
}

struct QsaIndexer {
    n_heads: i32,
    head_dim: i32,
    token_budget: i32,
    compress_ratio: i32,
    block_topk: i32,
    rotary_dim: i32,
    rope_theta: f32,
    eps: f32,
    index_qk_proj: Linear,
    q_layernorm: Array,
    k_layernorm: Array,
}

impl QsaIndexer {
    fn load(
        store: &SafetensorsStore,
        qmap: &QuantMap,
        prefix: &str,
        cfg: &TextConfig,
        fold_one: bool,
    ) -> io::Result<Self> {
        Ok(Self {
            n_heads: cfg.indexer_n_heads as i32,
            head_dim: cfg.indexer_head_dim as i32,
            token_budget: cfg.indexer_budget as i32,
            compress_ratio: cfg.indexer_compress_ratio as i32,
            block_topk: (cfg.indexer_budget / cfg.indexer_compress_ratio) as i32,
            rotary_dim: cfg.rotary_dim(),
            rope_theta: cfg.rope_parameters.rope_theta,
            eps: cfg.rms_norm_eps,
            index_qk_proj: Linear::load(store, qmap, &format!("{prefix}.index_qk_proj"))?,
            q_layernorm: load_norm_weight(store, &format!("{prefix}.q_layernorm.weight"), fold_one)?,
            k_layernorm: load_norm_weight(store, &format!("{prefix}.k_layernorm.weight"), fold_one)?,
        })
    }

    /// Update indexer cache and return `Some((tok_indices, valid_mask))` when `kv_len > token_budget`.
    fn forward(&self, x: &Array, cache: &mut AttentionCache) -> Option<(Array, Array)> {
        let b = x.dim(0);
        let s = x.dim(1);
        let r = self.compress_ratio;
        let qk = self.index_qk_proj.forward(x);
        let split = self.n_heads * self.head_dim;
        let q = qk
            .slice(&[0, 0, 0], &[b, s, split])
            .reshape(&[b, s, self.n_heads, self.head_dim]);
        let raw_k = qk
            .slice(&[0, 0, split], &[b, s, split + self.head_dim])
            .reshape(&[b, s, self.head_dim]);

        let prev_offset = cache.idx_offset;

        // Append raw_k into pre-allocated idx_keys: [B, kv_len, head_dim]
        let all_k = cache.update_idx_keys(&raw_k);
        let kv_len = all_k.dim(1);

        // Compute pooled block keys for the newly added S rows.
        let start = kv_len - s - (r - 1);
        let rows = if start < 0 {
            all_k.pad_axis1(-start, 0)
        } else {
            all_k.slice(&[0, start, 0], &[b, kv_len, self.head_dim])
        };
        let m = rows.dim(1) as i64;
        let d = self.head_dim as i64;
        let windows = rows.as_strided(&[b, s, r, self.head_dim], &[m * d, d, d, 1], 0);
        let pooled = windows
            .astype(Dtype::F32)
            .mean(2, false)
            .astype(all_k.dtype());
        let block_keys_new = Array::fast_rms_norm(&pooled, Some(&self.k_layernorm), self.eps);
        let block_keys_new = Array::fast_rope(
            &block_keys_new.expand_dims(1),
            self.rotary_dim,
            false,
            self.rope_theta,
            1.0,
            start,
        )
        .squeeze(1);

        let all_vals = cache.update_idx_values(&block_keys_new);

        if kv_len <= self.token_budget {
            return None;
        }

        let n_blocks = kv_len / r;
        let block_keys = all_vals.slice_strided(
            &[0, r - 1, 0],
            &[b, n_blocks * r, self.head_dim],
            &[1, r, 1],
        );

        let q = Array::fast_rms_norm(&q, Some(&self.q_layernorm), self.eps).transpose(&[0, 2, 1, 3]);
        let q = Array::fast_rope(&q, self.rotary_dim, false, self.rope_theta, 1.0, prev_offset)
            .astype(Dtype::F32);

        // Score all complete blocks: relu(q @ bk^T).sum(heads) / sqrt(head_dim)
        let bk_t = block_keys
            .astype(Dtype::F32)
            .expand_dims(1)
            .transpose(&[0, 1, 3, 2]); // [B, 1, D, n_blocks]
        let mut scores = q
            .matmul(&bk_t)
            .maximum_f32(0.0)
            .sum(1, false)
            .mul_f32(1.0 / (self.head_dim as f32).sqrt()); // [B, S, n_blocks]

        // Mask blocks not yet complete for each query position.
        let n_complete = Array::arange_i32(prev_offset + 1, prev_offset + 1 + s, 1)
            .mul_i32(1); // [S]
        let n_complete_vals: Vec<i32> = (0..s).map(|i| (prev_offset + 1 + i) / r).collect();
        let n_complete_arr = Array::from_i32_slice(&n_complete_vals, &[1, s, 1]);
        let cols = Array::arange_i32(0, n_blocks, 1).reshape(&[1, 1, n_blocks]);
        let vis = cols.less(&n_complete_arr);
        let neg_inf = Array::full_f32(&[1, 1, 1], f32::NEG_INFINITY, Dtype::F32);
        scores = Array::where_cond(&vis, &scores, &neg_inf);
        let _ = n_complete;

        let k = self.block_topk.min(n_blocks);
        let top = scores
            .neg()
            .argpartition(k - 1, -1)
            .slice(&[0, 0, 0], &[b, s, k]);
        let best = scores.take_along_axis(&top, -1);

        // Append each query's own partial block
        let ids = Array::concatenate(&[&top, &n_complete_arr], -1); // [B, S, k+1]
        let r_offs = Array::arange_i32(0, r, 1).reshape(&[1, 1, 1, r]);
        let tok = ids
            .expand_dims(-1)
            .mul_i32(r)
            .add(&r_offs)
            .reshape(&[b, s, (k + 1) * r]);

        let picked_blocks = best.greater_f32(f32::NEG_INFINITY);
        let ones_b = Array::ones(&[b, s, 1], Dtype::Bool);
        let picked = Array::concatenate(&[&picked_blocks, &ones_b], -1).repeat(r, -1);
        let q_max = Array::arange_i32(kv_len - s, kv_len, 1).reshape(&[1, s, 1]);
        let valid = picked.logical_and(&tok.less_equal(&q_max));
        let tok_clamped = tok.minimum_i32(kv_len - 1);

        Some((tok_clamped, valid))
    }
}

struct FullAttention {
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    rotary_dim: i32,
    rope_theta: f32,
    scale: f32,
    eps: f32,
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    q_norm: Array,
    k_norm: Array,
    indexer: QsaIndexer,
}

impl FullAttention {
    fn load(
        store: &SafetensorsStore,
        qmap: &QuantMap,
        prefix: &str,
        cfg: &TextConfig,
        fold_one: bool,
    ) -> io::Result<Self> {
        Ok(Self {
            n_heads: cfg.num_attention_heads as i32,
            n_kv_heads: cfg.num_key_value_heads as i32,
            head_dim: cfg.head_dim as i32,
            rotary_dim: cfg.rotary_dim(),
            rope_theta: cfg.rope_parameters.rope_theta,
            scale: (cfg.head_dim as f32).powf(-0.5),
            eps: cfg.rms_norm_eps,
            q_proj: Linear::load(store, qmap, &format!("{prefix}.q_proj"))?,
            k_proj: Linear::load(store, qmap, &format!("{prefix}.k_proj"))?,
            v_proj: Linear::load(store, qmap, &format!("{prefix}.v_proj"))?,
            o_proj: Linear::load(store, qmap, &format!("{prefix}.o_proj"))?,
            q_norm: load_norm_weight(store, &format!("{prefix}.q_norm.weight"), fold_one)?,
            k_norm: load_norm_weight(store, &format!("{prefix}.k_norm.weight"), fold_one)?,
            indexer: QsaIndexer::load(store, qmap, &format!("{prefix}.indexer"), cfg, fold_one)?,
        })
    }

    fn forward(
        &self,
        x: &Array,
        cache: &mut AttentionCache,
        mrope: Option<&(Array, Array)>,
        rope_delta: i32,
    ) -> Array {
        let b = x.dim(0);
        let s = x.dim(1);
        let offset = cache.offset + rope_delta;

        let qg = self
            .q_proj
            .forward(x)
            .reshape(&[b, s, self.n_heads, 2 * self.head_dim]);
        let q = qg.slice(&[0, 0, 0, 0], &[b, s, self.n_heads, self.head_dim]);
        let gate = qg
            .slice(&[0, 0, 0, self.head_dim], &[b, s, self.n_heads, 2 * self.head_dim])
            .reshape(&[b, s, self.n_heads * self.head_dim]);

        let q = Array::fast_rms_norm(&q, Some(&self.q_norm), self.eps).transpose(&[0, 2, 1, 3]);
        let k = Array::fast_rms_norm(
            &self
                .k_proj
                .forward(x)
                .reshape(&[b, s, self.n_kv_heads, self.head_dim]),
            Some(&self.k_norm),
            self.eps,
        )
        .transpose(&[0, 2, 1, 3]);
        let v = self
            .v_proj
            .forward(x)
            .reshape(&[b, s, self.n_kv_heads, self.head_dim])
            .transpose(&[0, 2, 1, 3]);

        let (q, k) = if let Some((cos, sin)) = mrope {
            (
                apply_mrope_rotary(&q, cos, sin, self.rotary_dim),
                apply_mrope_rotary(&k, cos, sin, self.rotary_dim),
            )
        } else {
            (
                Array::fast_rope(&q, self.rotary_dim, false, self.rope_theta, 1.0, offset),
                Array::fast_rope(&k, self.rotary_dim, false, self.rope_theta, 1.0, offset),
            )
        };

        let (k_all, v_all) = cache.update_kv(&k, &v);
        let kv_len = k_all.dim(2);

        let out = if let Some((tok, valid)) = self.indexer.forward(x, cache) {
            if s == 1 {
                // Sparse decode: gather only the picked keys & values!
                let idx_1d = tok.reshape(&[tok.dim(2)]);
                let k_sel = k_all.take(&idx_1d, 2); // [1, H_kv, K_sel, D]
                let v_sel = v_all.take(&idx_1d, 2);
                let mask = valid.expand_dims(1); // [1, 1, 1, K_sel]
                Array::fast_sdpa(&q, &k_sel, &v_sel, self.scale, "", Some(&mask))
            } else {
                // Sparse prefill: build dense boolean selection mask [B, 1, S, kv_len]
                let kv_len_arr = Array::full_i32(&[1, 1, 1], kv_len);
                let tok_masked = Array::where_cond(&valid, &tok, &kv_len_arr);
                let keep = Array::zeros(&[b, s, kv_len + 1], Dtype::Bool);
                let trues = Array::ones(&tok_masked.shape(), Dtype::Bool);
                let mask = keep
                    .put_along_axis(&tok_masked, &trues, -1)
                    .slice(&[0, 0, 0], &[b, s, kv_len])
                    .expand_dims(1);
                Array::fast_sdpa(&q, &k_all, &v_all, self.scale, "", Some(&mask))
            }
        } else {
            let mode = if s > 1 { "causal" } else { "" };
            Array::fast_sdpa(&q, &k_all, &v_all, self.scale, mode, None)
        };

        let out = out
            .transpose(&[0, 2, 1, 3])
            .reshape(&[b, s, self.n_heads * self.head_dim]);
        self.o_proj.forward(&out.mul(&gate.sigmoid()))
    }
}

struct SharedMlp {
    gate_proj: Linear,
    up_proj: Linear,
    down_proj: Linear,
}

impl SharedMlp {
    fn load(store: &SafetensorsStore, qmap: &QuantMap, prefix: &str) -> io::Result<Self> {
        Ok(Self {
            gate_proj: Linear::load(store, qmap, &format!("{prefix}.gate_proj"))?,
            up_proj: Linear::load(store, qmap, &format!("{prefix}.up_proj"))?,
            down_proj: Linear::load(store, qmap, &format!("{prefix}.down_proj"))?,
        })
    }

    fn forward(&self, x: &Array) -> Array {
        let h = self.gate_proj.forward(x).silu().mul(&self.up_proj.forward(x));
        self.down_proj.forward(&h)
    }
}

struct SparseMoeBlock {
    top_k: i32,
    gate: Linear,
    experts: LayerExpertCache,
    shared_expert: SharedMlp,
    shared_expert_gate: Linear,
}

impl SparseMoeBlock {
    fn load(
        store: Arc<SafetensorsStore>,
        qmap: &QuantMap,
        prefix: &str,
        cfg: &TextConfig,
        initial_slots: usize,
    ) -> io::Result<Self> {
        let gate = Linear::load(&store, qmap, &format!("{prefix}.gate"))?;
        let shared_expert = SharedMlp::load(&store, qmap, &format!("{prefix}.shared_expert"))?;
        let shared_expert_gate = Linear::load(&store, qmap, &format!("{prefix}.shared_expert_gate"))?;

        let proj_keys = |name: &str| {
            let p = format!("{prefix}.switch_mlp.{name}");
            let (group_size, bits) = qmap.get(&p);
            ExpertProjKeys {
                weight: format!("{p}.weight"),
                scales: format!("{p}.scales"),
                biases: format!("{p}.biases"),
                group_size,
                bits,
            }
        };
        let spec = ExpertLayerSpec {
            num_experts: cfg.num_experts,
            gate: proj_keys("gate_proj"),
            up: proj_keys("up_proj"),
            down: proj_keys("down_proj"),
        };
        let experts = LayerExpertCache::new(store, spec, initial_slots)?;

        Ok(Self {
            top_k: cfg.num_experts_per_tok as i32,
            gate,
            experts,
            shared_expert,
            shared_expert_gate,
        })
    }

    fn forward(&mut self, x: &Array) -> io::Result<Array> {
        let b = x.dim(0);
        let s = x.dim(1);
        let logits = self.gate.forward(&x.astype(Dtype::F32));
        let idx = logits
            .neg()
            .argpartition(self.top_k - 1, -1)
            .slice(&[0, 0, 0], &[b, s, self.top_k]);
        let top_logits = logits.take_along_axis(&idx, -1);
        let weights = top_logits.softmax(-1).expand_dims(-1); // [B, S, K, 1]

        let routed = self
            .experts
            .forward(x, &idx)?
            .mul(&weights)
            .sum(-2, false)
            .astype(x.dtype());
        let shared = self
            .shared_expert_gate
            .forward(x)
            .sigmoid()
            .mul(&self.shared_expert.forward(x));
        Ok(routed.add(&shared))
    }
}

enum AttnBlock {
    Full(FullAttention),
    Linear(GatedDeltaNet),
}

struct DecoderLayer {
    ple: Option<PleLayer>,
    attn_hc: GatedResidual,
    attn: AttnBlock,
    mlp_hc: GatedResidual,
    mlp: SparseMoeBlock,
}

struct MtpHead {
    eps: f32,
    hc: i32,
    d: i32,
    pre_fc_norm_embedding: Array,
    pre_fc_norm_hidden: Array,
    fc_embedding: Linear,
    fc_hidden: Linear,
    attn_hc: GatedResidual,
    attn: FullAttention,
    mlp_hc: GatedResidual,
    mlp: SparseMoeBlock,
    final_mixer: GatedResidual,
}

impl MtpHead {
    fn load(
        store: Arc<SafetensorsStore>,
        qmap: &QuantMap,
        cfg: &TextConfig,
        initial_slots: usize,
        fold_one: bool,
    ) -> io::Result<Option<Self>> {
        if !store.contains("mtp.fc_embedding.weight") {
            return Ok(None);
        }
        let pre_fc_norm_embedding =
            load_norm_weight(&store, "mtp.pre_fc_norm_embedding.weight", fold_one)?;
        let pre_fc_norm_hidden =
            load_norm_weight(&store, "mtp.pre_fc_norm_hidden.weight", fold_one)?;
        let fc_embedding = Linear::load(&store, qmap, "mtp.fc_embedding")?;
        let fc_hidden = Linear::load(&store, qmap, "mtp.fc_hidden")?;
        let attn_hc = GatedResidual::load(
            &store,
            qmap,
            "mtp.layers.0.attn_hyper_connection",
            cfg,
            true,
            fold_one,
        )?;
        let attn = FullAttention::load(&store, qmap, "mtp.layers.0.self_attn", cfg, fold_one)?;
        let mlp_hc = GatedResidual::load(
            &store,
            qmap,
            "mtp.layers.0.mlp_hyper_connection",
            cfg,
            true,
            fold_one,
        )?;
        let mlp = SparseMoeBlock::load(
            Arc::clone(&store),
            qmap,
            "mtp.layers.0.mlp",
            cfg,
            initial_slots,
        )?;
        let final_mixer = GatedResidual::load(
            &store,
            qmap,
            "mtp.hyper_connection_mixer",
            cfg,
            false,
            fold_one,
        )?;
        Ok(Some(Self {
            eps: cfg.rms_norm_eps,
            hc: cfg.hc_count as i32,
            d: cfg.hidden_size as i32,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            attn_hc,
            attn,
            mlp_hc,
            mlp,
            final_mixer,
        }))
    }

    fn forward(
        &mut self,
        h_main: &Array,
        next_ids: &[i32],
        embed_tokens: &Embedding,
        lm_head: Option<&Linear>,
        mtp_cache: &mut AttentionCache,
        rope_delta: i32,
    ) -> io::Result<Array> {
        let s = next_ids.len() as i32;
        let ids_arr = Array::from_i32_slice(next_ids, &[1, s]);
        let emb = embed_tokens.forward(&ids_arr);
        let e = self.fc_embedding.forward(&Array::fast_rms_norm(
            &emb,
            Some(&self.pre_fc_norm_embedding),
            self.eps,
        ));
        let h_norm = grouped_rms_norm(h_main, &self.pre_fc_norm_hidden, self.d, self.eps)
            .reshape(&[1, s, self.hc, self.d]);
        let h_proj = self.fc_hidden.forward(&h_norm);
        let mut h = h_proj
            .add(&e.expand_dims(-2))
            .reshape(&[1, s, self.hc * self.d]);

        let (x_a, inj_a) = self.attn_hc.forward(&h);
        let a_out = self.attn.forward(&x_a, mtp_cache, None, rope_delta);
        h = inject_residual(&h, &a_out, inj_a.as_ref().unwrap());

        let (x_m, inj_m) = self.mlp_hc.forward(&h);
        let m_out = self.mlp.forward(&x_m)?;
        h = inject_residual(&h, &m_out, inj_m.as_ref().unwrap());

        let (mut out, _) = self.final_mixer.forward(&h);
        if s > 1 {
            out = out.slice(&[0, s - 1, 0], &[1, s, self.d]);
        }
        let logits = match lm_head {
            Some(head) => head.forward(&out),
            None => embed_tokens.as_linear(&out),
        };
        Ok(logits)
    }
}

pub struct Qwen4Model {
    pub config: TextConfig,
    pub vision_config: Option<VisionConfig>,
    pub image_token_id: i32,
    pub video_token_id: i32,
    model_dir: PathBuf,
    vision_tower: Option<Qwen4VisionTower>,
    embed_tokens: Embedding,
    layers: Vec<DecoderLayer>,
    final_mixer: GatedResidual,
    lm_head: Option<Linear>,
    mtp: Option<MtpHead>,
    pub last_hidden: Option<Array>,
    layer_is_full: Vec<bool>,
    current_expert_slots: usize,
    bytes_per_slot_all_layers: u64,
}

impl Qwen4Model {
    pub fn load(model_dir: &Path, initial_expert_slots: usize) -> io::Result<Self> {
        let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))?;
        let file_cfg: ModelConfigFile = serde_json::from_str(&cfg_text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let qmap = QuantMap::from_value(
            file_cfg
                .quantization
                .as_ref()
                .or(file_cfg.quantization_config.as_ref()),
        );
        let cfg = file_cfg.text_config;

        let store = Arc::new(SafetensorsStore::open(model_dir)?);

        // Detect key prefix (`language_model.` vs `model.language_model.` vs flat)
        let prefix = if store.contains("language_model.model.embed_tokens.weight") {
            "language_model."
        } else if store.contains("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else {
            ""
        };
        let model_prefix = if prefix == "model.language_model." {
            "model.language_model"
        } else {
            &format!("{prefix}model")
        };

        // Fold `1 + w` on norms for mlx-vlm / HF checkpoints with `shards.{i}` PLE tables.
        let fold_one = store
            .keys()
            .any(|k| k.starts_with("model.language_model.") || (k.starts_with("language_model.") && k.contains(".ngram_embedding.shards.")));

        let embed_tokens = Embedding::load(&store, &qmap, &format!("{model_prefix}.embed_tokens"))?;
        let final_mixer = GatedResidual::load(
            &store,
            &qmap,
            &format!("{model_prefix}.hyper_connection_mixer"),
            &cfg,
            false,
            fold_one,
        )?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(Linear::load(&store, &qmap, &format!("{prefix}lm_head"))?)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_is_full = Vec::with_capacity(cfg.num_hidden_layers);
        let mut bytes_per_slot_all_layers: u64 = 0;

        for i in 0..cfg.num_hidden_layers {
            let lp = format!("{model_prefix}.layers.{i}");
            let is_full = cfg.is_full_attention(i);
            layer_is_full.push(is_full);

            let ple = if cfg.ple_layer_ids.contains(&(i + 1)) {
                Some(PleLayer::load(
                    Arc::clone(&store),
                    &qmap,
                    &format!("{lp}.ple"),
                    &cfg,
                    fold_one,
                )?)
            } else {
                None
            };

            let attn_hc = GatedResidual::load(
                &store,
                &qmap,
                &format!("{lp}.attn_hyper_connection"),
                &cfg,
                true,
                fold_one,
            )?;
            let attn = if is_full {
                AttnBlock::Full(FullAttention::load(
                    &store,
                    &qmap,
                    &format!("{lp}.self_attn"),
                    &cfg,
                    fold_one,
                )?)
            } else {
                AttnBlock::Linear(GatedDeltaNet::load(
                    &store,
                    &qmap,
                    &format!("{lp}.linear_attn"),
                    &cfg,
                )?)
            };
            let mlp_hc = GatedResidual::load(
                &store,
                &qmap,
                &format!("{lp}.mlp_hyper_connection"),
                &cfg,
                true,
                fold_one,
            )?;
            let mlp = SparseMoeBlock::load(
                Arc::clone(&store),
                &qmap,
                &format!("{lp}.mlp"),
                &cfg,
                initial_expert_slots,
            )?;
            bytes_per_slot_all_layers += mlp.experts.bytes_per_slot();

            layers.push(DecoderLayer {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                mlp,
            });
        }

        let mtp = MtpHead::load(
            Arc::clone(&store),
            &qmap,
            &cfg,
            initial_expert_slots,
            fold_one,
        )?;
        if let Some(ref m) = mtp {
            bytes_per_slot_all_layers += m.mlp.experts.bytes_per_slot();
        }

        let current_expert_slots = initial_expert_slots.clamp(1, cfg.num_experts);
        Ok(Self {
            config: cfg,
            vision_config: file_cfg.vision_config,
            image_token_id: file_cfg.image_token_id,
            video_token_id: file_cfg.video_token_id,
            model_dir: model_dir.to_path_buf(),
            vision_tower: None,
            embed_tokens,
            layers,
            final_mixer,
            lm_head,
            mtp,
            last_hidden: None,
            layer_is_full,
            current_expert_slots,
            bytes_per_slot_all_layers,
        })
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn ensure_vision_tower(&mut self) -> io::Result<&Qwen4VisionTower> {
        if self.vision_tower.is_none() {
            let vcfg = self.vision_config.clone().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    "Model does not define vision_config",
                )
            })?;
            let tower = Qwen4VisionTower::load(&self.model_dir, &vcfg)?;
            self.vision_tower = Some(tower);
        }
        Ok(self.vision_tower.as_ref().unwrap())
    }

    pub fn unload_vision_tower(&mut self) {
        if self.vision_tower.take().is_some() {
            crate::mlx::clear_cache();
        }
    }

    pub fn make_cache(&self) -> ModelCache {
        ModelCache::new(&self.layer_is_full)
    }

    pub fn current_expert_slots(&self) -> usize {
        self.current_expert_slots
    }

    pub fn bytes_per_slot_all_layers(&self) -> u64 {
        self.bytes_per_slot_all_layers
    }

    /// Resize all MoE layers' routed-expert slot pools (shrink under pressure or restore on demand).
    pub fn resize_experts(&mut self, new_slots: usize) -> io::Result<()> {
        let target = new_slots.clamp(1, self.config.num_experts);
        if target == self.current_expert_slots {
            return Ok(());
        }
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.mlp.experts.resize(target)?;
            if (i + 1) % 4 == 0 {
                crate::mlx::clear_cache();
            }
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.mlp.experts.resize(target)?;
        }
        self.current_expert_slots = target;
        crate::mlx::clear_cache();
        Ok(())
    }

    /// Forward pass for `ids: &[i32]` (batch size 1). When `compute_logits` is true,
    /// returns the last-token logits `[1, 1, vocab_size]`; when false (intermediate
    /// prefill chunks), skips `final_mixer` and `lm_head` completely and returns `None`.
    pub fn forward(
        &mut self,
        ids: &[i32],
        cache: &mut ModelCache,
        compute_logits: bool,
    ) -> io::Result<Option<Array>> {
        self.forward_multimodal(ids, None, None, cache, compute_logits)
    }

    /// Multimodal forward pass: optionally injects precomputed `visual_embeds` (`[N_vis, D]`)
    /// at every `image_token_id` / `video_token_id` position and applies 3D interleaved M-RoPE
    /// using `position_ids = (pos_t, pos_h, pos_w)`.
    pub fn forward_multimodal(
        &mut self,
        ids: &[i32],
        visual_embeds: Option<&Array>,
        position_ids: Option<(&[i32], &[i32], &[i32])>,
        cache: &mut ModelCache,
        compute_logits: bool,
    ) -> io::Result<Option<Array>> {
        let s = ids.len() as i32;
        let ids_arr = Array::from_i32_slice(ids, &[1, s]);
        let mut h0 = self.embed_tokens.forward(&ids_arr);
        if let Some(vis) = visual_embeds {
            let n_vis = vis.dim(0) as usize;
            let d = self.config.hidden_size as i32;
            let h0_2d = h0.reshape(&[s, d]);
            let vis_cast = if vis.dtype() == h0_2d.dtype() {
                vis.clone()
            } else {
                vis.astype(h0_2d.dtype())
            };
            let combined = Array::concatenate(&[&h0_2d, &vis_cast], 0);
            let mut gather_idx = Vec::with_capacity(ids.len());
            let mut vis_cursor = 0usize;
            for (i, &tok) in ids.iter().enumerate() {
                if (tok == self.image_token_id || tok == self.video_token_id) && vis_cursor < n_vis
                {
                    gather_idx.push(s + vis_cursor as i32);
                    vis_cursor += 1;
                } else {
                    gather_idx.push(i as i32);
                }
            }
            let idx_arr = Array::from_i32_slice(&gather_idx, &[s]);
            h0 = combined.take(&idx_arr, 0).reshape(&[1, s, d]);
        }

        let mrope = position_ids.map(|(pt, ph, pw)| {
            build_interleaved_mrope_cos_sin(
                pt,
                ph,
                pw,
                self.config.rotary_dim() as usize,
                self.config.rope_parameters.rope_theta,
                self.config.rope_parameters.mrope_section,
                h0.dtype(),
            )
        });
        let rope_delta = cache.rope_delta;

        let mut h = h0.tile(&[1, 1, self.config.hc_count as i32]);

        for (layer, lcache) in self.layers.iter_mut().zip(cache.layers.iter_mut()) {
            if let (Some(ple), LayerCache::Linear(lc)) = (&layer.ple, lcache.borrow_mut()) {
                let ple_out = ple.forward(&h, ids, lc, None)?;
                h = h.add(&ple_out);
            }

            let (x_attn, inject_attn) = layer.attn_hc.forward(&h);
            let attn_out = match (&layer.attn, lcache) {
                (AttnBlock::Full(a), LayerCache::Full(c)) => {
                    a.forward(&x_attn, c, mrope.as_ref(), rope_delta)
                }
                (AttnBlock::Linear(a), LayerCache::Linear(c)) => a.forward(&x_attn, c, None),
                _ => unreachable!("layer/cache type mismatch"),
            };
            h = inject_residual(&h, &attn_out, inject_attn.as_ref().unwrap());

            let (x_mlp, inject_mlp) = layer.mlp_hc.forward(&h);
            let mlp_out = layer.mlp.forward(&x_mlp)?;
            h = inject_residual(&h, &mlp_out, inject_mlp.as_ref().unwrap());
        }

        cache.tokens.extend_from_slice(ids);
        if !compute_logits {
            return Ok(None);
        }

        let wide_d = (self.config.hc_count * self.config.hidden_size) as i32;
        self.last_hidden = Some(if s > 1 {
            h.slice(&[0, s - 1, 0], &[1, s, wide_d])
        } else {
            h.clone()
        });

        let (mut out, _) = self.final_mixer.forward(&h);
        if s > 1 {
            out = out.slice(&[0, s - 1, 0], &[1, s, self.config.hidden_size as i32]);
        }
        let logits = match &self.lm_head {
            Some(head) => head.forward(&out),
            None => self.embed_tokens.as_linear(&out),
        };
        Ok(Some(logits))
    }

    /// Run 1-layer MTP head on `(h_main, next_ids)` and return greedy draft token ID.
    pub fn mtp_draft_next(
        &mut self,
        h_main: &Array,
        next_ids: &[i32],
        mtp_cache: &mut AttentionCache,
        rope_delta: i32,
    ) -> io::Result<i32> {
        let Some(ref mut mtp) = self.mtp else {
            return Err(io::Error::new(io::ErrorKind::Unsupported, "model has no MTP head"));
        };
        let logits = mtp.forward(
            h_main,
            next_ids,
            &self.embed_tokens,
            self.lm_head.as_ref(),
            mtp_cache,
            rope_delta,
        )?;
        let logits_1d = logits.reshape(&[self.config.vocab_size as i32]);
        Ok(logits_1d.argmax(-1).item_i32())
    }

    /// Run 2-token speculative verification `[tok0, draft_tok]`, returning
    /// `(logits_2: [1, 2, vocab], h_2: [1, 2, hc*d], rollback_snapshot)`.
    /// If `draft_tok` is rejected, call `rollback_snapshot.apply(cache)` in O(1) with zero recompute.
    pub fn forward_speculative_verify(
        &mut self,
        ids: &[i32; 2],
        cache: &mut ModelCache,
    ) -> io::Result<(Array, Array, SpecRollback)> {
        let s = 2i32;
        let ids_arr = Array::from_i32_slice(ids, &[1, s]);
        let h0 = self.embed_tokens.forward(&ids_arr);
        let rope_delta = cache.rope_delta;
        let compress_ratio = self.config.indexer_compress_ratio as i32;

        let mut linear_snaps: Vec<(usize, LinearCache)> = Vec::new();
        let mut full_snaps: Vec<(usize, i32, i32)> = Vec::new();
        let mut h = h0.tile(&[1, 1, self.config.hc_count as i32]);

        for (li, (layer, lcache)) in self.layers.iter_mut().zip(cache.layers.iter_mut()).enumerate() {
            match lcache {
                LayerCache::Linear(lc) => {
                    let mut snap = LinearCache::new();
                    if let Some(ple) = &layer.ple {
                        let ple_out = ple.forward(&h, ids, lc, Some(&mut snap))?;
                        h = h.add(&ple_out);
                    }
                    let (x_attn, inject_attn) = layer.attn_hc.forward(&h);
                    let attn_out = match &layer.attn {
                        AttnBlock::Linear(a) => a.forward(&x_attn, lc, Some(&mut snap)),
                        _ => unreachable!(),
                    };
                    h = inject_residual(&h, &attn_out, inject_attn.as_ref().unwrap());
                    let (x_mlp, inject_mlp) = layer.mlp_hc.forward(&h);
                    let mlp_out = layer.mlp.forward(&x_mlp)?;
                    h = inject_residual(&h, &mlp_out, inject_mlp.as_ref().unwrap());
                    linear_snaps.push((li, snap));
                }
                LayerCache::Full(fc) => {
                    let prev_offset = fc.offset;
                    let after_first_offset = prev_offset + 1;
                    let after_first_idx = after_first_offset / compress_ratio.max(1);
                    full_snaps.push((li, after_first_offset, after_first_idx));

                    let (x_attn, inject_attn) = layer.attn_hc.forward(&h);
                    let attn_out = match &layer.attn {
                        AttnBlock::Full(a) => a.forward(&x_attn, fc, None, rope_delta),
                        _ => unreachable!(),
                    };
                    h = inject_residual(&h, &attn_out, inject_attn.as_ref().unwrap());
                    let (x_mlp, inject_mlp) = layer.mlp_hc.forward(&h);
                    let mlp_out = layer.mlp.forward(&x_mlp)?;
                    h = inject_residual(&h, &mlp_out, inject_mlp.as_ref().unwrap());
                }
            }
        }

        cache.tokens.extend_from_slice(ids);
        let (out, _) = self.final_mixer.forward(&h);
        let logits = match &self.lm_head {
            Some(head) => head.forward(&out),
            None => self.embed_tokens.as_linear(&out),
        };
        Ok((
            logits,
            h,
            SpecRollback {
                linear_snaps,
                full_snaps,
            },
        ))
    }
}

pub struct SpecRollback {
    linear_snaps: Vec<(usize, LinearCache)>,
    full_snaps: Vec<(usize, i32, i32)>,
}

impl SpecRollback {
    pub fn apply(self, cache: &mut ModelCache) {
        cache.tokens.pop();
        for (li, snap) in self.linear_snaps {
            cache.layers[li] = LayerCache::Linear(snap);
        }
        for (li, off, idx_off) in self.full_snaps {
            if let LayerCache::Full(ref mut fc) = cache.layers[li] {
                fc.offset = off;
                fc.idx_offset = idx_off;
            }
        }
    }
}

/// Precompute interleaved 3D M-RoPE `(cos, sin)` of shape `[1, 1, S, rotary_dim]`.
fn build_interleaved_mrope_cos_sin(
    pos_t: &[i32],
    pos_h: &[i32],
    pos_w: &[i32],
    rotary_dim: usize,
    theta: f32,
    section: [usize; 3],
    dtype: Dtype,
) -> (Array, Array) {
    let s = pos_t.len();
    let half = rotary_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|k| 1.0f32 / theta.powf((2 * k) as f32 / rotary_dim as f32))
        .collect();
    // Qwen3-VL / Qwen4 interleaved axis assignment: T, H, W cycling up to section limits.
    let h_limit = section[1] * 3;
    let w_limit = section[2] * 3;
    let mut cos_v = Vec::with_capacity(s * rotary_dim);
    let mut sin_v = Vec::with_capacity(s * rotary_dim);
    for i in 0..s {
        let mut angles = Vec::with_capacity(half);
        for k in 0..half {
            let p = if k % 3 == 1 && k < h_limit {
                pos_h[i]
            } else if k % 3 == 2 && k < w_limit {
                pos_w[i]
            } else {
                pos_t[i]
            };
            angles.push(p as f32 * inv_freq[k]);
        }
        for _ in 0..2 {
            for &a in &angles {
                cos_v.push(a.cos());
                sin_v.push(a.sin());
            }
        }
    }
    let cos = Array::from_f32_slice(&cos_v, &[1, 1, s as i32, rotary_dim as i32]).astype(dtype);
    let sin = Array::from_f32_slice(&sin_v, &[1, 1, s as i32, rotary_dim as i32]).astype(dtype);
    (cos, sin)
}

/// Apply 3D M-RoPE `(cos, sin)` to the first `rotary_dim` channels of `x: [B, H, S, D]`.
fn apply_mrope_rotary(x: &Array, cos: &Array, sin: &Array, rotary_dim: i32) -> Array {
    let b = x.dim(0);
    let h = x.dim(1);
    let s = x.dim(2);
    let d = x.dim(3);
    let x_rot = x.slice(&[0, 0, 0, 0], &[b, h, s, rotary_dim]);
    let half = rotary_dim / 2;
    let x1 = x_rot.slice(&[0, 0, 0, 0], &[b, h, s, half]);
    let x2 = x_rot.slice(&[0, 0, 0, half], &[b, h, s, rotary_dim]);
    let rot_half = Array::concatenate(&[&x2.neg(), &x1], -1);
    let rotated = x_rot.mul(cos).add(&rot_half.mul(sin));
    if rotary_dim < d {
        let x_pass = x.slice(&[0, 0, 0, rotary_dim], &[b, h, s, d]);
        Array::concatenate(&[&rotated, &x_pass], -1)
    } else {
        rotated
    }
}

trait BorrowMutHelper {
    fn borrow_mut(&mut self) -> &mut Self {
        self
    }
}
impl BorrowMutHelper for LayerCache {}
