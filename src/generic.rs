//! General MLX transformer / hybrid / MoE decoder engine for experimental models
//! in `micromlx` server mode (Llama, Mistral, Qwen2, Qwen3, Qwen2/3-MoE, Mixtral,
//! Gemma2/3, LFM2, Phi-3). Uses the shared `ModelCache` so RAM/SSD prefix caching,
//! streaming SSE, and memory pressure relief work out of the box.

use crate::kv_cache::{LayerCache, ModelCache};
use crate::mlx::{Array, Dtype};
use crate::safetensors::SafetensorsStore;
use serde_json::Value;
use std::io;
use std::path::Path;

pub const SUPPORTED_GENERIC_TYPES: &[&str] = &[
    "llama",
    "mistral",
    "mistral3",
    "ministral3",
    "qwen2",
    "qwen2_moe",
    "qwen3",
    "qwen3_moe",
    "gemma2",
    "gemma3",
    "gemma3_text",
    "lfm2",
    "mixtral",
    "phi3",
];

fn bad(e: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

#[derive(Clone, Copy)]
struct QuantCfg {
    group: i32,
    bits: i32,
}

struct Linear {
    w: Array,
    scales: Option<Array>,
    biases: Option<Array>,
    bias: Option<Array>,
    quant: QuantCfg,
}

impl Linear {
    fn load(st: &SafetensorsStore, name: &str, cfg: &Value, default_q: QuantCfg) -> io::Result<Self> {
        let q = quant_for(cfg, name, default_q);
        let has_scales = st.contains(&format!("{name}.scales"));
        Ok(Self {
            w: st.load(&format!("{name}.weight"))?,
            scales: if has_scales {
                Some(st.load(&format!("{name}.scales"))?)
            } else {
                None
            },
            biases: if has_scales && st.contains(&format!("{name}.biases")) {
                Some(st.load(&format!("{name}.biases"))?)
            } else {
                None
            },
            bias: if st.contains(&format!("{name}.bias")) {
                Some(st.load(&format!("{name}.bias"))?)
            } else {
                None
            },
            quant: q,
        })
    }

    fn apply(&self, x: &Array) -> Array {
        let y = match &self.scales {
            Some(s) => Array::quantized_matmul(
                x,
                &self.w,
                s,
                self.biases.as_ref(),
                true,
                self.quant.group,
                self.quant.bits,
            ),
            None => x.matmul(&self.w.transpose(&[1, 0])),
        };
        match &self.bias {
            Some(b) => y.add(b),
            None => y,
        }
    }
}

struct SwitchLinear {
    w: Array,
    scales: Option<Array>,
    biases: Option<Array>,
    quant: QuantCfg,
}

impl SwitchLinear {
    fn load(st: &SafetensorsStore, name: &str, cfg: &Value, default_q: QuantCfg) -> io::Result<Self> {
        let q = quant_for(cfg, name, default_q);
        let has_scales = st.contains(&format!("{name}.scales"));
        Ok(Self {
            w: st.load(&format!("{name}.weight"))?,
            scales: if has_scales {
                Some(st.load(&format!("{name}.scales"))?)
            } else {
                None
            },
            biases: if has_scales && st.contains(&format!("{name}.biases")) {
                Some(st.load(&format!("{name}.biases"))?)
            } else {
                None
            },
            quant: q,
        })
    }

    fn gather(&self, x: &Array, rhs_indices: &Array) -> Array {
        match &self.scales {
            Some(s) => Array::gather_qmm(
                x,
                &self.w,
                s,
                self.biases.as_ref(),
                None,
                Some(rhs_indices),
                true,
                self.quant.group,
                self.quant.bits,
                false,
            ),
            None => {
                // Unquantized SwitchMLP fallback: gather expert weights and matmul.
                let w_sel = self.w.take(rhs_indices, 0); // [N, K, out, in]
                let x_exp = x.expand_dims(-2); // [N, K, 1, in] or [N, 1, 1, in]
                x_exp.matmul(&w_sel.transpose(&[0, 1, 3, 2])).squeeze(-2)
            }
        }
    }
}

fn quant_for(cfg: &Value, name: &str, default_q: QuantCfg) -> QuantCfg {
    if let Some(qobj) = cfg.get("quantization").and_then(|v| v.as_object()) {
        // Check exact tensor prefix or stripped `language_model.` prefix.
        for candidate in [
            name,
            name.strip_prefix("language_model.").unwrap_or(name),
            name.strip_prefix("model.language_model.").unwrap_or(name),
        ] {
            if let Some(entry) = qobj.get(candidate) {
                if let Some(obj) = entry.as_object() {
                    let group = obj
                        .get("group_size")
                        .and_then(|v| v.as_i64())
                        .map(|v| v as i32)
                        .unwrap_or(default_q.group);
                    let bits = obj
                        .get("bits")
                        .and_then(|v| v.as_i64())
                        .map(|v| v as i32)
                        .unwrap_or(default_q.bits);
                    return QuantCfg { group, bits };
                }
            }
        }
    }
    default_q
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Activation {
    Silu,
    GeluApprox,
}

fn apply_activation(x: &Array, act: Activation) -> Array {
    match act {
        Activation::Silu => x.silu(),
        // Exact tanh-GELU via identity: 0.5 * x * (1 + tanh(u)) = x * sigmoid(2 * u)
        Activation::GeluApprox => {
            let x3 = x.mul(x).mul(x);
            let u = x.add(&x3.mul_f32(0.044715)).mul_f32(0.797_884_6);
            x.mul(&u.mul_f32(2.0).sigmoid())
        }
    }
}

fn softcap(x: &Array, cap: f32) -> Array {
    // cap * tanh(x / cap) = cap * (2 * sigmoid(2 * x / cap) - 1)
    let t = x.mul_f32(2.0 / cap).sigmoid().mul_f32(2.0).add_f32(-1.0);
    t.mul_f32(cap)
}

enum AttnProj {
    Split { q: Linear, k: Linear, v: Linear },
    FusedQkv { qkv: Linear },
}

enum Mixer {
    Attention {
        proj: AttnProj,
        o: Linear,
        q_norm: Option<Array>,
        k_norm: Option<Array>,
        rope_base: f32,
        scale: f32,
        attn_softcap: Option<f32>,
    },
    Conv {
        in_proj: Linear,
        out_proj: Linear,
        weight: Array,
    },
}

enum Mlp {
    DenseSplit {
        gate: Linear,
        up: Linear,
        down: Linear,
        act: Activation,
    },
    DenseFused {
        gate_up: Linear,
        down: Linear,
        inter_size: i32,
        act: Activation,
    },
    SwitchMoe {
        router: Linear,
        gate: SwitchLinear,
        up: SwitchLinear,
        down: SwitchLinear,
        shared: Option<(Linear, Linear, Linear, Option<Linear>)>,
        top_k: i32,
        norm_topk_prob: bool,
        act: Activation,
    },
}

struct Layer {
    norm1: Array,
    post_attn_norm: Option<Array>,
    norm2: Array,
    post_ffn_norm: Option<Array>,
    mixer: Mixer,
    mlp: Mlp,
}

pub struct GenericModel {
    pub model_type: String,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    embed: Linear,
    head: Option<Linear>,
    norm: Array,
    layers: Vec<Layer>,
    layer_is_full: Vec<bool>,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    hidden: i32,
    eps: f32,
    embed_scale: Option<f32>,
    final_softcap: Option<f32>,
}

fn load_norm_weight(st: &SafetensorsStore, name: &str, gemma_plus_one: bool) -> io::Result<Array> {
    let w = st.load(name)?;
    if gemma_plus_one {
        Ok(w.add_f32(1.0))
    } else {
        Ok(w)
    }
}

impl GenericModel {
    pub fn load(dir: &Path) -> io::Result<Self> {
        let root_cfg: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?).map_err(bad)?;
        let text_cfg = if root_cfg.get("text_config").is_some_and(|v| v.is_object()) {
            &root_cfg["text_config"]
        } else {
            &root_cfg
        };

        let model_type = text_cfg["model_type"]
            .as_str()
            .or_else(|| root_cfg["model_type"].as_str())
            .ok_or_else(|| bad("config.json missing model_type"))?
            .to_string();

        if !SUPPORTED_GENERIC_TYPES.contains(&model_type.as_str()) {
            return Err(bad(format!(
                "unsupported model_type `{model_type}` (supported: qwen4_moe, {})",
                SUPPORTED_GENERIC_TYPES.join(", ")
            )));
        }

        let st = SafetensorsStore::open(dir)?;
        let prefix = if st.contains("model.embed_tokens.weight") {
            "model"
        } else if st.contains("language_model.model.embed_tokens.weight") {
            "language_model.model"
        } else if st.contains("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            return Err(bad("cannot find embed_tokens.weight in SafeTensors shards"));
        };
        let head_prefix = if st.contains("lm_head.weight") {
            Some("lm_head")
        } else if st.contains("language_model.lm_head.weight") {
            Some("language_model.lm_head")
        } else {
            None
        };

        let int = |k: &str| -> io::Result<i32> {
            text_cfg[k]
                .as_i64()
                .or_else(|| root_cfg[k].as_i64())
                .map(|x| x as i32)
                .ok_or_else(|| bad(format!("config missing `{k}`")))
        };
        let opt_int = |k: &str| -> Option<i32> {
            text_cfg[k]
                .as_i64()
                .or_else(|| root_cfg[k].as_i64())
                .map(|x| x as i32)
        };
        let opt_f32 = |k: &str| -> Option<f32> {
            text_cfg[k]
                .as_f64()
                .or_else(|| root_cfg[k].as_f64())
                .map(|x| x as f32)
        };

        let hidden = int("hidden_size")?;
        let heads = int("num_attention_heads")?;
        let kv_heads = opt_int("num_key_value_heads").unwrap_or(heads);
        let head_dim = opt_int("head_dim").unwrap_or(hidden / heads);
        let num_layers = int("num_hidden_layers")?;
        let vocab_size = opt_int("vocab_size").unwrap_or(128_256) as usize;
        let max_position_embeddings = opt_int("max_position_embeddings").unwrap_or(32_768) as usize;

        let q_root = root_cfg
            .get("quantization")
            .or_else(|| text_cfg.get("quantization"));
        let default_q = QuantCfg {
            group: q_root
                .and_then(|q| q["group_size"].as_i64())
                .unwrap_or(64) as i32,
            bits: q_root.and_then(|q| q["bits"].as_i64()).unwrap_or(4) as i32,
        };

        let is_lfm = model_type == "lfm2";
        let is_gemma = model_type.starts_with("gemma");
        let act = if is_gemma {
            Activation::GeluApprox
        } else {
            Activation::Silu
        };
        let eps = opt_f32("rms_norm_eps")
            .or_else(|| opt_f32("norm_eps"))
            .unwrap_or(1e-5);
        let rope_base = opt_f32("rope_theta")
            .or_else(|| text_cfg["rope_parameters"]["rope_theta"].as_f64().map(|x| x as f32))
            .unwrap_or(if is_gemma { 1_000_000.0 } else { 10_000.0 });
        let rope_local_base = opt_f32("rope_local_base_freq").unwrap_or(10_000.0);
        let sliding_pattern = opt_int("sliding_window_pattern").unwrap_or(6);
        let attn_scale = opt_f32("query_pre_attn_scalar")
            .map(|s| s.powf(-0.5))
            .unwrap_or_else(|| (head_dim as f32).powf(-0.5));
        let attn_softcap = opt_f32("attn_logit_softcapping").filter(|&c| c > 0.0);
        let final_softcap = opt_f32("final_logit_softcapping").filter(|&c| c > 0.0);
        let embed_scale = if is_gemma {
            Some((hidden as f32).sqrt())
        } else {
            None
        };

        let top_k = opt_int("num_experts_per_tok").unwrap_or(2);
        let norm_topk_prob = text_cfg["norm_topk_prob"]
            .as_bool()
            .or_else(|| root_cfg["norm_topk_prob"].as_bool())
            .unwrap_or(model_type == "qwen3_moe" || model_type == "mixtral");
        let inter_size = opt_int("intermediate_size").unwrap_or(hidden * 4);

        let mut layers = Vec::with_capacity(num_layers as usize);
        let mut layer_is_full = Vec::with_capacity(num_layers as usize);

        for i in 0..num_layers {
            let p = format!("{prefix}.layers.{i}");
            let is_conv = is_lfm
                && text_cfg["layer_types"][i as usize].as_str() != Some("full_attention")
                && st.contains(&format!("{p}.conv.conv.weight"));
            layer_is_full.push(!is_conv);

            let mixer = if is_conv {
                let mut weight = st.load(&format!("{p}.conv.conv.weight"))?;
                if weight.dim(2) > weight.dim(1) {
                    weight = weight.transpose(&[0, 2, 1]).contiguous();
                }
                Mixer::Conv {
                    in_proj: Linear::load(&st, &format!("{p}.conv.in_proj"), &root_cfg, default_q)?,
                    out_proj: Linear::load(&st, &format!("{p}.conv.out_proj"), &root_cfg, default_q)?,
                    weight,
                }
            } else {
                let a = format!("{p}.self_attn");
                let proj = if st.contains(&format!("{a}.qkv_proj.weight")) {
                    AttnProj::FusedQkv {
                        qkv: Linear::load(&st, &format!("{a}.qkv_proj"), &root_cfg, default_q)?,
                    }
                } else {
                    AttnProj::Split {
                        q: Linear::load(&st, &format!("{a}.q_proj"), &root_cfg, default_q)?,
                        k: Linear::load(&st, &format!("{a}.k_proj"), &root_cfg, default_q)?,
                        v: Linear::load(&st, &format!("{a}.v_proj"), &root_cfg, default_q)?,
                    }
                };
                let o_name = if st.contains(&format!("{a}.o_proj.weight")) {
                    format!("{a}.o_proj")
                } else {
                    format!("{a}.out_proj")
                };
                let q_norm = if st.contains(&format!("{a}.q_norm.weight")) {
                    Some(load_norm_weight(&st, &format!("{a}.q_norm.weight"), is_gemma)?)
                } else if st.contains(&format!("{a}.q_layernorm.weight")) {
                    Some(load_norm_weight(&st, &format!("{a}.q_layernorm.weight"), is_gemma)?)
                } else {
                    None
                };
                let k_norm = if st.contains(&format!("{a}.k_norm.weight")) {
                    Some(load_norm_weight(&st, &format!("{a}.k_norm.weight"), is_gemma)?)
                } else if st.contains(&format!("{a}.k_layernorm.weight")) {
                    Some(load_norm_weight(&st, &format!("{a}.k_layernorm.weight"), is_gemma)?)
                } else {
                    None
                };
                let layer_rope_base = if model_type.starts_with("gemma3")
                    && sliding_pattern > 0
                    && ((i + 1) % sliding_pattern != 0)
                {
                    rope_local_base
                } else {
                    rope_base
                };
                Mixer::Attention {
                    proj,
                    o: Linear::load(&st, &o_name, &root_cfg, default_q)?,
                    q_norm,
                    k_norm,
                    rope_base: layer_rope_base,
                    scale: attn_scale,
                    attn_softcap,
                }
            };

            let (n1_name, n2_name) = if is_lfm {
                ("operator_norm", "ffn_norm")
            } else if st.contains(&format!("{p}.pre_feedforward_layernorm.weight")) {
                ("input_layernorm", "pre_feedforward_layernorm")
            } else {
                ("input_layernorm", "post_attention_layernorm")
            };
            let norm1 = load_norm_weight(&st, &format!("{p}.{n1_name}.weight"), is_gemma)?;
            let norm2 = load_norm_weight(&st, &format!("{p}.{n2_name}.weight"), is_gemma)?;
            let post_attn_norm = if is_gemma
                && st.contains(&format!("{p}.post_attention_layernorm.weight"))
                && n2_name != "post_attention_layernorm"
            {
                Some(load_norm_weight(
                    &st,
                    &format!("{p}.post_attention_layernorm.weight"),
                    true,
                )?)
            } else {
                None
            };
            let post_ffn_norm = if st.contains(&format!("{p}.post_feedforward_layernorm.weight")) {
                Some(load_norm_weight(
                    &st,
                    &format!("{p}.post_feedforward_layernorm.weight"),
                    is_gemma,
                )?)
            } else {
                None
            };

            let mlp = load_mlp(&st, &p, is_lfm, act, top_k, norm_topk_prob, inter_size, &root_cfg, default_q)?;

            layers.push(Layer {
                norm1,
                post_attn_norm,
                norm2,
                post_ffn_norm,
                mixer,
                mlp,
            });
        }

        let norm_name = if is_lfm {
            format!("{prefix}.embedding_norm.weight")
        } else {
            format!("{prefix}.norm.weight")
        };

        Ok(Self {
            model_type,
            vocab_size,
            max_position_embeddings,
            embed: Linear::load(&st, &format!("{prefix}.embed_tokens"), &root_cfg, default_q)?,
            head: match head_prefix {
                Some(hp) => Some(Linear::load(&st, hp, &root_cfg, default_q)?),
                None => None,
            },
            norm: load_norm_weight(&st, &norm_name, is_gemma)?,
            layers,
            layer_is_full,
            heads,
            kv_heads,
            head_dim,
            hidden,
            eps,
            embed_scale,
            final_softcap,
        })
    }

    pub fn make_cache(&self) -> ModelCache {
        ModelCache::new(&self.layer_is_full)
    }

    fn embed_tokens(&self, ids: &Array) -> Array {
        let mut h = match &self.embed.scales {
            Some(s) => Array::dequantize(
                &self.embed.w.take(ids, 0),
                &s.take(ids, 0),
                self.embed.biases.as_ref().map(|b| b.take(ids, 0)).as_ref(),
                self.embed.quant.group,
                self.embed.quant.bits,
                s.dtype(),
            ),
            None => self.embed.w.take(ids, 0),
        };
        if let Some(sc) = self.embed_scale {
            h = h.mul_f32(sc);
        }
        h
    }

    pub fn forward(
        &mut self,
        token_ids: &[i32],
        cache: &mut ModelCache,
        compute_logits: bool,
    ) -> io::Result<Option<Array>> {
        let t = token_ids.len() as i32;
        if t == 0 {
            return Err(bad("empty token slice"));
        }
        let past = cache.seq_len() as i32;
        let ids = Array::from_i32_slice(token_ids, &[1, t]);
        let mut h = self.embed_tokens(&ids);

        for (layer, lc) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let x = Array::fast_rms_norm(&h, Some(&layer.norm1), self.eps);
            let mut r = match (&layer.mixer, lc) {
                (
                    Mixer::Attention {
                        proj,
                        o,
                        q_norm,
                        k_norm,
                        rope_base,
                        scale,
                        attn_softcap,
                    },
                    LayerCache::Full(ac),
                ) => {
                    let (q_raw, k_raw, v_raw) = match proj {
                        AttnProj::Split { q, k, v } => (q.apply(&x), k.apply(&x), v.apply(&x)),
                        AttnProj::FusedQkv { qkv } => {
                            let all = qkv.apply(&x);
                            let q_dim = self.heads * self.head_dim;
                            let kv_dim = self.kv_heads * self.head_dim;
                            (
                                all.slice(&[0, 0, 0], &[1, t, q_dim]),
                                all.slice(&[0, 0, q_dim], &[1, t, q_dim + kv_dim]),
                                all.slice(&[0, 0, q_dim + kv_dim], &[1, t, q_dim + 2 * kv_dim]),
                            )
                        }
                    };
                    let mut qs = q_raw.reshape(&[1, t, self.heads, self.head_dim]);
                    let mut ks = k_raw.reshape(&[1, t, self.kv_heads, self.head_dim]);
                    let vs = v_raw
                        .reshape(&[1, t, self.kv_heads, self.head_dim])
                        .transpose(&[0, 2, 1, 3]);
                    if let Some(qn) = q_norm {
                        qs = Array::fast_rms_norm(&qs, Some(qn), self.eps);
                    }
                    if let Some(kn) = k_norm {
                        ks = Array::fast_rms_norm(&ks, Some(kn), self.eps);
                    }
                    let qs = Array::fast_rope(
                        &qs.transpose(&[0, 2, 1, 3]),
                        self.head_dim,
                        false,
                        *rope_base,
                        1.0,
                        past,
                    );
                    let ks = Array::fast_rope(
                        &ks.transpose(&[0, 2, 1, 3]),
                        self.head_dim,
                        false,
                        *rope_base,
                        1.0,
                        past,
                    );
                    let (ks, vs) = ac.update_kv(&ks, &vs);
                    let out = if let Some(cap) = attn_softcap {
                        sdpa_softcap(&qs, &ks, &vs, *scale, *cap, t, past)
                    } else {
                        let mode = if t > 1 { "causal" } else { "" };
                        Array::fast_sdpa(&qs, &ks, &vs, *scale, mode, None)
                    };
                    o.apply(
                        &out.transpose(&[0, 2, 1, 3])
                            .reshape(&[1, t, self.heads * self.head_dim]),
                    )
                }
                (
                    Mixer::Conv {
                        in_proj,
                        out_proj,
                        weight,
                    },
                    LayerCache::Linear(lc),
                ) => {
                    let h3 = self.hidden;
                    let bcx = in_proj.apply(&x);
                    let part = |i: i32| bcx.slice(&[0, 0, i * h3], &[1, t, (i + 1) * h3]);
                    let bx = part(0).mul(&part(2));
                    let window = weight.dim(1) - 1;
                    let prev = match &lc.conv_state {
                        Some(p) => p.clone(),
                        None => Array::zeros(&[1, window, h3], bx.dtype()),
                    };
                    let full = Array::concatenate(&[&prev, &bx], 1);
                    let len = full.dim(1);
                    lc.conv_state = Some(full.slice(&[0, len - window, 0], &[1, len, h3]));
                    let y = Array::conv1d(&full, weight, 1, 0, 1, h3);
                    out_proj.apply(&part(1).mul(&y))
                }
                _ => return Err(bad("cache/layer type mismatch")),
            };
            if let Some(pan) = &layer.post_attn_norm {
                r = Array::fast_rms_norm(&r, Some(pan), self.eps);
            }
            h = h.add(&r);

            let x2 = Array::fast_rms_norm(&h, Some(&layer.norm2), self.eps);
            let mut ff = eval_mlp(&layer.mlp, &x2);
            if let Some(pfn) = &layer.post_ffn_norm {
                ff = Array::fast_rms_norm(&ff, Some(pfn), self.eps);
            }
            h = h.add(&ff);
        }

        cache.tokens.extend_from_slice(token_ids);
        if !compute_logits {
            return Ok(None);
        }

        let last = Array::fast_rms_norm(
            &h.slice(&[0, t - 1, 0], &[1, t, self.hidden]),
            Some(&self.norm),
            self.eps,
        );
        let mut logits = match (&self.head, &self.embed.scales) {
            (Some(head), _) => head.apply(&last),
            (None, Some(s)) => Array::quantized_matmul(
                &last,
                &self.embed.w,
                s,
                self.embed.biases.as_ref(),
                true,
                self.embed.quant.group,
                self.embed.quant.bits,
            ),
            (None, None) => last.matmul(&self.embed.w.transpose(&[1, 0])),
        };
        if let Some(cap) = self.final_softcap {
            logits = softcap(&logits.astype(Dtype::F32), cap);
        }
        Ok(Some(logits))
    }

    /// Batched 1-token decode across `B` concurrent sessions sharing one read of
    /// all linear/MLP/lm_head weights while keeping each session's exact KV/conv cache.
    /// Returns logits of shape `[B, vocab_size]`.
    pub fn forward_decode_batch(
        &mut self,
        token_ids: &[i32],
        caches: &mut [&mut ModelCache],
    ) -> io::Result<Array> {
        let b = token_ids.len() as i32;
        if b == 0 {
            return Err(bad("empty decode batch"));
        }
        if b == 1 {
            let l = self
                .forward(token_ids, caches[0], true)?
                .ok_or_else(|| bad("missing logits"))?;
            return Ok(l.reshape(&[1, self.vocab_size as i32]));
        }

        let ids = Array::from_i32_slice(token_ids, &[b, 1]);
        let mut h = self.embed_tokens(&ids); // [b, 1, hidden]
        let pasts: Vec<i32> = caches.iter().map(|c| c.seq_len() as i32).collect();

        for (li, layer) in self.layers.iter().enumerate() {
            let x = Array::fast_rms_norm(&h, Some(&layer.norm1), self.eps);
            let mut r = match &layer.mixer {
                Mixer::Attention {
                    proj,
                    o,
                    q_norm,
                    k_norm,
                    rope_base,
                    scale,
                    attn_softcap,
                } => {
                    let (q_raw, k_raw, v_raw) = match proj {
                        AttnProj::Split { q, k, v } => (q.apply(&x), k.apply(&x), v.apply(&x)),
                        AttnProj::FusedQkv { qkv } => {
                            let all = qkv.apply(&x);
                            let q_dim = self.heads * self.head_dim;
                            let kv_dim = self.kv_heads * self.head_dim;
                            (
                                all.slice(&[0, 0, 0], &[b, 1, q_dim]),
                                all.slice(&[0, 0, q_dim], &[b, 1, q_dim + kv_dim]),
                                all.slice(&[0, 0, q_dim + kv_dim], &[b, 1, q_dim + 2 * kv_dim]),
                            )
                        }
                    };
                    let mut qs_all = q_raw.reshape(&[b, 1, self.heads, self.head_dim]);
                    let mut ks_all = k_raw.reshape(&[b, 1, self.kv_heads, self.head_dim]);
                    let vs_all = v_raw
                        .reshape(&[b, 1, self.kv_heads, self.head_dim])
                        .transpose(&[0, 2, 1, 3]); // [b, kv_h, 1, d]
                    if let Some(qn) = q_norm {
                        qs_all = Array::fast_rms_norm(&qs_all, Some(qn), self.eps);
                    }
                    if let Some(kn) = k_norm {
                        ks_all = Array::fast_rms_norm(&ks_all, Some(kn), self.eps);
                    }
                    let qs_all = qs_all.transpose(&[0, 2, 1, 3]); // [b, h, 1, d]
                    let ks_all = ks_all.transpose(&[0, 2, 1, 3]); // [b, kv_h, 1, d]

                    let mut slot_outs = Vec::with_capacity(b as usize);
                    for bi in 0..b {
                        let LayerCache::Full(ac) = &mut caches[bi as usize].layers[li] else {
                            return Err(bad("cache/layer type mismatch"));
                        };
                        let qs = Array::fast_rope(
                            &qs_all.slice(&[bi, 0, 0, 0], &[bi + 1, self.heads, 1, self.head_dim]),
                            self.head_dim,
                            false,
                            *rope_base,
                            1.0,
                            pasts[bi as usize],
                        );
                        let ks = Array::fast_rope(
                            &ks_all.slice(&[bi, 0, 0, 0], &[bi + 1, self.kv_heads, 1, self.head_dim]),
                            self.head_dim,
                            false,
                            *rope_base,
                            1.0,
                            pasts[bi as usize],
                        );
                        let vs = vs_all.slice(&[bi, 0, 0, 0], &[bi + 1, self.kv_heads, 1, self.head_dim]);
                        let (ks, vs) = ac.update_kv(&ks, &vs);
                        let out = if let Some(cap) = attn_softcap {
                            sdpa_softcap(&qs, &ks, &vs, *scale, *cap, 1, pasts[bi as usize])
                        } else {
                            Array::fast_sdpa(&qs, &ks, &vs, *scale, "", None)
                        };
                        slot_outs.push(
                            out.transpose(&[0, 2, 1, 3])
                                .reshape(&[1, 1, self.heads * self.head_dim]),
                        );
                    }
                    let refs: Vec<&Array> = slot_outs.iter().collect();
                    let cat = Array::concatenate(&refs, 0);
                    o.apply(&cat)
                }
                Mixer::Conv {
                    in_proj,
                    out_proj,
                    weight,
                } => {
                    let h3 = self.hidden;
                    let bcx = in_proj.apply(&x); // [b, 1, 3*h]
                    let b_gate = bcx.slice(&[0, 0, 0], &[b, 1, h3]);
                    let c_gate = bcx.slice(&[0, 0, h3], &[b, 1, 2 * h3]);
                    let x_val = bcx.slice(&[0, 0, 2 * h3], &[b, 1, 3 * h3]);
                    let bx_all = b_gate.mul(&x_val); // [b, 1, h]
                    let window = weight.dim(1) - 1;
                    let mut slot_outs = Vec::with_capacity(b as usize);
                    for bi in 0..b {
                        let LayerCache::Linear(lc) = &mut caches[bi as usize].layers[li] else {
                            return Err(bad("cache/layer type mismatch"));
                        };
                        let bx = bx_all.slice(&[bi, 0, 0], &[bi + 1, 1, h3]);
                        let prev = match &lc.conv_state {
                            Some(p) => p.clone(),
                            None => Array::zeros(&[1, window, h3], bx.dtype()),
                        };
                        let full = Array::concatenate(&[&prev, &bx], 1);
                        let len = full.dim(1);
                        lc.conv_state = Some(full.slice(&[0, len - window, 0], &[1, len, h3]));
                        slot_outs.push(Array::conv1d(&full, weight, 1, 0, 1, h3));
                    }
                    let refs: Vec<&Array> = slot_outs.iter().collect();
                    let y_all = Array::concatenate(&refs, 0);
                    out_proj.apply(&c_gate.mul(&y_all))
                }
            };
            if let Some(pan) = &layer.post_attn_norm {
                r = Array::fast_rms_norm(&r, Some(pan), self.eps);
            }
            h = h.add(&r);

            let x2 = Array::fast_rms_norm(&h, Some(&layer.norm2), self.eps);
            let mut ff = eval_mlp(&layer.mlp, &x2);
            if let Some(pfn) = &layer.post_ffn_norm {
                ff = Array::fast_rms_norm(&ff, Some(pfn), self.eps);
            }
            h = h.add(&ff);
        }

        for (bi, &tok) in token_ids.iter().enumerate() {
            caches[bi].tokens.push(tok);
        }

        let last = Array::fast_rms_norm(&h, Some(&self.norm), self.eps); // [b, 1, hidden]
        let mut logits = match (&self.head, &self.embed.scales) {
            (Some(head), _) => head.apply(&last),
            (None, Some(s)) => Array::quantized_matmul(
                &last,
                &self.embed.w,
                s,
                self.embed.biases.as_ref(),
                true,
                self.embed.quant.group,
                self.embed.quant.bits,
            ),
            (None, None) => last.matmul(&self.embed.w.transpose(&[1, 0])),
        };
        if let Some(cap) = self.final_softcap {
            logits = softcap(&logits.astype(Dtype::F32), cap);
        }
        Ok(logits.reshape(&[b, self.vocab_size as i32]))
    }
}

#[allow(clippy::too_many_arguments)]
fn load_mlp(
    st: &SafetensorsStore,
    p: &str,
    is_lfm: bool,
    act: Activation,
    top_k: i32,
    norm_topk_prob: bool,
    inter_size: i32,
    cfg: &Value,
    default_q: QuantCfg,
) -> io::Result<Mlp> {
    // SwitchMLP (Qwen3-MoE, Qwen2-MoE, Mixtral in MLX format)
    let moe_prefix = if st.contains(&format!("{p}.mlp.switch_mlp.gate_proj.weight")) {
        Some(format!("{p}.mlp"))
    } else if st.contains(&format!("{p}.block_sparse_moe.switch_mlp.gate_proj.weight")) {
        Some(format!("{p}.block_sparse_moe"))
    } else {
        None
    };
    if let Some(mp) = moe_prefix {
        let router_name = if st.contains(&format!("{mp}.gate.weight")) {
            format!("{mp}.gate")
        } else {
            format!("{mp}.router")
        };
        let shared = if st.contains(&format!("{mp}.shared_expert.gate_proj.weight")) {
            let sg = if st.contains(&format!("{mp}.shared_expert_gate.weight")) {
                Some(Linear::load(st, &format!("{mp}.shared_expert_gate"), cfg, default_q)?)
            } else {
                None
            };
            Some((
                Linear::load(st, &format!("{mp}.shared_expert.gate_proj"), cfg, default_q)?,
                Linear::load(st, &format!("{mp}.shared_expert.up_proj"), cfg, default_q)?,
                Linear::load(st, &format!("{mp}.shared_expert.down_proj"), cfg, default_q)?,
                sg,
            ))
        } else {
            None
        };
        return Ok(Mlp::SwitchMoe {
            router: Linear::load(st, &router_name, cfg, default_q)?,
            gate: SwitchLinear::load(st, &format!("{mp}.switch_mlp.gate_proj"), cfg, default_q)?,
            up: SwitchLinear::load(st, &format!("{mp}.switch_mlp.up_proj"), cfg, default_q)?,
            down: SwitchLinear::load(st, &format!("{mp}.switch_mlp.down_proj"), cfg, default_q)?,
            shared,
            top_k,
            norm_topk_prob,
            act,
        });
    }

    // Fused gate_up_proj (Phi-3)
    if st.contains(&format!("{p}.mlp.gate_up_proj.weight")) {
        return Ok(Mlp::DenseFused {
            gate_up: Linear::load(st, &format!("{p}.mlp.gate_up_proj"), cfg, default_q)?,
            down: Linear::load(st, &format!("{p}.mlp.down_proj"), cfg, default_q)?,
            inter_size,
            act,
        });
    }

    // Standard split SwiGLU / GeGLU (Llama, Mistral, Qwen2/3, Gemma2/3, LFM2)
    let (ff, g, u, d) = if is_lfm {
        ("feed_forward", "w1", "w3", "w2")
    } else {
        ("mlp", "gate_proj", "up_proj", "down_proj")
    };
    Ok(Mlp::DenseSplit {
        gate: Linear::load(st, &format!("{p}.{ff}.{g}"), cfg, default_q)?,
        up: Linear::load(st, &format!("{p}.{ff}.{u}"), cfg, default_q)?,
        down: Linear::load(st, &format!("{p}.{ff}.{d}"), cfg, default_q)?,
        act,
    })
}

fn eval_mlp(mlp: &Mlp, x: &Array) -> Array {
    match mlp {
        Mlp::DenseSplit { gate, up, down, act } => {
            let ff = apply_activation(&gate.apply(x), *act).mul(&up.apply(x));
            down.apply(&ff)
        }
        Mlp::DenseFused {
            gate_up,
            down,
            inter_size,
            act,
        } => {
            let b = x.dim(0);
            let t = x.dim(1);
            let gu = gate_up.apply(x);
            let g = gu.slice(&[0, 0, 0], &[b, t, *inter_size]);
            let u = gu.slice(&[0, 0, *inter_size], &[b, t, *inter_size * 2]);
            down.apply(&apply_activation(&g, *act).mul(&u))
        }
        Mlp::SwitchMoe {
            router,
            gate,
            up,
            down,
            shared,
            top_k,
            norm_topk_prob,
            act,
        } => {
            let b = x.dim(0);
            let t = x.dim(1);
            let h = x.dim(2);
            let n = b * t;
            let x_flat = x.reshape(&[n, h]);
            let gates = router.apply(&x_flat).astype(Dtype::F32).softmax(-1);
            let ne = gates.dim(1);
            let k = (*top_k).min(ne);
            let neg = gates.neg();
            let top_idx = neg.argpartition(k - 1, -1).slice(&[0, 0], &[n, k]);
            let mut scores = gates.take_along_axis(&top_idx, -1);
            if *norm_topk_prob {
                let denom = scores.sum(-1, true).maximum_f32(1e-6);
                scores = scores.div(&denom);
            }
            let x_in = x_flat.reshape(&[n, 1, 1, h]);
            let g = gate.gather(&x_in, &top_idx);
            let u = up.gather(&x_in, &top_idx);
            let mid = apply_activation(&g, *act).mul(&u);
            let y = down.gather(&mid, &top_idx).squeeze(-2); // [n, k, h]
            let w = scores.astype(y.dtype()).expand_dims(-1);
            let mut out = y.mul(&w).sum(1, false).reshape(&[b, t, h]);
            if let Some((sg, su, sd, sgate)) = shared {
                let mut s_out = sd.apply(&apply_activation(&sg.apply(x), *act).mul(&su.apply(x)));
                if let Some(g_lin) = sgate {
                    s_out = s_out.mul(&g_lin.apply(x).sigmoid());
                }
                out = out.add(&s_out);
            }
            out
        }
    }
}

fn sdpa_softcap(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    cap: f32,
    t: i32,
    past: i32,
) -> Array {
    let h_q = q.dim(1);
    let h_kv = k.dim(1);
    let (k_eff, v_eff) = if h_q != h_kv {
        let reps = h_q / h_kv;
        (k.repeat(reps, 1), v.repeat(reps, 1))
    } else {
        (k.clone(), v.clone())
    };
    let scores = q
        .astype(Dtype::F32)
        .matmul(&k_eff.astype(Dtype::F32).transpose(&[0, 1, 3, 2]))
        .mul_f32(scale);
    let mut scores = softcap(&scores, cap);
    if t > 1 {
        let total = past + t;
        let mut mask = vec![0.0f32; (t * total) as usize];
        for qi in 0..t {
            let pos = past + qi;
            for ki in (pos + 1)..total {
                mask[(qi * total + ki) as usize] = -1e9;
            }
        }
        let m = Array::from_f32_slice(&mask, &[1, 1, t, total]);
        scores = scores.add(&m);
    }
    let probs = scores.softmax(-1).astype(v_eff.dtype());
    probs.matmul(&v_eff)
}
