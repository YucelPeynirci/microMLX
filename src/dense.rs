//! Small dense decoders (LFM2 / LFM2.5 and Qwen3) with batched, left-padded generation.
//! State (KV, conv window) lives only for the duration of one generation call.
use crate::mlx::{Array, Dtype};
use crate::safetensors::SafetensorsStore;
use serde_json::Value;
use std::io;
use std::path::Path;

fn bad(e: impl ToString) -> io::Error { io::Error::new(io::ErrorKind::InvalidData, e.to_string()) }

struct Quant { group: i32, bits: i32 }

struct Linear { w: Array, scales: Option<Array>, biases: Option<Array> }

impl Linear {
    fn load(st: &SafetensorsStore, name: &str) -> io::Result<Self> {
        let q = st.contains(&format!("{name}.scales"));
        Ok(Self {
            w: st.load(&format!("{name}.weight"))?,
            scales: if q { Some(st.load(&format!("{name}.scales"))?) } else { None },
            biases: if q { Some(st.load(&format!("{name}.biases"))?) } else { None },
        })
    }
    fn apply(&self, x: &Array, q: &Quant) -> Array {
        match &self.scales {
            Some(s) => Array::quantized_matmul(x, &self.w, s, self.biases.as_ref(), true, q.group, q.bits),
            None => x.matmul(&self.w.transpose(&[1, 0])),
        }
    }
}

enum Mixer {
    Attention { q: Linear, k: Linear, v: Linear, o: Linear, q_norm: Array, k_norm: Array },
    Conv { in_proj: Linear, out_proj: Linear, weight: Array },
}

struct Layer { norm1: Array, norm2: Array, mixer: Mixer, gate: Linear, up: Linear, down: Linear }

enum State { Empty, Kv(Array, Array), Conv(Array) }

pub struct DenseModel {
    pub model_type: String,
    embed: Linear,
    head: Option<Linear>,
    layers: Vec<Layer>,
    norm: Array,
    quant: Quant,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    hidden: i32,
    eps: f32,
    rope_base: f32,
    pub eos_ids: Vec<u32>,
}

impl DenseModel {
    pub fn load(dir: &Path) -> io::Result<Self> {
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?).map_err(bad)?;
        let model_type = cfg["model_type"].as_str().ok_or_else(|| bad("no model_type"))?.to_string();
        if model_type != "lfm2" && model_type != "qwen3" {
            return Err(bad(format!("batch mode supports lfm2 and qwen3, not {model_type}")));
        }
        let int = |k: &str| cfg[k].as_i64().map(|x| x as i32).ok_or_else(|| bad(format!("config.{k}")));
        let st = SafetensorsStore::open(dir)?;
        let hidden = int("hidden_size")?;
        let heads = int("num_attention_heads")?;
        let quant = Quant {
            group: cfg["quantization"]["group_size"].as_i64().unwrap_or(64) as i32,
            bits: cfg["quantization"]["bits"].as_i64().unwrap_or(8) as i32,
        };
        let lfm = model_type == "lfm2";
        let mut layers = vec![];
        for i in 0..int("num_hidden_layers")? {
            let p = format!("model.layers.{i}");
            let attn = !lfm || cfg["layer_types"][i as usize].as_str() == Some("full_attention");
            let mixer = if attn {
                let a = format!("{p}.self_attn");
                let (o, qn, kn) = if lfm { ("out_proj", "q_layernorm", "k_layernorm") } else { ("o_proj", "q_norm", "k_norm") };
                Mixer::Attention {
                    q: Linear::load(&st, &format!("{a}.q_proj"))?,
                    k: Linear::load(&st, &format!("{a}.k_proj"))?,
                    v: Linear::load(&st, &format!("{a}.v_proj"))?,
                    o: Linear::load(&st, &format!("{a}.{o}"))?,
                    q_norm: st.load(&format!("{a}.{qn}.weight"))?,
                    k_norm: st.load(&format!("{a}.{kn}.weight"))?,
                }
            } else {
                let mut weight = st.load(&format!("{p}.conv.conv.weight"))?;
                // MLX layout is (channels, kernel, 1); PyTorch exports (channels, 1, kernel).
                if weight.dim(2) > weight.dim(1) { weight = weight.transpose(&[0, 2, 1]).contiguous(); }
                Mixer::Conv {
                    in_proj: Linear::load(&st, &format!("{p}.conv.in_proj"))?,
                    out_proj: Linear::load(&st, &format!("{p}.conv.out_proj"))?,
                    weight,
                }
            };
            let (n1, n2, ff, g, u, d) = if lfm {
                ("operator_norm", "ffn_norm", "feed_forward", "w1", "w3", "w2")
            } else {
                ("input_layernorm", "post_attention_layernorm", "mlp", "gate_proj", "up_proj", "down_proj")
            };
            layers.push(Layer {
                norm1: st.load(&format!("{p}.{n1}.weight"))?,
                norm2: st.load(&format!("{p}.{n2}.weight"))?,
                mixer,
                gate: Linear::load(&st, &format!("{p}.{ff}.{g}"))?,
                up: Linear::load(&st, &format!("{p}.{ff}.{u}"))?,
                down: Linear::load(&st, &format!("{p}.{ff}.{d}"))?,
            });
        }
        let gen_cfg: Value = std::fs::read_to_string(dir.join("generation_config.json")).ok()
            .and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null);
        let mut eos_ids = vec![];
        for v in [&cfg["eos_token_id"], &gen_cfg["eos_token_id"]] {
            match v {
                Value::Array(a) => eos_ids.extend(a.iter().filter_map(|x| x.as_u64().map(|x| x as u32))),
                _ => eos_ids.extend(v.as_u64().map(|x| x as u32)),
            }
        }
        let rope_base = cfg["rope_theta"].as_f64().or(cfg["rope_parameters"]["rope_theta"].as_f64()).unwrap_or(1e6) as f32;
        Ok(Self {
            embed: Linear::load(&st, "model.embed_tokens")?,
            head: if st.contains("lm_head.weight") { Some(Linear::load(&st, "lm_head")?) } else { None },
            norm: st.load(if lfm { "model.embedding_norm.weight" } else { "model.norm.weight" })?,
            eps: cfg["norm_eps"].as_f64().or(cfg["rms_norm_eps"].as_f64()).unwrap_or(1e-5) as f32,
            head_dim: cfg["head_dim"].as_i64().map(|x| x as i32).unwrap_or(hidden / heads),
            kv_heads: int("num_key_value_heads")?,
            heads, hidden, layers, quant, rope_base, model_type, eos_ids,
        })
    }

    fn embed_tokens(&self, ids: &Array) -> Array {
        match &self.embed.scales {
            Some(s) => Array::dequantize(
                &self.embed.w.take(ids, 0), &s.take(ids, 0), self.embed.biases.as_ref().map(|b| b.take(ids, 0)).as_ref(),
                self.quant.group, self.quant.bits, s.dtype()),
            None => self.embed.w.take(ids, 0),
        }
    }

    /// `ids`: [B,T]. `valid[b][pos]` marks non-padding positions over the whole sequence so far
    /// (length = past + T). Returns float32 logits of the last position, [B, vocab].
    fn forward(&self, ids: &Array, valid: &[Vec<bool>], state: &mut [State]) -> Array {
        let (b, t) = (ids.dim(0), ids.dim(1));
        let total = valid[0].len() as i32;
        let past = total - t;

        // Attention mask [B,1,T,total]: causal over non-padding keys; padding queries see only
        // themselves so their softmax stays finite.
        let mut m = Vec::with_capacity((b * t * total) as usize);
        for row in valid {
            for q in past..total {
                for k in 0..total {
                    m.push(u8::from((k <= q && row[k as usize]) || k == q));
                }
            }
        }
        let mask = Array::from_bytes(&m, &[b, 1, t, total], Dtype::Bool);
        let pad: Vec<u8> = valid.iter().flat_map(|r| r[past as usize..].iter().map(|&v| u8::from(v))).collect();
        let keep = Array::from_bytes(&pad, &[b, t, 1], Dtype::Bool);

        let mut h = self.embed_tokens(ids);
        let q = &self.quant;
        for (layer, st) in self.layers.iter().zip(state.iter_mut()) {
            let x = Array::fast_rms_norm(&h, Some(&layer.norm1), self.eps);
            let r = match &layer.mixer {
                Mixer::Attention { q: wq, k: wk, v: wv, o, q_norm, k_norm } => {
                    let split = |a: Array, n: i32| a.reshape(&[b, t, n, self.head_dim]);
                    let heads_first = |a: Array| a.transpose(&[0, 2, 1, 3]);
                    let qs = heads_first(Array::fast_rms_norm(&split(wq.apply(&x, q), self.heads), Some(q_norm), self.eps));
                    let ks = heads_first(Array::fast_rms_norm(&split(wk.apply(&x, q), self.kv_heads), Some(k_norm), self.eps));
                    let vs = heads_first(split(wv.apply(&x, q), self.kv_heads));
                    let rope = |a: &Array| Array::fast_rope(a, self.head_dim, false, self.rope_base, 1.0, past);
                    let (qs, mut ks, mut vs) = (rope(&qs), rope(&ks), vs);
                    if let State::Kv(pk, pv) = st {
                        ks = Array::concatenate(&[pk, &ks], 2);
                        vs = Array::concatenate(&[pv, &vs], 2);
                    }
                    let out = Array::fast_sdpa(&qs, &ks, &vs, (self.head_dim as f32).powf(-0.5), "array", Some(&mask));
                    *st = State::Kv(ks, vs);
                    o.apply(&out.transpose(&[0, 2, 1, 3]).reshape(&[b, t, self.heads * self.head_dim]), q)
                }
                Mixer::Conv { in_proj, out_proj, weight } => {
                    let h3 = self.hidden;
                    let bcx = in_proj.apply(&x, q);
                    let part = |i: i32| bcx.slice(&[0, 0, i * h3], &[b, t, (i + 1) * h3]);
                    let bx = part(0).mul(&part(2));
                    let bx = Array::where_cond(&keep, &bx, &Array::zeros(&[1], bx.dtype()));
                    let window = weight.dim(1) - 1;
                    let prev = match st {
                        State::Conv(p) => p.clone(),
                        _ => Array::zeros(&[b, window, h3], bx.dtype()),
                    };
                    let full = Array::concatenate(&[&prev, &bx], 1);
                    let len = full.dim(1);
                    *st = State::Conv(full.slice(&[0, len - window, 0], &[b, len, h3]));
                    let y = Array::conv1d(&full, weight, 1, 0, 1, h3);
                    out_proj.apply(&part(1).mul(&y), q)
                }
            };
            h = h.add(&r);
            let x = Array::fast_rms_norm(&h, Some(&layer.norm2), self.eps);
            let ff = layer.gate.apply(&x, q).silu().mul(&layer.up.apply(&x, q));
            h = h.add(&layer.down.apply(&ff, q));
        }
        let last = Array::fast_rms_norm(&h.slice(&[0, t - 1, 0], &[b, t, self.hidden]), Some(&self.norm), self.eps);
        let logits = match (&self.head, &self.embed.scales) {
            (Some(head), _) => head.apply(&last, q),
            (None, Some(s)) => Array::quantized_matmul(&last, &self.embed.w, s, self.embed.biases.as_ref(), true, q.group, q.bits),
            (None, None) => last.matmul(&self.embed.w.transpose(&[1, 0])),
        };
        logits.astype(Dtype::F32)
    }

    /// Batched generation over independent prompts. `seeds[i]` drives sequence i's sampler.
    /// Returns the generated token ids per sequence, without the end-of-sequence token.
    pub fn generate(&self, prompts: &[Vec<i32>], max_tokens: usize, temp: f32, seeds: &[u64]) -> Vec<Vec<i32>> {
        let b = prompts.len();
        let width = prompts.iter().map(Vec::len).max().unwrap_or(0);
        if b == 0 || width == 0 { return vec![vec![]; b]; }
        let mut ids = vec![0i32; b * width];
        let mut valid = vec![vec![false; width]; b];
        for (i, p) in prompts.iter().enumerate() {
            let pad = width - p.len();
            ids[i * width + pad..(i + 1) * width].copy_from_slice(p);
            valid[i][pad..].fill(true);
        }
        let mut state: Vec<State> = self.layers.iter().map(|_| State::Empty).collect();
        let mut rng: Vec<u64> = seeds.to_vec();
        let mut out = vec![vec![]; b];
        let mut done = vec![false; b];
        let mut input = Array::from_i32_slice(&ids, &[b as i32, width as i32]);
        for step in 0..max_tokens {
            let logits = self.forward(&input, &valid, &mut state);
            logits.eval();
            let mut evals: Vec<&Array> = vec![];
            for s in &state {
                match s {
                    State::Kv(k, v) => evals.extend([k, v]),
                    State::Conv(c) => evals.push(c),
                    State::Empty => {}
                }
            }
            Array::eval_many(&evals);
            let flat = logits.to_vec_f32();
            let vocab = flat.len() / b;
            let mut next = vec![0i32; b];
            for i in 0..b {
                if done[i] { continue; }
                let tok = sample(&flat[i * vocab..(i + 1) * vocab], temp, &mut rng[i]);
                if self.eos_ids.contains(&(tok as u32)) {
                    done[i] = true;
                } else {
                    out[i].push(tok);
                    next[i] = tok;
                }
            }
            if done.iter().all(|&d| d) || step + 1 == max_tokens { break; }
            for row in &mut valid { row.push(true); }
            input = Array::from_i32_slice(&next, &[b as i32, 1]);
        }
        out
    }
}

pub fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Greedy when `temp <= 0`, otherwise softmax sampling from the seeded stream.
pub(crate) fn sample(logits: &[f32], temp: f32, rng: &mut u64) -> i32 {
    let mut best = 0;
    for (i, &x) in logits.iter().enumerate() {
        if x > logits[best] { best = i; }
    }
    if temp <= 0.0 { return best as i32; }
    let max = logits[best];
    let p: Vec<f64> = logits.iter().map(|&x| f64::from((x - max) / temp).exp()).collect();
    let mut u = (splitmix(rng) >> 11) as f64 / (1u64 << 53) as f64 * p.iter().sum::<f64>();
    for (i, &pi) in p.iter().enumerate() {
        u -= pi;
        if u < 0.0 { return i as i32; }
    }
    best as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sampling_is_seeded_and_greedy_at_zero() {
        let l = [0.0, 3.0, 2.9, -1.0];
        assert_eq!(sample(&l, 0.0, &mut 1), 1);
        let draw = |mut s: u64| (0..32).map(|_| sample(&l, 1.0, &mut s)).collect::<Vec<_>>();
        assert_eq!(draw(7), draw(7));
        assert_ne!(draw(7), draw(8));
    }
}
