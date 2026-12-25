//! `micromlx batch`: one model load, then JSON-lines requests on stdin, each a batch of
//! independent chats. No prompt, prefix or KV cache survives a request.
//!
//! Uses `DenseModel` (left-padded fast path) for `lfm2`/`qwen3`, and `GenericModel` +
//! `Tokenizer` + `forward_decode_batch` for all other supported MLX architectures
//! (Llama, Mistral/Ministral3, Qwen2/3, Gemma2/3, DeepSeek-Distill, Mixtral, Phi-3).
use crate::bpe::Bpe;
use crate::dense::{sample, splitmix, DenseModel};
use crate::generic::GenericModel;
use crate::kv_cache::ModelCache;
use crate::mlx::{self, Array, Dtype};
use crate::tokenizer::{format_chat_prompt_for, ChatFormat, ChatMessage, Tokenizer};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Msg {
    role: String,
    content: String,
}

#[derive(Deserialize)]
struct Request {
    chats: Vec<Vec<Msg>>,
    max_tokens: usize,
    #[serde(default)]
    temp: f32,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    debug: bool,
}

/// ChatML as used by LFM2 (with BOS) and Qwen3 (thinking disabled).
fn prompt(model_type: &str, chat: &[Msg]) -> String {
    let mut s = String::new();
    if model_type == "lfm2" {
        s.push_str("<|startoftext|>");
    }
    for m in chat {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    if model_type == "qwen3" {
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

enum BatchEngine {
    Dense {
        model: DenseModel,
        tok: Bpe,
    },
    Generic {
        model: GenericModel,
        tok: Tokenizer,
        chat_fmt: ChatFormat,
    },
}

impl BatchEngine {
    fn load(model_dir: &Path) -> io::Result<Self> {
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(
            model_dir.join("config.json"),
        )?)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let model_type = cfg
            .get("text_config")
            .and_then(|v| v.get("model_type"))
            .and_then(|v| v.as_str())
            .or_else(|| cfg.get("model_type").and_then(|v| v.as_str()))
            .unwrap_or("");
        if matches!(model_type, "lfm2" | "qwen3") {
            if let (Ok(model), Ok(tok)) = (DenseModel::load(model_dir), Bpe::load(model_dir)) {
                return Ok(Self::Dense { model, tok });
            }
        }
        let model = GenericModel::load(model_dir)?;
        let tok = Tokenizer::load(model_dir)?;
        let chat_fmt = tok.chat_format(&model.model_type);
        Ok(Self::Generic {
            model,
            tok,
            chat_fmt,
        })
    }

    fn model_type(&self) -> &str {
        match self {
            Self::Dense { model, .. } => &model.model_type,
            Self::Generic { model, .. } => &model.model_type,
        }
    }

    fn run_request(&mut self, r: &Request) -> io::Result<Value> {
        match self {
            Self::Dense { model, tok } => {
                let prompts: Vec<Vec<i32>> = r
                    .chats
                    .iter()
                    .map(|c| tok.encode(&prompt(&model.model_type, c)))
                    .collect();
                let mut s = r.seed;
                let seeds: Vec<u64> = prompts.iter().map(|_| splitmix(&mut s)).collect();
                let gen = model.generate(&prompts, r.max_tokens, r.temp, &seeds);
                let mut v = json!({
                    "texts": gen.iter().map(|g| tok.decode(g)).collect::<Vec<_>>(),
                    "in": prompts.iter().map(Vec::len).collect::<Vec<_>>(),
                    "out": gen.iter().map(Vec::len).collect::<Vec<_>>(),
                });
                if r.debug {
                    v["prompt_ids"] = json!(prompts);
                    v["token_ids"] = json!(gen);
                }
                Ok(v)
            }
            Self::Generic {
                model,
                tok,
                chat_fmt,
            } => {
                let prompts: Vec<Vec<i32>> = r
                    .chats
                    .iter()
                    .map(|c| {
                        let msgs: Vec<ChatMessage> = c
                            .iter()
                            .map(|m| ChatMessage {
                                role: m.role.clone(),
                                content: Value::String(m.content.clone()),
                                tool_calls: None,
                                tool_call_id: None,
                                name: None,
                            })
                            .collect();
                        let text = format_chat_prompt_for(
                            &msgs,
                            None,
                            false,
                            *chat_fmt,
                            tok.prompt_uses_think,
                            tok.bos_token.as_deref(),
                        );
                        tok.encode(&text)
                    })
                    .collect();
                let mut s = r.seed;
                let seeds: Vec<u64> = prompts.iter().map(|_| splitmix(&mut s)).collect();
                let gen = generate_generic(model, tok, &prompts, r.max_tokens, r.temp, &seeds)?;
                let mut v = json!({
                    "texts": gen.iter().map(|g| tok.decode(g)).collect::<Vec<_>>(),
                    "in": prompts.iter().map(Vec::len).collect::<Vec<_>>(),
                    "out": gen.iter().map(Vec::len).collect::<Vec<_>>(),
                });
                if r.debug {
                    v["prompt_ids"] = json!(prompts);
                    v["token_ids"] = json!(gen);
                }
                Ok(v)
            }
        }
    }
}

fn sample_row(logits_1d: &Array, temp: f32, rng: &mut u64) -> i32 {
    if temp <= 0.0 {
        let arg = logits_1d.argmax(-1);
        arg.eval();
        return arg.item_i32();
    }
    let f32_arr = logits_1d.astype(Dtype::F32);
    f32_arr.eval();
    let flat = f32_arr.to_vec_f32();
    sample(&flat, temp, rng)
}

/// Batched generation for `GenericModel`: prefill each prompt into its own `ModelCache`,
/// then decode all active sequences together via `forward_decode_batch`.
fn generate_generic(
    model: &mut GenericModel,
    tok: &Tokenizer,
    prompts: &[Vec<i32>],
    max_tokens: usize,
    temp: f32,
    seeds: &[u64],
) -> io::Result<Vec<Vec<i32>>> {
    let b = prompts.len();
    if b == 0 || max_tokens == 0 {
        return Ok(vec![vec![]; b]);
    }
    let mut caches: Vec<ModelCache> = (0..b).map(|_| model.make_cache()).collect();
    let mut rng: Vec<u64> = seeds.to_vec();
    let mut out: Vec<Vec<i32>> = vec![vec![]; b];
    let mut done: Vec<bool> = vec![false; b];
    let mut last_tok: Vec<i32> = vec![0; b];

    // Prefill each prompt and sample its first token.
    for i in 0..b {
        if prompts[i].is_empty() {
            done[i] = true;
            continue;
        }
        let logits = model
            .forward(&prompts[i], &mut caches[i], true)?
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing prefill logits"))?;
        let logits_1d = logits.reshape(&[model.vocab_size as i32]);
        let next = sample_row(&logits_1d, temp, &mut rng[i]);
        caches[i].eval_all();
        if next < 0 || tok.is_eos(next as u32) {
            done[i] = true;
        } else {
            out[i].push(next);
            last_tok[i] = next;
        }
    }

    // Batched decode loop across all active sequences.
    for _step in 1..max_tokens {
        let active_idx: Vec<usize> = (0..b).filter(|&i| !done[i]).collect();
        if active_idx.is_empty() {
            break;
        }
        let active_tokens: Vec<i32> = active_idx.iter().map(|&i| last_tok[i]).collect();
        let mut active_caches: Vec<&mut ModelCache> = Vec::with_capacity(active_idx.len());
        // Collect disjoint mutable references to active caches.
        let mut cursor = 0usize;
        let mut slice = caches.as_mut_slice();
        for &idx in &active_idx {
            let rel = idx - cursor;
            let (_, rest) = slice.split_at_mut(rel);
            let (first, tail) = rest.split_first_mut().unwrap();
            active_caches.push(first);
            slice = tail;
            cursor = idx + 1;
        }

        let logits = model.forward_decode_batch(&active_tokens, &mut active_caches)?;
        let next_ids: Vec<i32> = if temp <= 0.0 {
            let arg = logits.argmax(-1);
            arg.eval();
            let mut ids = Vec::with_capacity(active_idx.len());
            for row in 0..active_idx.len() as i32 {
                ids.push(arg.slice(&[row], &[row + 1]).item_i32());
            }
            ids
        } else {
            let f32_logits = logits.astype(Dtype::F32);
            f32_logits.eval();
            let flat = f32_logits.to_vec_f32();
            let vocab = model.vocab_size;
            active_idx
                .iter()
                .enumerate()
                .map(|(row, &idx)| sample(&flat[row * vocab..(row + 1) * vocab], temp, &mut rng[idx]))
                .collect()
        };
        for c in &active_caches {
            c.eval_all();
        }
        for (&idx, next) in active_idx.iter().zip(next_ids.into_iter()) {
            if next < 0 || tok.is_eos(next as u32) {
                done[idx] = true;
            } else {
                out[idx].push(next);
                last_tok[idx] = next;
            }
        }
    }
    Ok(out)
}

const BATCH_METAL_CACHE_LIMIT_BYTES: usize = 512 * 1024 * 1024;

pub fn run(model_dir: &Path) -> io::Result<()> {
    // Bound MLX's Metal buffer cache so per-step intermediates in batched
    // decoding do not bloat unified memory (e.g. >22 GB on 1.7B models).
    mlx::set_cache_limit(BATCH_METAL_CACHE_LIMIT_BYTES);
    let mut engine = BatchEngine::load(model_dir)?;
    let mut out = io::stdout().lock();
    writeln!(
        out,
        "{}",
        json!({"ready": true, "model_type": engine.model_type(), "mlx": mlx::version()})
    )?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Request>(&line) {
            Ok(r) => match engine.run_request(&r) {
                Ok(v) => v,
                Err(e) => json!({"error": format!("generation failed: {e}")}),
            },
            Err(e) => json!({"error": format!("bad request: {e}")}),
        };
        mlx::clear_cache();
        writeln!(out, "{reply}")?;
        out.flush()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_cache_limit_roundtrips_through_mlx() {
        let prev = mlx::set_cache_limit(BATCH_METAL_CACHE_LIMIT_BYTES);
        let applied = mlx::set_cache_limit(prev);
        assert_eq!(applied, BATCH_METAL_CACHE_LIMIT_BYTES);
    }
}
