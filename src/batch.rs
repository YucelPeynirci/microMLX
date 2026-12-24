//! `micromlx batch`: one model load, then JSON-lines requests on stdin, each a batch of
//! independent chats. No prompt, prefix or KV cache survives a request.
use crate::bpe::Bpe;
use crate::dense::{splitmix, DenseModel};
use crate::mlx;
use serde::Deserialize;
use serde_json::json;
use std::io::{self, BufRead, Write};
use std::path::Path;

#[derive(Deserialize)]
struct Msg { role: String, content: String }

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
    if model_type == "lfm2" { s.push_str("<|startoftext|>"); }
    for m in chat {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    if model_type == "qwen3" { s.push_str("<think>\n\n</think>\n\n"); }
    s
}

const BATCH_METAL_CACHE_LIMIT_BYTES: usize = 512 * 1024 * 1024;

pub fn run(model_dir: &Path) -> io::Result<()> {
    // Bound MLX's Metal buffer cache so per-step intermediates in batched
    // decoding do not bloat unified memory (e.g. >22 GB on 1.7B models).
    mlx::set_cache_limit(BATCH_METAL_CACHE_LIMIT_BYTES);
    let model = DenseModel::load(model_dir)?;
    let tok = Bpe::load(model_dir)?;
    let mut out = io::stdout().lock();
    writeln!(out, "{}", json!({"ready": true, "model_type": model.model_type, "mlx": mlx::version()}))?;
    out.flush()?;
    for line in io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() { continue; }
        let reply = match serde_json::from_str::<Request>(&line) {
            Ok(r) => {
                let prompts: Vec<Vec<i32>> = r.chats.iter().map(|c| tok.encode(&prompt(&model.model_type, c))).collect();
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
                v
            }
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
