//! Qwen4 Tiktoken BPE tokenizer, ChatML formatter (with tools & reasoning effort),
//! and incremental `<think>` / `<tool_call>` output parser.

use base64::Engine as _;
use fancy_regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io;
use std::path::Path;

#[derive(Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    pretokenize_regex: Option<String>,
    #[serde(default)]
    added_tokens_decoder: HashMap<String, AddedToken>,
}

#[derive(Deserialize)]
struct AddedToken {
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    ChatML,
    ChatMLXml,
    Llama3,
    Gemma,
    Phi3,
    Mistral,
    DeepSeek,
}

enum TokenizerBackend {
    Tiktoken {
        encoder: HashMap<Vec<u8>, u32>,
        decoder: Vec<Vec<u8>>,
        pretokenize: Regex,
    },
    HfBpe {
        ids: HashMap<Vec<u8>, u32>,
        bytes: HashMap<u32, Vec<u8>>,
        merges: HashMap<(Vec<u8>, Vec<u8>), u32>,
        split: Option<Regex>,
        metaspace: bool,
    },
}

pub struct Tokenizer {
    backend: TokenizerBackend,
    special_by_id: HashMap<u32, String>,
    special_list: Vec<(String, u32)>,
    pub im_end_id: u32,
    pub eos_ids: Vec<u32>,
    pub think_start_id: u32,
    pub think_end_id: u32,
    pub has_think_tokens: bool,
    pub prompt_uses_think: bool,
    pub bos_token: Option<String>,
}

fn gpt2_char_to_byte() -> HashMap<char, u8> {
    let mut m = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u32..256 {
        let printable =
            (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        let c = if printable {
            b
        } else {
            extra += 1;
            255 + extra
        };
        m.insert(char::from_u32(c).unwrap(), b as u8);
    }
    m
}

fn decode_hf_token(tok: &str, metaspace: bool, byte_table: &HashMap<char, u8>) -> Vec<u8> {
    if metaspace {
        // SentencePiece byte fallback tokens like `<0x0A>`.
        if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                return vec![b];
            }
        }
        return tok.replace('▁', " ").into_bytes();
    }
    tok.chars()
        .filter_map(|c| byte_table.get(&c).copied())
        .collect()
}

fn extract_hf_split_regex(pre: &serde_json::Value) -> Option<Regex> {
    if pre.is_null() {
        return None;
    }
    let parts = pre["pretokenizers"]
        .as_array()
        .cloned()
        .unwrap_or_else(|| vec![pre.clone()]);
    for p in &parts {
        if let Some(pat) = p["pattern"]["Regex"].as_str() {
            if let Ok(r) = Regex::new(pat) {
                return Some(r);
            }
        }
        if let Some(nested) = p["pretokenizers"].as_array() {
            for np in nested {
                if let Some(pat) = np["pattern"]["Regex"].as_str() {
                    if let Ok(r) = Regex::new(pat) {
                        return Some(r);
                    }
                }
            }
        }
    }
    None
}

fn collect_config_eos_ids(model_dir: &Path) -> Vec<u32> {
    let mut eos = Vec::new();
    for fname in ["config.json", "generation_config.json"] {
        let Ok(text) = std::fs::read_to_string(model_dir.join(fname)) else {
            continue;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        for root in [&v, &v["text_config"]] {
            match &root["eos_token_id"] {
                serde_json::Value::Array(arr) => {
                    for x in arr {
                        if let Some(id) = x.as_u64() {
                            if !eos.contains(&(id as u32)) {
                                eos.push(id as u32);
                            }
                        }
                    }
                }
                serde_json::Value::Number(n) => {
                    if let Some(id) = n.as_u64() {
                        if !eos.contains(&(id as u32)) {
                            eos.push(id as u32);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    eos
}

impl Tokenizer {
    pub fn load(model_dir: &Path) -> io::Result<Self> {
        if model_dir.join("tiktoken.model").exists() {
            return Self::load_tiktoken(model_dir);
        }
        if model_dir.join("tokenizer.json").exists() {
            return Self::load_hf_json(model_dir);
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            "model directory has neither tiktoken.model nor tokenizer.json",
        ))
    }

    fn load_tiktoken(model_dir: &Path) -> io::Result<Self> {
        let cfg_text = std::fs::read_to_string(model_dir.join("tokenizer_config.json"))?;
        let cfg: TokenizerConfig = serde_json::from_str(&cfg_text)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

        let regex_str = cfg.pretokenize_regex.as_deref().unwrap_or(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        );
        let pretokenize = Regex::new(regex_str)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("regex: {e}")))?;

        let mut encoder = HashMap::with_capacity(256_000);
        let mut decoder: Vec<Vec<u8>> = Vec::with_capacity(256_000);

        let b64 = base64::engine::general_purpose::STANDARD;
        let tiktoken_text = std::fs::read_to_string(model_dir.join("tiktoken.model"))?;
        for line in tiktoken_text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let Some((tok_b64, rank_s)) = line.split_once(' ') else {
                continue;
            };
            let bytes = b64
                .decode(tok_b64)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let rank: u32 = rank_s
                .parse()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let idx = rank as usize;
            if decoder.len() <= idx {
                decoder.resize(idx + 1, Vec::new());
            }
            decoder[idx] = bytes.clone();
            encoder.insert(bytes, rank);
        }

        let mut special_tokens = HashMap::new();
        let mut special_by_id = HashMap::new();
        for (id_s, tok) in cfg.added_tokens_decoder {
            if let Ok(id) = id_s.parse::<u32>() {
                special_tokens.insert(tok.content.clone(), id);
                special_by_id.insert(id, tok.content);
                let _ = tok.special;
            }
        }
        let mut special_list: Vec<(String, u32)> = special_tokens
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let im_end_id = *special_tokens.get("<|im_end|>").unwrap_or(&248046);
        let eot_id = *special_tokens.get("<|endoftext|>").unwrap_or(&248044);
        let think_start_id = *special_tokens.get("<think>").unwrap_or(&248068);
        let think_end_id = *special_tokens.get("</think>").unwrap_or(&248069);

        Ok(Self {
            backend: TokenizerBackend::Tiktoken {
                encoder,
                decoder,
                pretokenize,
            },
            special_by_id,
            special_list,
            im_end_id,
            eos_ids: vec![im_end_id, eot_id],
            think_start_id,
            think_end_id,
            has_think_tokens: true,
            prompt_uses_think: true,
            bos_token: None,
        })
    }

    fn load_hf_json(model_dir: &Path) -> io::Result<Self> {
        let bad = |e: String| io::Error::new(io::ErrorKind::InvalidData, e);
        let raw_json = std::fs::read_to_string(model_dir.join("tokenizer.json"))?;
        let v: serde_json::Value = serde_json::from_str(&raw_json).map_err(|e| bad(e.to_string()))?;

        let vocab_obj = v["model"]["vocab"]
            .as_object()
            .ok_or_else(|| bad("tokenizer.json missing model.vocab".into()))?;
        let decoder_str = v["decoder"].to_string();
        let pre_str = v["pre_tokenizer"].to_string();
        let has_byte_level =
            decoder_str.contains("ByteLevel") || pre_str.contains("ByteLevel");
        let metaspace = !has_byte_level
            && (decoder_str.contains("Metaspace")
                || decoder_str.contains("Replace")
                || pre_str.contains("Metaspace")
                || vocab_obj.contains_key("▁"));

        let byte_table = gpt2_char_to_byte();
        let mut ids = HashMap::with_capacity(vocab_obj.len());
        let mut bytes = HashMap::with_capacity(vocab_obj.len());
        for (tok, id_val) in vocab_obj {
            let Some(id) = id_val.as_u64() else { continue };
            let id = id as u32;
            let decoded = decode_hf_token(tok, metaspace, &byte_table);
            bytes.insert(id, decoded.clone());
            // For metaspace BPE, keep the raw UTF-8 token bytes (with `▁`) in `ids`
            // so BPE merges operate on `▁` pieces consistently.
            let key = if metaspace {
                if tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                    decoded
                } else {
                    tok.as_bytes().to_vec()
                }
            } else {
                decoded
            };
            ids.entry(key).or_insert(id);
        }

        let mut merges = HashMap::new();
        if let Some(arr) = v["model"]["merges"].as_array() {
            for (rank, m) in arr.iter().enumerate() {
                let pair = match m {
                    serde_json::Value::String(s) => s.split_once(' '),
                    serde_json::Value::Array(a) if a.len() >= 2 => {
                        a[0].as_str().zip(a[1].as_str())
                    }
                    _ => None,
                };
                if let Some((a, b)) = pair {
                    let ka = if metaspace {
                        a.as_bytes().to_vec()
                    } else {
                        decode_hf_token(a, false, &byte_table)
                    };
                    let kb = if metaspace {
                        b.as_bytes().to_vec()
                    } else {
                        decode_hf_token(b, false, &byte_table)
                    };
                    merges.insert((ka, kb), rank as u32);
                }
            }
        }

        let mut special_tokens = HashMap::new();
        let mut special_by_id = HashMap::new();
        for t in v["added_tokens"].as_array().into_iter().flatten() {
            if let (Some(s), Some(id)) = (t["content"].as_str(), t["id"].as_u64()) {
                let id = id as u32;
                let is_special = t["special"].as_bool().unwrap_or(false)
                    || (s.starts_with('<') && s.ends_with('>'));
                if is_special {
                    special_tokens.insert(s.to_string(), id);
                    special_by_id.insert(id, s.to_string());
                    bytes.insert(id, s.as_bytes().to_vec());
                } else {
                    let decoded = decode_hf_token(s, metaspace, &byte_table);
                    bytes.insert(id, decoded);
                }
            }
        }
        if let Ok(cfg_text) = std::fs::read_to_string(model_dir.join("tokenizer_config.json")) {
            if let Ok(cfg) = serde_json::from_str::<TokenizerConfig>(&cfg_text) {
                for (id_s, tok) in cfg.added_tokens_decoder {
                    if let Ok(id) = id_s.parse::<u32>() {
                        if tok.special || (tok.content.starts_with('<') && tok.content.ends_with('>')) {
                            special_tokens.entry(tok.content.clone()).or_insert(id);
                            special_by_id.entry(id).or_insert(tok.content);
                        }
                    }
                }
            }
        }

        let mut special_list: Vec<(String, u32)> = special_tokens
            .iter()
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        special_list.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut eos_ids = collect_config_eos_ids(model_dir);
        for stop_tok in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|eot_id|>",
            "<end_of_turn>",
            "<|end|>",
            "</s>",
            "<｜end▁of▁sentence｜>",
        ] {
            if let Some(&id) = special_tokens.get(stop_tok) {
                if !eos_ids.contains(&id) {
                    eos_ids.push(id);
                }
            }
        }

        let im_end_id = [
            "<|im_end|>",
            "<|eot_id|>",
            "<end_of_turn>",
            "<|end|>",
            "<｜end▁of▁sentence｜>",
            "</s>",
        ]
            .iter()
            .find_map(|s| special_tokens.get(*s).copied())
            .or_else(|| eos_ids.first().copied())
            .unwrap_or(u32::MAX);

        let think_start = special_tokens.get("<think>").copied();
        let think_end = special_tokens.get("</think>").copied();
        let has_think_tokens = think_start.is_some() && think_end.is_some();
        let template_text = std::fs::read_to_string(model_dir.join("chat_template.jinja"))
            .ok()
            .or_else(|| {
                std::fs::read_to_string(model_dir.join("tokenizer_config.json"))
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                    .and_then(|v| v["chat_template"].as_str().map(str::to_string))
            })
            .unwrap_or_default();
        let prompt_uses_think = has_think_tokens && template_text.contains("<think>");

        let bos_token = [
            "<|begin_of_text|>",
            "<｜begin▁of▁sentence｜>",
            "<bos>",
            "<|startoftext|>",
            "<s>",
        ]
        .iter()
        .find(|&&s| special_tokens.contains_key(s))
        .map(|s| (*s).to_string());

        let split = if metaspace {
            None
        } else {
            extract_hf_split_regex(&v["pre_tokenizer"]).or_else(|| {
                Regex::new(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+").ok()
            })
        };

        Ok(Self {
            backend: TokenizerBackend::HfBpe {
                ids,
                bytes,
                merges,
                split,
                metaspace,
            },
            special_by_id,
            special_list,
            im_end_id,
            eos_ids,
            think_start_id: think_start.unwrap_or(u32::MAX),
            think_end_id: think_end.unwrap_or(u32::MAX),
            has_think_tokens,
            prompt_uses_think,
            bos_token,
        })
    }

    pub fn has_special(&self, tok: &str) -> bool {
        self.special_list.iter().any(|(s, _)| s == tok)
    }

    pub fn chat_format(&self, model_type: &str) -> ChatFormat {
        if self.has_special("<｜User｜>") || self.has_special("<｜Assistant｜>")
            || self.has_special("<｜begin▁of▁sentence｜>")
        {
            return ChatFormat::DeepSeek;
        }
        if self.has_special("<|im_start|>") {
            if model_type.starts_with("qwen4") || model_type.starts_with("qwen3_5") {
                return ChatFormat::ChatMLXml;
            }
            return ChatFormat::ChatML;
        }
        if self.has_special("<|start_header_id|>") {
            return ChatFormat::Llama3;
        }
        if self.has_special("<start_of_turn>") || model_type.starts_with("gemma") {
            return ChatFormat::Gemma;
        }
        if self.has_special("<|user|>") && self.has_special("<|end|>") {
            return ChatFormat::Phi3;
        }
        if model_type.starts_with("mistral")
            || model_type.starts_with("ministral")
            || model_type == "mixtral"
            || self.has_special("[INST]")
        {
            return ChatFormat::Mistral;
        }
        ChatFormat::ChatML
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    /// Encode text allowing special tokens (used for formatted chat prompts).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_list {
                if let Some(pos) = rest.find(tok.as_str()) {
                    let replace = match earliest {
                        None => true,
                        Some((ep, el, _)) => pos < ep || (pos == ep && tok.len() > el),
                    };
                    if replace {
                        earliest = Some((pos, tok.len(), *id));
                        if pos == 0 {
                            break;
                        }
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_ordinary(&rest[..pos], &mut out);
                    }
                    out.push(id as i32);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_ordinary(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_ordinary(&self, text: &str, out: &mut Vec<i32>) {
        match &self.backend {
            TokenizerBackend::Tiktoken {
                encoder,
                pretokenize,
                ..
            } => {
                let mut pos = 0;
                while pos < text.len() {
                    match pretokenize.find_from_pos(text, pos) {
                        Ok(Some(m)) => {
                            if m.start() > pos {
                                tiktoken_bpe_piece(encoder, text[pos..m.start()].as_bytes(), out);
                            }
                            tiktoken_bpe_piece(encoder, m.as_str().as_bytes(), out);
                            pos = m.end();
                        }
                        _ => {
                            tiktoken_bpe_piece(encoder, text[pos..].as_bytes(), out);
                            break;
                        }
                    }
                }
            }
            TokenizerBackend::HfBpe {
                ids,
                merges,
                split,
                metaspace,
                ..
            } => {
                if *metaspace {
                    // Split into newline and `▁`-prefixed word chunks so BPE merges
                    // match SentencePiece and stay fast on long prompts.
                    let replaced = text.replace(' ', "▁");
                    let mut start = 0usize;
                    for (idx, ch) in replaced.char_indices() {
                        if ch == '\n' {
                            if idx > start {
                                hf_bpe_piece_chars(ids, merges, &replaced[start..idx], out);
                            }
                            hf_bpe_piece_chars(ids, merges, "\n", out);
                            start = idx + 1;
                        } else if ch == '▁' && idx > start {
                            hf_bpe_piece_chars(ids, merges, &replaced[start..idx], out);
                            start = idx;
                        }
                    }
                    if start < replaced.len() {
                        hf_bpe_piece_chars(ids, merges, &replaced[start..], out);
                    }
                } else if let Some(re) = split {
                    for m in re.find_iter(text).flatten() {
                        hf_bpe_piece_bytes(ids, merges, m.as_str().as_bytes(), out);
                    }
                } else {
                    hf_bpe_piece_bytes(ids, merges, text.as_bytes(), out);
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        if let Some(s) = self.special_by_id.get(&id) {
            return s.as_bytes().to_vec();
        }
        match &self.backend {
            TokenizerBackend::Tiktoken { decoder, .. } => {
                decoder.get(id as usize).cloned().unwrap_or_default()
            }
            TokenizerBackend::HfBpe { bytes, .. } => {
                bytes.get(&id).cloned().unwrap_or_default()
            }
        }
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut buf = Vec::new();
        for &id in ids {
            if id >= 0 {
                buf.extend_from_slice(&self.decode_token_bytes(id as u32));
            }
        }
        String::from_utf8_lossy(&buf).into_owned()
    }
}

fn tiktoken_bpe_piece(encoder: &HashMap<Vec<u8>, u32>, piece: &[u8], out: &mut Vec<i32>) {
    if piece.is_empty() {
        return;
    }
    if let Some(&id) = encoder.get(piece) {
        out.push(id as i32);
        return;
    }
    if piece.len() == 1 {
        if let Some(&id) = encoder.get(piece) {
            out.push(id as i32);
        }
        return;
    }

    let mut parts: Vec<(usize, u32)> = Vec::with_capacity(piece.len() + 1);
    for i in 0..piece.len() {
        parts.push((i, u32::MAX));
    }
    parts.push((piece.len(), u32::MAX));

    let get_rank = |parts: &[(usize, u32)], i: usize| -> u32 {
        if i + 2 >= parts.len() {
            return u32::MAX;
        }
        let span = &piece[parts[i].0..parts[i + 2].0];
        encoder.get(span).copied().unwrap_or(u32::MAX)
    };

    for i in 0..parts.len().saturating_sub(2) {
        parts[i].1 = get_rank(&parts, i);
    }

    loop {
        let mut min_rank = u32::MAX;
        let mut min_idx = 0;
        for i in 0..parts.len().saturating_sub(2) {
            if parts[i].1 < min_rank {
                min_rank = parts[i].1;
                min_idx = i;
            }
        }
        if min_rank == u32::MAX {
            break;
        }
        parts.remove(min_idx + 1);
        parts[min_idx].1 = get_rank(&parts, min_idx);
        if min_idx > 0 {
            parts[min_idx - 1].1 = get_rank(&parts, min_idx - 1);
        }
    }

    for i in 0..parts.len().saturating_sub(1) {
        let span = &piece[parts[i].0..parts[i + 1].0];
        if let Some(&id) = encoder.get(span) {
            out.push(id as i32);
        }
    }
}

fn hf_bpe_piece_bytes(
    ids: &HashMap<Vec<u8>, u32>,
    merges: &HashMap<(Vec<u8>, Vec<u8>), u32>,
    piece: &[u8],
    out: &mut Vec<i32>,
) {
    if piece.is_empty() {
        return;
    }
    if let Some(&id) = ids.get(piece) {
        out.push(id as i32);
        return;
    }
    let mut parts: Vec<Vec<u8>> = piece.iter().map(|&b| vec![b]).collect();
    loop {
        let best = parts
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| merges.get(&(w[0].clone(), w[1].clone())).map(|&r| (r, i)))
            .min();
        let Some((_, i)) = best else { break };
        let right = parts.remove(i + 1);
        parts[i].extend(right);
    }
    for p in &parts {
        if let Some(&id) = ids.get(p) {
            out.push(id as i32);
        }
    }
}

fn hf_bpe_piece_chars(
    ids: &HashMap<Vec<u8>, u32>,
    merges: &HashMap<(Vec<u8>, Vec<u8>), u32>,
    piece: &str,
    out: &mut Vec<i32>,
) {
    if piece.is_empty() {
        return;
    }
    let mut parts: Vec<Vec<u8>> = piece
        .chars()
        .map(|c| {
            let mut b = [0u8; 4];
            c.encode_utf8(&mut b).as_bytes().to_vec()
        })
        .collect();
    loop {
        let best = parts
            .windows(2)
            .enumerate()
            .filter_map(|(i, w)| merges.get(&(w[0].clone(), w[1].clone())).map(|&r| (r, i)))
            .min();
        let Some((_, i)) = best else { break };
        let right = parts.remove(i + 1);
        parts[i].extend(right);
    }
    for p in &parts {
        if let Some(&id) = ids.get(p) {
            out.push(id as i32);
        } else {
            for &b in p {
                if let Some(&id) = ids.get(&vec![b]) {
                    out.push(id as i32);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: serde_json::Value,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCallMsg>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCallMsg {
    #[serde(default)]
    pub id: String,
    #[serde(default = "default_function_type")]
    pub r#type: String,
    pub function: ToolCallFn,
}

fn default_function_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ToolCallFn {
    pub name: String,
    pub arguments: String,
}

fn extract_text_content(v: &serde_json::Value) -> String {
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(items) => {
            let mut out = String::new();
            for it in items {
                if let Some(t) = it.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        serde_json::Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Replace multimodal content arrays (`image_url` / `video_url`) with Qwen4 vision
/// delimiter and pad tokens (`<|vision_start|><|image_pad|>...<|vision_end|>` and
/// timestamped `<t seconds><|vision_start|><|video_pad|>...<|vision_end|>`).
pub fn expand_multimodal_messages(
    messages: &[ChatMessage],
    visuals: &[crate::media::PreparedVisual],
    merge_size: usize,
) -> Vec<ChatMessage> {
    let mut vis_idx = 0usize;
    messages
        .iter()
        .map(|m| {
            let Some(arr) = m.content.as_array() else {
                return m.clone();
            };
            let mut text = String::new();
            for part in arr {
                if let Some(t) = part.get("text").and_then(|x| x.as_str()) {
                    text.push_str(t);
                } else if crate::media::parse_media_part(part).is_some() {
                    if let Some(vis) = visuals.get(vis_idx) {
                        vis_idx += 1;
                        if vis.is_video {
                            let per_frame = vis.tokens_per_frame(merge_size);
                            for frame_idx in 0..vis.grid_thw.0 {
                                let ts = vis.timestamps.get(frame_idx).copied().unwrap_or(0.0);
                                text.push_str(&format!("<{ts:.1} seconds><|vision_start|>"));
                                for _ in 0..per_frame {
                                    text.push_str("<|video_pad|>");
                                }
                                text.push_str("<|vision_end|>");
                            }
                        } else {
                            let n_tok = vis.total_tokens(merge_size);
                            text.push_str("<|vision_start|>");
                            for _ in 0..n_tok {
                                text.push_str("<|image_pad|>");
                            }
                            text.push_str("<|vision_end|>");
                        }
                    }
                }
            }
            let mut cloned = m.clone();
            cloned.content = serde_json::Value::String(text);
            cloned
        })
        .collect()
}

/// Compute 3D M-RoPE `(pos_t, pos_h, pos_w)` and `rope_delta` for a tokenized Qwen4 multimodal prompt.
pub fn compute_qwen4_mrope_positions(
    tokens: &[i32],
    visuals: &[crate::media::PreparedVisual],
    merge_size: usize,
    image_token_id: i32,
    video_token_id: i32,
) -> (Vec<i32>, Vec<i32>, Vec<i32>, i32) {
    // Flatten visual items into per-frame `(merged_h, merged_w)` blocks in prompt order.
    let mut frame_grids: Vec<(usize, usize)> = Vec::new();
    for v in visuals {
        let hw = v.merged_hw(merge_size);
        for _ in 0..v.grid_thw.0 {
            frame_grids.push(hw);
        }
    }
    let mut pos_t = Vec::with_capacity(tokens.len());
    let mut pos_h = Vec::with_capacity(tokens.len());
    let mut pos_w = Vec::with_capacity(tokens.len());
    let mut cur_pos: i32 = 0;
    let mut grid_idx = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        if (tok == image_token_id || tok == video_token_id) && grid_idx < frame_grids.len() {
            let (mh, mw) = frame_grids[grid_idx];
            let block_len = mh * mw;
            if i + block_len <= tokens.len() {
                for r in 0..mh {
                    for c in 0..mw {
                        pos_t.push(cur_pos);
                        pos_h.push(cur_pos + r as i32);
                        pos_w.push(cur_pos + c as i32);
                    }
                }
                cur_pos += mh.max(mw) as i32;
                grid_idx += 1;
                i += block_len;
                continue;
            }
        }
        pos_t.push(cur_pos);
        pos_h.push(cur_pos);
        pos_w.push(cur_pos);
        cur_pos += 1;
        i += 1;
    }
    let rope_delta = cur_pos - tokens.len() as i32;
    (pos_t, pos_h, pos_w, rope_delta)
}

/// Render OpenAI messages + tools into Qwen3/Qwen4 ChatML format.
#[allow(dead_code)]
pub fn format_chat_prompt(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    enable_thinking: bool,
) -> String {
    format_chat_prompt_for(
        messages,
        tools,
        enable_thinking,
        ChatFormat::ChatML,
        true,
        None,
    )
}

fn build_system_with_tools(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    xml_tools: bool,
) -> (String, usize) {
    let mut sys_text = String::new();
    let mut start_idx = 0;
    if let Some(first) = messages.first() {
        if first.role == "system" {
            sys_text = extract_text_content(&first.content);
            start_idx = 1;
        }
    }
    if let Some(tools) = tools {
        if !tools.is_empty() {
            if !sys_text.is_empty() {
                sys_text.push_str("\n\n");
            }
            sys_text.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for t in tools {
                if let Ok(s) = serde_json::to_string(t) {
                    sys_text.push_str(&s);
                    sys_text.push('\n');
                }
            }
            if xml_tools {
                sys_text.push_str("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
            } else {
                sys_text.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>");
            }
        }
    }
    (sys_text, start_idx)
}

fn append_assistant_body_with_style(out: &mut String, m: &ChatMessage, xml_tools: bool) {
    let text = extract_text_content(&m.content);
    if !text.is_empty() {
        out.push_str(&text);
    }
    if let Some(tcs) = &m.tool_calls {
        for tc in tcs {
            if !out.ends_with('\n') {
                out.push('\n');
            }
            if xml_tools {
                out.push_str("<tool_call>\n<function=");
                out.push_str(&tc.function.name);
                out.push_str(">\n");
                if let Ok(serde_json::Value::Object(map)) =
                    serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                {
                    for (k, v) in map {
                        out.push_str("<parameter=");
                        out.push_str(&k);
                        out.push_str(">\n");
                        match v {
                            serde_json::Value::String(s) => out.push_str(&s),
                            other => out.push_str(&other.to_string()),
                        }
                        out.push_str("\n</parameter>\n");
                    }
                }
                out.push_str("</function>\n</tool_call>");
            } else {
                let args_val: serde_json::Value = serde_json::from_str(&tc.function.arguments)
                    .unwrap_or_else(|_| serde_json::Value::String(tc.function.arguments.clone()));
                let obj = serde_json::json!({
                    "name": tc.function.name,
                    "arguments": args_val
                });
                out.push_str("<tool_call>\n");
                out.push_str(&obj.to_string());
                out.push_str("\n</tool_call>");
            }
        }
    }
}

fn append_assistant_body(out: &mut String, m: &ChatMessage) {
    append_assistant_body_with_style(out, m, false);
}

/// Render OpenAI messages + tools into the model's native chat template.
pub fn format_chat_prompt_for(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    enable_thinking: bool,
    format: ChatFormat,
    has_think_tokens: bool,
    bos_token: Option<&str>,
) -> String {
    let xml_tools = matches!(format, ChatFormat::ChatMLXml);
    let (sys_text, start_idx) = build_system_with_tools(messages, tools, xml_tools);
    let mut out = String::new();

    match format {
        ChatFormat::ChatML | ChatFormat::ChatMLXml => {
            if let Some(bos) = bos_token {
                if bos == "<|startoftext|>" {
                    out.push_str(bos);
                }
            }
            if !sys_text.is_empty() {
                out.push_str("<|im_start|>system\n");
                out.push_str(&sys_text);
                out.push_str("<|im_end|>\n");
            }
            let mut i = start_idx;
            while i < messages.len() {
                let m = &messages[i];
                match m.role.as_str() {
                    "user" => {
                        out.push_str("<|im_start|>user\n");
                        out.push_str(&extract_text_content(&m.content));
                        out.push_str("<|im_end|>\n");
                    }
                    "assistant" => {
                        out.push_str("<|im_start|>assistant\n");
                        append_assistant_body_with_style(&mut out, m, xml_tools);
                        out.push_str("<|im_end|>\n");
                    }
                    "tool" => {
                        out.push_str("<|im_start|>user");
                        while i < messages.len() && messages[i].role == "tool" {
                            out.push_str("\n<tool_response>\n");
                            out.push_str(&extract_text_content(&messages[i].content));
                            out.push_str("\n</tool_response>");
                            i += 1;
                        }
                        out.push_str("<|im_end|>\n");
                        continue;
                    }
                    other => {
                        out.push_str("<|im_start|>");
                        out.push_str(other);
                        out.push('\n');
                        out.push_str(&extract_text_content(&m.content));
                        out.push_str("<|im_end|>\n");
                    }
                }
                i += 1;
            }
            out.push_str("<|im_start|>assistant\n");
            if has_think_tokens {
                if !enable_thinking {
                    out.push_str("<think>\n\n</think>\n\n");
                } else {
                    out.push_str("<think>\n");
                }
            }
        }
        ChatFormat::Llama3 => {
            out.push_str(bos_token.unwrap_or("<|begin_of_text|>"));
            if !sys_text.is_empty() {
                out.push_str("<|start_header_id|>system<|end_header_id|>\n\n");
                out.push_str(&sys_text);
                out.push_str("<|eot_id|>");
            }
            let mut i = start_idx;
            while i < messages.len() {
                let m = &messages[i];
                match m.role.as_str() {
                    "assistant" => {
                        out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                        append_assistant_body(&mut out, m);
                        out.push_str("<|eot_id|>");
                    }
                    "tool" => {
                        out.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
                        while i < messages.len() && messages[i].role == "tool" {
                            out.push_str("<tool_response>\n");
                            out.push_str(&extract_text_content(&messages[i].content));
                            out.push_str("\n</tool_response>\n");
                            i += 1;
                        }
                        out.push_str("<|eot_id|>");
                        continue;
                    }
                    other => {
                        out.push_str("<|start_header_id|>");
                        out.push_str(other);
                        out.push_str("<|end_header_id|>\n\n");
                        out.push_str(&extract_text_content(&m.content));
                        out.push_str("<|eot_id|>");
                    }
                }
                i += 1;
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        }
        ChatFormat::Gemma => {
            if let Some(bos) = bos_token {
                out.push_str(bos);
            }
            let mut pending_sys = if sys_text.is_empty() { None } else { Some(sys_text) };
            let mut i = start_idx;
            while i < messages.len() {
                let m = &messages[i];
                match m.role.as_str() {
                    "assistant" => {
                        out.push_str("<start_of_turn>model\n");
                        append_assistant_body(&mut out, m);
                        out.push_str("<end_of_turn>\n");
                    }
                    "tool" => {
                        out.push_str("<start_of_turn>user\n");
                        while i < messages.len() && messages[i].role == "tool" {
                            out.push_str("<tool_response>\n");
                            out.push_str(&extract_text_content(&messages[i].content));
                            out.push_str("\n</tool_response>\n");
                            i += 1;
                        }
                        out.push_str("<end_of_turn>\n");
                        continue;
                    }
                    _ => {
                        out.push_str("<start_of_turn>user\n");
                        if let Some(s) = pending_sys.take() {
                            out.push_str(&s);
                            out.push_str("\n\n");
                        }
                        out.push_str(&extract_text_content(&m.content));
                        out.push_str("<end_of_turn>\n");
                    }
                }
                i += 1;
            }
            if let Some(s) = pending_sys.take() {
                out.push_str("<start_of_turn>user\n");
                out.push_str(&s);
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
        }
        ChatFormat::Phi3 => {
            if !sys_text.is_empty() {
                out.push_str("<|system|>\n");
                out.push_str(&sys_text);
                out.push_str("<|end|>\n");
            }
            let mut i = start_idx;
            while i < messages.len() {
                let m = &messages[i];
                match m.role.as_str() {
                    "assistant" => {
                        out.push_str("<|assistant|>\n");
                        append_assistant_body(&mut out, m);
                        out.push_str("<|end|>\n");
                    }
                    "tool" => {
                        out.push_str("<|user|>\n");
                        while i < messages.len() && messages[i].role == "tool" {
                            out.push_str("<tool_response>\n");
                            out.push_str(&extract_text_content(&messages[i].content));
                            out.push_str("\n</tool_response>\n");
                            i += 1;
                        }
                        out.push_str("<|end|>\n");
                        continue;
                    }
                    _ => {
                        out.push_str("<|user|>\n");
                        out.push_str(&extract_text_content(&m.content));
                        out.push_str("<|end|>\n");
                    }
                }
                i += 1;
            }
            out.push_str("<|assistant|>\n");
        }
        ChatFormat::Mistral => {
            out.push_str(bos_token.unwrap_or("<s>"));
            let mut pending_sys = if sys_text.is_empty() { None } else { Some(sys_text) };
            let mut i = start_idx;
            while i < messages.len() {
                let m = &messages[i];
                match m.role.as_str() {
                    "assistant" => {
                        append_assistant_body(&mut out, m);
                        out.push_str("</s>");
                    }
                    "tool" => {
                        out.push_str("[INST] ");
                        while i < messages.len() && messages[i].role == "tool" {
                            out.push_str("<tool_response>\n");
                            out.push_str(&extract_text_content(&messages[i].content));
                            out.push_str("\n</tool_response>\n");
                            i += 1;
                        }
                        out.push_str(" [/INST]");
                        continue;
                    }
                    _ => {
                        out.push_str("[INST] ");
                        if let Some(s) = pending_sys.take() {
                            out.push_str(&s);
                            out.push_str("\n\n");
                        }
                        out.push_str(&extract_text_content(&m.content));
                        out.push_str(" [/INST]");
                    }
                }
                i += 1;
            }
        }
        ChatFormat::DeepSeek => {
            out.push_str(bos_token.unwrap_or("<｜begin▁of▁sentence｜>"));
            if !sys_text.is_empty() {
                out.push_str(&sys_text);
            }
            let mut i = start_idx;
            while i < messages.len() {
                let m = &messages[i];
                match m.role.as_str() {
                    "assistant" => {
                        out.push_str("<｜Assistant｜>");
                        append_assistant_body(&mut out, m);
                        out.push_str("<｜end▁of▁sentence｜>");
                    }
                    "tool" => {
                        out.push_str("<｜User｜>");
                        while i < messages.len() && messages[i].role == "tool" {
                            out.push_str("<tool_response>\n");
                            out.push_str(&extract_text_content(&messages[i].content));
                            out.push_str("\n</tool_response>\n");
                            i += 1;
                        }
                        continue;
                    }
                    _ => {
                        out.push_str("<｜User｜>");
                        out.push_str(&extract_text_content(&m.content));
                    }
                }
                i += 1;
            }
            out.push_str("<｜Assistant｜>");
            if has_think_tokens {
                if !enable_thinking {
                    out.push_str("<think>\n\n</think>\n\n");
                } else {
                    out.push_str("<think>\n");
                }
            }
        }
    }
    out
}

/// Parse `<tool_call>...</tool_call>` blocks from completed assistant text.
/// Supports both JSON (`{"name": ..., "arguments": ...}`) and Qwen3.5/Qwen4 XML
/// (`<function=name><parameter=key>val</parameter></function>`) formats.
#[allow(dead_code)]
pub fn parse_tool_calls(text: &str) -> (String, Vec<ToolCallMsg>) {
    parse_tool_calls_with_schema(text, None)
}

/// Schema-aware variant of `parse_tool_calls`: preserves string-typed XML parameters
/// verbatim (preventing `"123"`, `"true"`, or `"[1,2]"` from being coerced into non-string
/// JSON values) and recovers XML tool calls even when `</tool_call>` is omitted at EOS.
pub fn parse_tool_calls_with_schema(
    text: &str,
    tools: Option<&[serde_json::Value]>,
) -> (String, Vec<ToolCallMsg>) {
    let mut calls = Vec::new();
    let mut clean = String::new();
    let mut rest = text;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after.find("</tool_call>") {
            let body = after[..end].trim();
            if let Some((name, args)) =
                parse_json_tool_call(body).or_else(|| parse_xml_tool_call(body, tools))
            {
                idx += 1;
                calls.push(ToolCallMsg {
                    id: format!("call_mmlx_{idx}"),
                    r#type: "function".to_string(),
                    function: ToolCallFn {
                        name,
                        arguments: args,
                    },
                });
            }
            rest = &after[end + "</tool_call>".len()..];
        } else if let Some(fn_end) = after.find("</function>") {
            // Model omitted closing `</tool_call>` at EOS after a complete `</function>`.
            let body = after[..fn_end + "</function>".len()].trim();
            if let Some((name, args)) = parse_xml_tool_call(body, tools) {
                idx += 1;
                calls.push(ToolCallMsg {
                    id: format!("call_mmlx_{idx}"),
                    r#type: "function".to_string(),
                    function: ToolCallFn {
                        name,
                        arguments: args,
                    },
                });
                rest = &after[fn_end + "</function>".len()..];
            } else {
                clean.push_str(&rest[start..]);
                rest = "";
                break;
            }
        } else {
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

fn parse_json_tool_call(body: &str) -> Option<(String, String)> {
    let trimmed = body.trim();
    let json_str = if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = rest.split_once('\n').map(|(_, after)| after).unwrap_or(rest);
        rest.strip_suffix("```").unwrap_or(rest).trim()
    } else {
        trimmed
    };
    let val = if let Ok(v) = serde_json::from_str::<serde_json::Value>(json_str) {
        v
    } else {
        // Defensive recovery for hybrid XML+JSON output, e.g.
        // `<function{"arguments":...,"name":"bash"}\n</parameter>\n</function>`.
        let brace = json_str.find('{')?;
        let prefix = json_str[..brace].trim();
        if !prefix.is_empty() && prefix != "<function" {
            return None;
        }
        let mut de = serde_json::Deserializer::from_str(&json_str[brace..])
            .into_iter::<serde_json::Value>();
        let v = de.next()?.ok()?;
        let rest = &json_str[brace + de.byte_offset()..];
        let rest_clean = rest
            .replace("</parameter>", "")
            .replace("</function>", "")
            .replace("```", "");
        if !rest_clean.trim().is_empty() {
            return None;
        }
        v
    };
    let name = val.get("name")?.as_str()?.trim().to_string();
    if name.is_empty() {
        return None;
    }
    let args = match val.get("arguments") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => "{}".to_string(),
    };
    Some((name, args))
}

fn schema_param_is_string(
    tools: Option<&[serde_json::Value]>,
    fn_name: &str,
    param_key: &str,
) -> bool {
    let Some(tools) = tools else {
        return false;
    };
    for t in tools {
        let f = t.get("function").unwrap_or(t);
        if f.get("name").and_then(|v| v.as_str()) != Some(fn_name) {
            continue;
        }
        let Some(prop) = f
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.get(param_key))
        else {
            return false;
        };
        if let Some(ty) = prop.get("type").and_then(|v| v.as_str()) {
            return ty == "string";
        }
        if let Some(arr) = prop.get("type").and_then(|v| v.as_array()) {
            return arr.iter().any(|v| v.as_str() == Some("string"))
                && !arr.iter().any(|v| {
                    matches!(
                        v.as_str(),
                        Some("integer") | Some("number") | Some("boolean") | Some("object") | Some("array")
                    )
                });
        }
    }
    false
}

fn parse_xml_tool_call(
    body: &str,
    tools: Option<&[serde_json::Value]>,
) -> Option<(String, String)> {
    let fn_start = body.find("<function=")?;
    let after_tag = &body[fn_start + "<function=".len()..];
    let gt = after_tag.find('>')?;
    let name = after_tag[..gt].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let fn_body = &after_tag[gt + 1..];
    let fn_body = match fn_body.find("</function>") {
        Some(end) => &fn_body[..end],
        None => fn_body,
    };
    let mut args = serde_json::Map::new();
    let mut cur = fn_body;
    while let Some(p_start) = cur.find("<parameter=") {
        let after_p = &cur[p_start + "<parameter=".len()..];
        let Some(p_gt) = after_p.find('>') else { break };
        let key = after_p[..p_gt].trim().to_string();
        let val_start = &after_p[p_gt + 1..];
        let Some(p_end) = val_start.find("</parameter>") else { break };
        let raw_val = &val_start[..p_end];
        let val_str = raw_val.strip_prefix('\n').unwrap_or(raw_val);
        let val_str = val_str.strip_suffix('\n').unwrap_or(val_str);
        let parsed = if schema_param_is_string(tools, &name, &key) {
            serde_json::Value::String(val_str.to_string())
        } else {
            serde_json::from_str::<serde_json::Value>(val_str)
                .unwrap_or_else(|_| serde_json::Value::String(val_str.to_string()))
        };
        if !key.is_empty() {
            args.insert(key, parsed);
        }
        cur = &val_start[p_end + "</parameter>".len()..];
    }
    Some((name, serde_json::Value::Object(args).to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_formats_thinking_off_and_tools() {
        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: serde_json::json!("Hi"),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let p_off = format_chat_prompt(&msgs, None, false);
        assert!(p_off.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"));
        let p_on = format_chat_prompt(&msgs, None, true);
        assert!(p_on.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn parses_tool_calls_cleanly() {
        let raw = "Checking file.\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.rs\"}}\n</tool_call>";
        let (text, calls) = parse_tool_calls(raw);
        assert_eq!(text, "Checking file.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments, "{\"path\":\"a.rs\"}");

        let fenced = "<tool_call>\n```json\n{\"name\": \"read\", \"arguments\": {\"path\": \"b.rs\"}}\n```\n</tool_call>";
        let (fenced_text, fenced_calls) = parse_tool_calls(fenced);
        assert!(fenced_text.is_empty());
        assert_eq!(fenced_calls.len(), 1);
        assert_eq!(fenced_calls[0].function.name, "read");
        assert_eq!(fenced_calls[0].function.arguments, "{\"path\":\"b.rs\"}");
    }

    #[test]
    fn parses_multiple_and_malformed_tool_calls() {
        let raw = "Start\n<tool_call>{\"name\":\"a\",\"arguments\":{\"x\":1}}</tool_call>\
                   <tool_call>not json</tool_call>\
                   <tool_call>{\"name\":\"b\",\"arguments\":\"raw\"}</tool_call>";
        let (text, calls) = parse_tool_calls(raw);
        assert_eq!(text, "Start");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].function.name, "a");
        assert_eq!(calls[1].function.name, "b");
        assert_eq!(calls[1].function.arguments, "raw");
    }

    #[test]
    fn parses_qwen4_xml_tool_calls() {
        let raw = "I'll read the file.\n<tool_call>\n<function=read>\n<parameter=path>\nsecret.txt\n</parameter>\n<parameter=limit>20</parameter>\n</function>\n</tool_call>";
        let (text, calls) = parse_tool_calls(raw);
        assert_eq!(text, "I'll read the file.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read");
        let parsed: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(parsed["path"], "secret.txt");
        assert_eq!(parsed["limit"], 20);
    }

    #[test]
    fn xml_tool_call_respects_string_schema_and_recovers_unclosed_tag() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "old_string": { "type": "string" },
                        "new_string": { "type": "string" },
                        "count": { "type": "integer" }
                    }
                }
            }
        })];
        let raw = "<tool_call>\n<function=edit>\n<parameter=old_string>123</parameter>\n<parameter=new_string>true</parameter>\n<parameter=count>2</parameter>\n</function>";
        let (text, calls) = parse_tool_calls_with_schema(raw, Some(&tools));
        assert!(text.is_empty());
        assert_eq!(calls.len(), 1);
        let parsed: serde_json::Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(parsed["old_string"], serde_json::json!("123"));
        assert_eq!(parsed["new_string"], serde_json::json!("true"));
        assert_eq!(parsed["count"], serde_json::json!(2));
    }

    #[test]
    fn chatml_groups_consecutive_tool_responses_and_multimodal_text() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: serde_json::json!("Be brief."),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!([{"type": "text", "text": "Merhaba dünya"}]),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("res1"),
                tool_calls: None,
                tool_call_id: Some("c1".into()),
                name: Some("t1".into()),
            },
            ChatMessage {
                role: "tool".into(),
                content: serde_json::json!("res2"),
                tool_calls: None,
                tool_call_id: Some("c2".into()),
                name: Some("t2".into()),
            },
        ];
        let tools = vec![serde_json::json!({"type": "function", "function": {"name": "t1"}})];
        let prompt = format_chat_prompt(&msgs, Some(&tools), false);
        assert!(prompt.contains("# Tools"));
        assert!(prompt.contains("Merhaba dünya"));
        // Consecutive tool messages share a single `<|im_start|>user` turn.
        assert!(prompt.contains("<|im_start|>user\n<tool_response>\nres1\n</tool_response>\n<tool_response>\nres2\n</tool_response><|im_end|>"));
    }

    #[test]
    fn chatml_xml_formats_native_qwen4_tools_and_history() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: serde_json::json!("Be brief."),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "user".into(),
                content: serde_json::json!("Check git status"),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::json!(""),
                tool_calls: Some(vec![ToolCallMsg {
                    id: "call_1".into(),
                    r#type: "function".into(),
                    function: ToolCallFn {
                        name: "bash".into(),
                        arguments: r#"{"command":"git status","timeout":15000}"#.into(),
                    },
                }]),
                tool_call_id: None,
                name: None,
            },
        ];
        let tools = vec![serde_json::json!({"type": "function", "function": {"name": "bash"}})];
        let prompt = format_chat_prompt_for(
            &msgs,
            Some(&tools),
            true,
            ChatFormat::ChatMLXml,
            true,
            None,
        );
        assert!(prompt.contains("If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>"));
        assert!(!prompt.contains("return a json object with function name"));
        assert!(prompt.contains("<tool_call>\n<function=bash>\n<parameter=command>\ngit status\n</parameter>\n<parameter=timeout>\n15000\n</parameter>\n</function>\n</tool_call>"));
    }

    #[test]
    fn parses_hybrid_xml_json_tool_calls() {
        let hybrid_a = "<tool_call>\n{\"arguments\":{\"command\":\"git status\",\"timeout\":15000},\"name\":\"bash\"}\n</parameter>\n</function>\n</tool_call>";
        let (text_a, calls_a) = parse_tool_calls(hybrid_a);
        assert!(text_a.is_empty());
        assert_eq!(calls_a.len(), 1);
        assert_eq!(calls_a[0].function.name, "bash");
        let parsed_a: serde_json::Value = serde_json::from_str(&calls_a[0].function.arguments).unwrap();
        assert_eq!(parsed_a["command"], "git status");
        assert_eq!(parsed_a["timeout"], 15000);

        let hybrid_b = "<tool_call>\n<function{\"arguments\":{\"command\":\"git rev-parse master\"},\"name\":\"bash\"}\n</parameter>\n</function>\n</tool_call>";
        let (text_b, calls_b) = parse_tool_calls(hybrid_b);
        assert!(text_b.is_empty());
        assert_eq!(calls_b.len(), 1);
        assert_eq!(calls_b[0].function.name, "bash");
        let parsed_b: serde_json::Value = serde_json::from_str(&calls_b[0].function.arguments).unwrap();
        assert_eq!(parsed_b["command"], "git rev-parse master");
    }
}
