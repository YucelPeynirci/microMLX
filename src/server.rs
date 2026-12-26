//! OpenAI-compatible HTTP/SSE server + dedicated single-engine worker with live
//! memory pressure relief, expert slot adaptation, SSD prefix caching, and telemetry.

use crate::generic::GenericModel;
use crate::kv_cache::{ModelCache, PrefixCache};
use crate::media;
use crate::memory::{
    initial_expert_slots, target_expert_slots_with_reserves, MemoryMonitor, MemorySample,
    PressureLevel, ReliefAction, ReliefLadder, GIB, MIN_EXPERT_SLOTS,
};
use crate::mlx::{self, Array};
use crate::qwen4::Qwen4Model;
use crate::tokenizer::{
    compute_qwen4_mrope_positions, expand_multimodal_messages, format_chat_prompt_for,
    parse_tool_calls_with_schema, ChatMessage, Tokenizer, ToolCallMsg,
};
use crate::vision::VisionMode;

use axum::extract::State;
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

const PREFILL_CHUNK_SIZE: usize = 512;
const DEFAULT_MAX_NEW_TOKENS: usize = 32_768;
const MAX_BATCH_SLOTS: usize = 8;
const METAL_CACHE_LIMIT_BYTES: usize = 1024 * 1024 * 1024;
/// Persist prefix snapshots to SSD only after substantial new prefill work in a
/// multi-turn conversation, avoiding multi-hundred-MB disk writes on one-shot
/// summarizer calls or short incremental turns.
const SSD_PERSIST_MIN_NEW_TOKENS: usize = 6144;
const TOOL_CALL_OPEN_TAG: &str = "<tool_call>";

#[cfg(target_os = "macos")]
extern "C" {
    fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
}

fn release_heap_memory() {
    #[cfg(target_os = "macos")]
    unsafe {
        let _ = malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
}

/// Incrementally drain valid UTF-8 from `buf`, replacing genuinely invalid byte sequences
/// with U+FFFD so a single malformed BPE byte never freezes subsequent streamed output,
/// while preserving incomplete multi-byte trailing sequences for the next token.
pub(crate) fn drain_utf8_buf(buf: &mut Vec<u8>) -> Option<String> {
    if buf.is_empty() {
        return None;
    }
    let mut out = String::new();
    loop {
        match std::str::from_utf8(buf) {
            Ok(valid) => {
                out.push_str(valid);
                buf.clear();
                break;
            }
            Err(e) => {
                let valid_len = e.valid_up_to();
                if valid_len > 0 {
                    if let Ok(prefix) = std::str::from_utf8(&buf[..valid_len]) {
                        out.push_str(prefix);
                    }
                    buf.drain(..valid_len);
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    let drop_len = err_len.min(buf.len());
                    buf.drain(..drop_len);
                    if buf.is_empty() {
                        break;
                    }
                } else {
                    // Incomplete multi-byte sequence at the end; wait for next token.
                    break;
                }
            }
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

static PRNG_STATE: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);

/// Incremental filter that suppresses `<tool_call>...` from streamed assistant text
/// even when `<tool_call>` is split across multiple tokens.
pub(crate) struct ToolCallStreamFilter {
    pending: String,
    suppressed: bool,
}

impl ToolCallStreamFilter {
    pub(crate) fn new() -> Self {
        Self {
            pending: String::new(),
            suppressed: false,
        }
    }

    pub(crate) fn push(&mut self, piece: &str) -> Option<String> {
        if self.suppressed {
            return None;
        }
        self.pending.push_str(piece);
        if let Some(pos) = self.pending.find(TOOL_CALL_OPEN_TAG) {
            let emit = self.pending[..pos].to_string();
            self.pending.clear();
            self.suppressed = true;
            return if emit.is_empty() { None } else { Some(emit) };
        }
        // Hold back any trailing suffix that could be the start of `<tool_call>`.
        let max_hold = TOOL_CALL_OPEN_TAG.len() - 1;
        let mut hold = 0usize;
        for cand in (1..=max_hold.min(self.pending.len())).rev() {
            if self.pending.is_char_boundary(self.pending.len() - cand)
                && TOOL_CALL_OPEN_TAG.starts_with(&self.pending[self.pending.len() - cand..])
            {
                hold = cand;
                break;
            }
        }
        let emit_len = self.pending.len() - hold;
        if emit_len == 0 {
            return None;
        }
        let emit = self.pending[..emit_len].to_string();
        self.pending.drain(..emit_len);
        Some(emit)
    }

    pub(crate) fn was_suppressed(&self) -> bool {
        self.suppressed
    }

    pub(crate) fn finish(&mut self) -> Option<String> {
        if self.suppressed || self.pending.is_empty() {
            self.pending.clear();
            return None;
        }
        Some(std::mem::take(&mut self.pending))
    }
}

#[derive(Clone)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    pub model_id: String,
    pub host: String,
    pub port: u16,
    pub ssd_cache_dir: Option<PathBuf>,
    pub ssd_max_gb: u64,
    pub pinned_expert_slots: Option<usize>,
    pub idle_unload_secs: u64,
    pub vision_mode: VisionMode,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopSequences {
    Single(String),
    Multiple(Vec<String>),
}

impl StopSequences {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            Self::Multiple(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }
}

#[derive(Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub stop: Option<StopSequences>,
    #[serde(default)]
    pub response_format: Option<serde_json::Value>,
    #[serde(default)]
    pub tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<serde_json::Value>,
}

#[derive(Serialize)]
struct TelemetryRecord {
    recomputed_tokens: usize,
    prefill_ms: f64,
    decode_tok_s: f64,
    completion_tokens: usize,
    cancelled: bool,
}

enum StreamItem {
    Admitted,
    Delta {
        content: Option<String>,
        reasoning: Option<String>,
    },
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        finish_reason: String,
        clean_content: String,
        tool_calls: Vec<ToolCallMsg>,
    },
    Overloaded(String),
    Error(String),
}

struct WorkerJob {
    req: ChatCompletionRequest,
    tx: mpsc::Sender<StreamItem>,
    cancelled: Arc<AtomicBool>,
}

struct SharedState {
    model_id: String,
    max_context_tokens: usize,
    mlx_version: String,
    expert_slots: Arc<AtomicUsize>,
    learned_swap_onset: Arc<std::sync::atomic::AtomicU64>,
    job_tx: mpsc::Sender<WorkerJob>,
}

fn should_enable_thinking(req: &ChatCompletionRequest) -> bool {
    if let Some(b) = req.enable_thinking {
        return b;
    }
    if let Some(b) = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
    {
        return b;
    }
    match req.reasoning_effort.as_deref() {
        Some("none") | Some("off") | Some("disabled") => false,
        Some(_) => true,
        None => true,
    }
}

/// Detect an exact repeating suffix of `repeats` consecutive copies of a `p`-token
/// sequence (`min_period <= p <= max_period`) to break degenerate decode loops.
pub(crate) fn detect_repetition_loop(
    tokens: &[i32],
    min_period: usize,
    max_period: usize,
    repeats: usize,
) -> bool {
    let n = tokens.len();
    if repeats < 2 || n == 0 {
        return false;
    }
    let last = tokens[n - 1];
    let hi = max_period.min(n / repeats);
    for p in min_period.max(1)..=hi {
        if tokens[n - 1 - p] != last {
            continue;
        }
        let span = p * (repeats - 1);
        if tokens[n - span..n] == tokens[n - span - p..n - p] {
            return true;
        }
    }
    false
}

/// Detect non-consecutive repetition loops (e.g. alternating paragraphs `A B A C A`)
/// by counting non-overlapping occurrences of the trailing `ngram_len`-token phrase
/// within the last `window` tokens.
pub(crate) fn detect_ngram_repetition(
    tokens: &[i32],
    ngram_len: usize,
    window: usize,
    repeats: usize,
) -> bool {
    let n = tokens.len();
    if ngram_len == 0 || repeats < 2 || n < ngram_len * repeats {
        return false;
    }
    let start = n.saturating_sub(window);
    let slice = &tokens[start..n];
    let m = slice.len();
    let needle = &slice[m - ngram_len..m];
    let mut count = 1usize;
    let mut i = m - ngram_len;
    while i >= ngram_len {
        if &slice[i - ngram_len..i] == needle {
            count += 1;
            if count >= repeats {
                return true;
            }
            i -= ngram_len;
        } else {
            i -= 1;
        }
    }
    false
}

fn is_think_looping(tokens: &[i32], think_tokens: usize) -> bool {
    think_tokens >= 64
        && (detect_repetition_loop(tokens, 1, 4, 8)
            || detect_repetition_loop(tokens, 5, 64, 4)
            || detect_ngram_repetition(tokens, 12, 512, 4))
}

fn is_output_looping(tokens: &[i32]) -> bool {
    detect_repetition_loop(tokens, 1, 3, 24)
        || detect_repetition_loop(tokens, 4, 64, 6)
        || detect_ngram_repetition(tokens, 16, 512, 5)
}

pub(crate) fn apply_presence_penalty(vals: &mut [f32], seen_tokens: &[i32], penalty: f32) {
    if penalty <= 0.0 || seen_tokens.is_empty() {
        return;
    }
    let mut seen = std::collections::HashSet::with_capacity(seen_tokens.len().min(512));
    for &tok in seen_tokens {
        if tok >= 0 && seen.insert(tok) {
            if let Some(slot) = vals.get_mut(tok as usize) {
                *slot -= penalty;
            }
        }
    }
}

pub(crate) fn apply_presence_penalty_candidates(
    idxs: &[i32],
    vals: &mut [f32],
    seen_tokens: &[i32],
    penalty: f32,
) {
    if penalty <= 0.0 || seen_tokens.is_empty() {
        return;
    }
    let seen: std::collections::HashSet<i32> = seen_tokens.iter().copied().filter(|&t| t >= 0).collect();
    for (&tok, val) in idxs.iter().zip(vals.iter_mut()) {
        if seen.contains(&tok) {
            *val -= penalty;
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SamplingDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    pub presence_penalty: f32,
}

impl Default for SamplingDefaults {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            presence_penalty: 0.0,
        }
    }
}

impl SamplingDefaults {
    pub(crate) fn load(model_dir: &std::path::Path) -> Self {
        let Ok(text) = std::fs::read_to_string(model_dir.join("generation_config.json")) else {
            return Self::default();
        };
        let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Self::default();
        };
        if cfg.get("do_sample").and_then(|v| v.as_bool()) == Some(false) {
            return Self::default();
        }
        let temperature = cfg
            .get("temperature")
            .and_then(|v| v.as_f64())
            .map(|v| (v as f32).clamp(0.0, 2.0))
            .unwrap_or(0.0);
        if temperature <= 1e-4 {
            return Self::default();
        }
        let top_p = cfg
            .get("top_p")
            .and_then(|v| v.as_f64())
            .map(|v| (v as f32).clamp(1e-4, 1.0))
            .unwrap_or(1.0);
        let top_k = cfg
            .get("top_k")
            .and_then(|v| v.as_u64())
            .filter(|&k| k > 0)
            .map(|k| k as usize);
        let presence_penalty = cfg
            .get("presence_penalty")
            .and_then(|v| v.as_f64())
            .map(|v| (v as f32).clamp(0.0, 2.0))
            .unwrap_or(0.0);
        Self {
            temperature,
            top_p,
            top_k,
            presence_penalty,
        }
    }

    /// Resolve effective `(temperature, top_p, top_k, presence_penalty)` for a request.
    /// Explicit `req.temperature` (e.g. `0.0` for deterministic tests/benchmarks) is always
    /// honored verbatim; when omitted, model `generation_config.json` defaults apply (plus
    /// a mild `0.5` presence penalty on thinking turns to prevent quantized decode loops).
    pub(crate) fn resolve(
        &self,
        req: &ChatCompletionRequest,
        enable_thinking: bool,
    ) -> (f32, f32, Option<usize>, f32) {
        if let Some(temp) = req.temperature {
            let temp = temp.max(0.0);
            let greedy = temp <= 1e-4;
            let top_p = req.top_p.unwrap_or(if greedy { 1.0 } else { self.top_p });
            let top_k = req.top_k.or(if greedy { None } else { self.top_k });
            let penalty = req.presence_penalty.unwrap_or(0.0).clamp(0.0, 2.0);
            return (temp, top_p, top_k, penalty);
        }
        let temp = self.temperature;
        let top_p = req.top_p.unwrap_or(self.top_p);
        let top_k = req.top_k.or(self.top_k);
        let default_penalty = if self.presence_penalty > 0.0 {
            self.presence_penalty
        } else if enable_thinking && temp > 1e-4 {
            0.5
        } else {
            0.0
        };
        let penalty = req.presence_penalty.unwrap_or(default_penalty).clamp(0.0, 2.0);
        (temp, top_p, top_k, penalty)
    }
}

fn next_rand_unit_f32() -> f32 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let prev = PRNG_STATE.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    let mut x = prev ^ nanos.rotate_left(17);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    let y = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
    ((y >> 40) as f32) / ((1u32 << 24) as f32)
}

pub(crate) fn sample_from_logits_slice(vals: &[f32], temperature: f32, top_p: f32, rand_u: f32) -> i32 {
    if vals.is_empty() {
        return 0;
    }
    if temperature <= 1e-4 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }
    let inv_t = 1.0 / temperature.max(1e-4);
    let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(usize, f32)> = Vec::with_capacity(64);
    let mut sum = 0.0f32;
    for (i, &v) in vals.iter().enumerate() {
        let p = ((v - max_v) * inv_t).exp();
        if p > 1e-7 {
            probs.push((i, p));
            sum += p;
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return 0;
    }
    let effective_top_p = top_p.clamp(1e-4, 1.0);
    if effective_top_p < 1.0 {
        probs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &probs {
            cum += p / sum;
            keep += 1;
            if cum >= effective_top_p {
                break;
            }
        }
        probs.truncate(keep.max(1));
        sum = probs.iter().map(|&(_, p)| p).sum();
    }
    let r = rand_u.clamp(0.0, 0.999_999) * sum;
    let mut acc = 0.0f32;
    for &(idx, p) in &probs {
        acc += p;
        if acc >= r {
            return idx as i32;
        }
    }
    probs[0].0 as i32
}

fn sample_token(
    logits_1d: &Array,
    temperature: f32,
    top_p: f32,
    top_k: Option<usize>,
    presence_penalty: f32,
    seen_tokens: &[i32],
) -> i32 {
    let apply_penalty = presence_penalty > 0.0 && !seen_tokens.is_empty();
    if !apply_penalty && temperature <= 1e-4 {
        return logits_1d.argmax(-1).item_i32();
    }
    let vocab = logits_1d.dim(0);
    // Select top-K candidates on GPU via `argpartition` so we transfer ~512 bytes
    // instead of the full ~1 MB vocabulary logits tensor on every sampled token.
    let k = top_k
        .filter(|&tk| tk > 0)
        .map(|tk| (tk as i32).min(vocab))
        .unwrap_or_else(|| 128i32.min(vocab));
    let k_cand = if apply_penalty {
        (k.saturating_mul(4)).max(128).min(vocab)
    } else {
        k
    };
    if vocab > k_cand {
        let neg = logits_1d.neg();
        let top_idx = neg.argpartition(k_cand - 1, 0).slice(&[0], &[k_cand]);
        let top_vals = logits_1d.take(&top_idx, 0);
        Array::eval_many(&[&top_idx, &top_vals]);
        let idxs = top_idx.to_vec_i32();
        let mut vals = top_vals.to_vec_f32();
        if apply_penalty {
            apply_presence_penalty_candidates(&idxs, &mut vals, seen_tokens, presence_penalty);
            if k < k_cand {
                let mut pairs: Vec<(i32, f32)> =
                    idxs.into_iter().zip(vals.into_iter()).collect();
                let ku = k as usize;
                pairs.select_nth_unstable_by(ku - 1, |a, b| {
                    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
                });
                pairs.truncate(ku);
                let top_v: Vec<f32> = pairs.iter().map(|&(_, v)| v).collect();
                let local =
                    sample_from_logits_slice(&top_v, temperature, top_p, next_rand_unit_f32())
                        as usize;
                return pairs.get(local).map(|&(id, _)| id).unwrap_or(0);
            }
        }
        let local = sample_from_logits_slice(&vals, temperature, top_p, next_rand_unit_f32()) as usize;
        return idxs.get(local).copied().unwrap_or(0);
    }
    let mut vals = logits_1d.to_vec_f32();
    if apply_penalty {
        apply_presence_penalty(&mut vals, seen_tokens, presence_penalty);
    }
    sample_from_logits_slice(&vals, temperature, top_p, next_rand_unit_f32())
}

fn apply_response_format(messages: &[ChatMessage], rf: Option<&serde_json::Value>) -> Vec<ChatMessage> {
    let Some(rf) = rf else {
        return messages.to_vec();
    };
    let rf_type = rf.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let instruction = match rf_type {
        "json_object" => "Respond with a single valid JSON object only, with no markdown fences or extra text.".to_string(),
        "json_schema" => {
            if let Some(schema) = rf.get("json_schema").and_then(|j| j.get("schema")) {
                format!(
                    "Respond with a single valid JSON value strictly conforming to this JSON Schema, with no markdown fences or extra text:\n{}",
                    schema
                )
            } else {
                "Respond with a single valid JSON value only, with no markdown fences or extra text.".to_string()
            }
        }
        _ => return messages.to_vec(),
    };
    let mut out = messages.to_vec();
    if let Some(first) = out.first_mut().filter(|m| m.role == "system") {
        let existing = match &first.content {
            serde_json::Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        first.content = serde_json::Value::String(format!("{existing}\n\n{instruction}"));
    } else {
        out.insert(
            0,
            ChatMessage {
                role: "system".into(),
                content: serde_json::Value::String(instruction),
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
        );
    }
    out
}

fn flush_telemetry(path: Option<&PathBuf>, rec: &TelemetryRecord) {
    let Some(p) = path else { return };
    if let Ok(line) = serde_json::to_string(rec) {
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
            let _ = writeln!(f, "{line}");
            let _ = f.flush();
        }
    }
}

enum EngineModel {
    Qwen4(Qwen4Model),
    Generic(GenericModel),
}

impl EngineModel {
    fn load(model_dir: &std::path::Path, initial_slots: usize) -> std::io::Result<Self> {
        let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))?;
        let cfg: serde_json::Value = serde_json::from_str(&cfg_text)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        let mt = cfg["text_config"]["model_type"]
            .as_str()
            .or_else(|| cfg["model_type"].as_str())
            .unwrap_or("qwen4_moe");
        if mt == "qwen4_moe" || mt == "qwen4_moe_text" {
            Ok(Self::Qwen4(Qwen4Model::load(model_dir, initial_slots)?))
        } else {
            Ok(Self::Generic(GenericModel::load(model_dir)?))
        }
    }

    fn model_type(&self) -> &str {
        match self {
            Self::Qwen4(_) => "qwen4_moe",
            Self::Generic(g) => &g.model_type,
        }
    }

    fn max_position_embeddings(&self) -> usize {
        match self {
            Self::Qwen4(m) => m.config.max_position_embeddings,
            Self::Generic(g) => g.max_position_embeddings,
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            Self::Qwen4(m) => m.config.vocab_size,
            Self::Generic(g) => g.vocab_size,
        }
    }

    fn num_experts(&self) -> usize {
        match self {
            Self::Qwen4(m) => m.config.num_experts,
            Self::Generic(_) => 0,
        }
    }

    fn supports_expert_offload(&self) -> bool {
        matches!(self, Self::Qwen4(_))
    }

    fn unload_vision_tower(&mut self) {
        if let Self::Qwen4(m) = self {
            m.unload_vision_tower();
        }
    }

    fn current_expert_slots(&self) -> usize {
        match self {
            Self::Qwen4(m) => m.current_expert_slots(),
            Self::Generic(_) => 0,
        }
    }

    fn bytes_per_slot_all_layers(&self) -> u64 {
        match self {
            Self::Qwen4(m) => m.bytes_per_slot_all_layers(),
            Self::Generic(_) => 0,
        }
    }

    fn resize_experts(&mut self, new_slots: usize) -> std::io::Result<()> {
        match self {
            Self::Qwen4(m) => m.resize_experts(new_slots),
            Self::Generic(_) => Ok(()),
        }
    }

    fn make_cache(&self) -> ModelCache {
        match self {
            Self::Qwen4(m) => m.make_cache(),
            Self::Generic(g) => g.make_cache(),
        }
    }

    fn forward(
        &mut self,
        token_ids: &[i32],
        cache: &mut ModelCache,
        compute_logits: bool,
    ) -> std::io::Result<Option<Array>> {
        match self {
            Self::Qwen4(m) => m.forward(token_ids, cache, compute_logits),
            Self::Generic(g) => g.forward(token_ids, cache, compute_logits),
        }
    }
}

/// Start the inference worker thread and Axum HTTP server.
pub async fn run_server(cfg: EngineConfig) -> Result<(), Box<dyn std::error::Error>> {
    let mlx_ver = mlx::version();
    eprintln!(
        "microMLX starting: model={} mlx={} port={}",
        cfg.model_dir.display(),
        mlx_ver,
        cfg.port
    );

    let (ready_tx, ready_rx) = oneshot::channel::<Result<(usize, usize), String>>();
    let (job_tx, mut job_rx) = mpsc::channel::<WorkerJob>(32);
    let expert_slots_atomic = Arc::new(AtomicUsize::new(MIN_EXPERT_SLOTS));
    let expert_slots_worker = Arc::clone(&expert_slots_atomic);
    let learned_swap_onset_atomic = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let learned_swap_onset_worker = Arc::clone(&learned_swap_onset_atomic);

    let worker_cfg = cfg.clone();
    std::thread::spawn(move || {
        // Bound MLX's idle Metal buffer cache so freed intermediates do not bloat
        // unified memory and trigger false macOS Soft memory pressure.
        mlx::set_cache_limit(METAL_CACHE_LIMIT_BYTES);
        let sampling_defaults = SamplingDefaults::load(&worker_cfg.model_dir);
        let initial_slots = initial_expert_slots(
            MemorySample::sample_macos(),
            256,
            worker_cfg.pinned_expert_slots,
        );
        let tokenizer = match Tokenizer::load(&worker_cfg.model_dir) {
            Ok(t) => t,
            Err(e) => {
                let _ = ready_tx.send(Err(format!("tokenizer load failed: {e}")));
                return;
            }
        };
        let mut model: Option<EngineModel> =
            match EngineModel::load(&worker_cfg.model_dir, initial_slots) {
                Ok(m) => Some(m),
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("model load failed: {e}")));
                    return;
                }
            };
        let max_ctx = model.as_ref().unwrap().max_position_embeddings();
        expert_slots_worker.store(model.as_ref().unwrap().current_expert_slots(), Ordering::Relaxed);
        let _ = ready_tx.send(Ok((max_ctx, model.as_ref().unwrap().current_expert_slots())));

        // Warm up MLX Metal shaders with a single dummy token while idle right after
        // reporting `/health` ready so the user's first prompt does not pay one-time
        // shader compilation latency.
        if job_rx.is_empty() {
            if let Some(m) = model.as_mut() {
                let mut warmup_cache = m.make_cache();
                if let Ok(Some(logits)) = m.forward(&[0], &mut warmup_cache, true) {
                    warmup_cache.eval_all();
                    logits.eval();
                }
                drop(warmup_cache);
                mlx::clear_cache();
            }
        }

        let mut prefix_cache = PrefixCache::new(worker_cfg.ssd_cache_dir.clone(), worker_cfg.ssd_max_gb);
        let telemetry_path = worker_cfg
            .ssd_cache_dir
            .as_ref()
            .map(|d| d.join("telemetry.jsonl"));
        let mut monitor = MemoryMonitor::new();
        // Seed monitor with post-load memory state so if model loading itself pushed
        // kernel pressure or headroom into Soft/Hard, the 30s growth cooldown starts immediately.
        let _ = monitor.evaluate(MemorySample::sample_macos(), Instant::now());
        let mut idle_ladder = ReliefLadder::new();
        let mut last_idle_check = Instant::now();
        let mut last_activity = Instant::now();

        loop {
            // While idle, keep RAM warm under Normal pressure and release via the exact
            // same graduated ReliefLadder only when memory pressure arrives.
            let maybe_job = match job_rx.try_recv() {
                Ok(j) => Some(j),
                Err(mpsc::error::TryRecvError::Empty) => {
                    std::thread::sleep(Duration::from_millis(20));
                    if worker_cfg.idle_unload_secs > 0
                        && model.is_some()
                        && last_activity.elapsed() >= Duration::from_secs(worker_cfg.idle_unload_secs)
                    {
                        prefix_cache.evict_ram();
                        model = None;
                        mlx::clear_cache();
                        release_heap_memory();
                        expert_slots_worker.store(0, Ordering::Relaxed);
                        idle_ladder.reset();
                        last_idle_check = Instant::now();
                    } else if last_idle_check.elapsed() >= Duration::from_secs(2) {
                        last_idle_check = Instant::now();
                        let now = Instant::now();
                        let sample = MemorySample::sample_macos();
                        let level = monitor.evaluate(sample, now);
                        learned_swap_onset_worker.store(
                            monitor.learned_swap_onset_bytes().unwrap_or(0),
                            Ordering::Relaxed,
                        );
                        if level == PressureLevel::Normal {
                            idle_ladder.reset();
                            // Do not speculatively grow expert slots while idle;
                            // slots scale up on demand when a request arrives.
                        } else if let Some(m) = model.as_mut() {
                            if apply_relief(
                                &mut idle_ladder,
                                level,
                                m,
                                &mut prefix_cache,
                                worker_cfg.pinned_expert_slots.is_some(),
                                &expert_slots_worker,
                            ) {
                                // Sustained Hard pressure while idle even at MIN_EXPERT_SLOTS:
                                // release the model and reload automatically on the next request.
                                prefix_cache.evict_ram();
                                model = None;
                                mlx::clear_cache();
                                release_heap_memory();
                                expert_slots_worker.store(0, Ordering::Relaxed);
                                idle_ladder.reset();
                            }
                        }
                    }
                    None
                }
                Err(mpsc::error::TryRecvError::Disconnected) => break,
            };

            let Some(job) = maybe_job else { continue };
            idle_ladder.reset();
            if model.is_none() {
                let reload_slots = initial_expert_slots(
                    MemorySample::sample_macos(),
                    256,
                    worker_cfg.pinned_expert_slots,
                );
                match EngineModel::load(&worker_cfg.model_dir, reload_slots) {
                    Ok(m) => {
                        expert_slots_worker.store(m.current_expert_slots(), Ordering::Relaxed);
                        model = Some(m);
                    }
                    Err(e) => {
                        let _ = job.tx.blocking_send(StreamItem::Error(format!(
                            "model reload failed: {e}"
                        )));
                        continue;
                    }
                }
            }
            match model.as_mut().unwrap() {
                EngineModel::Qwen4(_) => {
                    handle_job(
                        model.as_mut().unwrap(),
                        &tokenizer,
                        &mut prefix_cache,
                        &mut monitor,
                        &worker_cfg,
                        sampling_defaults,
                        telemetry_path.as_ref(),
                        &expert_slots_worker,
                        job,
                    );
                }
                EngineModel::Generic(gen_model) => {
                    handle_generic_batch(
                        gen_model,
                        &tokenizer,
                        &mut prefix_cache,
                        &mut monitor,
                        sampling_defaults,
                        telemetry_path.as_ref(),
                        &mut job_rx,
                        job,
                    );
                }
            }
            learned_swap_onset_worker.store(
                monitor.learned_swap_onset_bytes().unwrap_or(0),
                Ordering::Relaxed,
            );
            last_activity = Instant::now();
            last_idle_check = Instant::now();
        }
    });

    let (max_context_tokens, init_slots) = ready_rx
        .await
        .map_err(|_| "worker exited during startup")?
        .map_err(|e| format!("engine init error: {e}"))?;

    eprintln!(
        "microMLX ready on http://{}:{} (max_context={}, initial_expert_slots={})",
        cfg.host, cfg.port, max_context_tokens, init_slots
    );

    let state = Arc::new(SharedState {
        model_id: cfg.model_id,
        max_context_tokens,
        mlx_version: mlx_ver,
        expert_slots: expert_slots_atomic,
        learned_swap_onset: learned_swap_onset_atomic,
        job_tx,
    });

    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .with_state(state);

    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_job(
    model: &mut EngineModel,
    tokenizer: &Tokenizer,
    prefix_cache: &mut PrefixCache,
    monitor: &mut MemoryMonitor,
    cfg: &EngineConfig,
    sampling_defaults: SamplingDefaults,
    telemetry_path: Option<&PathBuf>,
    expert_slots_atomic: &AtomicUsize,
    job: WorkerJob,
) {
    if job.cancelled.load(Ordering::Relaxed) || job.tx.is_closed() {
        return;
    }
    let now = Instant::now();
    let sample = MemorySample::sample_macos();
    let level = monitor.evaluate(sample, now);

    // Admission check: refuse if Hard pressure persists after releasing non-active resources.
    if level == PressureLevel::Hard {
        model.unload_vision_tower();
        mlx::clear_cache();
        prefix_cache.evict_ram();
        if model.supports_expert_offload()
            && cfg.pinned_expert_slots.is_none()
            && model.current_expert_slots() > MIN_EXPERT_SLOTS
        {
            let _ = model.resize_experts(MIN_EXPERT_SLOTS);
            expert_slots_atomic.store(model.current_expert_slots(), Ordering::Relaxed);
        }
        release_heap_memory();
        let recheck = monitor.evaluate(MemorySample::sample_macos(), Instant::now());
        if recheck == PressureLevel::Hard {
            let _ = job.tx.blocking_send(StreamItem::Overloaded(
                "System memory pressure is critical; retry once memory is available.".into(),
            ));
            return;
        }
    } else if model.supports_expert_offload() {
        // Demand-driven expert slot sizing at request start using learned swap-onset reserves.
        let target = target_expert_slots_with_reserves(
            sample,
            model.current_expert_slots(),
            model.bytes_per_slot_all_layers(),
            model.num_experts(),
            monitor.growth_allowed(now),
            cfg.pinned_expert_slots,
            monitor.soft_headroom_bytes(),
            monitor.grow_reserve_bytes(),
        );
        if target != model.current_expert_slots() {
            if model.resize_experts(target).is_ok() {
                expert_slots_atomic.store(model.current_expert_slots(), Ordering::Relaxed);
            }
        }
    }

    if job.tx.blocking_send(StreamItem::Admitted).is_err() {
        return;
    }

    let enable_thinking = tokenizer.prompt_uses_think && should_enable_thinking(&job.req);
    let chat_format = tokenizer.chat_format(model.model_type());
    let effective_messages = apply_response_format(&job.req.messages, job.req.response_format.as_ref());
    let has_media = media::has_media_parts(&effective_messages);

    let (
        prompt_len,
        cached_len,
        recomputed_tokens,
        mut cache,
        last_logits,
        prefill_ms,
        should_persist_ssd,
        should_persist_system_ssd,
    ) = if has_media {
        if cfg.vision_mode == VisionMode::Off {
            let _ = job.tx.blocking_send(StreamItem::Error(
                "image_input_unsupported: vision is disabled (--vision off)".into(),
            ));
            return;
        }
        let EngineModel::Qwen4(qwen) = model else {
            let _ = job.tx.blocking_send(StreamItem::Error(
                "image_input_unsupported: loaded model does not support vision".into(),
            ));
            return;
        };
        let Some(vcfg) = qwen.vision_config.clone() else {
            let _ = job.tx.blocking_send(StreamItem::Error(
                "image_input_unsupported: model has no vision_config".into(),
            ));
            return;
        };
        let items = media::extract_media_items(&job.req.messages);
        let mut prepared = Vec::with_capacity(items.len());
        for item in &items {
            match media::prepare_media_item(
                item,
                vcfg.patch_size,
                vcfg.temporal_patch_size,
                vcfg.spatial_merge_size,
            ) {
                Ok(v) => prepared.push(v),
                Err(e) => {
                    let _ = job
                        .tx
                        .blocking_send(StreamItem::Error(format!("media decode error: {e}")));
                    return;
                }
            }
        }
        let prefill_start = Instant::now();
        let tower = match qwen.ensure_vision_tower() {
            Ok(t) => t,
            Err(e) => {
                let _ = job
                    .tx
                    .blocking_send(StreamItem::Error(format!("vision tower load error: {e}")));
                return;
            }
        };
        let mut encoded_parts: Vec<Array> = Vec::with_capacity(prepared.len());
        for v in &prepared {
            encoded_parts.push(tower.encode(&v.patches_f32, v.grid_thw));
        }
        let vis_embeds = if encoded_parts.len() == 1 {
            encoded_parts.pop().unwrap()
        } else {
            let refs: Vec<&Array> = encoded_parts.iter().collect();
            Array::concatenate(&refs, 0)
        };
        let expanded_msgs =
            expand_multimodal_messages(&effective_messages, &prepared, vcfg.spatial_merge_size);
        let prompt_str = format_chat_prompt_for(
            &expanded_msgs,
            job.req.tools.as_deref(),
            enable_thinking,
            chat_format,
            tokenizer.prompt_uses_think,
            tokenizer.bos_token.as_deref(),
        );
        let prompt_tokens = tokenizer.encode(&prompt_str);
        let prompt_len = prompt_tokens.len();
        if prompt_len == 0 {
            let _ = job
                .tx
                .blocking_send(StreamItem::Error("Empty prompt".into()));
            return;
        }
        let (pos_t, pos_h, pos_w, rope_delta) = compute_qwen4_mrope_positions(
            &prompt_tokens,
            &prepared,
            vcfg.spatial_merge_size,
            qwen.image_token_id,
            qwen.video_token_id,
        );
        let mut cache = qwen.make_cache();
        let logits = match qwen.forward_multimodal(
            &prompt_tokens,
            Some(&vis_embeds),
            Some((&pos_t, &pos_h, &pos_w)),
            &mut cache,
            true,
        ) {
            Ok(l) => l,
            Err(e) => {
                let _ = job
                    .tx
                    .blocking_send(StreamItem::Error(format!("multimodal prefill error: {e}")));
                return;
            }
        };
        cache.rope_delta = rope_delta;
        cache.eval_all();
        mlx::clear_cache();
        let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
        (prompt_len, 0usize, prompt_len, cache, logits, prefill_ms, false, false)
    } else {
    let prompt_str = format_chat_prompt_for(
        &effective_messages,
        job.req.tools.as_deref(),
        enable_thinking,
        chat_format,
        tokenizer.prompt_uses_think,
        tokenizer.bos_token.as_deref(),
    );
    let prompt_tokens = tokenizer.encode(&prompt_str);
    let prompt_len = prompt_tokens.len();
    if prompt_len == 0 {
        let _ = job
            .tx
            .blocking_send(StreamItem::Error("Empty prompt".into()));
        return;
    }

    // Reuse longest matching prefix from RAM/SSD cache.
    let mut cache = prefix_cache
        .lookup(&prompt_tokens)
        .unwrap_or_else(|| model.make_cache());
    let cached_len = cache.seq_len();
    let recomputed_tokens = prompt_len.saturating_sub(cached_len);

    // Find the last `<|im_end|>` boundary in the prompt so we can snapshot the
    // conversation history BEFORE the trailing `<|im_start|>assistant\n<think>...`
    // suffix (which changes on subsequent turns).
    let stable_boundary = prompt_tokens
        .iter()
        .rposition(|&t| t as u32 == tokenizer.im_end_id)
        .map(|idx| idx + 1)
        .filter(|&b| b > cached_len && b < prompt_len);

    // Also snapshot the shared system-prompt + tools prefix (first `<|im_end|>`)
    // when not yet cached so every new session skips re-prefilling it.
    let first_im_end = if job
        .req
        .messages
        .first()
        .is_some_and(|m| m.role == "system")
    {
        prompt_tokens
            .iter()
            .position(|&t| t as u32 == tokenizer.im_end_id)
            .map(|idx| idx + 1)
    } else {
        None
    };
    // If an SSD lookup restored the exact system prefix after a restart, promote it
    // back into RAM so subsequent new sessions hit RAM directly.
    if let Some(fb) = first_im_end {
        if cached_len == fb && !prefix_cache.has_system_prefix(&prompt_tokens[..fb]) {
            prefix_cache.insert_system_prefix(cache.clone());
        }
    }
    let system_boundary =
        first_im_end.filter(|&b| b > cached_len && b < stable_boundary.unwrap_or(prompt_len));

    let mut ladder = ReliefLadder::new();
    let prefill_start = Instant::now();
    let mut last_logits: Option<Array> = None;

    // (segment, wants_logits, snapshot_system, snapshot_chat)
    let mut prefill_segments: Vec<(&[i32], bool, bool, bool)> = Vec::with_capacity(3);
    let mut cursor = cached_len;
    if let Some(sb) = system_boundary {
        prefill_segments.push((&prompt_tokens[cursor..sb], false, true, false));
        cursor = sb;
    }
    if let Some(b) = stable_boundary {
        prefill_segments.push((&prompt_tokens[cursor..b], false, false, true));
        cursor = b;
    }
    prefill_segments.push((&prompt_tokens[cursor..], true, false, false));

    let multi_turn_chat = job.req.messages.len() >= 3;
    let mut processed = 0usize;
    let mut should_persist_ssd = false;
    let mut should_persist_system_ssd = false;
    // Larger prefill chunks amortize expert reloads when running below full residency,
    // while keeping chunks <= 2048 so mid-prefill cancellation and live memory pressure
    // checks stay responsive.
    let prefill_chunk = if model.supports_expert_offload()
        && model.current_expert_slots() < model.num_experts()
    {
        if sample.available_bytes >= 8 * GIB && sample.kernel_pressure < 2 {
            2048
        } else {
            1024
        }
    } else if sample.available_bytes >= 4 * GIB {
        1024
    } else {
        PREFILL_CHUNK_SIZE
    };
    for (segment, wants_logits, snapshot_system, snapshot_chat) in prefill_segments {
        for (chunk_idx, chunk) in segment.chunks(prefill_chunk).enumerate() {
            if job.cancelled.load(Ordering::Relaxed) || job.tx.is_closed() {
                // Preserve completed prefill progress in RAM (skipping synchronous SSD writes
                // so cancellation returns immediately and never writes under pressure).
                if processed >= 1024
                    && monitor.evaluate(MemorySample::sample_macos(), Instant::now())
                        == PressureLevel::Normal
                {
                    prefix_cache.insert_with_policy(cache, false);
                } else {
                    drop(cache);
                }
                mlx::clear_cache();
                flush_telemetry(
                    telemetry_path,
                    &TelemetryRecord {
                        recomputed_tokens: processed,
                        prefill_ms: prefill_start.elapsed().as_secs_f64() * 1000.0,
                        decode_tok_s: 0.0,
                        completion_tokens: 0,
                        cancelled: true,
                    },
                );
                return;
            }
            let is_last_chunk = (chunk_idx + 1) * prefill_chunk >= segment.len();
            let compute_logits = wants_logits && is_last_chunk;
            let logits = match model.forward(chunk, &mut cache, compute_logits) {
                Ok(l) => l,
                Err(e) => {
                    let _ = job
                        .tx
                        .blocking_send(StreamItem::Error(format!("prefill error: {e}")));
                    return;
                }
            };
            processed += chunk.len();
            cache.eval_all();
            if let Some(l) = logits {
                last_logits = Some(l);
            }
            // Periodically release transient Metal buffers during long prefills so
            // gpu_cache_bytes does not bloat and trigger unnecessary Soft pressure.
            if (chunk_idx + 1) % 4 == 0 {
                mlx::clear_cache();
            }

            // Mid-prefill live pressure check.
            let s = MemorySample::sample_macos();
            let lvl = monitor.evaluate(s, Instant::now());
            if apply_relief(
                &mut ladder,
                lvl,
                model,
                prefix_cache,
                cfg.pinned_expert_slots.is_some(),
                expert_slots_atomic,
            ) {
                drop(cache);
                mlx::clear_cache();
                release_heap_memory();
                let _ = job.tx.blocking_send(StreamItem::Overloaded(
                    "Memory pressure remained critical during prefill.".into(),
                ));
                return;
            }
        }
        if snapshot_system {
            prefix_cache.insert_system_prefix(cache.trimmed_clone());
            if cache.tokens.len() >= 256 {
                should_persist_system_ssd = true;
            }
        }
        if snapshot_chat {
            let snap = cache.trimmed_clone();
            if multi_turn_chat
                && (recomputed_tokens >= SSD_PERSIST_MIN_NEW_TOKENS
                    || (cached_len == 0 && snap.tokens.len() >= SSD_PERSIST_MIN_NEW_TOKENS))
            {
                should_persist_ssd = true;
            }
            prefix_cache.insert_with_policy(snap, false);
        }
    }
    if processed >= 1024 {
        mlx::clear_cache();
    }
    let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;

    // Also save full prompt snapshot when there was no earlier boundary.
    if stable_boundary.is_none() {
        let snap = cache.trimmed_clone();
        if multi_turn_chat
            && (recomputed_tokens >= SSD_PERSIST_MIN_NEW_TOKENS
                || (cached_len == 0 && snap.tokens.len() >= SSD_PERSIST_MIN_NEW_TOKENS))
        {
            should_persist_ssd = true;
        }
        prefix_cache.insert_with_policy(snap, false);
    }
    (
        prompt_len,
        cached_len,
        recomputed_tokens,
        cache,
        last_logits,
        prefill_ms,
        should_persist_ssd,
        should_persist_system_ssd,
    )
    };

    let max_new = job
        .req
        .max_completion_tokens
        .or(job.req.max_tokens)
        .unwrap_or(DEFAULT_MAX_NEW_TOKENS)
        .min(model.max_position_embeddings().saturating_sub(prompt_len).max(1));
    let (temperature, top_p, top_k, presence_penalty) =
        sampling_defaults.resolve(&job.req, enable_thinking);
    let stop_seqs: Vec<String> = job
        .req
        .stop
        .clone()
        .map(StopSequences::into_vec)
        .unwrap_or_default();
    let mut ladder = ReliefLadder::new();

    // Decode loop.
    let mut logits = match last_logits {
        Some(l) => l,
        None => {
            let _ = job
                .tx
                .blocking_send(StreamItem::Error("no logits produced".into()));
            return;
        }
    };

    let use_mtp = temperature <= 1e-4
        && presence_penalty <= 1e-4
        && max_new >= 4
        && matches!(model, EngineModel::Qwen4(q) if q.has_mtp());
    let mut mtp_cache = crate::kv_cache::AttentionCache::new();
    let mut mtp_pending_h: Vec<Array> = Vec::new();
    let mut mtp_pending_ids: Vec<i32> = Vec::new();
    let mut pending_verified_tok: Option<i32> = None;
    let mut last_h: Option<Array> = match model {
        EngineModel::Qwen4(q) if use_mtp => q.last_hidden.take(),
        _ => None,
    };

    let decode_start = Instant::now();
    let mut last_pressure_check = decode_start;
    let mut completion_tokens = 0usize;
    let mut in_think = enable_thinking;
    let mut think_tokens = 0usize;
    let mut think_closed_by_loop = false;
    let mut recent_tokens: Vec<i32> = Vec::with_capacity(512);
    let mut utf8_buf: Vec<u8> = Vec::new();
    let mut full_content = String::new();
    let mut tool_filter = ToolCallStreamFilter::new();
    let mut finish_reason = "length".to_string();
    let mut cancelled = false;

    for _ in 0..max_new {
        if job.cancelled.load(Ordering::Relaxed) || job.tx.is_closed() {
            cancelled = true;
            break;
        }

        // Single fused GPU evaluation: `logits` is still lazy from the previous
        // `model.forward()`, so `argmax` / top-K executes in the same eval roundtrip.
        let came_from_pending = pending_verified_tok.is_some();
        let mut next_id = if let Some(tok) = pending_verified_tok.take() {
            tok
        } else {
            let logits_1d = logits.reshape(&[model.vocab_size() as i32]);
            sample_token(
                &logits_1d,
                temperature,
                top_p,
                top_k,
                presence_penalty,
                &recent_tokens,
            )
        };
        if next_id < 0 || tokenizer.is_eos(next_id as u32) {
            finish_reason = "stop".to_string();
            break;
        }
        // Only break genuinely degenerate repetition loops inside `<think>` (no
        // artificial token budget), so deep analysis can think as long as needed.
        let think_looping =
            in_think && tokenizer.has_think_tokens && is_think_looping(&recent_tokens, think_tokens);
        if in_think
            && tokenizer.has_think_tokens
            && next_id as u32 != tokenizer.think_end_id
            && think_looping
        {
            next_id = tokenizer.think_end_id as i32;
            think_closed_by_loop = true;
        }
        completion_tokens += 1;

        let next_u32 = next_id as u32;
        if tokenizer.has_think_tokens && next_u32 == tokenizer.think_end_id {
            in_think = false;
            recent_tokens.clear();
            utf8_buf.clear();
        } else if tokenizer.has_think_tokens && next_u32 == tokenizer.think_start_id {
            if !think_closed_by_loop {
                in_think = true;
                recent_tokens.clear();
                utf8_buf.clear();
            }
        } else {
            recent_tokens.push(next_id);
            if in_think {
                think_tokens += 1;
            }
            utf8_buf.extend_from_slice(&tokenizer.decode_token_bytes(next_u32));
            if let Some(piece) = drain_utf8_buf(&mut utf8_buf) {
                if in_think {
                    if job
                        .tx
                        .blocking_send(StreamItem::Delta {
                            content: None,
                            reasoning: Some(piece),
                        })
                        .is_err()
                    {
                        cancelled = true;
                        break;
                    }
                } else {
                    full_content.push_str(&piece);
                    if let Some(emit) = tool_filter.push(&piece) {
                        if job
                            .tx
                            .blocking_send(StreamItem::Delta {
                                content: Some(emit),
                                reasoning: None,
                            })
                            .is_err()
                        {
                            cancelled = true;
                            break;
                        }
                    }
                }
            }
            if !in_think && !stop_seqs.is_empty() {
                if let Some(pos) = stop_seqs.iter().filter_map(|s| full_content.find(s)).min() {
                    full_content.truncate(pos);
                    finish_reason = "stop".to_string();
                    break;
                }
            }
            // Break degenerate repetition loops outside `<think>` so a stuck
            // response or unclosed `<tool_call>` cannot stall until `max_new`.
            if !in_think && is_output_looping(&recent_tokens) {
                finish_reason = "stop".to_string();
                break;
            }
        }

        // Throttled in-generation relief check (every 16 tokens or >= 250ms so Mach/sysctl
        // calls never sit on every single token's hot path while pressure response stays sub-second).
        if completion_tokens % 16 == 0 || last_pressure_check.elapsed() >= Duration::from_millis(250)
        {
            last_pressure_check = Instant::now();
            let s = MemorySample::sample_macos();
            let lvl = monitor.evaluate(s, last_pressure_check);
            if apply_relief(
                &mut ladder,
                lvl,
                model,
                prefix_cache,
                cfg.pinned_expert_slots.is_some(),
                expert_slots_atomic,
            ) {
                drop(cache);
                mlx::clear_cache();
                release_heap_memory();
                let _ = job.tx.blocking_send(StreamItem::Overloaded(
                    "Memory pressure remained critical during generation.".into(),
                ));
                flush_telemetry(
                    telemetry_path,
                    &TelemetryRecord {
                        recomputed_tokens,
                        prefill_ms,
                        decode_tok_s: 0.0,
                        completion_tokens,
                        cancelled: true,
                    },
                );
                return;
            }
        }

        if came_from_pending {
            // `logits` already holds the verified logits for the next token after `draft`.
            continue;
        }

        // Next decode step: use lossless 1-step MTP speculative decode for greedy Qwen4.
        if use_mtp && completion_tokens + 1 < max_new {
            if let (EngineModel::Qwen4(qwen), Some(h_cur)) = (&mut *model, last_h.take()) {
                mtp_pending_h.push(h_cur);
                mtp_pending_ids.push(next_id);
                let h_in = if mtp_pending_h.len() == 1 {
                    mtp_pending_h.pop().unwrap()
                } else {
                    let refs: Vec<&Array> = mtp_pending_h.iter().collect();
                    let cat = Array::concatenate(&refs, 1);
                    mtp_pending_h.clear();
                    cat
                };
                let draft_res = qwen.mtp_draft_next(
                    &h_in,
                    &mtp_pending_ids,
                    &mut mtp_cache,
                    cache.rope_delta,
                );
                mtp_pending_ids.clear();
                if let Ok(draft_id) = draft_res {
                    match qwen.forward_speculative_verify(&[next_id, draft_id], &mut cache) {
                        Ok((logits_2, h_2, rollback)) => {
                            let vocab = qwen.config.vocab_size as i32;
                            let wide_d = (qwen.config.hc_count * qwen.config.hidden_size) as i32;
                            let l0 = logits_2.slice(&[0, 0, 0], &[1, 1, vocab]);
                            let verified_tok = l0.reshape(&[vocab]).argmax(-1).item_i32();
                            if verified_tok == draft_id {
                                // ACCEPT: both `next_id` and `draft_id` verified in one pass!
                                pending_verified_tok = Some(draft_id);
                                logits = logits_2.slice(&[0, 1, 0], &[1, 2, vocab]);
                                mtp_pending_h.push(h_2.slice(&[0, 0, 0], &[1, 1, wide_d]));
                                mtp_pending_ids.push(draft_id);
                                last_h = Some(h_2.slice(&[0, 1, 0], &[1, 2, wide_d]));
                            } else {
                                // REJECT: O(1) rollback, zero recompute, emit exact `verified_tok`.
                                rollback.apply(&mut cache);
                                logits = l0;
                                last_h = Some(h_2.slice(&[0, 0, 0], &[1, 1, wide_d]));
                            }
                            continue;
                        }
                        Err(e) => {
                            let _ = job
                                .tx
                                .blocking_send(StreamItem::Error(format!("decode error: {e}")));
                            return;
                        }
                    }
                }
            }
        }

        // Standard single-token decode step (kept lazy so `sample_token` fuses argmax/top-K).
        match model.forward(&[next_id], &mut cache, true) {
            Ok(Some(l)) => {
                logits = l;
                if let EngineModel::Qwen4(q) = model {
                    if use_mtp {
                        last_h = q.last_hidden.take();
                    }
                }
            }
            Ok(None) => {
                let _ = job
                    .tx
                    .blocking_send(StreamItem::Error("decode produced no logits".into()));
                return;
            }
            Err(e) => {
                let _ = job
                    .tx
                    .blocking_send(StreamItem::Error(format!("decode error: {e}")));
                return;
            }
        }
    }

    let decode_secs = decode_start.elapsed().as_secs_f64();
    let decode_tok_s = if completion_tokens > 1 && decode_secs > 0.0 {
        (completion_tokens - 1) as f64 / decode_secs
    } else {
        0.0
    };

    flush_telemetry(
        telemetry_path,
        &TelemetryRecord {
            recomputed_tokens,
            prefill_ms,
            decode_tok_s,
            completion_tokens,
            cancelled,
        },
    );

    if cancelled {
        return;
    }

    if let Some(tail) = tool_filter.finish() {
        let _ = job.tx.blocking_send(StreamItem::Delta {
            content: Some(tail),
            reasoning: None,
        });
    }

    let (clean_content, tool_calls) =
        parse_tool_calls_with_schema(&full_content, job.req.tools.as_deref());
    if !tool_calls.is_empty() {
        finish_reason = "tool_calls".to_string();
    } else if tool_filter.was_suppressed() {
        // Streaming held back `<tool_call>...`, but parsing found no valid tool call:
        // flush the raw suppressed tail so the client receives it instead of an empty reply.
        if let Some(pos) = full_content.find(TOOL_CALL_OPEN_TAG) {
            let suppressed_tail = full_content[pos..].to_string();
            if !suppressed_tail.is_empty() {
                let _ = job.tx.blocking_send(StreamItem::Delta {
                    content: Some(suppressed_tail),
                    reasoning: None,
                });
            }
        }
    }

    let _ = job.tx.blocking_send(StreamItem::Done {
        prompt_tokens: prompt_len,
        cached_tokens: cached_len,
        completion_tokens,
        finish_reason,
        clean_content,
        tool_calls,
    });

    // Persist reusable prefix snapshots to SSD after the client already received `[DONE]`
    // and only under Normal memory pressure, so disk writes never delay responses or worsen pressure.
    if (should_persist_ssd || should_persist_system_ssd)
        && monitor.evaluate(MemorySample::sample_macos(), Instant::now()) == PressureLevel::Normal
    {
        if should_persist_system_ssd {
            prefix_cache.persist_system_prefix_to_ssd();
        }
        if should_persist_ssd {
            prefix_cache.persist_latest_to_ssd();
        }
    }
}

struct ActiveSlot {
    job: WorkerJob,
    cache: ModelCache,
    logits: Array,
    prompt_len: usize,
    recomputed_tokens: usize,
    prefill_ms: f64,
    decode_start: Instant,
    max_new: usize,
    temperature: f32,
    top_p: f32,
    top_k: Option<usize>,
    presence_penalty: f32,
    completion_tokens: usize,
    in_think: bool,
    think_tokens: usize,
    think_closed_by_loop: bool,
    recent_tokens: Vec<i32>,
    utf8_buf: Vec<u8>,
    full_content: String,
    tool_filter: ToolCallStreamFilter,
    finish_reason: String,
    cancelled: bool,
}

fn admit_generic_slot(
    model: &mut GenericModel,
    tokenizer: &Tokenizer,
    prefix_cache: &mut PrefixCache,
    monitor: &mut MemoryMonitor,
    sampling_defaults: SamplingDefaults,
    telemetry_path: Option<&PathBuf>,
    job: WorkerJob,
) -> Option<ActiveSlot> {
    if job.cancelled.load(Ordering::Relaxed) || job.tx.is_closed() {
        return None;
    }
    let now = Instant::now();
    let sample = MemorySample::sample_macos();
    if monitor.evaluate(sample, now) == PressureLevel::Hard {
        mlx::clear_cache();
        prefix_cache.evict_ram();
        release_heap_memory();
        if monitor.evaluate(MemorySample::sample_macos(), Instant::now()) == PressureLevel::Hard {
            let _ = job.tx.blocking_send(StreamItem::Overloaded(
                "System memory pressure is critical; retry once memory is available.".into(),
            ));
            return None;
        }
    }
    if job.tx.blocking_send(StreamItem::Admitted).is_err() {
        return None;
    }

    let enable_thinking = tokenizer.prompt_uses_think && should_enable_thinking(&job.req);
    let chat_format = tokenizer.chat_format(&model.model_type);
    let effective_messages = apply_response_format(&job.req.messages, job.req.response_format.as_ref());
    let prompt_str = format_chat_prompt_for(
        &effective_messages,
        job.req.tools.as_deref(),
        enable_thinking,
        chat_format,
        tokenizer.prompt_uses_think,
        tokenizer.bos_token.as_deref(),
    );
    let prompt_tokens = tokenizer.encode(&prompt_str);
    let prompt_len = prompt_tokens.len();
    if prompt_len == 0 {
        let _ = job.tx.blocking_send(StreamItem::Error("Empty prompt".into()));
        return None;
    }

    let max_new = job
        .req
        .max_completion_tokens
        .or(job.req.max_tokens)
        .unwrap_or(DEFAULT_MAX_NEW_TOKENS)
        .min(model.max_position_embeddings.saturating_sub(prompt_len).max(1));
    let (temperature, top_p, top_k, presence_penalty) =
        sampling_defaults.resolve(&job.req, enable_thinking);

    let mut cache = prefix_cache
        .lookup(&prompt_tokens)
        .unwrap_or_else(|| model.make_cache());
    let cached_len = cache.seq_len();
    let recomputed_tokens = prompt_len.saturating_sub(cached_len);

    let stable_boundary = prompt_tokens
        .iter()
        .rposition(|&t| t as u32 == tokenizer.im_end_id)
        .map(|idx| idx + 1)
        .filter(|&b| b > cached_len && b < prompt_len);
    let first_im_end = if job.req.messages.first().is_some_and(|m| m.role == "system") {
        prompt_tokens
            .iter()
            .position(|&t| t as u32 == tokenizer.im_end_id)
            .map(|idx| idx + 1)
    } else {
        None
    };
    if let Some(fb) = first_im_end {
        if cached_len == fb && !prefix_cache.has_system_prefix(&prompt_tokens[..fb]) {
            prefix_cache.insert_system_prefix(cache.clone());
        }
    }
    let system_boundary =
        first_im_end.filter(|&b| b > cached_len && b < stable_boundary.unwrap_or(prompt_len));

    let prefill_start = Instant::now();
    let mut segments: Vec<(&[i32], bool, bool, bool)> = Vec::with_capacity(3);
    let mut cursor = cached_len;
    if let Some(sb) = system_boundary {
        segments.push((&prompt_tokens[cursor..sb], false, true, false));
        cursor = sb;
    }
    if let Some(b) = stable_boundary {
        segments.push((&prompt_tokens[cursor..b], false, false, true));
        cursor = b;
    }
    segments.push((&prompt_tokens[cursor..], true, false, false));

    let mut last_logits: Option<Array> = None;
    let mut processed = 0usize;
    for (seg, wants_logits, snap_sys, snap_chat) in segments {
        for (chunk_idx, chunk) in seg.chunks(1024).enumerate() {
            if job.cancelled.load(Ordering::Relaxed) || job.tx.is_closed() {
                flush_telemetry(
                    telemetry_path,
                    &TelemetryRecord {
                        recomputed_tokens: processed,
                        prefill_ms: prefill_start.elapsed().as_secs_f64() * 1000.0,
                        decode_tok_s: 0.0,
                        completion_tokens: 0,
                        cancelled: true,
                    },
                );
                return None;
            }
            let is_last = (chunk_idx + 1) * 1024 >= seg.len();
            let logits = match model.forward(chunk, &mut cache, wants_logits && is_last) {
                Ok(l) => l,
                Err(e) => {
                    let _ = job.tx.blocking_send(StreamItem::Error(format!("prefill error: {e}")));
                    return None;
                }
            };
            processed += chunk.len();
            cache.eval_all();
            if let Some(l) = logits {
                last_logits = Some(l.reshape(&[model.vocab_size as i32]));
            }
        }
        if snap_sys {
            prefix_cache.insert_system_prefix(cache.trimmed_clone());
        }
        if snap_chat {
            prefix_cache.insert_with_policy(cache.trimmed_clone(), false);
        }
    }
    if stable_boundary.is_none() {
        prefix_cache.insert_with_policy(cache.trimmed_clone(), false);
    }

    let Some(logits) = last_logits else {
        let _ = job.tx.blocking_send(StreamItem::Error("no logits produced".into()));
        return None;
    };
    Some(ActiveSlot {
        job,
        cache,
        logits,
        prompt_len,
        recomputed_tokens,
        prefill_ms: prefill_start.elapsed().as_secs_f64() * 1000.0,
        decode_start: Instant::now(),
        max_new,
        temperature,
        top_p,
        top_k,
        presence_penalty,
        completion_tokens: 0,
        in_think: enable_thinking,
        think_tokens: 0,
        think_closed_by_loop: false,
        recent_tokens: Vec::with_capacity(256),
        utf8_buf: Vec::new(),
        full_content: String::new(),
        tool_filter: ToolCallStreamFilter::new(),
        finish_reason: "length".to_string(),
        cancelled: false,
    })
}

fn finish_generic_slot(
    mut slot: ActiveSlot,
    prefix_cache: &mut PrefixCache,
    telemetry_path: Option<&PathBuf>,
) {
    if !slot.cancelled {
        if !slot.utf8_buf.is_empty() {
            let tail = String::from_utf8_lossy(&slot.utf8_buf).into_owned();
            if slot.in_think {
                let _ = slot.job.tx.blocking_send(StreamItem::Delta {
                    content: None,
                    reasoning: Some(tail),
                });
            } else {
                slot.full_content.push_str(&tail);
                if let Some(emit) = slot.tool_filter.push(&tail) {
                    let _ = slot.job.tx.blocking_send(StreamItem::Delta {
                        content: Some(emit),
                        reasoning: None,
                    });
                }
            }
        }
        if let Some(tail) = slot.tool_filter.finish() {
            let _ = slot.job.tx.blocking_send(StreamItem::Delta {
                content: Some(tail),
                reasoning: None,
            });
        }
        let (clean_content, tool_calls) =
            parse_tool_calls_with_schema(&slot.full_content, slot.job.req.tools.as_deref());
        let final_clean = if tool_calls.is_empty() && slot.tool_filter.was_suppressed() {
            if let Some(pos) = slot.full_content.find(TOOL_CALL_OPEN_TAG) {
                let _ = slot.job.tx.blocking_send(StreamItem::Delta {
                    content: Some(slot.full_content[pos..].to_string()),
                    reasoning: None,
                });
            }
            slot.full_content.clone()
        } else {
            clean_content
        };
        let final_reason = if !tool_calls.is_empty() {
            "tool_calls".to_string()
        } else {
            slot.finish_reason.clone()
        };
        let _ = slot.job.tx.blocking_send(StreamItem::Done {
            finish_reason: final_reason,
            tool_calls,
            prompt_tokens: slot.prompt_len,
            completion_tokens: slot.completion_tokens,
            cached_tokens: slot.prompt_len.saturating_sub(slot.recomputed_tokens),
            clean_content: final_clean,
        });
        if slot.completion_tokens > 0 {
            prefix_cache.insert_with_policy(slot.cache.trimmed_clone(), false);
        }
    }
    let decode_secs = slot.decode_start.elapsed().as_secs_f64();
    let decode_tok_s = if decode_secs > 0.0 && slot.completion_tokens > 0 {
        slot.completion_tokens as f64 / decode_secs
    } else {
        0.0
    };
    flush_telemetry(
        telemetry_path,
        &TelemetryRecord {
            recomputed_tokens: slot.recomputed_tokens,
            prefill_ms: slot.prefill_ms,
            decode_tok_s,
            completion_tokens: slot.completion_tokens,
            cancelled: slot.cancelled,
        },
    );
}

/// Continuous multi-session batched decode loop for `GenericModel`:
/// runs up to `MAX_BATCH_SLOTS` concurrent sessions sharing one read of all
/// model weights per decode step while keeping per-session KV/prefix caches.
fn handle_generic_batch(
    model: &mut GenericModel,
    tokenizer: &Tokenizer,
    prefix_cache: &mut PrefixCache,
    monitor: &mut MemoryMonitor,
    sampling_defaults: SamplingDefaults,
    telemetry_path: Option<&PathBuf>,
    job_rx: &mut mpsc::Receiver<WorkerJob>,
    first_job: WorkerJob,
) {
    let mut active: Vec<ActiveSlot> = Vec::with_capacity(MAX_BATCH_SLOTS);
    if let Some(slot) = admit_generic_slot(
        model,
        tokenizer,
        prefix_cache,
        monitor,
        sampling_defaults,
        telemetry_path,
        first_job,
    ) {
        active.push(slot);
    }

    let mut step_count = 0usize;
    let mut last_pressure_check = Instant::now();

    while !active.is_empty() {
        // Admit any queued concurrent requests before the next decode step.
        while active.len() < MAX_BATCH_SLOTS {
            match job_rx.try_recv() {
                Ok(new_job) => {
                    if let Some(slot) = admit_generic_slot(
                        model,
                        tokenizer,
                        prefix_cache,
                        monitor,
                        sampling_defaults,
                        telemetry_path,
                        new_job,
                    ) {
                        active.push(slot);
                    }
                }
                Err(_) => break,
            }
        }

        // Sample next token for every active slot. When all active slots are greedy,
        // fuse their GPU argmax evaluations into a single `eval_many` roundtrip.
        let all_greedy = active
            .iter()
            .all(|s| s.temperature <= 1e-4 && s.presence_penalty <= 1e-4);
        let sampled: Vec<i32> = if all_greedy {
            let argmaxes: Vec<Array> = active.iter().map(|s| s.logits.argmax(-1)).collect();
            let refs: Vec<&Array> = argmaxes.iter().collect();
            Array::eval_many(&refs);
            argmaxes.iter().map(|a| a.item_i32()).collect()
        } else {
            active
                .iter()
                .map(|s| {
                    sample_token(
                        &s.logits,
                        s.temperature,
                        s.top_p,
                        s.top_k,
                        s.presence_penalty,
                        &s.recent_tokens,
                    )
                })
                .collect()
        };

        let mut next_active: Vec<ActiveSlot> = Vec::with_capacity(active.len());
        let mut next_ids: Vec<i32> = Vec::with_capacity(active.len());

        for (mut slot, mut next_id) in active.into_iter().zip(sampled.into_iter()) {
            if slot.job.cancelled.load(Ordering::Relaxed) || slot.job.tx.is_closed() {
                slot.cancelled = true;
                finish_generic_slot(slot, prefix_cache, telemetry_path);
                continue;
            }
            if next_id < 0 || tokenizer.is_eos(next_id as u32) {
                slot.finish_reason = "stop".to_string();
                finish_generic_slot(slot, prefix_cache, telemetry_path);
                continue;
            }
            let think_looping = slot.in_think
                && tokenizer.has_think_tokens
                && is_think_looping(&slot.recent_tokens, slot.think_tokens);
            if slot.in_think
                && tokenizer.has_think_tokens
                && next_id as u32 != tokenizer.think_end_id
                && think_looping
            {
                next_id = tokenizer.think_end_id as i32;
                slot.think_closed_by_loop = true;
            }
            slot.completion_tokens += 1;

            let next_u32 = next_id as u32;
            let mut stopped = false;
            if tokenizer.has_think_tokens && next_u32 == tokenizer.think_end_id {
                slot.in_think = false;
                slot.recent_tokens.clear();
                slot.utf8_buf.clear();
            } else if tokenizer.has_think_tokens && next_u32 == tokenizer.think_start_id {
                if !slot.think_closed_by_loop {
                    slot.in_think = true;
                    slot.recent_tokens.clear();
                    slot.utf8_buf.clear();
                }
            } else {
                slot.recent_tokens.push(next_id);
                if slot.in_think {
                    slot.think_tokens += 1;
                }
                slot.utf8_buf
                    .extend_from_slice(&tokenizer.decode_token_bytes(next_u32));
                if let Some(piece) = drain_utf8_buf(&mut slot.utf8_buf) {
                    if slot.in_think {
                        if slot
                            .job
                            .tx
                            .blocking_send(StreamItem::Delta {
                                content: None,
                                reasoning: Some(piece),
                            })
                            .is_err()
                        {
                            slot.cancelled = true;
                            stopped = true;
                        }
                    } else {
                        slot.full_content.push_str(&piece);
                        if let Some(emit) = slot.tool_filter.push(&piece) {
                            if slot
                                .job
                                .tx
                                .blocking_send(StreamItem::Delta {
                                    content: Some(emit),
                                    reasoning: None,
                                })
                                .is_err()
                            {
                                slot.cancelled = true;
                                stopped = true;
                            }
                        }
                    }
                }
                if !stopped && !slot.in_think && is_output_looping(&slot.recent_tokens) {
                    slot.finish_reason = "stop".to_string();
                    stopped = true;
                }
            }

            if stopped || slot.completion_tokens >= slot.max_new {
                finish_generic_slot(slot, prefix_cache, telemetry_path);
            } else {
                next_ids.push(next_id);
                next_active.push(slot);
            }
        }

        active = next_active;
        if active.is_empty() {
            break;
        }

        // Batched forward decode step across all remaining active sessions.
        let mut cache_refs: Vec<&mut ModelCache> =
            active.iter_mut().map(|s| &mut s.cache).collect();
        match model.forward_decode_batch(&next_ids, &mut cache_refs) {
            Ok(batch_logits) => {
                let vocab = model.vocab_size as i32;
                for (i, slot) in active.iter_mut().enumerate() {
                    slot.logits = batch_logits
                        .slice(&[i as i32, 0], &[i as i32 + 1, vocab])
                        .reshape(&[vocab]);
                }
            }
            Err(e) => {
                for mut slot in active.drain(..) {
                    let _ = slot
                        .job
                        .tx
                        .blocking_send(StreamItem::Error(format!("decode error: {e}")));
                    slot.cancelled = true;
                    finish_generic_slot(slot, prefix_cache, telemetry_path);
                }
                break;
            }
        }

        step_count += 1;
        if step_count % 16 == 0 || last_pressure_check.elapsed() >= Duration::from_millis(250) {
            last_pressure_check = Instant::now();
            let lvl = monitor.evaluate(MemorySample::sample_macos(), last_pressure_check);
            if lvl == PressureLevel::Soft {
                prefix_cache.trim_ram_to_latest();
                mlx::clear_cache();
            } else if lvl == PressureLevel::Hard {
                prefix_cache.evict_ram();
                mlx::clear_cache();
                release_heap_memory();
            }
        }
    }
    mlx::clear_cache();
}

/// Returns true if persistent Hard pressure requires aborting the turn with retryable 503.
fn apply_relief(
    ladder: &mut ReliefLadder,
    level: PressureLevel,
    model: &mut EngineModel,
    prefix_cache: &mut PrefixCache,
    experts_pinned: bool,
    expert_slots_atomic: &AtomicUsize,
) -> bool {
    match ladder.step(
        level,
        model.current_expert_slots(),
        experts_pinned || !model.supports_expert_offload(),
        Instant::now(),
    ) {
        ReliefAction::None => false,
        ReliefAction::CacheFlush => {
            mlx::clear_cache();
            false
        }
        ReliefAction::EvictRamPrefixCache => {
            if level == PressureLevel::Hard {
                prefix_cache.evict_ram();
            } else {
                // Under Soft pressure, drop stale secondary entries but keep the active
                // conversation's latest prefix snapshot warm to avoid costly cold re-prefills.
                prefix_cache.trim_ram_to_latest();
            }
            mlx::clear_cache();
            false
        }
        ReliefAction::HalveExperts => {
            let halved = (model.current_expert_slots() / 2).max(MIN_EXPERT_SLOTS);
            if model.resize_experts(halved).is_ok() {
                expert_slots_atomic.store(model.current_expert_slots(), Ordering::Relaxed);
            }
            false
        }
        ReliefAction::AbortOverloaded => true,
    }
}

async fn health_handler(State(st): State<Arc<SharedState>>) -> Json<serde_json::Value> {
    let sample = MemorySample::sample_macos();
    let learned_onset = st.learned_swap_onset.load(Ordering::Relaxed);
    Json(serde_json::json!({
        "status": "ok",
        "engine": "microMLX",
        "mlx_version": st.mlx_version,
        "model": st.model_id,
        "max_context_tokens": st.max_context_tokens,
        "expert_slots": st.expert_slots.load(Ordering::Relaxed),
        "gpu_active_bytes": mlx::get_active_memory(),
        "gpu_cache_bytes": mlx::get_cache_memory(),
        "footprint_bytes": sample.footprint_bytes,
        "phys_footprint_bytes": sample.footprint_bytes,
        "available_bytes": sample.available_bytes,
        "kernel_pressure": sample.kernel_pressure,
        "swapouts_bytes": sample.swapouts_bytes,
        "learned_swap_onset_bytes": if learned_onset > 0 { serde_json::Value::from(learned_onset) } else { serde_json::Value::Null },
    }))
}

async fn models_handler(State(st): State<Arc<SharedState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "owned_by": "microMLX"
        }]
    }))
}

fn overloaded_response(msg: String) -> Response {
    let mut resp = (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(serde_json::json!({"error": {"message": msg, "type": "memory_pressure"}})),
    )
        .into_response();
    resp.headers_mut()
        .insert(header::RETRY_AFTER, HeaderValue::from_static("5"));
    resp
}

async fn chat_completions_handler(
    State(st): State<Arc<SharedState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let stream_mode = req.stream;
    let model_id = req.model.clone().unwrap_or_else(|| st.model_id.clone());
    let (tx, mut rx) = mpsc::channel::<StreamItem>(64);
    let cancelled = Arc::new(AtomicBool::new(false));
    // Guard cancels the worker job if the HTTP client disconnects before completion
    // (applies to BOTH non-streaming and streaming requests).
    let cancel_guard = CancelOnDrop(Arc::clone(&cancelled));
    let job = WorkerJob {
        req,
        tx,
        cancelled: Arc::clone(&cancelled),
    };

    if st.job_tx.send(job).await.is_err() {
        return overloaded_response("engine unavailable".into());
    }

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let id = format!("chatcmpl-mmlx-{created}");

    if !stream_mode {
        let mut reasoning = String::new();
        while let Some(item) = rx.recv().await {
            match item {
                StreamItem::Admitted => {}
                StreamItem::Delta { reasoning: r, .. } => {
                    if let Some(s) = r {
                        reasoning.push_str(&s);
                    }
                }
                StreamItem::Done {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    finish_reason,
                    clean_content,
                    tool_calls,
                } => {
                    let mut msg = serde_json::json!({
                        "role": "assistant",
                        "content": if clean_content.is_empty() && !tool_calls.is_empty() {
                            serde_json::Value::Null
                        } else {
                            serde_json::Value::String(clean_content)
                        }
                    });
                    if !reasoning.is_empty() {
                        msg["reasoning_content"] = serde_json::Value::String(reasoning);
                    }
                    if !tool_calls.is_empty() {
                        msg["tool_calls"] = serde_json::to_value(&tool_calls).unwrap_or_default();
                    }
                    return Json(serde_json::json!({
                        "id": id,
                        "object": "chat.completion",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "message": msg,
                            "finish_reason": finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": cached_tokens
                            }
                        }
                    }))
                    .into_response();
                }
                StreamItem::Overloaded(msg) => return overloaded_response(msg),
                StreamItem::Error(msg) => {
                    return (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        Json(serde_json::json!({"error": {"message": msg}})),
                    )
                        .into_response();
                }
            }
        }
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({"error": {"message": "generation ended unexpectedly"}})),
        )
            .into_response();
    }

    // Briefly wait for an immediate admission/rejection decision when the worker is idle
    // so Hard pressure returns HTTP 503 with Retry-After. If the request is queued behind
    // an active turn, commit 200 OK SSE headers promptly so keepalive frames prevent
    // downstream client/proxy header timeouts while waiting in queue.
    if let Ok(first) = tokio::time::timeout(Duration::from_millis(250), rx.recv()).await {
        match first {
            Some(StreamItem::Admitted) => {}
            Some(StreamItem::Overloaded(msg)) => return overloaded_response(msg),
            Some(StreamItem::Error(msg)) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": {"message": msg}})),
                )
                    .into_response();
            }
            _ => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({"error": {"message": "engine closed before admission"}})),
                )
                    .into_response();
            }
        }
    }

    // Streaming SSE response. Dropping the stream sets `cancelled` immediately (even during prefill).
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);
    tokio::spawn(async move {
        let _guard = cancel_guard;
        loop {
            let item = tokio::select! {
                _ = sse_tx.closed() => break,
                maybe = rx.recv() => match maybe {
                    Some(i) => i,
                    None => break,
                }
            };
            match item {
                StreamItem::Admitted => {}
                StreamItem::Delta { content, reasoning } => {
                    let mut delta = serde_json::Map::new();
                    if let Some(c) = content {
                        delta.insert("content".into(), serde_json::Value::String(c));
                    }
                    if let Some(r) = reasoning {
                        delta.insert("reasoning_content".into(), serde_json::Value::String(r));
                    }
                    let chunk = serde_json::json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": delta,
                            "finish_reason": serde_json::Value::Null
                        }]
                    });
                    if sse_tx
                        .send(Ok(Event::default().data(chunk.to_string())))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                StreamItem::Done {
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    finish_reason,
                    tool_calls,
                    ..
                } => {
                    if !tool_calls.is_empty() {
                        let tc_deltas: Vec<serde_json::Value> = tool_calls
                            .iter()
                            .enumerate()
                            .map(|(i, tc)| {
                                serde_json::json!({
                                    "index": i,
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments
                                    }
                                })
                            })
                            .collect();
                        let tc_chunk = serde_json::json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_id,
                            "choices": [{
                                "index": 0,
                                "delta": { "tool_calls": tc_deltas },
                                "finish_reason": serde_json::Value::Null
                            }]
                        });
                        let _ = sse_tx
                            .send(Ok(Event::default().data(tc_chunk.to_string())))
                            .await;
                    }

                    let final_chunk = serde_json::json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": cached_tokens
                            }
                        }
                    });
                    let _ = sse_tx
                        .send(Ok(Event::default().data(final_chunk.to_string())))
                        .await;
                    let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
                    break;
                }
                StreamItem::Overloaded(msg) | StreamItem::Error(msg) => {
                    let err_chunk = serde_json::json!({"error": {"message": msg}});
                    let _ = sse_tx
                        .send(Ok(Event::default().data(err_chunk.to_string())))
                        .await;
                    break;
                }
            }
        }
    });

    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_call_stream_filter_handles_split_tag_and_false_alarms() {
        let mut f = ToolCallStreamFilter::new();
        let mut emitted = String::new();
        for piece in ["Merhaba ", "<to", "ol_info>", " devam ", "<", "tool", "_call", ">", "{\"name\":\"x\"}"] {
            if let Some(s) = f.push(piece) {
                emitted.push_str(&s);
            }
        }
        if let Some(tail) = f.finish() {
            emitted.push_str(&tail);
        }
        assert_eq!(emitted, "Merhaba <tool_info> devam ");
    }

    #[test]
    fn tool_call_stream_filter_flushes_trailing_partial_on_finish() {
        let mut f = ToolCallStreamFilter::new();
        let mut emitted = String::new();
        for piece in ["2 < 3 and ", "<to"] {
            if let Some(s) = f.push(piece) {
                emitted.push_str(&s);
            }
        }
        if let Some(tail) = f.finish() {
            emitted.push_str(&tail);
        }
        assert_eq!(emitted, "2 < 3 and <to");
    }

    #[test]
    fn sample_logits_respects_greedy_and_top_p() {
        let logits = [0.1f32, 5.0, 4.9, -10.0];
        assert_eq!(sample_from_logits_slice(&logits, 0.0, 1.0, 0.5), 1);
        // With very tight top_p, only top token (index 1) stays in nucleus.
        assert_eq!(sample_from_logits_slice(&logits, 1.0, 0.1, 0.99), 1);
        // With top_p = 0.95, both index 1 and 2 can be sampled depending on rand_u.
        assert_eq!(sample_from_logits_slice(&logits, 1.0, 0.95, 0.01), 1);
        assert_eq!(sample_from_logits_slice(&logits, 1.0, 0.95, 0.90), 2);
    }

    #[test]
    fn thinking_toggle_precedence() {
        let base = ChatCompletionRequest {
            model: None,
            messages: vec![],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            presence_penalty: None,
            stop: None,
            response_format: None,
            tools: None,
            reasoning_effort: Some("off".into()),
            enable_thinking: None,
            chat_template_kwargs: None,
        };
        assert!(!should_enable_thinking(&base));
        let mut low = base;
        low.reasoning_effort = Some("low".into());
        assert!(should_enable_thinking(&low));
        low.chat_template_kwargs = Some(serde_json::json!({"enable_thinking": false}));
        assert!(!should_enable_thinking(&low));
        let mut forced = low;
        forced.enable_thinking = Some(true);
        forced.reasoning_effort = Some("off".into());
        assert!(should_enable_thinking(&forced));
    }

    #[test]
    fn stop_sequences_and_response_format_work() {
        let s1: StopSequences = serde_json::from_str(r#""END""#).unwrap();
        assert_eq!(s1.into_vec(), vec!["END".to_string()]);
        let s2: StopSequences = serde_json::from_str(r#"["A", "", "B"]"#).unwrap();
        assert_eq!(s2.into_vec(), vec!["A".to_string(), "B".to_string()]);

        let msgs = vec![ChatMessage {
            role: "user".into(),
            content: serde_json::json!("Give JSON"),
            tool_calls: None,
            tool_call_id: None,
            name: None,
        }];
        let rf = serde_json::json!({"type": "json_object"});
        let out = apply_response_format(&msgs, Some(&rf));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].role, "system");
        assert!(out[0].content.as_str().unwrap().contains("valid JSON object"));
    }

    #[test]
    fn drain_utf8_buf_handles_split_multibyte_and_invalid_bytes() {
        let mut buf = Vec::new();
        // Split 2-byte Turkish character 'ş' (0xC5 0x9F) across two tokens.
        buf.extend_from_slice(&[b'a', 0xC5]);
        assert_eq!(drain_utf8_buf(&mut buf).as_deref(), Some("a"));
        assert_eq!(buf, vec![0xC5]);
        buf.push(0x9F);
        assert_eq!(drain_utf8_buf(&mut buf).as_deref(), Some("ş"));
        assert!(buf.is_empty());

        // Lone invalid continuation byte must not freeze subsequent valid text.
        buf.extend_from_slice(&[0xFF, b'o', b'k']);
        assert_eq!(drain_utf8_buf(&mut buf).as_deref(), Some("\u{FFFD}ok"));
        assert!(buf.is_empty());
    }

    #[test]
    fn detect_repetition_loop_catches_periodic_loops_without_false_positives() {
        let mut seq = vec![1, 2, 3, 4, 5];
        assert!(!detect_repetition_loop(&seq, 1, 64, 4));
        // 3 repeats of a 6-token phrase is not yet 4 repeats.
        let phrase = [10, 11, 12, 13, 14, 15];
        for _ in 0..3 {
            seq.extend_from_slice(&phrase);
        }
        assert!(!detect_repetition_loop(&seq, 5, 64, 4));
        // 4th consecutive repeat triggers detection.
        seq.extend_from_slice(&phrase);
        assert!(detect_repetition_loop(&seq, 5, 64, 4));
        // Single-token stutter (8x) triggers short-period detector.
        let stutter = vec![42; 8];
        assert!(detect_repetition_loop(&stutter, 1, 4, 8));
    }

    #[test]
    fn detect_ngram_repetition_catches_alternating_paragraph_loops() {
        let a: Vec<i32> = (100..112).collect();
        let b: Vec<i32> = (200..208).collect();
        let c: Vec<i32> = (300..308).collect();
        // A B A C A: only 3 occurrences of A -> not yet 4.
        let mut seq = Vec::new();
        seq.extend_from_slice(&a);
        seq.extend_from_slice(&b);
        seq.extend_from_slice(&a);
        seq.extend_from_slice(&c);
        seq.extend_from_slice(&a);
        assert!(!detect_repetition_loop(&seq, 5, 64, 4));
        assert!(!detect_ngram_repetition(&seq, 12, 512, 4));
        // A B A C A B A: 4th non-consecutive occurrence of A triggers detection.
        seq.extend_from_slice(&b);
        seq.extend_from_slice(&a);
        assert!(!detect_repetition_loop(&seq, 5, 64, 4));
        assert!(detect_ngram_repetition(&seq, 12, 512, 4));
    }

    #[test]
    fn apply_presence_penalty_penalizes_each_seen_token_once() {
        let mut logits = vec![1.0, 5.0, 4.5, 2.0];
        // Token 1 appears 3 times in history, but presence_penalty subtracts once.
        apply_presence_penalty(&mut logits, &[1, 1, 1, 3], 1.0);
        assert!((logits[1] - 4.0).abs() < 1e-6);
        assert!((logits[2] - 4.5).abs() < 1e-6);
        assert!((logits[3] - 1.0).abs() < 1e-6);
        assert_eq!(sample_from_logits_slice(&logits, 0.0, 1.0, 0.5), 2);
    }

    #[test]
    fn sampling_defaults_honor_generation_config_and_explicit_greedy() {
        let defaults = SamplingDefaults {
            temperature: 1.0,
            top_p: 0.95,
            top_k: Some(20),
            presence_penalty: 0.0,
        };
        let mut req = ChatCompletionRequest {
            model: None,
            messages: vec![],
            stream: false,
            max_tokens: None,
            max_completion_tokens: None,
            temperature: None,
            top_p: None,
            top_k: None,
            presence_penalty: None,
            stop: None,
            response_format: None,
            tools: None,
            reasoning_effort: None,
            enable_thinking: None,
            chat_template_kwargs: None,
        };
        // Omitted temperature uses generation_config defaults + 0.5 presence_penalty when thinking.
        let (t, p, k, pen) = defaults.resolve(&req, true);
        assert!((t - 1.0).abs() < 1e-6);
        assert!((p - 0.95).abs() < 1e-6);
        assert_eq!(k, Some(20));
        assert!((pen - 0.5).abs() < 1e-6);
        // Non-thinking without configured penalty stays 0.0.
        let (_, _, _, pen_no_think) = defaults.resolve(&req, false);
        assert_eq!(pen_no_think, 0.0);
        // Explicit temperature=0.0 stays pure greedy (0.0 penalty) so MTP & deterministic tests hold.
        req.temperature = Some(0.0);
        let (t0, p0, k0, pen0) = defaults.resolve(&req, true);
        assert_eq!(t0, 0.0);
        assert_eq!(p0, 1.0);
        assert_eq!(k0, None);
        assert_eq!(pen0, 0.0);
    }
}
