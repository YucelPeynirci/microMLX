//! Per-layer KV / GatedDeltaNet / PLE state cache + RAM & bounded SSD prefix cache.

use crate::mlx::{Array, Dtype};
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// Pre-allocation step size along the sequence axis for KV and QSA indexer caches,
/// avoiding O(N^2) full-tensor copies on every single decode token.
const KV_STEP: i32 = 256;

/// Full-attention KV cache for one layer (plus QSA indexer keys/block_keys).
#[derive(Clone)]
pub struct AttentionCache {
    pub keys: Option<Array>,
    pub values: Option<Array>,
    pub idx_keys: Option<Array>,
    pub idx_values: Option<Array>,
    pub offset: i32,
    pub idx_offset: i32,
}

impl AttentionCache {
    pub fn new() -> Self {
        Self {
            keys: None,
            values: None,
            idx_keys: None,
            idx_values: None,
            offset: 0,
            idx_offset: 0,
        }
    }

    /// Append `k, v: [B, H_kv, S, D]` into pre-allocated step buffers and return
    /// exact views `[B, H_kv, offset, D]` without per-token full-history concatenation.
    pub fn update_kv(&mut self, k: &Array, v: &Array) -> (Array, Array) {
        let b = k.dim(0);
        let h = k.dim(1);
        let s = k.dim(2);
        let d = k.dim(3);
        let prev = self.offset;
        let new_offset = prev + s;

        let need_alloc = match &self.keys {
            Some(pk) => new_offset > pk.dim(2),
            None => true,
        };
        if need_alloc {
            let n_steps = (KV_STEP + s - 1) / KV_STEP;
            let grow = n_steps * KV_STEP;
            let k_pad = Array::zeros(&[b, h, grow, d], k.dtype());
            let v_pad = Array::zeros(&[b, h, grow, d], v.dtype());
            match (&self.keys, &self.values) {
                (Some(pk), Some(pv)) => {
                    let cur_k = if prev < pk.dim(2) {
                        pk.slice(&[0, 0, 0, 0], &[b, h, prev, d])
                    } else {
                        pk.clone()
                    };
                    let cur_v = if prev < pv.dim(2) {
                        pv.slice(&[0, 0, 0, 0], &[b, h, prev, d])
                    } else {
                        pv.clone()
                    };
                    self.keys = Some(Array::concatenate(&[&cur_k, &k_pad], 2));
                    self.values = Some(Array::concatenate(&[&cur_v, &v_pad], 2));
                }
                _ => {
                    self.keys = Some(k_pad);
                    self.values = Some(v_pad);
                }
            }
        }

        let start = [0, 0, prev, 0];
        let stop = [b, h, new_offset, d];
        let updated_k = self.keys.as_ref().unwrap().slice_update(k, &start, &stop);
        let updated_v = self.values.as_ref().unwrap().slice_update(v, &start, &stop);
        self.offset = new_offset;
        self.keys = Some(updated_k.clone());
        self.values = Some(updated_v.clone());

        (
            updated_k.slice(&[0, 0, 0, 0], &[b, h, new_offset, d]),
            updated_v.slice(&[0, 0, 0, 0], &[b, h, new_offset, d]),
        )
    }

    /// Append `raw_k: [B, S, D]` into the pre-allocated QSA `idx_keys` buffer and return `[B, kv_len, D]`.
    pub fn update_idx_keys(&mut self, raw_k: &Array) -> Array {
        let b = raw_k.dim(0);
        let s = raw_k.dim(1);
        let d = raw_k.dim(2);
        let prev = self.idx_offset;
        let new_len = prev + s;

        let need_alloc = match &self.idx_keys {
            Some(pk) => new_len > pk.dim(1),
            None => true,
        };
        if need_alloc {
            let grow = ((KV_STEP + s - 1) / KV_STEP) * KV_STEP;
            let pad = Array::zeros(&[b, grow, d], raw_k.dtype());
            self.idx_keys = Some(match &self.idx_keys {
                Some(pk) => {
                    let cur = if prev < pk.dim(1) {
                        pk.slice(&[0, 0, 0], &[b, prev, d])
                    } else {
                        pk.clone()
                    };
                    Array::concatenate(&[&cur, &pad], 1)
                }
                None => pad,
            });
        }

        let updated = self
            .idx_keys
            .as_ref()
            .unwrap()
            .slice_update(raw_k, &[0, prev, 0], &[b, new_len, d]);
        self.idx_keys = Some(updated.clone());
        updated.slice(&[0, 0, 0], &[b, new_len, d])
    }

    /// Append `block_keys_new: [B, S, D]` into the pre-allocated QSA `idx_values` buffer,
    /// advance `idx_offset`, and return `[B, kv_len, D]`.
    pub fn update_idx_values(&mut self, block_keys_new: &Array) -> Array {
        let b = block_keys_new.dim(0);
        let s = block_keys_new.dim(1);
        let d = block_keys_new.dim(2);
        let prev = self.idx_offset;
        let new_len = prev + s;

        let need_alloc = match &self.idx_values {
            Some(pv) => new_len > pv.dim(1),
            None => true,
        };
        if need_alloc {
            let grow = ((KV_STEP + s - 1) / KV_STEP) * KV_STEP;
            let pad = Array::zeros(&[b, grow, d], block_keys_new.dtype());
            self.idx_values = Some(match &self.idx_values {
                Some(pv) => {
                    let cur = if prev < pv.dim(1) {
                        pv.slice(&[0, 0, 0], &[b, prev, d])
                    } else {
                        pv.clone()
                    };
                    Array::concatenate(&[&cur, &pad], 1)
                }
                None => pad,
            });
        }

        let updated = self.idx_values.as_ref().unwrap().slice_update(
            block_keys_new,
            &[0, prev, 0],
            &[b, new_len, d],
        );
        self.idx_offset = new_len;
        self.idx_values = Some(updated.clone());
        updated.slice(&[0, 0, 0], &[b, new_len, d])
    }

    /// Return a clone whose backing buffers are sliced to exact `offset` / `idx_offset`
    /// so RAM prefix snapshots and SSD `.kv` files do not store wasted step padding.
    pub fn trimmed_clone(&self) -> Self {
        let trim_4d = |opt: &Option<Array>, len: i32| -> Option<Array> {
            opt.as_ref().map(|a| {
                if a.dim(2) > len {
                    a.slice(&[0, 0, 0, 0], &[a.dim(0), a.dim(1), len, a.dim(3)])
                } else {
                    a.clone()
                }
            })
        };
        let trim_3d = |opt: &Option<Array>, len: i32| -> Option<Array> {
            opt.as_ref().map(|a| {
                if a.dim(1) > len {
                    a.slice(&[0, 0, 0], &[a.dim(0), len, a.dim(2)])
                } else {
                    a.clone()
                }
            })
        };
        Self {
            keys: trim_4d(&self.keys, self.offset),
            values: trim_4d(&self.values, self.offset),
            idx_keys: trim_3d(&self.idx_keys, self.idx_offset),
            idx_values: trim_3d(&self.idx_values, self.idx_offset),
            offset: self.offset,
            idx_offset: self.idx_offset,
        }
    }
}

/// Linear-attention (GatedDeltaNet) + optional PLE state for one layer.
#[derive(Clone)]
pub struct LinearCache {
    pub conv_state: Option<Array>,
    pub ssm_state: Option<Array>,
    pub ple_conv_state: Option<Array>,
    pub ple_ngram_prev: Option<Array>,
    pub ple_ngram_prev_cpu: Option<Vec<i32>>,
}

impl LinearCache {
    pub fn new() -> Self {
        Self {
            conv_state: None,
            ssm_state: None,
            ple_conv_state: None,
            ple_ngram_prev: None,
            ple_ngram_prev_cpu: None,
        }
    }
}

#[derive(Clone)]
pub enum LayerCache {
    Full(AttentionCache),
    Linear(LinearCache),
}

/// Full model inference state across all layers for one conversation sequence.
#[derive(Clone)]
pub struct ModelCache {
    pub layers: Vec<LayerCache>,
    pub tokens: Vec<i32>,
    /// Offset delta for 1D decode RoPE after a 3D M-RoPE multimodal prefill (`max_3d_pos + 1 - seq_len`).
    pub rope_delta: i32,
}

impl ModelCache {
    pub fn new(layer_is_full: &[bool]) -> Self {
        let layers = layer_is_full
            .iter()
            .map(|&is_full| {
                if is_full {
                    LayerCache::Full(AttentionCache::new())
                } else {
                    LayerCache::Linear(LinearCache::new())
                }
            })
            .collect();
        Self {
            layers,
            tokens: Vec::new(),
            rope_delta: 0,
        }
    }

    pub fn seq_len(&self) -> usize {
        self.tokens.len()
    }

    /// Clone with full-attention step buffers sliced to exact `offset` / `idx_offset`.
    pub fn trimmed_clone(&self) -> Self {
        let layers = self
            .layers
            .iter()
            .map(|l| match l {
                LayerCache::Full(c) => LayerCache::Full(c.trimmed_clone()),
                LayerCache::Linear(c) => LayerCache::Linear(c.clone()),
            })
            .collect();
        Self {
            layers,
            tokens: self.tokens.clone(),
            rope_delta: self.rope_delta,
        }
    }

    pub fn eval_all(&self) {
        let mut refs: Vec<&Array> = Vec::new();
        for l in &self.layers {
            match l {
                LayerCache::Full(c) => {
                    if let Some(a) = &c.keys { refs.push(a); }
                    if let Some(a) = &c.values { refs.push(a); }
                    if let Some(a) = &c.idx_keys { refs.push(a); }
                    if let Some(a) = &c.idx_values { refs.push(a); }
                }
                LayerCache::Linear(c) => {
                    if let Some(a) = &c.conv_state { refs.push(a); }
                    if let Some(a) = &c.ssm_state { refs.push(a); }
                    if let Some(a) = &c.ple_conv_state { refs.push(a); }
                    if let Some(a) = &c.ple_ngram_prev { refs.push(a); }
                }
            }
        }
        if !refs.is_empty() {
            Array::eval_many(&refs);
        }
    }
}

/// RAM + bounded SSD prefix cache (stores reusable prompt-prefix snapshots under `chunks/`).
pub struct PrefixCache {
    ram: VecDeque<ModelCache>,
    /// Shared system-prompt + tools prefixes reused across tabs/sessions (never evicted by
    /// conversation-level prefix deduplication).
    system_prefixes: VecDeque<ModelCache>,
    max_ram_entries: usize,
    max_system_entries: usize,
    ssd_dir: Option<PathBuf>,
    ssd_max_bytes: u64,
}

impl PrefixCache {
    pub fn new(ssd_cache_dir: Option<PathBuf>, ssd_max_gb: u64) -> Self {
        let ssd_dir = ssd_cache_dir.map(|d| d.join("chunks"));
        if let Some(ref dir) = ssd_dir {
            let _ = fs::create_dir_all(dir);
        }
        Self {
            ram: VecDeque::new(),
            system_prefixes: VecDeque::new(),
            max_ram_entries: 4,
            max_system_entries: 4,
            ssd_dir,
            ssd_max_bytes: ssd_max_gb.saturating_mul(1024 * 1024 * 1024),
        }
    }

    /// Clear all in-memory prefix snapshots (called under Hard memory pressure or idle unload).
    pub fn evict_ram(&mut self) {
        self.ram.clear();
        self.system_prefixes.clear();
    }

    /// Evict older/secondary RAM prefix snapshots while keeping the single most recent
    /// active conversation prefix warm (called under Soft pressure so a brief pressure
    /// blip does not force multi-minute cold re-prefills).
    pub fn trim_ram_to_latest(&mut self) {
        while self.ram.len() > 1 {
            self.ram.pop_back();
        }
        while self.system_prefixes.len() > 1 {
            self.system_prefixes.pop_back();
        }
    }

    /// Store a shared system-prompt + tools prefix in RAM so new sessions and concurrent
    /// folder tabs skip re-prefilling it.
    pub fn insert_system_prefix(&mut self, cache: ModelCache) {
        if cache.tokens.is_empty() {
            return;
        }
        self.system_prefixes.retain(|e| e.tokens != cache.tokens);
        self.system_prefixes.push_front(cache);
        while self.system_prefixes.len() > self.max_system_entries {
            self.system_prefixes.pop_back();
        }
    }

    pub fn has_system_prefix(&self, tokens: &[i32]) -> bool {
        self.system_prefixes.iter().any(|e| e.tokens == tokens)
    }

    /// Persist the most recently inserted shared system prefix to SSD so new sessions stay fast across restarts.
    pub fn persist_system_prefix_to_ssd(&self) {
        if let Some(sys) = self.system_prefixes.front() {
            self.persist_to_ssd(sys);
        }
    }

    /// Find an exact prefix match in RAM (or on SSD) where `cached.tokens` is a strict prefix
    /// of `prompt_tokens` (leaving at least 1 token to process for logits).
    pub fn lookup(&mut self, prompt_tokens: &[i32]) -> Option<ModelCache> {
        if prompt_tokens.len() < 2 {
            return None;
        }
        // Check RAM first (longest matching prefix across conversation entries and system prefixes).
        let mut best: Option<&ModelCache> = None;
        let mut best_len = 0usize;
        for sys in &self.system_prefixes {
            let n = sys.tokens.len();
            if n > best_len && n < prompt_tokens.len() && prompt_tokens[..n] == sys.tokens[..] {
                best_len = n;
                best = Some(sys);
            }
        }
        for entry in &self.ram {
            let n = entry.tokens.len();
            if n > best_len && n < prompt_tokens.len() && prompt_tokens[..n] == entry.tokens[..] {
                best_len = n;
                best = Some(entry);
            }
        }
        if let Some(hit) = best {
            return Some(hit.clone());
        }

        // Check SSD cache for exact prefix boundary hashes.
        if let Some(ref dir) = self.ssd_dir {
            if self.ssd_max_bytes > 0 {
                if let Some(hit) = load_best_ssd_prefix(dir, prompt_tokens) {
                    return Some(hit);
                }
            }
        }
        None
    }

    /// Store a prefix snapshot in RAM and optionally persist to SSD.
    #[allow(dead_code)]
    pub fn insert(&mut self, cache: ModelCache) {
        self.insert_with_policy(cache, true);
    }

    /// Store a prefix snapshot in RAM, persisting to SSD only when `persist_ssd` is true.
    pub fn insert_with_policy(&mut self, cache: ModelCache, persist_ssd: bool) {
        if cache.tokens.is_empty() {
            return;
        }
        // Deduplicate exact matches AND replace superseded shorter prefixes of the same
        // growing conversation so RAM never holds multiple dead copies of one chat.
        self.ram.retain(|e| {
            e.tokens != cache.tokens
                && !(cache.tokens.len() > e.tokens.len() && cache.tokens.starts_with(&e.tokens))
        });
        if persist_ssd {
            self.persist_to_ssd(&cache);
        }
        self.ram.push_front(cache);
        while self.ram.len() > self.max_ram_entries {
            self.ram.pop_back();
        }
    }

    /// Persist the most recently inserted RAM snapshot to SSD (avoids cloning during decode).
    pub fn persist_latest_to_ssd(&self) {
        if let Some(latest) = self.ram.front() {
            self.persist_to_ssd(latest);
        }
    }

    /// Persist a snapshot to SSD if configured and long enough.
    pub fn persist_to_ssd(&self, cache: &ModelCache) {
        if let Some(ref dir) = self.ssd_dir {
            if self.ssd_max_bytes > 0 && cache.tokens.len() >= 32 {
                let _ = save_ssd_prefix(dir, cache, self.ssd_max_bytes);
            }
        }
    }
}

fn fnv1a_tokens(tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn write_opt_arr(w: &mut impl Write, arr: Option<&Array>) -> io::Result<()> {
    match arr {
        None => w.write_all(&[0u8]),
        Some(a) => {
            w.write_all(&[1u8])?;
            let shape = a.shape();
            w.write_all(&[a.dtype() as u8, shape.len() as u8])?;
            for d in shape {
                w.write_all(&d.to_le_bytes())?;
            }
            let bytes = a.to_bytes();
            w.write_all(&(bytes.len() as u64).to_le_bytes())?;
            w.write_all(&bytes)
        }
    }
}

fn read_opt_arr(r: &mut impl Read) -> io::Result<Option<Array>> {
    let mut tag = [0u8; 1];
    r.read_exact(&mut tag)?;
    if tag[0] == 0 {
        return Ok(None);
    }
    let mut meta = [0u8; 2];
    r.read_exact(&mut meta)?;
    let dtype = Dtype::from_i32(meta[0] as i32);
    let ndim = meta[1] as usize;
    let mut shape = Vec::with_capacity(ndim);
    for _ in 0..ndim {
        let mut d = [0u8; 4];
        r.read_exact(&mut d)?;
        shape.push(i32::from_le_bytes(d));
    }
    let mut nbuf = [0u8; 8];
    r.read_exact(&mut nbuf)?;
    let nbytes = u64::from_le_bytes(nbuf) as usize;
    let mut data = vec![0u8; nbytes];
    r.read_exact(&mut data)?;
    Ok(Some(Array::from_bytes(&data, &shape, dtype)))
}

const SSD_MAGIC: &[u8; 8] = b"MMLXKV01";

fn save_ssd_prefix(dir: &Path, cache: &ModelCache, max_bytes: u64) -> io::Result<()> {
    let hash = fnv1a_tokens(&cache.tokens);
    let path = dir.join(format!("{:016x}_{}.kv", hash, cache.tokens.len()));
    if path.exists() {
        return Ok(());
    }
    let tmp = dir.join(format!("{:016x}_{}.tmp", hash, cache.tokens.len()));
    let mut f = io::BufWriter::new(File::create(&tmp)?);
    f.write_all(SSD_MAGIC)?;
    f.write_all(&(cache.tokens.len() as u64).to_le_bytes())?;
    for &t in &cache.tokens {
        f.write_all(&t.to_le_bytes())?;
    }
    f.write_all(&(cache.layers.len() as u32).to_le_bytes())?;
    for l in &cache.layers {
        match l {
            LayerCache::Full(c) => {
                f.write_all(&[1u8])?;
                f.write_all(&c.offset.to_le_bytes())?;
                write_opt_arr(&mut f, c.keys.as_ref())?;
                write_opt_arr(&mut f, c.values.as_ref())?;
                write_opt_arr(&mut f, c.idx_keys.as_ref())?;
                write_opt_arr(&mut f, c.idx_values.as_ref())?;
            }
            LayerCache::Linear(c) => {
                f.write_all(&[2u8])?;
                write_opt_arr(&mut f, c.conv_state.as_ref())?;
                write_opt_arr(&mut f, c.ssm_state.as_ref())?;
                write_opt_arr(&mut f, c.ple_conv_state.as_ref())?;
                write_opt_arr(&mut f, c.ple_ngram_prev.as_ref())?;
            }
        }
    }
    f.flush()?;
    drop(f);
    fs::rename(&tmp, &path)?;
    enforce_ssd_limit(dir, max_bytes);
    Ok(())
}

fn load_best_ssd_prefix(dir: &Path, prompt_tokens: &[i32]) -> Option<ModelCache> {
    let entries = fs::read_dir(dir).ok()?;
    let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".kv") {
            continue;
        }
        let stem = name.trim_end_matches(".kv");
        let mut parts = stem.split('_');
        let (Some(hex_h), Some(len_s)) = (parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(file_hash), Ok(len)) = (u64::from_str_radix(hex_h, 16), len_s.parse::<usize>()) else {
            continue;
        };
        if len > 0 && len < prompt_tokens.len() && fnv1a_tokens(&prompt_tokens[..len]) == file_hash {
            candidates.push((len, e.path()));
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, path) in candidates {
        if let Ok(cache) = read_ssd_file(&path, prompt_tokens) {
            return Some(cache);
        }
    }
    None
}

fn read_ssd_file(path: &Path, prompt_tokens: &[i32]) -> io::Result<ModelCache> {
    let mut f = io::BufReader::new(File::open(path)?);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != SSD_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad magic"));
    }
    let mut tlen_b = [0u8; 8];
    f.read_exact(&mut tlen_b)?;
    let tlen = u64::from_le_bytes(tlen_b) as usize;
    if tlen >= prompt_tokens.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "prefix too long"));
    }
    let mut tokens = Vec::with_capacity(tlen);
    for _ in 0..tlen {
        let mut tb = [0u8; 4];
        f.read_exact(&mut tb)?;
        tokens.push(i32::from_le_bytes(tb));
    }
    if prompt_tokens[..tlen] != tokens[..] {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "hash collision"));
    }
    let mut nlayers_b = [0u8; 4];
    f.read_exact(&mut nlayers_b)?;
    let nlayers = u32::from_le_bytes(nlayers_b) as usize;
    let mut layers = Vec::with_capacity(nlayers);
    for _ in 0..nlayers {
        let mut kind = [0u8; 1];
        f.read_exact(&mut kind)?;
        if kind[0] == 1 {
            let mut off_b = [0u8; 4];
            f.read_exact(&mut off_b)?;
            let offset = i32::from_le_bytes(off_b);
            let keys = read_opt_arr(&mut f)?;
            let values = read_opt_arr(&mut f)?;
            let idx_keys = read_opt_arr(&mut f)?;
            let idx_values = read_opt_arr(&mut f)?;
            let idx_offset = idx_keys.as_ref().map_or(0, |a| a.dim(1));
            layers.push(LayerCache::Full(AttentionCache {
                keys,
                values,
                idx_keys,
                idx_values,
                offset,
                idx_offset,
            }));
        } else {
            let conv_state = read_opt_arr(&mut f)?;
            let ssm_state = read_opt_arr(&mut f)?;
            let ple_conv_state = read_opt_arr(&mut f)?;
            let ple_ngram_prev = read_opt_arr(&mut f)?;
            let ple_ngram_prev_cpu = ple_ngram_prev.as_ref().map(|a| a.to_vec_i32());
            layers.push(LayerCache::Linear(LinearCache {
                conv_state,
                ssm_state,
                ple_conv_state,
                ple_ngram_prev,
                ple_ngram_prev_cpu,
            }));
        }
    }
    Ok(ModelCache { layers, tokens, rope_delta: 0 })
}

fn enforce_ssd_limit(dir: &Path, max_bytes: u64) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let mut total: u64 = 0;
    for e in entries.flatten() {
        let Ok(meta) = e.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        let len = meta.len();
        let mtime = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        total += len;
        files.push((mtime, len, e.path()));
    }
    if total <= max_bytes {
        return;
    }
    files.sort_by_key(|(t, _, _)| *t);
    for (_, len, path) in files {
        if total <= max_bytes {
            break;
        }
        if fs::remove_file(path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_dummy_cache(tokens: Vec<i32>) -> ModelCache {
        let mut mc = ModelCache::new(&[false, true]);
        if let LayerCache::Linear(ref mut lc) = mc.layers[0] {
            lc.conv_state = Some(Array::from_i32_slice(&[1, 2, 3, 4], &[1, 2, 2]));
            lc.ssm_state = Some(Array::ones(&[1, 2, 2], Dtype::F32));
        }
        if let LayerCache::Full(ref mut fc) = mc.layers[1] {
            let k = Array::ones(&[1, 1, tokens.len() as i32, 4], Dtype::F32);
            let v = Array::zeros(&[1, 1, tokens.len() as i32, 4], Dtype::F32);
            fc.update_kv(&k, &v);
        }
        mc.tokens = tokens;
        mc
    }

    #[test]
    fn ram_and_ssd_prefix_cache_roundtrip_and_corruption_resilience() {
        let dir = std::env::temp_dir().join(format!("mmlx_kv_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut pc = PrefixCache::new(Some(dir.clone()), 1);

        let prefix: Vec<i32> = (1..=40).collect();
        pc.insert(make_dummy_cache(prefix.clone()));

        let mut query = prefix.clone();
        query.extend_from_slice(&[99, 100]);

        // RAM hit
        let hit_ram = pc.lookup(&query).expect("RAM prefix hit");
        assert_eq!(hit_ram.seq_len(), 40);

        // Exact-length query must NOT match (need >= 1 token left for logits)
        assert!(pc.lookup(&prefix).is_none());

        // Evict RAM -> must still hit via SSD chunks/*.kv
        pc.evict_ram();
        let hit_ssd = pc.lookup(&query).expect("SSD prefix hit");
        assert_eq!(hit_ssd.seq_len(), 40);
        if let LayerCache::Full(ref fc) = hit_ssd.layers[1] {
            assert_eq!(fc.offset, 40);
            assert!(fc.keys.is_some());
        } else {
            panic!("expected full attention layer");
        }

        // Corrupt the .kv file -> lookup must fail gracefully without panicking
        for e in fs::read_dir(dir.join("chunks")).unwrap().flatten() {
            fs::write(e.path(), b"CORRUPT").unwrap();
        }
        assert!(pc.lookup(&query).is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ssd_limit_evicts_oldest_files() {
        let dir = std::env::temp_dir().join(format!("mmlx_kv_evict_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let p1 = dir.join("a.kv");
        let p2 = dir.join("b.kv");
        fs::write(&p1, vec![1u8; 200]).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        fs::write(&p2, vec![2u8; 200]).unwrap();
        enforce_ssd_limit(&dir, 250);
        assert!(!p1.exists());
        assert!(p2.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ram_only_insert_skips_ssd_until_explicit_persist() {
        let dir = std::env::temp_dir().join(format!("mmlx_kv_ram_only_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut pc = PrefixCache::new(Some(dir.clone()), 1);

        let prefix: Vec<i32> = (1..=48).collect();
        let cache = make_dummy_cache(prefix.clone());
        pc.insert_with_policy(cache.clone(), false);

        let mut query = prefix.clone();
        query.push(999);
        assert!(pc.lookup(&query).is_some());
        let ssd_count = fs::read_dir(dir.join("chunks"))
            .unwrap()
            .flatten()
            .count();
        assert_eq!(ssd_count, 0, "RAM-only insert must not write to SSD");

        pc.persist_to_ssd(&cache);
        let ssd_count_after = fs::read_dir(dir.join("chunks"))
            .unwrap()
            .flatten()
            .count();
        assert_eq!(ssd_count_after, 1, "explicit persist must write .kv file");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ram_prefix_cache_replaces_superseded_prefixes_of_same_chat() {
        let mut pc = PrefixCache::new(None, 0);
        let turn1: Vec<i32> = (1..=40).collect();
        let turn2: Vec<i32> = (1..=80).collect();
        let other_tab: Vec<i32> = (1000..=1040).collect();

        pc.insert_with_policy(make_dummy_cache(turn1), false);
        pc.insert_with_policy(make_dummy_cache(other_tab.clone()), false);
        pc.insert_with_policy(make_dummy_cache(turn2.clone()), false);

        assert_eq!(pc.ram.len(), 2, "superseded turn1 prefix should be replaced in RAM");
        let mut q1 = turn2.clone();
        q1.push(999);
        assert_eq!(pc.lookup(&q1).unwrap().seq_len(), 80);
        let mut q2 = other_tab.clone();
        q2.push(9999);
        assert_eq!(pc.lookup(&q2).unwrap().seq_len(), 41);

        // Under Soft pressure, trim_ram_to_latest keeps the active conversation warm
        // while evicting stale secondary tabs.
        pc.trim_ram_to_latest();
        assert_eq!(pc.ram.len(), 1);
        assert_eq!(pc.lookup(&q1).unwrap().seq_len(), 80);
        assert!(pc.lookup(&q2).is_none());
    }

    #[test]
    fn system_prefix_survives_chat_dedup_and_accelerates_new_sessions() {
        let mut pc = PrefixCache::new(None, 0);
        let sys: Vec<i32> = (1..=30).collect();
        let mut session1 = sys.clone();
        session1.extend_from_slice(&[100, 101, 102, 103]);

        pc.insert_system_prefix(make_dummy_cache(sys.clone()));
        pc.insert_with_policy(make_dummy_cache(session1.clone()), false);
        pc.trim_ram_to_latest();

        // Continuing session 1 hits the longer conversation prefix.
        let mut q1 = session1.clone();
        q1.push(104);
        assert_eq!(pc.lookup(&q1).unwrap().seq_len(), 34);

        // Starting a brand-new session with a different user message hits the shared system prefix.
        let mut session2 = sys.clone();
        session2.extend_from_slice(&[200, 201, 202]);
        assert_eq!(pc.lookup(&session2).unwrap().seq_len(), 30);

        // Hard pressure / idle unload clears both.
        pc.evict_ram();
        assert!(pc.lookup(&session2).is_none());
    }

    #[test]
    fn step_preallocated_kv_and_idx_caches_grow_and_trim_cleanly() {
        let mut ac = AttentionCache::new();
        // Prefill 250 tokens, then decode 10 tokens crossing the 256-token step boundary.
        let k0 = Array::ones(&[1, 2, 250, 4], Dtype::F32);
        let v0 = Array::zeros(&[1, 2, 250, 4], Dtype::F32);
        let (ka, va) = ac.update_kv(&k0, &v0);
        assert_eq!(ka.shape(), vec![1, 2, 250, 4]);
        assert_eq!(va.shape(), vec![1, 2, 250, 4]);
        assert_eq!(ac.keys.as_ref().unwrap().dim(2), KV_STEP);

        let rk0 = Array::ones(&[1, 250, 4], Dtype::F32);
        let bk0 = Array::zeros(&[1, 250, 4], Dtype::F32);
        assert_eq!(ac.update_idx_keys(&rk0).shape(), vec![1, 250, 4]);
        assert_eq!(ac.update_idx_values(&bk0).shape(), vec![1, 250, 4]);

        for step in 1..=10 {
            let k1 = Array::ones(&[1, 2, 1, 4], Dtype::F32);
            let v1 = Array::zeros(&[1, 2, 1, 4], Dtype::F32);
            let (k_cur, _) = ac.update_kv(&k1, &v1);
            assert_eq!(k_cur.dim(2), 250 + step);
            let rk1 = Array::ones(&[1, 1, 4], Dtype::F32);
            let bk1 = Array::zeros(&[1, 1, 4], Dtype::F32);
            assert_eq!(ac.update_idx_keys(&rk1).dim(1), 250 + step);
            assert_eq!(ac.update_idx_values(&bk1).dim(1), 250 + step);
        }
        assert_eq!(ac.offset, 260);
        assert_eq!(ac.idx_offset, 260);
        assert_eq!(ac.keys.as_ref().unwrap().dim(2), KV_STEP * 2);

        let trimmed = ac.trimmed_clone();
        assert_eq!(trimmed.keys.as_ref().unwrap().dim(2), 260);
        assert_eq!(trimmed.values.as_ref().unwrap().dim(2), 260);
        assert_eq!(trimmed.idx_keys.as_ref().unwrap().dim(1), 260);
        assert_eq!(trimmed.idx_values.as_ref().unwrap().dim(1), 260);
    }
}
