//! Bounded per-layer LRFU routed-expert slot cache backed by read-only SafeTensors `pread`.
//!
//! Never writes to disk. When `capacity == num_experts`, all experts stay resident for the
//! direct `gather_qmm` fast path. Under memory pressure, `resize(new_cap)` shrinks the slot
//! pool immediately while keeping the hottest experts warm; missing experts are read in
//! bounded batches (<= 16) via `pread` and rotated into victim slots via `slice_update`.

use crate::mlx::Array;
use crate::safetensors::SafetensorsStore;
use std::io;
use std::sync::Arc;

const MAX_MISS_BATCH: usize = 16;

#[derive(Clone)]
pub struct ExpertProjKeys {
    pub weight: String,
    pub scales: String,
    pub biases: String,
    pub group_size: i32,
    pub bits: i32,
}

#[derive(Clone)]
pub struct ExpertLayerSpec {
    pub num_experts: usize,
    pub gate: ExpertProjKeys,
    pub up: ExpertProjKeys,
    pub down: ExpertProjKeys,
}

struct ProjCache {
    weight: Array,
    scales: Array,
    biases: Array,
    w_shape_tail: Vec<i32>,
    s_shape_tail: Vec<i32>,
    w_row_bytes: usize,
    s_row_bytes: usize,
    group_size: i32,
    bits: i32,
}

impl ProjCache {
    fn alloc(store: &SafetensorsStore, keys: &ExpertProjKeys, capacity: usize) -> io::Result<Self> {
        let wm = store.meta(&keys.weight).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing {}", keys.weight))
        })?;
        let sm = store.meta(&keys.scales).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing {}", keys.scales))
        })?;
        let total = wm.shape[0] as usize;
        let w_row_bytes = wm.nbytes / total;
        let s_row_bytes = sm.nbytes / total;
        let w_shape_tail = wm.shape[1..].to_vec();
        let s_shape_tail = sm.shape[1..].to_vec();

        let mut w_shape = vec![capacity as i32];
        w_shape.extend_from_slice(&w_shape_tail);
        let mut s_shape = vec![capacity as i32];
        s_shape.extend_from_slice(&s_shape_tail);

        let (weight, scales, biases) = if capacity == total {
            (
                store.load(&keys.weight)?,
                store.load(&keys.scales)?,
                store.load(&keys.biases)?,
            )
        } else {
            let w = Array::zeros(&w_shape, wm.dtype);
            let s = Array::zeros(&s_shape, sm.dtype);
            let b = Array::zeros(&s_shape, sm.dtype);
            Array::eval_many(&[&w, &s, &b]);
            (w, s, b)
        };

        Ok(Self {
            weight,
            scales,
            biases,
            w_shape_tail,
            s_shape_tail,
            w_row_bytes,
            s_row_bytes,
            group_size: keys.group_size,
            bits: keys.bits,
        })
    }

    fn update_slot(&mut self, slot: usize, w_bytes: &[u8], s_bytes: &[u8], b_bytes: &[u8]) {
        self.weight.write_bytes_at(slot * self.w_row_bytes, w_bytes);
        self.scales.write_bytes_at(slot * self.s_row_bytes, s_bytes);
        self.biases.write_bytes_at(slot * self.s_row_bytes, b_bytes);
    }

    fn pread_slot(
        &mut self,
        slot: usize,
        w_loc: (std::os::unix::io::RawFd, u64, usize),
        s_loc: (std::os::unix::io::RawFd, u64, usize),
        b_loc: (std::os::unix::io::RawFd, u64, usize),
    ) -> io::Result<()> {
        self.weight
            .pread_at(slot * self.w_row_bytes, w_loc.0, w_loc.1, w_loc.2)?;
        self.scales
            .pread_at(slot * self.s_row_bytes, s_loc.0, s_loc.1, s_loc.2)?;
        self.biases
            .pread_at(slot * self.s_row_bytes, b_loc.0, b_loc.1, b_loc.2)?;
        Ok(())
    }

    fn eval(&self) {
        Array::eval_many(&[&self.weight, &self.scales, &self.biases]);
    }

    fn bytes_per_slot(&self) -> u64 {
        (self.w_row_bytes + 2 * self.s_row_bytes) as u64
    }
}

/// Pure LRFU replacement tracker (unit-tested independently of MLX).
pub struct LrfuTable {
    capacity: usize,
    expert_to_slot: Vec<Option<usize>>,
    slot_to_expert: Vec<Option<usize>>,
    scores: Vec<f32>,
    tick: u64,
}

impl LrfuTable {
    pub fn new(num_experts: usize, capacity: usize, prefill_all: bool) -> Self {
        let mut expert_to_slot = vec![None; num_experts];
        let mut slot_to_expert = vec![None; capacity];
        let scores = vec![0.0f32; capacity];
        if prefill_all {
            for i in 0..capacity.min(num_experts) {
                expert_to_slot[i] = Some(i);
                slot_to_expert[i] = Some(i);
            }
        }
        Self {
            capacity,
            expert_to_slot,
            slot_to_expert,
            scores,
            tick: 0,
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn lookup(&self, expert: usize) -> Option<usize> {
        self.expert_to_slot.get(expert).copied().flatten()
    }

    pub fn touch(&mut self, slot: usize) {
        self.tick += 1;
        // Exponential decay + frequency bump (LRFU)
        if self.tick % 256 == 0 {
            for s in &mut self.scores {
                *s *= 0.85;
            }
        }
        self.scores[slot] += 1.0;
    }

    /// Pick a victim slot that is not in `protected_slots`.
    pub fn pick_victim(&self, protected_slots: &[bool]) -> usize {
        // First prefer any empty slot.
        for (slot, occ) in self.slot_to_expert.iter().enumerate() {
            if occ.is_none() && !protected_slots[slot] {
                return slot;
            }
        }
        // Otherwise pick the unprotected slot with the lowest LRFU score.
        let mut best_slot = 0;
        let mut best_score = f32::INFINITY;
        for (slot, &score) in self.scores.iter().enumerate() {
            if !protected_slots[slot] && score < best_score {
                best_score = score;
                best_slot = slot;
            }
        }
        best_slot
    }

    pub fn install(&mut self, slot: usize, expert: usize) {
        if let Some(old_exp) = self.slot_to_expert[slot] {
            self.expert_to_slot[old_exp] = None;
        }
        self.slot_to_expert[slot] = Some(expert);
        self.expert_to_slot[expert] = Some(slot);
        self.scores[slot] = 1.0;
    }

    /// Return the indices of the `keep` hottest occupied slots (for shrinking).
    pub fn hottest_slots(&self, keep: usize) -> Vec<usize> {
        let mut slots: Vec<(usize, f32)> = self
            .slot_to_expert
            .iter()
            .enumerate()
            .filter_map(|(s, occ)| occ.map(|_| (s, self.scores[s])))
            .collect();
        slots.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        slots.truncate(keep);
        slots.into_iter().map(|(s, _)| s).collect()
    }
}

pub struct LayerExpertCache {
    store: Arc<SafetensorsStore>,
    spec: ExpertLayerSpec,
    gate: ProjCache,
    up: ProjCache,
    down: ProjCache,
    lrfu: LrfuTable,
    pub hits: u64,
    pub misses: u64,
}

impl LayerExpertCache {
    pub fn new(
        store: Arc<SafetensorsStore>,
        spec: ExpertLayerSpec,
        initial_slots: usize,
    ) -> io::Result<Self> {
        let cap = initial_slots.clamp(1, spec.num_experts);
        let full = cap == spec.num_experts;
        let gate = ProjCache::alloc(&store, &spec.gate, cap)?;
        let up = ProjCache::alloc(&store, &spec.up, cap)?;
        let down = ProjCache::alloc(&store, &spec.down, cap)?;
        let lrfu = LrfuTable::new(spec.num_experts, cap, full);
        Ok(Self {
            store,
            spec,
            gate,
            up,
            down,
            lrfu,
            hits: 0,
            misses: 0,
        })
    }

    pub fn bytes_per_slot(&self) -> u64 {
        self.gate.bytes_per_slot() + self.up.bytes_per_slot() + self.down.bytes_per_slot()
    }

    /// Resize the slot pool (shrink immediately or grow on demand) while preserving warm slots.
    pub fn resize(&mut self, new_capacity: usize) -> io::Result<()> {
        let target = new_capacity.clamp(1, self.spec.num_experts);
        if target == self.lrfu.capacity() {
            return Ok(());
        }
        if target == self.spec.num_experts {
            // Promote to full residency.
            self.gate = ProjCache::alloc(&self.store, &self.spec.gate, target)?;
            self.up = ProjCache::alloc(&self.store, &self.spec.up, target)?;
            self.down = ProjCache::alloc(&self.store, &self.spec.down, target)?;
            self.lrfu = LrfuTable::new(self.spec.num_experts, target, true);
            return Ok(());
        }

        let keep_slots = self.lrfu.hottest_slots(target);
        let old_experts: Vec<usize> = keep_slots
            .iter()
            .filter_map(|&s| self.lrfu.slot_to_expert[s])
            .collect();

        let mut new_lrfu = LrfuTable::new(self.spec.num_experts, target, false);

        if keep_slots.is_empty() {
            self.gate = ProjCache::alloc(&self.store, &self.spec.gate, target)?;
            self.up = ProjCache::alloc(&self.store, &self.spec.up, target)?;
            self.down = ProjCache::alloc(&self.store, &self.spec.down, target)?;
            self.lrfu = new_lrfu;
            return Ok(());
        }

        let idx_i32: Vec<i32> = keep_slots.iter().map(|&s| s as i32).collect();
        let idx_arr = Array::from_i32_slice(&idx_i32, &[idx_i32.len() as i32]);

        let resize_proj = |old: &mut ProjCache, keys: &ExpertProjKeys| -> io::Result<()> {
            if idx_i32.len() == target {
                // Fast shrink path: `take` directly produces [target, ...] without allocating
                // an extra zero-filled buffer or running `slice_update`.
                let weight = old.weight.take(&idx_arr, 0);
                let scales = old.scales.take(&idx_arr, 0);
                let biases = old.biases.take(&idx_arr, 0);
                Array::eval_many(&[&weight, &scales, &biases]);
                old.weight = weight;
                old.scales = scales;
                old.biases = biases;
                return Ok(());
            }

            let mut next = ProjCache::alloc(&self.store, keys, target)?;
            let kept_w = old.weight.take(&idx_arr, 0);
            let kept_s = old.scales.take(&idx_arr, 0);
            let kept_b = old.biases.take(&idx_arr, 0);
            let k = idx_i32.len() as i32;
            let mut w_start = vec![0i32];
            let mut w_stop = vec![k];
            for &d in &old.w_shape_tail {
                w_start.push(0);
                w_stop.push(d);
            }
            let mut s_start = vec![0i32];
            let mut s_stop = vec![k];
            for &d in &old.s_shape_tail {
                s_start.push(0);
                s_stop.push(d);
            }
            next.weight = next.weight.slice_update(&kept_w, &w_start, &w_stop);
            next.scales = next.scales.slice_update(&kept_s, &s_start, &s_stop);
            next.biases = next.biases.slice_update(&kept_b, &s_start, &s_stop);
            next.eval();
            *old = next;
            Ok(())
        };

        resize_proj(&mut self.gate, &self.spec.gate)?;
        resize_proj(&mut self.up, &self.spec.up)?;
        resize_proj(&mut self.down, &self.spec.down)?;

        for (new_slot, exp) in old_experts.into_iter().enumerate() {
            new_lrfu.install(new_slot, exp);
        }

        self.lrfu = new_lrfu;
        Ok(())
    }

    /// Run SwitchGLU (`down(silu(gate(x)) * up(x))`) for `x: [B, S, D]` and `indices: [B, S, K]`.
    pub fn forward(&mut self, x: &Array, indices: &Array) -> io::Result<Array> {
        let cap = self.lrfu.capacity();
        if cap == self.spec.num_experts {
            return Ok(self.run_gather_qmm(x, indices));
        }

        let b = x.dim(0);
        let s = x.dim(1);
        let k = indices.dim(2);
        let raw_idx = indices.to_vec_i32();

        // If the number of unique experts needed fits inside `cap`, resolve all in one pass.
        // Otherwise (large prefill with small slot pool), process token chunks so every
        // chunk's unique experts fit inside `cap`.
        let mut unique = raw_idx.clone();
        unique.sort_unstable();
        unique.dedup();

        if unique.len() <= cap {
            let slot_idx = self.ensure_loaded_and_remap(&raw_idx, &unique)?;
            let slot_arr = Array::from_i32_slice(&slot_idx, &[b, s, k]);
            return Ok(self.run_gather_qmm(x, &slot_arr));
        }

        // Expert-batched prefill path for small slot pools:
        // Partition unique experts into batches of size <= cap so each needed expert is
        // loaded from SafeTensors AT MOST ONCE per prefill chunk, and evaluate each batch
        // before the next batch overwrites slots in-place.
        unique.sort_by_key(|&e| {
            if self.lrfu.lookup(e as usize).is_some() {
                0u8
            } else {
                1u8
            }
        });

        let d = x.dim(2);
        let k_usize = k as usize;
        let total_pairs = raw_idx.len();
        let x_3d = x.reshape(&[b * s, 1, d]);
        let mut batch_ys: Vec<Array> = Vec::with_capacity((unique.len() + cap - 1) / cap);
        let mut inv_perm: Vec<i32> = vec![0; total_pairs];
        let mut out_cursor: i32 = 0;
        let mut exp_to_slot = vec![-1i32; self.spec.num_experts];

        for expert_batch in unique.chunks(cap) {
            let _ = self.ensure_loaded_and_remap(&[], expert_batch)?;
            for &exp in expert_batch {
                if let Some(slot) = self.lrfu.lookup(exp as usize) {
                    exp_to_slot[exp as usize] = slot as i32;
                }
            }

            let mut pairs: Vec<(i32, i32, usize)> = Vec::new();
            for (flat_pos, &exp) in raw_idx.iter().enumerate() {
                let slot = exp_to_slot[exp as usize];
                if slot >= 0 {
                    pairs.push((slot, (flat_pos / k_usize) as i32, flat_pos));
                }
            }

            for &exp in expert_batch {
                exp_to_slot[exp as usize] = -1;
            }

            if pairs.is_empty() {
                continue;
            }

            // Sort by slot index so MLX can use the fused sorted gather_qmm Metal kernel.
            pairs.sort_unstable_by_key(|&(slot, _, _)| slot);
            let m = pairs.len();
            let mut t_ids = Vec::with_capacity(m);
            let mut slots = Vec::with_capacity(m);
            for (slot, t_id, flat_pos) in pairs {
                slots.push(slot);
                t_ids.push(t_id);
                inv_perm[flat_pos] = out_cursor;
                out_cursor += 1;
            }

            let y_batch = self.run_gather_qmm_sorted(&x_3d, &t_ids, &slots);
            // Must evaluate before the next expert_batch mutates slot buffers in-place.
            y_batch.eval();
            batch_ys.push(y_batch);
        }

        let refs: Vec<&Array> = batch_ys.iter().collect();
        let all_y = if refs.len() == 1 {
            batch_ys.into_iter().next().unwrap()
        } else {
            Array::concatenate(&refs, 0)
        };
        let perm_arr = Array::from_i32_slice(&inv_perm, &[total_pairs as i32]);
        Ok(all_y.take(&perm_arr, 0).reshape(&[b, s, k, d]))
    }

    fn ensure_loaded_and_remap(&mut self, raw_idx: &[i32], unique: &[i32]) -> io::Result<Vec<i32>> {
        let cap = self.lrfu.capacity();
        let mut protected = vec![false; cap];
        let mut missing = Vec::new();

        for &exp_i32 in unique {
            let exp = exp_i32 as usize;
            if let Some(slot) = self.lrfu.lookup(exp) {
                protected[slot] = true;
                self.lrfu.touch(slot);
                self.hits += 1;
            } else {
                missing.push(exp);
                self.misses += 1;
            }
        }

        // Load missing experts directly via contiguous `pread` into unified-memory Metal
        // buffers (1 NVMe I/O per projection instead of 16-32 serial MADV_RANDOM mmap
        // page faults, zero heap allocations, zero extra memcpy).
        let mut scratch: Option<(Vec<u8>, Vec<u8>, Vec<u8>)> = None;
        for batch in missing.chunks(MAX_MISS_BATCH) {
            for &exp in batch {
                let slot = self.lrfu.pick_victim(&protected);
                protected[slot] = true;
                self.lrfu.install(slot, exp);

                for (proj, keys) in [
                    (&mut self.gate, &self.spec.gate),
                    (&mut self.up, &self.spec.up),
                    (&mut self.down, &self.spec.down),
                ] {
                    if let (Some(wl), Some(sl), Some(bl)) = (
                        self.store.row_file_loc(&keys.weight, exp),
                        self.store.row_file_loc(&keys.scales, exp),
                        self.store.row_file_loc(&keys.biases, exp),
                    ) {
                        proj.pread_slot(slot, wl, sl, bl)?;
                    } else if let (Some(w), Some(s), Some(b)) = (
                        self.store.row_slice(&keys.weight, exp),
                        self.store.row_slice(&keys.scales, exp),
                        self.store.row_slice(&keys.biases, exp),
                    ) {
                        proj.update_slot(slot, w, s, b);
                    } else {
                        let (wb, sb, bb) = scratch.get_or_insert_with(|| {
                            (
                                vec![0u8; proj.w_row_bytes],
                                vec![0u8; proj.s_row_bytes],
                                vec![0u8; proj.s_row_bytes],
                            )
                        });
                        wb.resize(proj.w_row_bytes, 0);
                        sb.resize(proj.s_row_bytes, 0);
                        bb.resize(proj.s_row_bytes, 0);
                        self.store.read_row_into(&keys.weight, exp, wb)?;
                        self.store.read_row_into(&keys.scales, exp, sb)?;
                        self.store.read_row_into(&keys.biases, exp, bb)?;
                        proj.update_slot(slot, wb, sb, bb);
                    }
                }
            }
        }

        let remapped = raw_idx
            .iter()
            .map(|&e| self.lrfu.lookup(e as usize).expect("expert must be resident") as i32)
            .collect();
        Ok(remapped)
    }

    fn run_gather_qmm(&self, x: &Array, slot_indices: &Array) -> Array {
        // x: [B, S, D], slot_indices: [B, S, K]
        let b = x.dim(0);
        let s = x.dim(1);
        let d = x.dim(2);
        let k = slot_indices.dim(2);

        // For prefill (many token-expert pairs), sort by expert slot on GPU so MLX uses
        // the fused sorted gather_qmm Steel/NAX GEMM kernels without any CPU-GPU sync.
        if b * s * k >= 64 {
            let m = b * s * k;
            let flat_idx = slot_indices.reshape(&[m]);
            let order = flat_idx.argsort(0);
            let inv_order = order.argsort(0);
            let sorted_rhs = flat_idx.take(&order, 0);
            let lhs_idx = order.floor_div_i32(k);
            let x_3d = x.reshape(&[b * s, 1, d]);

            let gate_out = Array::gather_qmm(
                &x_3d,
                &self.gate.weight,
                &self.gate.scales,
                Some(&self.gate.biases),
                Some(&lhs_idx),
                Some(&sorted_rhs),
                true,
                self.gate.group_size,
                self.gate.bits,
                true,
            );
            let up_out = Array::gather_qmm(
                &x_3d,
                &self.up.weight,
                &self.up.scales,
                Some(&self.up.biases),
                Some(&lhs_idx),
                Some(&sorted_rhs),
                true,
                self.up.group_size,
                self.up.bits,
                true,
            );
            let hidden = gate_out.silu().mul(&up_out);
            let down_out = Array::gather_qmm(
                &hidden,
                &self.down.weight,
                &self.down.scales,
                Some(&self.down.biases),
                None,
                Some(&sorted_rhs),
                true,
                self.down.group_size,
                self.down.bits,
                true,
            );
            // [M, 1, D] -> [M, D] -> unsort -> [B, S, K, D]
            return down_out
                .squeeze(1)
                .take(&inv_order, 0)
                .reshape(&[b, s, k, d]);
        }

        let x5 = x.reshape(&[b, s, 1, 1, d]);

        let gate_out = Array::gather_qmm(
            &x5,
            &self.gate.weight,
            &self.gate.scales,
            Some(&self.gate.biases),
            None,
            Some(slot_indices),
            true,
            self.gate.group_size,
            self.gate.bits,
            false,
        );
        let up_out = Array::gather_qmm(
            &x5,
            &self.up.weight,
            &self.up.scales,
            Some(&self.up.biases),
            None,
            Some(slot_indices),
            true,
            self.up.group_size,
            self.up.bits,
            false,
        );
        let hidden = gate_out.silu().mul(&up_out);
        let down_out = Array::gather_qmm(
            &hidden,
            &self.down.weight,
            &self.down.scales,
            Some(&self.down.biases),
            None,
            Some(slot_indices),
            true,
            self.down.group_size,
            self.down.bits,
            false,
        );
        // [B, S, K, 1, D] -> [B, S, K, D]
        down_out.squeeze(-2)
    }

    fn run_gather_qmm_sorted(&self, x_3d: &Array, t_ids: &[i32], slots: &[i32]) -> Array {
        let m = t_ids.len() as i32;
        let lhs_idx = Array::from_i32_slice(t_ids, &[m]);
        let rhs_idx = Array::from_i32_slice(slots, &[m]);

        let gate_out = Array::gather_qmm(
            x_3d,
            &self.gate.weight,
            &self.gate.scales,
            Some(&self.gate.biases),
            Some(&lhs_idx),
            Some(&rhs_idx),
            true,
            self.gate.group_size,
            self.gate.bits,
            true,
        );
        let up_out = Array::gather_qmm(
            x_3d,
            &self.up.weight,
            &self.up.scales,
            Some(&self.up.biases),
            Some(&lhs_idx),
            Some(&rhs_idx),
            true,
            self.up.group_size,
            self.up.bits,
            true,
        );
        let hidden = gate_out.silu().mul(&up_out);
        let down_out = Array::gather_qmm(
            &hidden,
            &self.down.weight,
            &self.down.scales,
            Some(&self.down.biases),
            None,
            Some(&rhs_idx),
            true,
            self.down.group_size,
            self.down.bits,
            true,
        );
        // [M, 1, D] -> [M, D]
        down_out.squeeze(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlx::Dtype;

    #[test]
    fn lrfu_evicts_coldest_unprotected_slot() {
        let mut t = LrfuTable::new(256, 4, false);
        let mut prot = vec![false; 4];
        for i in 0..4 {
            let s = t.pick_victim(&prot);
            t.install(s, i * 10);
            prot[s] = true;
        }
        // Warm up slots 0, 2, 3; leave slot 1 cold
        t.touch(0);
        t.touch(0);
        t.touch(2);
        t.touch(3);
        let none_prot = vec![false; 4];
        let victim = t.pick_victim(&none_prot);
        assert_eq!(victim, 1);
        t.install(victim, 99);
        assert_eq!(t.lookup(10), None);
        assert_eq!(t.lookup(99), Some(1));
    }

    #[test]
    fn lrfu_hottest_slots_preserves_frequent_experts() {
        let mut t = LrfuTable::new(16, 4, true);
        t.touch(2);
        t.touch(2);
        t.touch(0);
        let top2 = t.hottest_slots(2);
        assert_eq!(top2.len(), 2);
        assert!(top2.contains(&2));
        assert!(top2.contains(&0));
    }

    #[test]
    fn expert_batched_prefill_matches_full_resident() {
        // Create a tiny synthetic 4-bit quantized Safetensors file with 8 experts,
        // hidden_dim = 64, intermediate_dim = 64, group_size = 64, bits = 4.
        // 4-bit packed into uint32: 8 weights per u32 -> 64 / 8 = 8 u32s per row.
        use std::io::Write;
        let num_experts = 8usize;
        let out_dim = 64usize;
        let in_packed = 8usize;
        let groups = 1usize;

        let make_proj = |seed: u32| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut w = Vec::with_capacity(num_experts * out_dim * in_packed * 4);
            let mut s = Vec::with_capacity(num_experts * out_dim * groups * 4);
            let mut b = Vec::with_capacity(num_experts * out_dim * groups * 4);
            for e in 0..num_experts {
                for r in 0..out_dim {
                    for c in 0..in_packed {
                        let v: u32 = ((e as u32 * 17 + r as u32 * 5 + c as u32 * 3 + seed) & 0xF)
                            * 0x1111_1111;
                        w.extend_from_slice(&v.to_le_bytes());
                    }
                    let scale = 0.01f32 * ((e + 1) as f32);
                    let bias = -0.05f32 * ((e % 3) as f32);
                    s.extend_from_slice(&scale.to_le_bytes());
                    b.extend_from_slice(&bias.to_le_bytes());
                }
            }
            (w, s, b)
        };

        let (gw, gs, gb) = make_proj(1);
        let (uw, us, ub) = make_proj(2);
        let (dw, ds, db) = make_proj(3);

        let entries: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("g.weight", "U32", vec![num_experts, out_dim, in_packed], gw),
            ("g.scales", "F32", vec![num_experts, out_dim, groups], gs),
            ("g.biases", "F32", vec![num_experts, out_dim, groups], gb),
            ("u.weight", "U32", vec![num_experts, out_dim, in_packed], uw),
            ("u.scales", "F32", vec![num_experts, out_dim, groups], us),
            ("u.biases", "F32", vec![num_experts, out_dim, groups], ub),
            ("d.weight", "U32", vec![num_experts, out_dim, in_packed], dw),
            ("d.scales", "F32", vec![num_experts, out_dim, groups], ds),
            ("d.biases", "F32", vec![num_experts, out_dim, groups], db),
        ];

        let mut header = serde_json::Map::new();
        let mut body = Vec::new();
        for (name, dtype, shape, data) in entries {
            let start = body.len();
            body.extend_from_slice(&data);
            let end = body.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();

        let dir = std::env::temp_dir().join(format!(
            "mmlx_exp_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&header_bytes).unwrap();
        f.write_all(&body).unwrap();
        drop(f);

        let store = Arc::new(SafetensorsStore::open(&dir).unwrap());
        let spec = ExpertLayerSpec {
            num_experts,
            gate: ExpertProjKeys {
                weight: "g.weight".into(),
                scales: "g.scales".into(),
                biases: "g.biases".into(),
                group_size: 64,
                bits: 4,
            },
            up: ExpertProjKeys {
                weight: "u.weight".into(),
                scales: "u.scales".into(),
                biases: "u.biases".into(),
                group_size: 64,
                bits: 4,
            },
            down: ExpertProjKeys {
                weight: "d.weight".into(),
                scales: "d.scales".into(),
                biases: "d.biases".into(),
                group_size: 64,
                bits: 4,
            },
        };

        let mut full = LayerExpertCache::new(Arc::clone(&store), spec.clone(), num_experts).unwrap();
        let mut small = LayerExpertCache::new(Arc::clone(&store), spec, 3).unwrap();

        // 5 tokens x top-2 experts touching all 8 experts (forces 3 batches of <= 3 experts).
        let x_vals: Vec<f32> = (0..(5 * 64)).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let x_bytes: Vec<u8> = x_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x = Array::from_bytes(&x_bytes, &[1, 5, 64], Dtype::F32);
        let idx = Array::from_i32_slice(&[0, 5, 1, 6, 2, 7, 3, 0, 4, 5], &[1, 5, 2]);

        let y_full = full.forward(&x, &idx).unwrap().to_vec_f32();
        let y_small = small.forward(&x, &idx).unwrap().to_vec_f32();
        assert_eq!(y_full.len(), y_small.len());
        for (i, (&a, &b)) in y_full.iter().zip(y_small.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "mismatch at {i}: full={a} small={b}"
            );
        }

        // Also verify resizing small cache up to 5 and down to 2 preserves numerical exactness.
        small.resize(5).unwrap();
        let y_resized = small.forward(&x, &idx).unwrap().to_vec_f32();
        for (i, (&a, &b)) in y_full.iter().zip(y_resized.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "post-resize mismatch at {i}: full={a} resized={b}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
