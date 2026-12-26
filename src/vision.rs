//! Qwen4 / Qwen3-VL 27-layer Vision Tower (lazy-loaded on demand).

use std::io;
use std::path::Path;

use serde::Deserialize;

use crate::mlx::Array;
use crate::safetensors::SafetensorsStore;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionMode {
    Off,
    Lazy,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    #[serde(default = "default_depth")]
    pub depth: usize,
    #[serde(default = "default_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_intermediate")]
    pub intermediate_size: usize,
    #[serde(default = "default_heads")]
    pub num_heads: usize,
    #[serde(default = "default_out_hidden")]
    pub out_hidden_size: usize,
    #[serde(default = "default_patch")]
    pub patch_size: usize,
    #[serde(default = "default_temporal")]
    pub temporal_patch_size: usize,
    #[serde(default = "default_merge")]
    pub spatial_merge_size: usize,
    #[serde(default = "default_in_ch")]
    pub in_channels: usize,
    #[serde(default = "default_num_pos")]
    pub num_position_embeddings: usize,
}

fn default_depth() -> usize { 27 }
fn default_hidden() -> usize { 1152 }
fn default_intermediate() -> usize { 4304 }
fn default_heads() -> usize { 16 }
fn default_out_hidden() -> usize { 2048 }
fn default_patch() -> usize { 16 }
fn default_temporal() -> usize { 2 }
fn default_merge() -> usize { 2 }
fn default_in_ch() -> usize { 3 }
fn default_num_pos() -> usize { 2304 }

struct DenseBias {
    w_t: Array, // [in_dim, out_dim]
    b: Array,   // [out_dim]
}

impl DenseBias {
    fn load(store: &SafetensorsStore, prefix: &str) -> io::Result<Self> {
        let w = store.load(&format!("{prefix}.weight"))?;
        let b = store.load(&format!("{prefix}.bias"))?;
        let w_t = w.transpose(&[1, 0]);
        Ok(Self { w_t, b })
    }

    fn forward(&self, x: &Array) -> Array {
        x.matmul(&self.w_t).add(&self.b)
    }
}

struct VisionBlock {
    norm1_w: Array,
    norm1_b: Array,
    qkv: DenseBias,
    proj: DenseBias,
    norm2_w: Array,
    norm2_b: Array,
    fc1: DenseBias,
    fc2: DenseBias,
}

impl VisionBlock {
    fn load(store: &SafetensorsStore, prefix: &str) -> io::Result<Self> {
        Ok(Self {
            norm1_w: store.load(&format!("{prefix}.norm1.weight"))?,
            norm1_b: store.load(&format!("{prefix}.norm1.bias"))?,
            qkv: DenseBias::load(store, &format!("{prefix}.attn.qkv"))?,
            proj: DenseBias::load(store, &format!("{prefix}.attn.proj"))?,
            norm2_w: store.load(&format!("{prefix}.norm2.weight"))?,
            norm2_b: store.load(&format!("{prefix}.norm2.bias"))?,
            fc1: DenseBias::load(store, &format!("{prefix}.mlp.linear_fc1"))?,
            fc2: DenseBias::load(store, &format!("{prefix}.mlp.linear_fc2"))?,
        })
    }
}

pub struct Qwen4VisionTower {
    pub cfg: VisionConfig,
    patch_embed_w_t: Array, // [1536, 1152]
    patch_embed_b: Array,   // [1152]
    pos_embed: Array,       // [2304, 1152]
    blocks: Vec<VisionBlock>,
    merger_norm_w: Array,
    merger_norm_b: Array,
    merger_fc1: DenseBias,
    merger_fc2: DenseBias,
}

impl Qwen4VisionTower {
    pub fn load(model_dir: &Path, cfg: &VisionConfig) -> io::Result<Self> {
        let store = SafetensorsStore::open(model_dir)?;
        let prefix = if store.contains("vision_tower.patch_embed.proj.weight") {
            "vision_tower"
        } else if store.contains("visual.patch_embed.proj.weight") {
            "visual"
        } else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "vision_tower weights not found in safetensors",
            ));
        };

        let patch_dim = (cfg.temporal_patch_size * cfg.patch_size * cfg.patch_size * cfg.in_channels) as i32;
        let patch_w = store
            .load(&format!("{prefix}.patch_embed.proj.weight"))?
            .reshape(&[cfg.hidden_size as i32, patch_dim])
            .transpose(&[1, 0]);
        let patch_b = store.load(&format!("{prefix}.patch_embed.proj.bias"))?;
        let pos_embed = store.load(&format!("{prefix}.pos_embed.weight"))?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            blocks.push(VisionBlock::load(&store, &format!("{prefix}.blocks.{i}"))?);
        }

        let merger_norm_w = store.load(&format!("{prefix}.merger.norm.weight"))?;
        let merger_norm_b = store.load(&format!("{prefix}.merger.norm.bias"))?;
        let merger_fc1 = DenseBias::load(&store, &format!("{prefix}.merger.linear_fc1"))?;
        let merger_fc2 = DenseBias::load(&store, &format!("{prefix}.merger.linear_fc2"))?;

        Ok(Self {
            cfg: cfg.clone(),
            patch_embed_w_t: patch_w,
            patch_embed_b: patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1,
            merger_fc2,
        })
    }

    /// Bilinearly interpolate `[num_pos, D]` learned 2D position embeddings to `(T, H, W)`
    /// in Qwen4 spatial-merge block order.
    fn interpolate_pos_embed(&self, grid_thw: (usize, usize, usize)) -> Array {
        let (t_grid, h_grid, w_grid) = grid_thw;
        let merge = self.cfg.spatial_merge_size;
        let side = (self.cfg.num_position_embeddings as f64).sqrt().round() as usize;

        let mut idx00 = Vec::with_capacity(h_grid * w_grid);
        let mut idx01 = Vec::with_capacity(h_grid * w_grid);
        let mut idx10 = Vec::with_capacity(h_grid * w_grid);
        let mut idx11 = Vec::with_capacity(h_grid * w_grid);
        let mut w00 = Vec::with_capacity(h_grid * w_grid);
        let mut w01 = Vec::with_capacity(h_grid * w_grid);
        let mut w10 = Vec::with_capacity(h_grid * w_grid);
        let mut w11 = Vec::with_capacity(h_grid * w_grid);

        let h_blocks = h_grid / merge;
        let w_blocks = w_grid / merge;
        for bh in 0..h_blocks {
            for bw in 0..w_blocks {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let h = bh * merge + mh;
                        let w = bw * merge + mw;
                        let hf = if h_grid > 1 {
                            (h as f32) * ((side - 1) as f32) / ((h_grid - 1) as f32)
                        } else {
                            0.0
                        };
                        let wf = if w_grid > 1 {
                            (w as f32) * ((side - 1) as f32) / ((w_grid - 1) as f32)
                        } else {
                            0.0
                        };
                        let h0 = (hf.floor() as usize).min(side - 1);
                        let w0 = (wf.floor() as usize).min(side - 1);
                        let h1 = (h0 + 1).min(side - 1);
                        let w1 = (w0 + 1).min(side - 1);
                        let dh = hf - h0 as f32;
                        let dw = wf - w0 as f32;

                        idx00.push((h0 * side + w0) as i32);
                        idx01.push((h0 * side + w1) as i32);
                        idx10.push((h1 * side + w0) as i32);
                        idx11.push((h1 * side + w1) as i32);
                        w00.push((1.0 - dh) * (1.0 - dw));
                        w01.push((1.0 - dh) * dw);
                        w10.push(dh * (1.0 - dw));
                        w11.push(dh * dw);
                    }
                }
            }
        }

        let n_hw = (h_grid * w_grid) as i32;
        let gather = |idxs: &[i32], ws: &[f32]| -> Array {
            let i_arr = Array::from_i32_slice(idxs, &[n_hw]);
            let w_arr = Array::from_f32_slice(ws, &[n_hw, 1]).astype(self.pos_embed.dtype());
            self.pos_embed.take(&i_arr, 0).mul(&w_arr)
        };
        let pe_frame = gather(&idx00, &w00)
            .add(&gather(&idx01, &w01))
            .add(&gather(&idx10, &w10))
            .add(&gather(&idx11, &w11));
        if t_grid == 1 {
            pe_frame
        } else {
            pe_frame.tile(&[t_grid as i32, 1])
        }
    }

    /// Build 2D rotary `(cos, sin)` arrays of shape `[1, 1, H*W, head_dim]` in merge-block order.
    fn build_2d_rope(&self, h_grid: usize, w_grid: usize) -> (Array, Array) {
        let head_dim = self.cfg.hidden_size / self.cfg.num_heads;
        let rot_dim = head_dim / 2; // 36 for head_dim=72
        let half_rot = rot_dim / 2; // 18 freqs per spatial axis
        let inv_freq: Vec<f32> = (0..half_rot)
            .map(|i| 1.0f32 / 10000.0f32.powf((2 * i) as f32 / rot_dim as f32))
            .collect();

        let merge = self.cfg.spatial_merge_size;
        let n_hw = h_grid * w_grid;
        let mut cos_v = Vec::with_capacity(n_hw * head_dim);
        let mut sin_v = Vec::with_capacity(n_hw * head_dim);

        for bh in 0..(h_grid / merge) {
            for bw in 0..(w_grid / merge) {
                for mh in 0..merge {
                    for mw in 0..merge {
                        let h = (bh * merge + mh) as f32;
                        let w = (bw * merge + mw) as f32;
                        let mut freqs = Vec::with_capacity(rot_dim);
                        for &f in &inv_freq {
                            freqs.push(h * f);
                        }
                        for &f in &inv_freq {
                            freqs.push(w * f);
                        }
                        // Duplicate to match rotate_half layout [freqs, freqs]
                        for _ in 0..2 {
                            for &ang in &freqs {
                                cos_v.push(ang.cos());
                                sin_v.push(ang.sin());
                            }
                        }
                    }
                }
            }
        }
        let dtype = self.pos_embed.dtype();
        let cos = Array::from_f32_slice(&cos_v, &[1, 1, n_hw as i32, head_dim as i32]).astype(dtype);
        let sin = Array::from_f32_slice(&sin_v, &[1, 1, n_hw as i32, head_dim as i32]).astype(dtype);
        (cos, sin)
    }

    /// Encode one prepared image or video into `[T * (H/2) * (W/2), out_hidden_size]` BF16 embeddings.
    pub fn encode(&self, patches_f32: &[f32], grid_thw: (usize, usize, usize)) -> Array {
        let (t_grid, h_grid, w_grid) = grid_thw;
        let n_patches = t_grid * h_grid * w_grid;
        let n_hw = (h_grid * w_grid) as i32;
        let patch_dim = (self.cfg.temporal_patch_size
            * self.cfg.patch_size
            * self.cfg.patch_size
            * self.cfg.in_channels) as i32;
        let d = self.cfg.hidden_size as i32;
        let n_heads = self.cfg.num_heads as i32;
        let head_dim = d / n_heads;
        let scale = (head_dim as f32).powf(-0.5);
        let dtype = self.pos_embed.dtype();

        let patches = Array::from_f32_slice(patches_f32, &[n_patches as i32, patch_dim]).astype(dtype);
        let mut x = patches
            .matmul(&self.patch_embed_w_t)
            .add(&self.patch_embed_b)
            .add(&self.interpolate_pos_embed(grid_thw));

        let (cos, sin) = self.build_2d_rope(h_grid, w_grid);

        for blk in &self.blocks {
            let h = Array::fast_layer_norm(&x, Some(&blk.norm1_w), Some(&blk.norm1_b), 1e-6);
            let qkv = blk
                .qkv
                .forward(&h)
                .reshape(&[t_grid as i32, n_hw, 3, n_heads, head_dim]);
            let q = qkv
                .slice(&[0, 0, 0, 0, 0], &[t_grid as i32, n_hw, 1, n_heads, head_dim])
                .squeeze(2)
                .transpose(&[0, 2, 1, 3]); // [T, H_heads, H*W, head_dim]
            let k = qkv
                .slice(&[0, 0, 1, 0, 0], &[t_grid as i32, n_hw, 2, n_heads, head_dim])
                .squeeze(2)
                .transpose(&[0, 2, 1, 3]);
            let v = qkv
                .slice(&[0, 0, 2, 0, 0], &[t_grid as i32, n_hw, 3, n_heads, head_dim])
                .squeeze(2)
                .transpose(&[0, 2, 1, 3]);

            let q = apply_rotary_2d(&q, &cos, &sin);
            let k = apply_rotary_2d(&k, &cos, &sin);

            let attn = Array::fast_sdpa(&q, &k, &v, scale, "", None)
                .transpose(&[0, 2, 1, 3])
                .reshape(&[n_patches as i32, d]);
            x = x.add(&blk.proj.forward(&attn));

            let h2 = Array::fast_layer_norm(&x, Some(&blk.norm2_w), Some(&blk.norm2_b), 1e-6);
            let mlp = blk.fc2.forward(&blk.fc1.forward(&h2).gelu_tanh());
            x = x.add(&mlp);
            // Keep peak intermediate graph bounded across 27 ViT layers.
            x.eval();
        }

        let merge_sq = (self.cfg.spatial_merge_size * self.cfg.spatial_merge_size) as i32;
        let merged_n = (n_patches as i32) / merge_sq;
        let normed = Array::fast_layer_norm(&x, Some(&self.merger_norm_w), Some(&self.merger_norm_b), 1e-6)
            .reshape(&[merged_n, d * merge_sq]);
        let out = self
            .merger_fc2
            .forward(&self.merger_fc1.forward(&normed).gelu_tanh());
        out.eval();
        out
    }
}

fn apply_rotary_2d(x: &Array, cos: &Array, sin: &Array) -> Array {
    let d = x.dim(-1);
    let half = d / 2;
    let b = x.dim(0);
    let h = x.dim(1);
    let s = x.dim(2);
    let x1 = x.slice(&[0, 0, 0, 0], &[b, h, s, half]);
    let x2 = x.slice(&[0, 0, 0, half], &[b, h, s, d]);
    let rot = Array::concatenate(&[&x2.neg(), &x1], -1);
    x.mul(cos).add(&rot.mul(sin))
}
