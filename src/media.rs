//! Image and video decoding + Qwen4/Qwen3-VL patch packing via local `ffmpeg`/`ffprobe`.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;

use crate::tokenizer::ChatMessage;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub enum MediaItem {
    Image {
        url: String,
    },
    Video {
        url: String,
        fps: Option<f32>,
        max_frames: Option<usize>,
    },
}

/// Preprocessed image or video ready for `Qwen4VisionTower::encode`.
#[derive(Debug, Clone)]
pub struct PreparedVisual {
    pub is_video: bool,
    /// `(T, H_patches, W_patches)` where `H_patches` and `W_patches` are multiples of `merge_size`.
    pub grid_thw: (usize, usize, usize),
    /// Flattened normalized RGB patches in Qwen4 spatial-merge block order:
    /// `[T * H_patches * W_patches, temporal_patch_size * patch_size * patch_size * 3]`.
    pub patches_f32: Vec<f32>,
    /// For videos, `T` midpoint timestamps (in seconds), one per temporal patch slice.
    pub timestamps: Vec<f32>,
}

impl PreparedVisual {
    pub fn merged_hw(&self, merge_size: usize) -> (usize, usize) {
        (self.grid_thw.1 / merge_size, self.grid_thw.2 / merge_size)
    }

    pub fn tokens_per_frame(&self, merge_size: usize) -> usize {
        let (mh, mw) = self.merged_hw(merge_size);
        mh * mw
    }

    pub fn total_tokens(&self, merge_size: usize) -> usize {
        self.grid_thw.0 * self.tokens_per_frame(merge_size)
    }
}

/// Extract all `image_url` / `video_url` media items from OpenAI chat messages in order.
pub fn extract_media_items(messages: &[ChatMessage]) -> Vec<MediaItem> {
    let mut items = Vec::new();
    for msg in messages {
        if let Some(arr) = msg.content.as_array() {
            for part in arr {
                if let Some(item) = parse_media_part(part) {
                    items.push(item);
                }
            }
        }
    }
    items
}

pub fn has_media_parts(messages: &[ChatMessage]) -> bool {
    messages.iter().any(|m| {
        m.content
            .as_array()
            .is_some_and(|arr| arr.iter().any(|p| parse_media_part(p).is_some()))
    })
}

pub fn parse_media_part(part: &serde_json::Value) -> Option<MediaItem> {
    let ty = part.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match ty {
        "image_url" | "image" | "input_image" => {
            let url = part
                .get("image_url")
                .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                .or_else(|| part.get("image").and_then(|v| v.as_str()))
                .or_else(|| part.get("url").and_then(|v| v.as_str()))
                .or_else(|| part.get("path").and_then(|v| v.as_str()))?;
            Some(MediaItem::Image {
                url: url.to_string(),
            })
        }
        "video_url" | "video" | "input_video" => {
            let vobj = part.get("video_url").or_else(|| part.get("video"));
            let url = vobj
                .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str())))
                .or_else(|| part.get("url").and_then(|v| v.as_str()))
                .or_else(|| part.get("path").and_then(|v| v.as_str()))?;
            let fps = part
                .get("fps")
                .or_else(|| vobj.and_then(|v| v.get("fps")))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32);
            let max_frames = part
                .get("max_frames")
                .or_else(|| vobj.and_then(|v| v.get("max_frames")))
                .and_then(|v| v.as_u64())
                .map(|v| v as usize);
            Some(MediaItem::Video {
                url: url.to_string(),
                fps,
                max_frames,
            })
        }
        _ => None,
    }
}

struct TempMediaFile {
    path: PathBuf,
    delete_on_drop: bool,
}

impl Drop for TempMediaFile {
    fn drop(&mut self) {
        if self.delete_on_drop {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn resolve_media_source(url: &str, default_ext: &str) -> Result<TempMediaFile, String> {
    let trimmed = url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        return Err("Remote http(s) media URLs are disabled; pass a data: URI or local file path.".into());
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let (meta, b64) = rest
            .split_once(',')
            .ok_or_else(|| "Malformed data: URI (missing comma)".to_string())?;
        if !meta.contains(";base64") {
            return Err("Only base64-encoded data: URIs are supported".into());
        }
        let ext = if meta.contains("image/png") {
            "png"
        } else if meta.contains("image/jpeg") || meta.contains("image/jpg") {
            "jpg"
        } else if meta.contains("image/webp") {
            "webp"
        } else if meta.contains("video/mp4") {
            "mp4"
        } else if meta.contains("video/webm") {
            "webm"
        } else if meta.contains("video/quicktime") {
            "mov"
        } else {
            default_ext
        };
        let clean_b64: String = b64.chars().filter(|c| !c.is_whitespace()).collect();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&clean_b64)
            .map_err(|e| format!("Invalid base64 media payload: {e}"))?;
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "micromlx-media-{}-{seq}.{ext}",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).map_err(|e| format!("Failed writing temp media: {e}"))?;
        return Ok(TempMediaFile {
            path,
            delete_on_drop: true,
        });
    }
    let local = trimmed.strip_prefix("file://").unwrap_or(trimmed);
    let path = PathBuf::from(local);
    if !path.is_file() {
        return Err(format!("Media file not found: {}", path.display()));
    }
    Ok(TempMediaFile {
        path,
        delete_on_drop: false,
    })
}

fn find_tool(name: &str) -> String {
    for prefix in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
        let p = Path::new(prefix).join(name);
        if p.is_file() {
            return p.to_string_lossy().into_owned();
        }
    }
    name.to_string()
}

/// Qwen2-VL / Qwen3-VL / Qwen4-VL smart resize: keeps aspect ratio, bounds pixel area,
/// and rounds both dimensions to multiples of `factor` (`patch_size * merge_size = 32`).
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let h = height.max(factor) as f64;
    let w = width.max(factor) as f64;
    let f = factor as f64;
    let mut h_bar = (h / f).round() * f;
    let mut w_bar = (w / f).round() * f;
    if h_bar * w_bar > max_pixels as f64 {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = ((h / beta / f).floor().max(1.0)) * f;
        w_bar = ((w / beta / f).floor().max(1.0)) * f;
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    ((h_bar as usize).max(factor), (w_bar as usize).max(factor))
}

fn probe_media(path: &Path) -> Result<(usize, usize, Option<f32>), String> {
    let ffprobe = find_tool("ffprobe");
    let out = Command::new(&ffprobe)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration:format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .map_err(|e| format!("Failed to run ffprobe ({ffprobe}): {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("ffprobe failed: {}", stderr.trim()));
    }
    let v: serde_json::Value =
        serde_json::from_slice(&out.stdout).map_err(|e| format!("ffprobe JSON parse: {e}"))?;
    let stream = v
        .get("streams")
        .and_then(|s| s.as_array())
        .and_then(|a| a.first())
        .ok_or_else(|| "No video/image stream found in media".to_string())?;
    let w = stream
        .get("width")
        .and_then(|x| x.as_u64())
        .ok_or_else(|| "Missing width in ffprobe output".to_string())? as usize;
    let h = stream
        .get("height")
        .and_then(|x| x.as_u64())
        .ok_or_else(|| "Missing height in ffprobe output".to_string())? as usize;
    let dur = stream
        .get("duration")
        .or_else(|| v.get("format").and_then(|f| f.get("duration")))
        .and_then(|x| {
            x.as_f64()
                .or_else(|| x.as_str().and_then(|s| s.parse::<f64>().ok()))
        })
        .map(|d| d as f32)
        .filter(|d| d.is_finite() && *d > 0.0);
    Ok((w, h, dur))
}

/// Pack `frames` (each `h * w * 3` RGB24 bytes, `frames.len() % temporal_patch_size == 0`)
/// into Qwen4 spatial-merge block order:
/// `[T, H/merge, W/merge, merge, merge, temporal_patch_size, patch_size, patch_size, 3]`.
pub fn pack_frames_to_patches(
    frames: &[&[u8]],
    height: usize,
    width: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
) -> (Vec<f32>, (usize, usize, usize)) {
    let t_grid = frames.len() / temporal_patch_size;
    let h_grid = height / patch_size;
    let w_grid = width / patch_size;
    let h_blocks = h_grid / merge_size;
    let w_blocks = w_grid / merge_size;
    let patch_dim = temporal_patch_size * patch_size * patch_size * 3;
    let mut out = Vec::with_capacity(t_grid * h_grid * w_grid * patch_dim);

    for t in 0..t_grid {
        for bh in 0..h_blocks {
            for bw in 0..w_blocks {
                for mh in 0..merge_size {
                    for mw in 0..merge_size {
                        let py0 = (bh * merge_size + mh) * patch_size;
                        let px0 = (bw * merge_size + mw) * patch_size;
                        for dt in 0..temporal_patch_size {
                            let frame = frames[t * temporal_patch_size + dt];
                            for dy in 0..patch_size {
                                let row_off = ((py0 + dy) * width + px0) * 3;
                                for dx in 0..patch_size {
                                    let idx = row_off + dx * 3;
                                    // Qwen4 normalization: (x / 255 - 0.5) / 0.5 = x * (2/255) - 1
                                    out.push(frame[idx] as f32 * (2.0 / 255.0) - 1.0);
                                    out.push(frame[idx + 1] as f32 * (2.0 / 255.0) - 1.0);
                                    out.push(frame[idx + 2] as f32 * (2.0 / 255.0) - 1.0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (out, (t_grid, h_grid, w_grid))
}

/// Decode a single `MediaItem` (image or video) into a `PreparedVisual`.
pub fn prepare_media_item(
    item: &MediaItem,
    patch_size: usize,
    temporal_patch_size: usize,
    merge_size: usize,
) -> Result<PreparedVisual, String> {
    let factor = patch_size * merge_size;
    match item {
        MediaItem::Image { url } => {
            let src = resolve_media_source(url, "png")?;
            let (orig_w, orig_h, _) = probe_media(&src.path)?;
            let (target_h, target_w) = smart_resize(orig_h, orig_w, factor, 56 * 56, 768 * 768);
            let ffmpeg = find_tool("ffmpeg");
            let vf = format!("scale={target_w}:{target_h}:flags=bicubic");
            let out = Command::new(&ffmpeg)
                .args([
                    "-v",
                    "error",
                    "-i",
                ])
                .arg(&src.path)
                .args([
                    "-frames:v",
                    "1",
                    "-vf",
                    &vf,
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ])
                .output()
                .map_err(|e| format!("Failed to run ffmpeg ({ffmpeg}): {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "ffmpeg image decode failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            let frame_bytes = target_h * target_w * 3;
            if out.stdout.len() < frame_bytes {
                return Err(format!(
                    "ffmpeg returned {} bytes, expected at least {frame_bytes}",
                    out.stdout.len()
                ));
            }
            let frame = &out.stdout[..frame_bytes];
            let frames: Vec<&[u8]> = (0..temporal_patch_size).map(|_| frame).collect();
            let (patches_f32, grid_thw) = pack_frames_to_patches(
                &frames,
                target_h,
                target_w,
                patch_size,
                temporal_patch_size,
                merge_size,
            );
            Ok(PreparedVisual {
                is_video: false,
                grid_thw,
                patches_f32,
                timestamps: Vec::new(),
            })
        }
        MediaItem::Video {
            url,
            fps,
            max_frames,
        } => {
            let src = resolve_media_source(url, "mp4")?;
            let (orig_w, orig_h, duration_opt) = probe_media(&src.path)?;
            let (target_h, target_w) = smart_resize(orig_h, orig_w, factor, 56 * 56, 448 * 448);
            let duration = duration_opt.unwrap_or(4.0).max(0.1);
            let cap = max_frames.unwrap_or(16).clamp(temporal_patch_size, 32);
            let cap_even = (cap / temporal_patch_size) * temporal_patch_size;
            let sample_fps = if let Some(req_fps) = fps.filter(|f| f.is_finite() && *f > 0.0) {
                let max_fps = cap_even as f32 / duration;
                req_fps.min(max_fps).max(0.1)
            } else {
                // Aim for ~1-2 fps, capped at `cap_even` frames total.
                (cap_even as f32 / duration).min(2.0).max(2.0 / duration)
            };
            let ffmpeg = find_tool("ffmpeg");
            let vf = format!("fps={sample_fps:.4},scale={target_w}:{target_h}:flags=bicubic");
            let out = Command::new(&ffmpeg)
                .args(["-v", "error", "-i"])
                .arg(&src.path)
                .args([
                    "-vf",
                    &vf,
                    "-frames:v",
                    &cap_even.to_string(),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ])
                .output()
                .map_err(|e| format!("Failed to run ffmpeg ({ffmpeg}): {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "ffmpeg video decode failed: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            let frame_bytes = target_h * target_w * 3;
            let n_decoded = out.stdout.len() / frame_bytes;
            if n_decoded == 0 {
                return Err("ffmpeg decoded 0 video frames".into());
            }
            let mut frames: Vec<&[u8]> = (0..n_decoded)
                .map(|i| &out.stdout[i * frame_bytes..(i + 1) * frame_bytes])
                .collect();
            let mut frame_times: Vec<f32> = (0..n_decoded)
                .map(|i| i as f32 / sample_fps)
                .collect();
            // Pad to a multiple of temporal_patch_size by repeating the last frame.
            while frames.len() % temporal_patch_size != 0 {
                frames.push(*frames.last().unwrap());
                frame_times.push(*frame_times.last().unwrap());
            }
            let timestamps: Vec<f32> = frame_times
                .chunks(temporal_patch_size)
                .map(|c| (c[0] + c[c.len() - 1]) * 0.5)
                .collect();
            let (patches_f32, grid_thw) = pack_frames_to_patches(
                &frames,
                target_h,
                target_w,
                patch_size,
                temporal_patch_size,
                merge_size,
            );
            Ok(PreparedVisual {
                is_video: true,
                grid_thw,
                patches_f32,
                timestamps,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_rounds_to_factor_and_respects_bounds() {
        let (h, w) = smart_resize(1080, 1920, 32, 56 * 56, 768 * 768);
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);
        assert!(h * w <= 768 * 768);
        assert!(w > h);
    }

    #[test]
    fn pack_frames_to_patches_matches_merge_block_order() {
        // 2 frames of 32x32 RGB (patch=16, temporal=2, merge=2 -> grid (1, 2, 2))
        let f0 = vec![0u8; 32 * 32 * 3];
        let mut f1 = vec![255u8; 32 * 32 * 3];
        f1[0] = 128;
        let (patches, grid) = pack_frames_to_patches(&[&f0, &f1], 32, 32, 16, 2, 2);
        assert_eq!(grid, (1, 2, 2));
        assert_eq!(patches.len(), 4 * 2 * 16 * 16 * 3);
        // First pixel of frame 0 = 0 -> -1.0
        assert!((patches[0] - (-1.0)).abs() < 1e-5);
        // First pixel of frame 1 (offset 16*16*3 = 768) = 128 -> ~0.0039
        assert!((patches[768] - (128.0 * 2.0 / 255.0 - 1.0)).abs() < 1e-4);
    }
}
