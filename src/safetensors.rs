//! Read-only sharded SafeTensors store using `mmap` + `pread` fallback (zero disk copies, thread-safe).

use crate::mlx::{Array, Dtype};
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::Arc;

struct MappedShard {
    ptr: *const u8,
    len: usize,
}

// Read-only private mapping of an immutable SafeTensors shard.
unsafe impl Send for MappedShard {}
unsafe impl Sync for MappedShard {}

impl MappedShard {
    fn map(file: &File) -> Option<Self> {
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if len == 0 {
            return None;
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        unsafe {
            // Hint random access so PLE n-gram and MoE expert lookups do not trigger
            // aggressive sequential OS page-cache read-ahead across 28+ GiB shards.
            libc::madvise(ptr, len, libc::MADV_RANDOM);
        }
        Some(Self {
            ptr: ptr as *const u8,
            len,
        })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn advise_range(&self, offset: usize, len: usize, advice: libc::c_int) {
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if page <= 0 {
            return;
        }
        let page = page as usize;
        let aligned_start = offset & !(page - 1);
        let end = offset.saturating_add(len).min(self.len);
        let aligned_len = end.saturating_sub(aligned_start);
        if aligned_len == 0 {
            return;
        }
        unsafe {
            libc::madvise(
                self.ptr.add(aligned_start) as *mut libc::c_void,
                aligned_len,
                advice,
            );
        }
    }
}

impl Drop for MappedShard {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: Dtype,
    pub shape: Vec<i32>,
    /// Absolute byte offset of tensor data within the shard file.
    pub file_offset: u64,
    pub nbytes: usize,
}

#[derive(Deserialize)]
struct IndexJson {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

pub struct SafetensorsStore {
    shards: Vec<Arc<File>>,
    maps: Vec<Option<MappedShard>>,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsStore {
    pub fn open(model_dir: &Path) -> io::Result<Self> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_names: Vec<String> = if index_path.exists() {
            let text = std::fs::read_to_string(&index_path)?;
            let idx: IndexJson = serde_json::from_str(&text)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let mut names: Vec<String> = idx.weight_map.into_values().collect();
            names.sort();
            names.dedup();
            names
        } else {
            vec!["model.safetensors".to_string()]
        };

        let mut shards = Vec::with_capacity(shard_names.len());
        let mut maps = Vec::with_capacity(shard_names.len());
        let mut tensors = HashMap::new();

        for (shard_idx, name) in shard_names.iter().enumerate() {
            let path = model_dir.join(name);
            let file = File::open(&path)?;
            let mut len_buf = [0u8; 8];
            file.read_exact_at(&mut len_buf, 0)?;
            let header_len = u64::from_le_bytes(len_buf) as usize;
            let mut header_buf = vec![0u8; header_len];
            file.read_exact_at(&mut header_buf, 8)?;
            let data_base = 8 + header_len as u64;

            let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_buf)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            for (key, val) in raw {
                if key == "__metadata__" {
                    continue;
                }
                let entry: RawEntry = serde_json::from_value(val)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let dtype = Dtype::from_safetensors(&entry.dtype).ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("unsupported dtype {} for {key}", entry.dtype),
                    )
                })?;
                let start = entry.data_offsets[0];
                let end = entry.data_offsets[1];
                let shape: Vec<i32> = entry.shape.into_iter().map(|d| d as i32).collect();
                tensors.insert(
                    key,
                    TensorMeta {
                        shard_idx,
                        dtype,
                        shape,
                        file_offset: data_base + start,
                        nbytes: (end - start) as usize,
                    },
                );
            }

            maps.push(MappedShard::map(&file));
            shards.push(Arc::new(file));
        }

        Ok(Self {
            shards,
            maps,
            tensors,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    /// Copy `dst.len()` bytes from `shard_idx` at `offset` (zero-syscall via mmap when mapped).
    #[inline]
    pub fn copy_bytes(&self, shard_idx: usize, offset: u64, dst: &mut [u8]) -> io::Result<()> {
        if let Some(Some(m)) = self.maps.get(shard_idx) {
            let start = offset as usize;
            let end = start + dst.len();
            let slice = m.as_slice();
            if end <= slice.len() {
                dst.copy_from_slice(&slice[start..end]);
                return Ok(());
            }
        }
        self.shards[shard_idx].read_exact_at(dst, offset)
    }

    /// Load a full tensor into an MLX array.
    pub fn load(&self, name: &str) -> io::Result<Array> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor: {name}"))
        })?;
        if let Some(Some(m)) = self.maps.get(meta.shard_idx) {
            let start = meta.file_offset as usize;
            let end = start + meta.nbytes;
            let slice = m.as_slice();
            if end <= slice.len() {
                // Temporarily enable sequential read-ahead for large full-tensor loads
                // (avoids synchronous per-page faults under MADV_RANDOM), then restore
                // MADV_RANDOM + MADV_DONTNEED so copied weights do not double-bloat the
                // OS file page cache alongside MLX unified memory.
                let large = meta.nbytes >= 256 * 1024;
                if large {
                    m.advise_range(start, meta.nbytes, libc::MADV_SEQUENTIAL);
                    m.advise_range(start, meta.nbytes, libc::MADV_WILLNEED);
                }
                let arr = Array::from_bytes(&slice[start..end], &meta.shape, meta.dtype);
                if large {
                    m.advise_range(start, meta.nbytes, libc::MADV_RANDOM);
                    m.advise_range(start, meta.nbytes, libc::MADV_DONTNEED);
                }
                return Ok(arr);
            }
        }
        let mut buf = vec![0u8; meta.nbytes];
        self.shards[meta.shard_idx].read_exact_at(&mut buf, meta.file_offset)?;
        Ok(Array::from_bytes(&buf, &meta.shape, meta.dtype))
    }

    /// Return `(raw_fd, file_offset, row_bytes)` for a single row along axis 0 so callers
    /// can issue one contiguous `pread` directly into a unified-memory Metal buffer instead
    /// of faulting individual pages through an `MADV_RANDOM` mmap.
    #[inline]
    pub fn row_file_loc(
        &self,
        name: &str,
        row: usize,
    ) -> Option<(std::os::unix::io::RawFd, u64, usize)> {
        let meta = self.tensors.get(name)?;
        let file = self.shards.get(meta.shard_idx)?;
        let total_rows = meta.shape[0] as usize;
        let row_bytes = meta.nbytes / total_rows;
        let offset = meta.file_offset + (row * row_bytes) as u64;
        Some((file.as_raw_fd(), offset, row_bytes))
    }

    /// Zero-copy view of a single row along axis 0 when the shard is memory-mapped.
    #[inline]
    pub fn row_slice(&self, name: &str, row: usize) -> Option<&[u8]> {
        let meta = self.tensors.get(name)?;
        let m = self.maps.get(meta.shard_idx)?.as_ref()?;
        let total_rows = meta.shape[0] as usize;
        let row_bytes = meta.nbytes / total_rows;
        let start = meta.file_offset as usize + row * row_bytes;
        let end = start + row_bytes;
        m.as_slice().get(start..end)
    }

    /// Read a single row along axis 0 into a pre-allocated buffer.
    pub fn read_row_into(&self, name: &str, row: usize, dst: &mut [u8]) -> io::Result<()> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("missing tensor: {name}"))
        })?;
        let total_rows = meta.shape[0] as usize;
        let row_bytes = meta.nbytes / total_rows;
        debug_assert_eq!(dst.len(), row_bytes);
        let offset = meta.file_offset + (row * row_bytes) as u64;
        self.copy_bytes(meta.shard_idx, offset, dst)
    }
}
