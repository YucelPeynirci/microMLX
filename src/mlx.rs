//! Safe Rust wrapper around the minimal C++ MLX bridge (`libmlx.dylib`).
#![allow(dead_code)]

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::ptr;

#[repr(C)]
pub struct MlxArr {
    _private: [u8; 0],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum Dtype {
    Bool = 0,
    U8 = 1,
    U16 = 2,
    U32 = 3,
    U64 = 4,
    I8 = 5,
    I16 = 6,
    I32 = 7,
    I64 = 8,
    F16 = 9,
    F32 = 10,
    BF16 = 11,
}

impl Dtype {
    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => Self::Bool,
            1 => Self::U8,
            2 => Self::U16,
            3 => Self::U32,
            4 => Self::U64,
            5 => Self::I8,
            6 => Self::I16,
            7 => Self::I32,
            8 => Self::I64,
            9 => Self::F16,
            10 => Self::F32,
            11 => Self::BF16,
            _ => Self::F32,
        }
    }

    pub fn from_safetensors(s: &str) -> Option<Self> {
        match s {
            "BOOL" => Some(Self::Bool),
            "U8" => Some(Self::U8),
            "U16" => Some(Self::U16),
            "U32" => Some(Self::U32),
            "U64" => Some(Self::U64),
            "I8" => Some(Self::I8),
            "I16" => Some(Self::I16),
            "I32" => Some(Self::I32),
            "I64" => Some(Self::I64),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            "BF16" => Some(Self::BF16),
            _ => None,
        }
    }

    pub fn byte_size(self) -> usize {
        match self {
            Self::Bool | Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 | Self::F16 | Self::BF16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 => 8,
        }
    }
}

extern "C" {
    fn mlx_c_version() -> *const c_char;
    fn mlx_c_clear_cache();
    fn mlx_c_set_cache_limit(limit: usize) -> usize;
    fn mlx_c_set_memory_limit(limit: usize) -> usize;
    fn mlx_c_get_active_memory() -> usize;
    fn mlx_c_get_cache_memory() -> usize;
    fn mlx_c_get_peak_memory() -> usize;
    fn mlx_c_reset_peak_memory();

    fn mlx_c_clone(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_free(a: *mut MlxArr);
    fn mlx_c_eval(a: *mut MlxArr);
    fn mlx_c_eval_many(arrs: *const *mut MlxArr, count: usize);
    fn mlx_c_ndim(a: *const MlxArr) -> c_int;
    fn mlx_c_dim(a: *const MlxArr, axis: c_int) -> c_int;
    fn mlx_c_size(a: *const MlxArr) -> usize;
    fn mlx_c_nbytes(a: *const MlxArr) -> usize;
    fn mlx_c_dtype(a: *const MlxArr) -> c_int;

    fn mlx_c_from_bytes(data: *const c_void, nbytes: usize, shape: *const c_int, ndim: c_int, dtype: c_int) -> *mut MlxArr;
    fn mlx_c_to_bytes(a: *const MlxArr, out: *mut c_void, max_bytes: usize) -> c_int;
    fn mlx_c_write_bytes_at(a: *mut MlxArr, byte_offset: usize, data: *const c_void, nbytes: usize) -> c_int;
    fn mlx_c_pread_at(a: *mut MlxArr, byte_offset: usize, fd: c_int, file_offset: i64, nbytes: usize) -> c_int;
    fn mlx_c_item_i32(a: *const MlxArr) -> i32;
    fn mlx_c_item_f32(a: *const MlxArr) -> f32;
    fn mlx_c_zeros(shape: *const c_int, ndim: c_int, dtype: c_int) -> *mut MlxArr;
    fn mlx_c_ones(shape: *const c_int, ndim: c_int, dtype: c_int) -> *mut MlxArr;
    fn mlx_c_full_f32(shape: *const c_int, ndim: c_int, val: f32, dtype: c_int) -> *mut MlxArr;
    fn mlx_c_full_i32(shape: *const c_int, ndim: c_int, val: i32) -> *mut MlxArr;
    fn mlx_c_full_i64(shape: *const c_int, ndim: c_int, val: i64) -> *mut MlxArr;
    fn mlx_c_arange_i32(start: i32, stop: i32, step: i32) -> *mut MlxArr;

    fn mlx_c_astype(a: *const MlxArr, dtype: c_int) -> *mut MlxArr;
    fn mlx_c_reshape(a: *const MlxArr, shape: *const c_int, ndim: c_int) -> *mut MlxArr;
    fn mlx_c_transpose(a: *const MlxArr, axes: *const c_int, ndim: c_int) -> *mut MlxArr;
    fn mlx_c_contiguous(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_broadcast_to(a: *const MlxArr, shape: *const c_int, ndim: c_int) -> *mut MlxArr;
    fn mlx_c_tile(a: *const MlxArr, reps: *const c_int, ndim: c_int) -> *mut MlxArr;
    fn mlx_c_repeat(a: *const MlxArr, repeats: c_int, axis: c_int) -> *mut MlxArr;
    fn mlx_c_concatenate(arrs: *const *mut MlxArr, count: usize, axis: c_int) -> *mut MlxArr;
    fn mlx_c_slice(a: *const MlxArr, start: *const c_int, stop: *const c_int, strides: *const c_int, ndim: c_int) -> *mut MlxArr;
    fn mlx_c_slice_update(src: *const MlxArr, upd: *const MlxArr, start: *const c_int, stop: *const c_int, ndim: c_int) -> *mut MlxArr;
    fn mlx_c_pad_axis1(a: *const MlxArr, pad_before: c_int, pad_after: c_int) -> *mut MlxArr;
    fn mlx_c_as_strided(a: *const MlxArr, shape: *const c_int, strides: *const i64, ndim: c_int, offset: usize) -> *mut MlxArr;
    fn mlx_c_take(a: *const MlxArr, indices: *const MlxArr, axis: c_int) -> *mut MlxArr;
    fn mlx_c_take_along_axis(a: *const MlxArr, indices: *const MlxArr, axis: c_int) -> *mut MlxArr;
    fn mlx_c_put_along_axis(a: *const MlxArr, indices: *const MlxArr, values: *const MlxArr, axis: c_int) -> *mut MlxArr;
    fn mlx_c_expand_dims(a: *const MlxArr, axis: c_int) -> *mut MlxArr;
    fn mlx_c_squeeze(a: *const MlxArr, axis: c_int) -> *mut MlxArr;

    fn mlx_c_add(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_sub(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_mul(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_div(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_neg(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_abs(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_sign(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_sqrt(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_exp(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_sigmoid(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_silu(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_softplus(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_maximum(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_minimum(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_where(cond: *const MlxArr, x: *const MlxArr, y: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_less(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_less_equal(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_greater(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_equal(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_logical_and(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_bitwise_xor(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_remainder(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_add_scalar_f32(a: *const MlxArr, s: f32) -> *mut MlxArr;
    fn mlx_c_mul_scalar_f32(a: *const MlxArr, s: f32) -> *mut MlxArr;
    fn mlx_c_maximum_scalar_f32(a: *const MlxArr, s: f32) -> *mut MlxArr;
    fn mlx_c_greater_scalar_f32(a: *const MlxArr, s: f32) -> *mut MlxArr;
    fn mlx_c_add_scalar_i32(a: *const MlxArr, s: i32) -> *mut MlxArr;
    fn mlx_c_mul_scalar_i32(a: *const MlxArr, s: i32) -> *mut MlxArr;
    fn mlx_c_floor_divide_scalar_i32(a: *const MlxArr, s: i32) -> *mut MlxArr;
    fn mlx_c_minimum_scalar_i32(a: *const MlxArr, s: i32) -> *mut MlxArr;
    fn mlx_c_equal_scalar_i64(a: *const MlxArr, s: i64) -> *mut MlxArr;
    fn mlx_c_sum(a: *const MlxArr, axis: c_int, keepdims: c_int) -> *mut MlxArr;
    fn mlx_c_mean(a: *const MlxArr, axis: c_int, keepdims: c_int) -> *mut MlxArr;
    fn mlx_c_softmax(a: *const MlxArr, axis: c_int) -> *mut MlxArr;
    fn mlx_c_argmax(a: *const MlxArr, axis: c_int) -> *mut MlxArr;
    fn mlx_c_argsort(a: *const MlxArr, axis: c_int) -> *mut MlxArr;
    fn mlx_c_argpartition(a: *const MlxArr, kth: c_int, axis: c_int) -> *mut MlxArr;
    fn mlx_c_matmul(a: *const MlxArr, b: *const MlxArr) -> *mut MlxArr;

    fn mlx_c_quantized_matmul(
        x: *const MlxArr,
        w: *const MlxArr,
        scales: *const MlxArr,
        biases: *const MlxArr,
        transpose: c_int,
        group_size: c_int,
        bits: c_int,
    ) -> *mut MlxArr;

    fn mlx_c_gather_qmm(
        x: *const MlxArr,
        w: *const MlxArr,
        scales: *const MlxArr,
        biases: *const MlxArr,
        lhs_indices: *const MlxArr,
        rhs_indices: *const MlxArr,
        transpose: c_int,
        group_size: c_int,
        bits: c_int,
        sorted_indices: c_int,
    ) -> *mut MlxArr;

    fn mlx_c_dequantize(
        w: *const MlxArr,
        scales: *const MlxArr,
        biases: *const MlxArr,
        group_size: c_int,
        bits: c_int,
        out_dtype: c_int,
    ) -> *mut MlxArr;

    fn mlx_c_conv1d(
        input: *const MlxArr,
        weight: *const MlxArr,
        stride: c_int,
        padding: c_int,
        dilation: c_int,
        groups: c_int,
    ) -> *mut MlxArr;

    fn mlx_c_fast_rms_norm(x: *const MlxArr, weight: *const MlxArr, eps: f32) -> *mut MlxArr;
    fn mlx_c_fast_layer_norm(x: *const MlxArr, weight: *const MlxArr, bias: *const MlxArr, eps: f32) -> *mut MlxArr;
    fn mlx_c_cos(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_sin(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_tanh(a: *const MlxArr) -> *mut MlxArr;
    fn mlx_c_fast_rope(x: *const MlxArr, dims: c_int, traditional: c_int, base: f32, scale: f32, offset: c_int) -> *mut MlxArr;
    fn mlx_c_fast_sdpa(
        q: *const MlxArr,
        k: *const MlxArr,
        v: *const MlxArr,
        scale: f32,
        mask_mode: *const c_char,
        mask_arr: *const MlxArr,
    ) -> *mut MlxArr;

    fn mlx_c_fast_gated_delta_update(
        q: *const MlxArr,
        k: *const MlxArr,
        v: *const MlxArr,
        g: *const MlxArr,
        beta: *const MlxArr,
        state: *const MlxArr,
        out_y: *mut *mut MlxArr,
        out_state: *mut *mut MlxArr,
    );
}

pub fn version() -> String {
    unsafe { CStr::from_ptr(mlx_c_version()).to_string_lossy().into_owned() }
}
pub fn clear_cache() { unsafe { mlx_c_clear_cache() } }
pub fn set_cache_limit(limit: usize) -> usize { unsafe { mlx_c_set_cache_limit(limit) } }
pub fn set_memory_limit(limit: usize) -> usize { unsafe { mlx_c_set_memory_limit(limit) } }
pub fn get_active_memory() -> usize { unsafe { mlx_c_get_active_memory() } }
pub fn get_cache_memory() -> usize { unsafe { mlx_c_get_cache_memory() } }
pub fn get_peak_memory() -> usize { unsafe { mlx_c_get_peak_memory() } }
pub fn reset_peak_memory() { unsafe { mlx_c_reset_peak_memory() } }

/// Owned MLX array handle.
pub struct Array {
    ptr: *mut MlxArr,
}

unsafe impl Send for Array {}
unsafe impl Sync for Array {}

impl Clone for Array {
    fn clone(&self) -> Self {
        Self::from_raw(unsafe { mlx_c_clone(self.ptr) })
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { mlx_c_free(self.ptr) };
        }
    }
}

impl Array {
    fn from_raw(ptr: *mut MlxArr) -> Self {
        assert!(!ptr.is_null(), "MLX returned null array");
        Self { ptr }
    }

    pub fn eval(&self) {
        unsafe { mlx_c_eval(self.ptr) };
    }

    pub fn eval_many(arrs: &[&Array]) {
        let ptrs: Vec<*mut MlxArr> = arrs.iter().map(|a| a.ptr).collect();
        unsafe { mlx_c_eval_many(ptrs.as_ptr(), ptrs.len()) };
    }

    pub fn ndim(&self) -> usize { unsafe { mlx_c_ndim(self.ptr) as usize } }
    pub fn dim(&self, axis: i32) -> i32 { unsafe { mlx_c_dim(self.ptr, axis) } }
    pub fn shape(&self) -> Vec<i32> {
        let n = self.ndim();
        (0..n).map(|i| self.dim(i as i32)).collect()
    }
    pub fn size(&self) -> usize { unsafe { mlx_c_size(self.ptr) } }
    pub fn nbytes(&self) -> usize { unsafe { mlx_c_nbytes(self.ptr) } }
    pub fn dtype(&self) -> Dtype { Dtype::from_i32(unsafe { mlx_c_dtype(self.ptr) }) }

    pub fn from_bytes(bytes: &[u8], shape: &[i32], dtype: Dtype) -> Self {
        Self::from_raw(unsafe {
            mlx_c_from_bytes(
                bytes.as_ptr() as *const c_void,
                bytes.len(),
                shape.as_ptr(),
                shape.len() as c_int,
                dtype as c_int,
            )
        })
    }

    pub fn from_i32_slice(data: &[i32], shape: &[i32]) -> Self {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes, shape, Dtype::I32)
    }

    pub fn from_i64_slice(data: &[i64], shape: &[i32]) -> Self {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes, shape, Dtype::I64)
    }

    pub fn from_f32_slice(data: &[f32], shape: &[i32]) -> Self {
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
        };
        Self::from_bytes(bytes, shape, Dtype::F32)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let n = self.nbytes();
        let mut out = vec![0u8; n];
        let rc = unsafe { mlx_c_to_bytes(self.ptr, out.as_mut_ptr() as *mut c_void, n) };
        assert_eq!(rc, 0, "mlx_c_to_bytes failed");
        out
    }

    pub fn write_bytes_at(&mut self, byte_offset: usize, data: &[u8]) {
        let rc = unsafe {
            mlx_c_write_bytes_at(
                self.ptr,
                byte_offset,
                data.as_ptr() as *const c_void,
                data.len(),
            )
        };
        assert_eq!(rc, 0, "mlx_c_write_bytes_at failed");
    }

    /// Read `nbytes` directly from `fd` at `file_offset` into this array's unified-memory
    /// buffer at `byte_offset` via `pread`, issuing one contiguous I/O instead of serial
    /// `MADV_RANDOM` mmap page faults.
    pub fn pread_at(
        &mut self,
        byte_offset: usize,
        fd: std::os::unix::io::RawFd,
        file_offset: u64,
        nbytes: usize,
    ) -> std::io::Result<()> {
        let rc = unsafe {
            mlx_c_pread_at(self.ptr, byte_offset, fd, file_offset as i64, nbytes)
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                format!("mlx_c_pread_at failed (rc={rc})"),
            ))
        }
    }

    pub fn to_vec_i32(&self) -> Vec<i32> {
        let a = if self.dtype() == Dtype::I32 { self.clone() } else { self.astype(Dtype::I32) };
        let bytes = a.to_bytes();
        bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    pub fn to_vec_f32(&self) -> Vec<f32> {
        let a = if self.dtype() == Dtype::F32 { self.clone() } else { self.astype(Dtype::F32) };
        let bytes = a.to_bytes();
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    pub fn item_i32(&self) -> i32 { unsafe { mlx_c_item_i32(self.ptr) } }
    pub fn item_f32(&self) -> f32 { unsafe { mlx_c_item_f32(self.ptr) } }

    pub fn zeros(shape: &[i32], dtype: Dtype) -> Self {
        Self::from_raw(unsafe { mlx_c_zeros(shape.as_ptr(), shape.len() as c_int, dtype as c_int) })
    }
    pub fn ones(shape: &[i32], dtype: Dtype) -> Self {
        Self::from_raw(unsafe { mlx_c_ones(shape.as_ptr(), shape.len() as c_int, dtype as c_int) })
    }
    pub fn full_f32(shape: &[i32], val: f32, dtype: Dtype) -> Self {
        Self::from_raw(unsafe { mlx_c_full_f32(shape.as_ptr(), shape.len() as c_int, val, dtype as c_int) })
    }
    pub fn full_i32(shape: &[i32], val: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_full_i32(shape.as_ptr(), shape.len() as c_int, val) })
    }
    pub fn full_i64(shape: &[i32], val: i64) -> Self {
        Self::from_raw(unsafe { mlx_c_full_i64(shape.as_ptr(), shape.len() as c_int, val) })
    }
    pub fn arange_i32(start: i32, stop: i32, step: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_arange_i32(start, stop, step) })
    }

    pub fn astype(&self, dtype: Dtype) -> Self {
        Self::from_raw(unsafe { mlx_c_astype(self.ptr, dtype as c_int) })
    }
    pub fn reshape(&self, shape: &[i32]) -> Self {
        Self::from_raw(unsafe { mlx_c_reshape(self.ptr, shape.as_ptr(), shape.len() as c_int) })
    }
    pub fn transpose(&self, axes: &[i32]) -> Self {
        Self::from_raw(unsafe { mlx_c_transpose(self.ptr, axes.as_ptr(), axes.len() as c_int) })
    }
    pub fn contiguous(&self) -> Self {
        Self::from_raw(unsafe { mlx_c_contiguous(self.ptr) })
    }
    pub fn broadcast_to(&self, shape: &[i32]) -> Self {
        Self::from_raw(unsafe { mlx_c_broadcast_to(self.ptr, shape.as_ptr(), shape.len() as c_int) })
    }
    pub fn tile(&self, reps: &[i32]) -> Self {
        Self::from_raw(unsafe { mlx_c_tile(self.ptr, reps.as_ptr(), reps.len() as c_int) })
    }
    pub fn repeat(&self, repeats: i32, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_repeat(self.ptr, repeats, axis) })
    }
    pub fn concatenate(arrs: &[&Array], axis: i32) -> Self {
        let ptrs: Vec<*mut MlxArr> = arrs.iter().map(|a| a.ptr).collect();
        Self::from_raw(unsafe { mlx_c_concatenate(ptrs.as_ptr(), ptrs.len(), axis) })
    }
    pub fn slice(&self, start: &[i32], stop: &[i32]) -> Self {
        assert_eq!(start.len(), stop.len());
        Self::from_raw(unsafe {
            mlx_c_slice(self.ptr, start.as_ptr(), stop.as_ptr(), ptr::null(), start.len() as c_int)
        })
    }
    pub fn slice_strided(&self, start: &[i32], stop: &[i32], strides: &[i32]) -> Self {
        assert_eq!(start.len(), stop.len());
        assert_eq!(start.len(), strides.len());
        Self::from_raw(unsafe {
            mlx_c_slice(self.ptr, start.as_ptr(), stop.as_ptr(), strides.as_ptr(), start.len() as c_int)
        })
    }
    pub fn slice_update(&self, upd: &Array, start: &[i32], stop: &[i32]) -> Self {
        assert_eq!(start.len(), stop.len());
        Self::from_raw(unsafe {
            mlx_c_slice_update(self.ptr, upd.ptr, start.as_ptr(), stop.as_ptr(), start.len() as c_int)
        })
    }
    pub fn pad_axis1(&self, before: i32, after: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_pad_axis1(self.ptr, before, after) })
    }
    pub fn as_strided(&self, shape: &[i32], strides: &[i64], offset: usize) -> Self {
        assert_eq!(shape.len(), strides.len());
        Self::from_raw(unsafe {
            mlx_c_as_strided(self.ptr, shape.as_ptr(), strides.as_ptr(), shape.len() as c_int, offset)
        })
    }
    pub fn take(&self, indices: &Array, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_take(self.ptr, indices.ptr, axis) })
    }
    pub fn take_along_axis(&self, indices: &Array, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_take_along_axis(self.ptr, indices.ptr, axis) })
    }
    pub fn put_along_axis(&self, indices: &Array, values: &Array, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_put_along_axis(self.ptr, indices.ptr, values.ptr, axis) })
    }
    pub fn expand_dims(&self, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_expand_dims(self.ptr, axis) })
    }
    pub fn squeeze(&self, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_squeeze(self.ptr, axis) })
    }

    pub fn add(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_add(self.ptr, b.ptr) }) }
    pub fn sub(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_sub(self.ptr, b.ptr) }) }
    pub fn mul(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_mul(self.ptr, b.ptr) }) }
    pub fn div(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_div(self.ptr, b.ptr) }) }
    pub fn neg(&self) -> Self { Self::from_raw(unsafe { mlx_c_neg(self.ptr) }) }
    pub fn abs(&self) -> Self { Self::from_raw(unsafe { mlx_c_abs(self.ptr) }) }
    pub fn sign(&self) -> Self { Self::from_raw(unsafe { mlx_c_sign(self.ptr) }) }
    pub fn sqrt(&self) -> Self { Self::from_raw(unsafe { mlx_c_sqrt(self.ptr) }) }
    pub fn exp(&self) -> Self { Self::from_raw(unsafe { mlx_c_exp(self.ptr) }) }
    pub fn sigmoid(&self) -> Self { Self::from_raw(unsafe { mlx_c_sigmoid(self.ptr) }) }
    pub fn silu(&self) -> Self { Self::from_raw(unsafe { mlx_c_silu(self.ptr) }) }
    pub fn softplus(&self) -> Self { Self::from_raw(unsafe { mlx_c_softplus(self.ptr) }) }
    pub fn maximum(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_maximum(self.ptr, b.ptr) }) }
    pub fn minimum(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_minimum(self.ptr, b.ptr) }) }
    pub fn where_cond(cond: &Array, x: &Array, y: &Array) -> Self {
        Self::from_raw(unsafe { mlx_c_where(cond.ptr, x.ptr, y.ptr) })
    }
    pub fn less(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_less(self.ptr, b.ptr) }) }
    pub fn less_equal(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_less_equal(self.ptr, b.ptr) }) }
    pub fn greater(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_greater(self.ptr, b.ptr) }) }
    pub fn equal(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_equal(self.ptr, b.ptr) }) }
    pub fn logical_and(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_logical_and(self.ptr, b.ptr) }) }
    pub fn bitwise_xor(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_bitwise_xor(self.ptr, b.ptr) }) }
    pub fn remainder(&self, b: &Array) -> Self { Self::from_raw(unsafe { mlx_c_remainder(self.ptr, b.ptr) }) }

    pub fn add_f32(&self, s: f32) -> Self { Self::from_raw(unsafe { mlx_c_add_scalar_f32(self.ptr, s) }) }
    pub fn mul_f32(&self, s: f32) -> Self { Self::from_raw(unsafe { mlx_c_mul_scalar_f32(self.ptr, s) }) }
    pub fn maximum_f32(&self, s: f32) -> Self { Self::from_raw(unsafe { mlx_c_maximum_scalar_f32(self.ptr, s) }) }
    pub fn greater_f32(&self, s: f32) -> Self { Self::from_raw(unsafe { mlx_c_greater_scalar_f32(self.ptr, s) }) }
    pub fn add_i32(&self, s: i32) -> Self { Self::from_raw(unsafe { mlx_c_add_scalar_i32(self.ptr, s) }) }
    pub fn mul_i32(&self, s: i32) -> Self { Self::from_raw(unsafe { mlx_c_mul_scalar_i32(self.ptr, s) }) }
    pub fn floor_div_i32(&self, s: i32) -> Self { Self::from_raw(unsafe { mlx_c_floor_divide_scalar_i32(self.ptr, s) }) }
    pub fn minimum_i32(&self, s: i32) -> Self { Self::from_raw(unsafe { mlx_c_minimum_scalar_i32(self.ptr, s) }) }
    pub fn equal_i64(&self, s: i64) -> Self { Self::from_raw(unsafe { mlx_c_equal_scalar_i64(self.ptr, s) }) }

    pub fn sum(&self, axis: i32, keepdims: bool) -> Self {
        Self::from_raw(unsafe { mlx_c_sum(self.ptr, axis, keepdims as c_int) })
    }
    pub fn mean(&self, axis: i32, keepdims: bool) -> Self {
        Self::from_raw(unsafe { mlx_c_mean(self.ptr, axis, keepdims as c_int) })
    }
    pub fn softmax(&self, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_softmax(self.ptr, axis) })
    }
    pub fn argmax(&self, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_argmax(self.ptr, axis) })
    }
    pub fn argsort(&self, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_argsort(self.ptr, axis) })
    }
    pub fn argpartition(&self, kth: i32, axis: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_argpartition(self.ptr, kth, axis) })
    }
    pub fn matmul(&self, b: &Array) -> Self {
        Self::from_raw(unsafe { mlx_c_matmul(self.ptr, b.ptr) })
    }

    pub fn quantized_matmul(
        x: &Array,
        w: &Array,
        scales: &Array,
        biases: Option<&Array>,
        transpose: bool,
        group_size: i32,
        bits: i32,
    ) -> Self {
        Self::from_raw(unsafe {
            mlx_c_quantized_matmul(
                x.ptr,
                w.ptr,
                scales.ptr,
                biases.map_or(ptr::null(), |b| b.ptr),
                transpose as c_int,
                group_size,
                bits,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gather_qmm(
        x: &Array,
        w: &Array,
        scales: &Array,
        biases: Option<&Array>,
        lhs_indices: Option<&Array>,
        rhs_indices: Option<&Array>,
        transpose: bool,
        group_size: i32,
        bits: i32,
        sorted_indices: bool,
    ) -> Self {
        Self::from_raw(unsafe {
            mlx_c_gather_qmm(
                x.ptr,
                w.ptr,
                scales.ptr,
                biases.map_or(ptr::null(), |b| b.ptr),
                lhs_indices.map_or(ptr::null(), |i| i.ptr),
                rhs_indices.map_or(ptr::null(), |i| i.ptr),
                transpose as c_int,
                group_size,
                bits,
                sorted_indices as c_int,
            )
        })
    }

    pub fn dequantize(
        w: &Array,
        scales: &Array,
        biases: Option<&Array>,
        group_size: i32,
        bits: i32,
        out_dtype: Dtype,
    ) -> Self {
        Self::from_raw(unsafe {
            mlx_c_dequantize(
                w.ptr,
                scales.ptr,
                biases.map_or(ptr::null(), |b| b.ptr),
                group_size,
                bits,
                out_dtype as c_int,
            )
        })
    }

    pub fn conv1d(input: &Array, weight: &Array, stride: i32, padding: i32, dilation: i32, groups: i32) -> Self {
        Self::from_raw(unsafe { mlx_c_conv1d(input.ptr, weight.ptr, stride, padding, dilation, groups) })
    }

    pub fn cos(&self) -> Self { Self::from_raw(unsafe { mlx_c_cos(self.ptr) }) }
    pub fn sin(&self) -> Self { Self::from_raw(unsafe { mlx_c_sin(self.ptr) }) }
    pub fn tanh(&self) -> Self { Self::from_raw(unsafe { mlx_c_tanh(self.ptr) }) }
    pub fn gelu_tanh(&self) -> Self {
        // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        let x3 = self.mul(self).mul(self);
        let inner = self.add(&x3.mul_f32(0.044715)).mul_f32(0.7978845608);
        self.mul(&inner.tanh().add_f32(1.0)).mul_f32(0.5)
    }

    pub fn fast_rms_norm(x: &Array, weight: Option<&Array>, eps: f32) -> Self {
        Self::from_raw(unsafe {
            mlx_c_fast_rms_norm(x.ptr, weight.map_or(ptr::null(), |w| w.ptr), eps)
        })
    }

    pub fn fast_layer_norm(x: &Array, weight: Option<&Array>, bias: Option<&Array>, eps: f32) -> Self {
        Self::from_raw(unsafe {
            mlx_c_fast_layer_norm(
                x.ptr,
                weight.map_or(ptr::null(), |w| w.ptr),
                bias.map_or(ptr::null(), |b| b.ptr),
                eps,
            )
        })
    }

    pub fn fast_rope(x: &Array, dims: i32, traditional: bool, base: f32, scale: f32, offset: i32) -> Self {
        Self::from_raw(unsafe {
            mlx_c_fast_rope(x.ptr, dims, traditional as c_int, base, scale, offset)
        })
    }

    pub fn fast_sdpa(
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        mask_mode: &str,
        mask_arr: Option<&Array>,
    ) -> Self {
        let mode = CString::new(mask_mode).unwrap();
        Self::from_raw(unsafe {
            mlx_c_fast_sdpa(
                q.ptr,
                k.ptr,
                v.ptr,
                scale,
                mode.as_ptr(),
                mask_arr.map_or(ptr::null(), |m| m.ptr),
            )
        })
    }

    pub fn fast_gated_delta_update(
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
        state: Option<&Array>,
    ) -> (Self, Self) {
        let mut out_y: *mut MlxArr = ptr::null_mut();
        let mut out_state: *mut MlxArr = ptr::null_mut();
        unsafe {
            mlx_c_fast_gated_delta_update(
                q.ptr,
                k.ptr,
                v.ptr,
                g.ptr,
                beta.ptr,
                state.map_or(ptr::null(), |s| s.ptr),
                &mut out_y,
                &mut out_state,
            );
        }
        (Self::from_raw(out_y), Self::from_raw(out_state))
    }
}
