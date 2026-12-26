#include "mlx_bridge.h"

#include <mlx/mlx.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <string>
#include <unistd.h>
#include <vector>

namespace mx = mlx::core;

struct MlxArr {
    mx::array arr;
    explicit MlxArr(mx::array&& a) : arr(std::move(a)) {}
    explicit MlxArr(const mx::array& a) : arr(a) {}
};

static mx::Dtype to_dtype(int d) {
    switch (d) {
        case MLX_BOOL: return mx::bool_;
        case MLX_UINT8: return mx::uint8;
        case MLX_UINT16: return mx::uint16;
        case MLX_UINT32: return mx::uint32;
        case MLX_UINT64: return mx::uint64;
        case MLX_INT8: return mx::int8;
        case MLX_INT16: return mx::int16;
        case MLX_INT32: return mx::int32;
        case MLX_INT64: return mx::int64;
        case MLX_FLOAT16: return mx::float16;
        case MLX_FLOAT32: return mx::float32;
        case MLX_BFLOAT16: return mx::bfloat16;
        default: return mx::float32;
    }
}

static int from_dtype(mx::Dtype d) {
    switch (d.val()) {
        case mx::Dtype::Val::bool_: return MLX_BOOL;
        case mx::Dtype::Val::uint8: return MLX_UINT8;
        case mx::Dtype::Val::uint16: return MLX_UINT16;
        case mx::Dtype::Val::uint32: return MLX_UINT32;
        case mx::Dtype::Val::uint64: return MLX_UINT64;
        case mx::Dtype::Val::int8: return MLX_INT8;
        case mx::Dtype::Val::int16: return MLX_INT16;
        case mx::Dtype::Val::int32: return MLX_INT32;
        case mx::Dtype::Val::int64: return MLX_INT64;
        case mx::Dtype::Val::float16: return MLX_FLOAT16;
        case mx::Dtype::Val::float32: return MLX_FLOAT32;
        case mx::Dtype::Val::bfloat16: return MLX_BFLOAT16;
        default: return MLX_FLOAT32;
    }
}

static mx::Shape to_shape(const int* shape, int ndim) {
    mx::Shape s;
    s.reserve(ndim);
    for (int i = 0; i < ndim; ++i) s.push_back(shape[i]);
    return s;
}

static inline MlxArr* wrap(mx::array&& a) {
    return new MlxArr(std::move(a));
}

extern "C" {

const char* mlx_c_version(void) { return mx::version(); }
void mlx_c_clear_cache(void) { mx::clear_cache(); }
size_t mlx_c_set_cache_limit(size_t limit) { return mx::set_cache_limit(limit); }
size_t mlx_c_set_memory_limit(size_t limit) { return mx::set_memory_limit(limit); }
size_t mlx_c_get_active_memory(void) { return mx::get_active_memory(); }
size_t mlx_c_get_cache_memory(void) { return mx::get_cache_memory(); }
size_t mlx_c_get_peak_memory(void) { return mx::get_peak_memory(); }
void mlx_c_reset_peak_memory(void) { mx::reset_peak_memory(); }

MlxArr* mlx_c_clone(const MlxArr* a) { return new MlxArr(a->arr); }
void mlx_c_free(MlxArr* a) { delete a; }
void mlx_c_eval(MlxArr* a) {
    try {
        mx::eval(a->arr);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "microMLX mlx_c_eval exception: %s\n", e.what());
    }
}

void mlx_c_eval_many(MlxArr* const* arrs, size_t count) {
    try {
        std::vector<mx::array> v;
        v.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (arrs[i]) v.push_back(arrs[i]->arr);
        }
        if (!v.empty()) mx::eval(v);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "microMLX mlx_c_eval_many exception: %s\n", e.what());
    }
}

int mlx_c_ndim(const MlxArr* a) { return static_cast<int>(a->arr.ndim()); }
int mlx_c_dim(const MlxArr* a, int axis) { return a->arr.shape(axis); }
size_t mlx_c_size(const MlxArr* a) { return a->arr.size(); }
size_t mlx_c_nbytes(const MlxArr* a) { return a->arr.nbytes(); }
int mlx_c_dtype(const MlxArr* a) { return from_dtype(a->arr.dtype()); }

MlxArr* mlx_c_from_bytes(const void* data, size_t nbytes, const int* shape, int ndim, int dtype) {
    void* buf = std::malloc(nbytes > 0 ? nbytes : 1);
    if (!buf) return nullptr;
    if (nbytes > 0 && data) std::memcpy(buf, data, nbytes);
    return wrap(mx::array(buf, to_shape(shape, ndim), to_dtype(dtype), std::free));
}

int mlx_c_to_bytes(const MlxArr* a, void* out, size_t max_bytes) {
    try {
        mx::array c = mx::contiguous(a->arr);
        mx::eval(c);
        size_t n = c.nbytes();
        if (n > max_bytes) return -1;
        if (n > 0) std::memcpy(out, c.data<uint8_t>(), n);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "microMLX mlx_c_to_bytes exception: %s\n", e.what());
        return -1;
    }
}

int mlx_c_write_bytes_at(MlxArr* a, size_t byte_offset, const void* data, size_t nbytes) {
    try {
        mx::eval(a->arr);
        if (byte_offset + nbytes > a->arr.nbytes()) return -1;
        if (nbytes > 0 && data) {
            std::memcpy(a->arr.data<uint8_t>() + byte_offset, data, nbytes);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "microMLX mlx_c_write_bytes_at exception: %s\n", e.what());
        return -1;
    }
}

int mlx_c_pread_at(MlxArr* a, size_t byte_offset, int fd, int64_t file_offset, size_t nbytes) {
    try {
        mx::eval(a->arr);
        if (byte_offset + nbytes > a->arr.nbytes()) return -1;
        uint8_t* dst = a->arr.data<uint8_t>() + byte_offset;
        size_t done = 0;
        while (done < nbytes) {
            ssize_t n = ::pread(fd, dst + done, nbytes - done, static_cast<off_t>(file_offset + static_cast<int64_t>(done)));
            if (n > 0) {
                done += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                return -1;
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "microMLX mlx_c_pread_at exception: %s\n", e.what());
        return -1;
    }
}

int32_t mlx_c_item_i32(const MlxArr* a) {
    mx::array x = a->arr.dtype() == mx::int32 ? a->arr : mx::astype(a->arr, mx::int32);
    mx::eval(x);
    return x.item<int32_t>();
}

float mlx_c_item_f32(const MlxArr* a) {
    mx::array x = a->arr.dtype() == mx::float32 ? a->arr : mx::astype(a->arr, mx::float32);
    mx::eval(x);
    return x.item<float>();
}

MlxArr* mlx_c_zeros(const int* shape, int ndim, int dtype) {
    return wrap(mx::zeros(to_shape(shape, ndim), to_dtype(dtype)));
}

MlxArr* mlx_c_ones(const int* shape, int ndim, int dtype) {
    return wrap(mx::ones(to_shape(shape, ndim), to_dtype(dtype)));
}

MlxArr* mlx_c_full_f32(const int* shape, int ndim, float val, int dtype) {
    return wrap(mx::full(to_shape(shape, ndim), val, to_dtype(dtype)));
}

MlxArr* mlx_c_full_i32(const int* shape, int ndim, int32_t val) {
    return wrap(mx::full(to_shape(shape, ndim), val, mx::int32));
}

MlxArr* mlx_c_full_i64(const int* shape, int ndim, int64_t val) {
    return wrap(mx::full(to_shape(shape, ndim), val, mx::int64));
}

MlxArr* mlx_c_arange_i32(int32_t start, int32_t stop, int32_t step) {
    return wrap(mx::arange(start, stop, step, mx::int32));
}

MlxArr* mlx_c_astype(const MlxArr* a, int dtype) { return wrap(mx::astype(a->arr, to_dtype(dtype))); }
MlxArr* mlx_c_reshape(const MlxArr* a, const int* shape, int ndim) { return wrap(mx::reshape(a->arr, to_shape(shape, ndim))); }

MlxArr* mlx_c_transpose(const MlxArr* a, const int* axes, int ndim) {
    std::vector<int> ax(axes, axes + ndim);
    return wrap(mx::transpose(a->arr, ax));
}

MlxArr* mlx_c_contiguous(const MlxArr* a) { return wrap(mx::contiguous(a->arr)); }
MlxArr* mlx_c_broadcast_to(const MlxArr* a, const int* shape, int ndim) { return wrap(mx::broadcast_to(a->arr, to_shape(shape, ndim))); }

MlxArr* mlx_c_tile(const MlxArr* a, const int* reps, int ndim) {
    std::vector<int> r(reps, reps + ndim);
    return wrap(mx::tile(a->arr, r));
}

MlxArr* mlx_c_repeat(const MlxArr* a, int repeats, int axis) {
    return wrap(mx::repeat(a->arr, repeats, axis));
}

MlxArr* mlx_c_concatenate(MlxArr* const* arrs, size_t count, int axis) {
    std::vector<mx::array> v;
    v.reserve(count);
    for (size_t i = 0; i < count; ++i) v.push_back(arrs[i]->arr);
    return wrap(mx::concatenate(v, axis));
}

MlxArr* mlx_c_slice(const MlxArr* a, const int* start, const int* stop, const int* strides, int ndim) {
    if (strides) {
        return wrap(mx::slice(a->arr, to_shape(start, ndim), to_shape(stop, ndim), to_shape(strides, ndim)));
    }
    return wrap(mx::slice(a->arr, to_shape(start, ndim), to_shape(stop, ndim)));
}

MlxArr* mlx_c_slice_update(const MlxArr* src, const MlxArr* upd, const int* start, const int* stop, int ndim) {
    return wrap(mx::slice_update(src->arr, upd->arr, to_shape(start, ndim), to_shape(stop, ndim)));
}

MlxArr* mlx_c_pad_axis1(const MlxArr* a, int pad_before, int pad_after) {
    std::vector<std::pair<int, int>> pads(a->arr.ndim(), {0, 0});
    pads[1] = {pad_before, pad_after};
    return wrap(mx::pad(a->arr, pads));
}

MlxArr* mlx_c_as_strided(const MlxArr* a, const int* shape, const int64_t* strides, int ndim, size_t offset) {
    mx::Strides st(strides, strides + ndim);
    return wrap(mx::as_strided(a->arr, to_shape(shape, ndim), st, offset));
}

MlxArr* mlx_c_take(const MlxArr* a, const MlxArr* indices, int axis) { return wrap(mx::take(a->arr, indices->arr, axis)); }
MlxArr* mlx_c_take_along_axis(const MlxArr* a, const MlxArr* indices, int axis) { return wrap(mx::take_along_axis(a->arr, indices->arr, axis)); }
MlxArr* mlx_c_put_along_axis(const MlxArr* a, const MlxArr* indices, const MlxArr* values, int axis) { return wrap(mx::put_along_axis(a->arr, indices->arr, values->arr, axis)); }
MlxArr* mlx_c_expand_dims(const MlxArr* a, int axis) { return wrap(mx::expand_dims(a->arr, axis)); }
MlxArr* mlx_c_squeeze(const MlxArr* a, int axis) { return wrap(mx::squeeze(a->arr, axis)); }

MlxArr* mlx_c_add(const MlxArr* a, const MlxArr* b) { return wrap(mx::add(a->arr, b->arr)); }
MlxArr* mlx_c_sub(const MlxArr* a, const MlxArr* b) { return wrap(mx::subtract(a->arr, b->arr)); }
MlxArr* mlx_c_mul(const MlxArr* a, const MlxArr* b) { return wrap(mx::multiply(a->arr, b->arr)); }
MlxArr* mlx_c_div(const MlxArr* a, const MlxArr* b) { return wrap(mx::divide(a->arr, b->arr)); }
MlxArr* mlx_c_neg(const MlxArr* a) { return wrap(mx::negative(a->arr)); }
MlxArr* mlx_c_abs(const MlxArr* a) { return wrap(mx::abs(a->arr)); }
MlxArr* mlx_c_sign(const MlxArr* a) { return wrap(mx::sign(a->arr)); }
MlxArr* mlx_c_sqrt(const MlxArr* a) { return wrap(mx::sqrt(a->arr)); }
MlxArr* mlx_c_exp(const MlxArr* a) { return wrap(mx::exp(a->arr)); }
MlxArr* mlx_c_sigmoid(const MlxArr* a) { return wrap(mx::sigmoid(a->arr)); }
MlxArr* mlx_c_silu(const MlxArr* a) { return wrap(mx::multiply(a->arr, mx::sigmoid(a->arr))); }
MlxArr* mlx_c_softplus(const MlxArr* a) {
    // logaddexp(x, 0) in float32 for numerical stability
    mx::array x = mx::astype(a->arr, mx::float32);
    return wrap(mx::logaddexp(x, mx::array(0.0f)));
}
MlxArr* mlx_c_maximum(const MlxArr* a, const MlxArr* b) { return wrap(mx::maximum(a->arr, b->arr)); }
MlxArr* mlx_c_minimum(const MlxArr* a, const MlxArr* b) { return wrap(mx::minimum(a->arr, b->arr)); }
MlxArr* mlx_c_where(const MlxArr* cond, const MlxArr* x, const MlxArr* y) { return wrap(mx::where(cond->arr, x->arr, y->arr)); }
MlxArr* mlx_c_less(const MlxArr* a, const MlxArr* b) { return wrap(mx::less(a->arr, b->arr)); }
MlxArr* mlx_c_less_equal(const MlxArr* a, const MlxArr* b) { return wrap(mx::less_equal(a->arr, b->arr)); }
MlxArr* mlx_c_greater(const MlxArr* a, const MlxArr* b) { return wrap(mx::greater(a->arr, b->arr)); }
MlxArr* mlx_c_equal(const MlxArr* a, const MlxArr* b) { return wrap(mx::equal(a->arr, b->arr)); }
MlxArr* mlx_c_logical_and(const MlxArr* a, const MlxArr* b) { return wrap(mx::logical_and(a->arr, b->arr)); }
MlxArr* mlx_c_bitwise_xor(const MlxArr* a, const MlxArr* b) { return wrap(mx::bitwise_xor(a->arr, b->arr)); }
MlxArr* mlx_c_remainder(const MlxArr* a, const MlxArr* b) { return wrap(mx::remainder(a->arr, b->arr)); }

MlxArr* mlx_c_add_scalar_f32(const MlxArr* a, float s) { return wrap(mx::add(a->arr, mx::array(s, a->arr.dtype()))); }
MlxArr* mlx_c_mul_scalar_f32(const MlxArr* a, float s) { return wrap(mx::multiply(a->arr, mx::array(s, a->arr.dtype()))); }
MlxArr* mlx_c_maximum_scalar_f32(const MlxArr* a, float s) { return wrap(mx::maximum(a->arr, mx::array(s, a->arr.dtype()))); }
MlxArr* mlx_c_greater_scalar_f32(const MlxArr* a, float s) { return wrap(mx::greater(a->arr, mx::array(s, a->arr.dtype()))); }
MlxArr* mlx_c_add_scalar_i32(const MlxArr* a, int32_t s) { return wrap(mx::add(a->arr, mx::array(s, mx::int32))); }
MlxArr* mlx_c_mul_scalar_i32(const MlxArr* a, int32_t s) { return wrap(mx::multiply(a->arr, mx::array(s, mx::int32))); }
MlxArr* mlx_c_floor_divide_scalar_i32(const MlxArr* a, int32_t s) { return wrap(mx::floor_divide(a->arr, mx::array(s, mx::int32))); }
MlxArr* mlx_c_minimum_scalar_i32(const MlxArr* a, int32_t s) { return wrap(mx::minimum(a->arr, mx::array(s, mx::int32))); }
MlxArr* mlx_c_equal_scalar_i64(const MlxArr* a, int64_t s) { return wrap(mx::equal(a->arr, mx::array(s, mx::int64))); }

MlxArr* mlx_c_sum(const MlxArr* a, int axis, int keepdims) { return wrap(mx::sum(a->arr, axis, keepdims != 0)); }
MlxArr* mlx_c_mean(const MlxArr* a, int axis, int keepdims) { return wrap(mx::mean(a->arr, axis, keepdims != 0)); }
MlxArr* mlx_c_softmax(const MlxArr* a, int axis) { return wrap(mx::softmax(a->arr, axis, true)); }
MlxArr* mlx_c_argmax(const MlxArr* a, int axis) { return wrap(mx::argmax(a->arr, axis)); }
MlxArr* mlx_c_argsort(const MlxArr* a, int axis) { return wrap(mx::argsort(a->arr, axis)); }
MlxArr* mlx_c_argpartition(const MlxArr* a, int kth, int axis) { return wrap(mx::argpartition(a->arr, kth, axis)); }
MlxArr* mlx_c_matmul(const MlxArr* a, const MlxArr* b) { return wrap(mx::matmul(a->arr, b->arr)); }

MlxArr* mlx_c_quantized_matmul(
    const MlxArr* x,
    const MlxArr* w,
    const MlxArr* scales,
    const MlxArr* biases,
    int transpose,
    int group_size,
    int bits) {
    std::optional<mx::array> b = biases ? std::optional<mx::array>(biases->arr) : std::nullopt;
    return wrap(mx::quantized_matmul(
        x->arr, w->arr, scales->arr, b, transpose != 0, group_size, bits, "affine"));
}

MlxArr* mlx_c_gather_qmm(
    const MlxArr* x,
    const MlxArr* w,
    const MlxArr* scales,
    const MlxArr* biases,
    const MlxArr* lhs_indices,
    const MlxArr* rhs_indices,
    int transpose,
    int group_size,
    int bits,
    int sorted_indices) {
    std::optional<mx::array> b = biases ? std::optional<mx::array>(biases->arr) : std::nullopt;
    std::optional<mx::array> lhs = lhs_indices ? std::optional<mx::array>(lhs_indices->arr) : std::nullopt;
    std::optional<mx::array> rhs = rhs_indices ? std::optional<mx::array>(rhs_indices->arr) : std::nullopt;
    return wrap(mx::gather_qmm(
        x->arr, w->arr, scales->arr, b, lhs, rhs, transpose != 0, group_size, bits, "affine", std::nullopt, sorted_indices != 0));
}

MlxArr* mlx_c_dequantize(
    const MlxArr* w,
    const MlxArr* scales,
    const MlxArr* biases,
    int group_size,
    int bits,
    int out_dtype) {
    std::optional<mx::array> b = biases ? std::optional<mx::array>(biases->arr) : std::nullopt;
    return wrap(mx::dequantize(w->arr, scales->arr, b, group_size, bits, "affine", std::nullopt, to_dtype(out_dtype)));
}

MlxArr* mlx_c_conv1d(
    const MlxArr* input,
    const MlxArr* weight,
    int stride,
    int padding,
    int dilation,
    int groups) {
    return wrap(mx::conv1d(input->arr, weight->arr, stride, padding, dilation, groups));
}

MlxArr* mlx_c_fast_rms_norm(const MlxArr* x, const MlxArr* weight, float eps) {
    std::optional<mx::array> w = weight ? std::optional<mx::array>(weight->arr) : std::nullopt;
    return wrap(mx::fast::rms_norm(x->arr, w, eps));
}

MlxArr* mlx_c_fast_layer_norm(const MlxArr* x, const MlxArr* weight, const MlxArr* bias, float eps) {
    std::optional<mx::array> w = weight ? std::optional<mx::array>(weight->arr) : std::nullopt;
    std::optional<mx::array> b = bias ? std::optional<mx::array>(bias->arr) : std::nullopt;
    return wrap(mx::fast::layer_norm(x->arr, w, b, eps));
}

MlxArr* mlx_c_cos(const MlxArr* a) { return wrap(mx::cos(a->arr)); }
MlxArr* mlx_c_sin(const MlxArr* a) { return wrap(mx::sin(a->arr)); }
MlxArr* mlx_c_tanh(const MlxArr* a) { return wrap(mx::tanh(a->arr)); }

MlxArr* mlx_c_fast_rope(const MlxArr* x, int dims, int traditional, float base, float scale, int offset) {
    return wrap(mx::fast::rope(x->arr, dims, traditional != 0, base, scale, offset));
}

MlxArr* mlx_c_fast_sdpa(
    const MlxArr* q,
    const MlxArr* k,
    const MlxArr* v,
    float scale,
    const char* mask_mode,
    const MlxArr* mask_arr) {
    std::string mode = mask_mode ? std::string(mask_mode) : std::string();
    std::optional<mx::array> m = mask_arr ? std::optional<mx::array>(mask_arr->arr) : std::nullopt;
    return wrap(mx::fast::scaled_dot_product_attention(q->arr, k->arr, v->arr, scale, -1, mode, m));
}

void mlx_c_fast_gated_delta_update(
    const MlxArr* q,
    const MlxArr* k,
    const MlxArr* v,
    const MlxArr* g,
    const MlxArr* beta,
    const MlxArr* state,
    MlxArr** out_y,
    MlxArr** out_state) {
    std::optional<mx::array> st = state ? std::optional<mx::array>(state->arr) : std::nullopt;
    auto res = mx::fast::gated_delta_update(q->arr, k->arr, v->arr, g->arr, beta->arr, st);
    *out_y = wrap(std::move(res[0]));
    *out_state = wrap(std::move(res[1]));
}

} // extern "C"
