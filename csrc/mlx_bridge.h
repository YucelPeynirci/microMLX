#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MlxArr MlxArr;

enum MlxDtype {
    MLX_BOOL = 0,
    MLX_UINT8 = 1,
    MLX_UINT16 = 2,
    MLX_UINT32 = 3,
    MLX_UINT64 = 4,
    MLX_INT8 = 5,
    MLX_INT16 = 6,
    MLX_INT32 = 7,
    MLX_INT64 = 8,
    MLX_FLOAT16 = 9,
    MLX_FLOAT32 = 10,
    MLX_BFLOAT16 = 11,
};

// Runtime / memory
const char* mlx_c_version(void);
void mlx_c_clear_cache(void);
size_t mlx_c_set_cache_limit(size_t limit);
size_t mlx_c_set_memory_limit(size_t limit);
size_t mlx_c_get_active_memory(void);
size_t mlx_c_get_cache_memory(void);
size_t mlx_c_get_peak_memory(void);
void mlx_c_reset_peak_memory(void);

// Lifecycle & metadata
MlxArr* mlx_c_clone(const MlxArr* a);
void mlx_c_free(MlxArr* a);
void mlx_c_eval(MlxArr* a);
void mlx_c_eval_many(MlxArr* const* arrs, size_t count);
int mlx_c_ndim(const MlxArr* a);
int mlx_c_dim(const MlxArr* a, int axis);
size_t mlx_c_size(const MlxArr* a);
size_t mlx_c_nbytes(const MlxArr* a);
int mlx_c_dtype(const MlxArr* a);

// Construction & host transfer
MlxArr* mlx_c_from_bytes(const void* data, size_t nbytes, const int* shape, int ndim, int dtype);
int mlx_c_to_bytes(const MlxArr* a, void* out, size_t max_bytes);
int mlx_c_write_bytes_at(MlxArr* a, size_t byte_offset, const void* data, size_t nbytes);
int mlx_c_pread_at(MlxArr* a, size_t byte_offset, int fd, int64_t file_offset, size_t nbytes);
int32_t mlx_c_item_i32(const MlxArr* a);
float mlx_c_item_f32(const MlxArr* a);
MlxArr* mlx_c_zeros(const int* shape, int ndim, int dtype);
MlxArr* mlx_c_ones(const int* shape, int ndim, int dtype);
MlxArr* mlx_c_full_f32(const int* shape, int ndim, float val, int dtype);
MlxArr* mlx_c_full_i32(const int* shape, int ndim, int32_t val);
MlxArr* mlx_c_full_i64(const int* shape, int ndim, int64_t val);
MlxArr* mlx_c_arange_i32(int32_t start, int32_t stop, int32_t step);

// Shape / layout / indexing
MlxArr* mlx_c_astype(const MlxArr* a, int dtype);
MlxArr* mlx_c_reshape(const MlxArr* a, const int* shape, int ndim);
MlxArr* mlx_c_transpose(const MlxArr* a, const int* axes, int ndim);
MlxArr* mlx_c_contiguous(const MlxArr* a);
MlxArr* mlx_c_broadcast_to(const MlxArr* a, const int* shape, int ndim);
MlxArr* mlx_c_tile(const MlxArr* a, const int* reps, int ndim);
MlxArr* mlx_c_repeat(const MlxArr* a, int repeats, int axis);
MlxArr* mlx_c_concatenate(MlxArr* const* arrs, size_t count, int axis);
MlxArr* mlx_c_slice(const MlxArr* a, const int* start, const int* stop, const int* strides, int ndim);
MlxArr* mlx_c_slice_update(const MlxArr* src, const MlxArr* upd, const int* start, const int* stop, int ndim);
MlxArr* mlx_c_pad_axis1(const MlxArr* a, int pad_before, int pad_after);
MlxArr* mlx_c_as_strided(const MlxArr* a, const int* shape, const int64_t* strides, int ndim, size_t offset);
MlxArr* mlx_c_take(const MlxArr* a, const MlxArr* indices, int axis);
MlxArr* mlx_c_take_along_axis(const MlxArr* a, const MlxArr* indices, int axis);
MlxArr* mlx_c_put_along_axis(const MlxArr* a, const MlxArr* indices, const MlxArr* values, int axis);
MlxArr* mlx_c_expand_dims(const MlxArr* a, int axis);
MlxArr* mlx_c_squeeze(const MlxArr* a, int axis);

// Elementwise & math
MlxArr* mlx_c_add(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_sub(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_mul(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_div(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_neg(const MlxArr* a);
MlxArr* mlx_c_abs(const MlxArr* a);
MlxArr* mlx_c_sign(const MlxArr* a);
MlxArr* mlx_c_sqrt(const MlxArr* a);
MlxArr* mlx_c_exp(const MlxArr* a);
MlxArr* mlx_c_sigmoid(const MlxArr* a);
MlxArr* mlx_c_silu(const MlxArr* a);
MlxArr* mlx_c_softplus(const MlxArr* a);
MlxArr* mlx_c_maximum(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_minimum(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_where(const MlxArr* cond, const MlxArr* x, const MlxArr* y);
MlxArr* mlx_c_less(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_less_equal(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_greater(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_equal(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_logical_and(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_bitwise_xor(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_remainder(const MlxArr* a, const MlxArr* b);
MlxArr* mlx_c_add_scalar_f32(const MlxArr* a, float s);
MlxArr* mlx_c_mul_scalar_f32(const MlxArr* a, float s);
MlxArr* mlx_c_maximum_scalar_f32(const MlxArr* a, float s);
MlxArr* mlx_c_greater_scalar_f32(const MlxArr* a, float s);
MlxArr* mlx_c_add_scalar_i32(const MlxArr* a, int32_t s);
MlxArr* mlx_c_mul_scalar_i32(const MlxArr* a, int32_t s);
MlxArr* mlx_c_floor_divide_scalar_i32(const MlxArr* a, int32_t s);
MlxArr* mlx_c_minimum_scalar_i32(const MlxArr* a, int32_t s);
MlxArr* mlx_c_equal_scalar_i64(const MlxArr* a, int64_t s);
MlxArr* mlx_c_sum(const MlxArr* a, int axis, int keepdims);
MlxArr* mlx_c_mean(const MlxArr* a, int axis, int keepdims);
MlxArr* mlx_c_softmax(const MlxArr* a, int axis);
MlxArr* mlx_c_argmax(const MlxArr* a, int axis);
MlxArr* mlx_c_argsort(const MlxArr* a, int axis);
MlxArr* mlx_c_argpartition(const MlxArr* a, int kth, int axis);
MlxArr* mlx_c_matmul(const MlxArr* a, const MlxArr* b);

// Neural & fast Metal ops
MlxArr* mlx_c_quantized_matmul(
    const MlxArr* x,
    const MlxArr* w,
    const MlxArr* scales,
    const MlxArr* biases,
    int transpose,
    int group_size,
    int bits);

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
    int sorted_indices);

MlxArr* mlx_c_dequantize(
    const MlxArr* w,
    const MlxArr* scales,
    const MlxArr* biases,
    int group_size,
    int bits,
    int out_dtype);

MlxArr* mlx_c_conv1d(
    const MlxArr* input,
    const MlxArr* weight,
    int stride,
    int padding,
    int dilation,
    int groups);

MlxArr* mlx_c_fast_rms_norm(const MlxArr* x, const MlxArr* weight, float eps);
MlxArr* mlx_c_fast_layer_norm(const MlxArr* x, const MlxArr* weight, const MlxArr* bias, float eps);
MlxArr* mlx_c_cos(const MlxArr* a);
MlxArr* mlx_c_sin(const MlxArr* a);
MlxArr* mlx_c_tanh(const MlxArr* a);
MlxArr* mlx_c_fast_rope(const MlxArr* x, int dims, int traditional, float base, float scale, int offset);
MlxArr* mlx_c_fast_sdpa(
    const MlxArr* q,
    const MlxArr* k,
    const MlxArr* v,
    float scale,
    const char* mask_mode,
    const MlxArr* mask_arr);

void mlx_c_fast_gated_delta_update(
    const MlxArr* q,
    const MlxArr* k,
    const MlxArr* v,
    const MlxArr* g,
    const MlxArr* beta,
    const MlxArr* state,
    MlxArr** out_y,
    MlxArr** out_state);

#ifdef __cplusplus
}
#endif
