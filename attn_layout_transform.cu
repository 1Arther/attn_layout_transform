#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                  \
                         __FILE__, __LINE__, cudaGetErrorString(err));          \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                       \
    } while (0)

// ============================================================
// v1: Naive
//
// 输入:
// packed_qkv: [B, S, Hq + 2 * Hkv, D]
//
// 输出:
// Q: [B, Hq,  S, D]
// K: [B, Hkv, S, D]
// V: [B, Hkv, S, D]
//
// 一个线程处理一个 float。
// ============================================================
__global__ void attn_layout_transform_naive_kernel(
    const float* __restrict__ packed_qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {

    long long output_idx =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

    long long q_elements =
        static_cast<long long>(batch_size) *
        num_q_heads *
        seq_len *
        head_dim;

    long long kv_elements =
        static_cast<long long>(batch_size) *
        num_kv_heads *
        seq_len *
        head_dim;

    long long total_output_elements =
        q_elements + 2 * kv_elements;

    if (output_idx >= total_output_elements) {
        return;
    }

    float* output_ptr = nullptr;

    long long local_idx = 0;
    int current_num_heads = 0;
    int packed_head_offset = 0;

    if (output_idx < q_elements) {
        output_ptr = q;
        local_idx = output_idx;
        current_num_heads = num_q_heads;
        packed_head_offset = 0;
    } else if (output_idx < q_elements + kv_elements) {
        output_ptr = k;
        local_idx = output_idx - q_elements;
        current_num_heads = num_kv_heads;
        packed_head_offset = num_q_heads;
    } else {
        output_ptr = v;
        local_idx = output_idx - q_elements - kv_elements;
        current_num_heads = num_kv_heads;
        packed_head_offset = num_q_heads + num_kv_heads;
    }

    int d = static_cast<int>(local_idx % head_dim);
    local_idx /= head_dim;

    int s = static_cast<int>(local_idx % seq_len);
    local_idx /= seq_len;

    int h = static_cast<int>(local_idx % current_num_heads);
    local_idx /= current_num_heads;

    int b = static_cast<int>(local_idx);

    int total_packed_heads =
        num_q_heads + 2 * num_kv_heads;

    long long input_offset =
        (((static_cast<long long>(b) * seq_len + s) *
          total_packed_heads +
          packed_head_offset + h) *
         head_dim +
         d);

    output_ptr[output_idx < q_elements
                   ? output_idx
                   : (output_idx < q_elements + kv_elements
                          ? output_idx - q_elements
                          : output_idx - q_elements - kv_elements)] =
        packed_qkv[input_offset];
}

// ============================================================
// v1: float4 vectorized
//
// 要求 head_dim % 4 == 0。
// 一个线程搬运 4 个连续 float。
// ============================================================
__global__ void attn_layout_transform_float4_kernel(
    const float* __restrict__ packed_qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {

    int head_dim_vec4 = head_dim / 4;

    long long output_vec_idx =
        static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

    long long q_vec_elements =
        static_cast<long long>(batch_size) *
        num_q_heads *
        seq_len *
        head_dim_vec4;

    long long kv_vec_elements =
        static_cast<long long>(batch_size) *
        num_kv_heads *
        seq_len *
        head_dim_vec4;

    long long total_output_vec_elements =
        q_vec_elements + 2 * kv_vec_elements;

    if (output_vec_idx >= total_output_vec_elements) {
        return;
    }

    float4* output_ptr = nullptr;

    long long local_vec_idx = 0;
    int current_num_heads = 0;
    int packed_head_offset = 0;

    if (output_vec_idx < q_vec_elements) {
        output_ptr = reinterpret_cast<float4*>(q);
        local_vec_idx = output_vec_idx;
        current_num_heads = num_q_heads;
        packed_head_offset = 0;
    } else if (output_vec_idx < q_vec_elements + kv_vec_elements) {
        output_ptr = reinterpret_cast<float4*>(k);
        local_vec_idx = output_vec_idx - q_vec_elements;
        current_num_heads = num_kv_heads;
        packed_head_offset = num_q_heads;
    } else {
        output_ptr = reinterpret_cast<float4*>(v);
        local_vec_idx =
            output_vec_idx - q_vec_elements - kv_vec_elements;
        current_num_heads = num_kv_heads;
        packed_head_offset = num_q_heads + num_kv_heads;
    }

    long long output_offset = local_vec_idx;

    int d4 = static_cast<int>(local_vec_idx % head_dim_vec4);
    local_vec_idx /= head_dim_vec4;

    int s = static_cast<int>(local_vec_idx % seq_len);
    local_vec_idx /= seq_len;

    int h = static_cast<int>(local_vec_idx % current_num_heads);
    local_vec_idx /= current_num_heads;

    int b = static_cast<int>(local_vec_idx);

    int total_packed_heads =
        num_q_heads + 2 * num_kv_heads;

    long long input_offset =
        (((static_cast<long long>(b) * seq_len + s) *
          total_packed_heads +
          packed_head_offset + h) *
         head_dim_vec4 +
         d4);

    const float4* packed_qkv_vec4 =
        reinterpret_cast<const float4*>(packed_qkv);

    output_ptr[output_offset] =
        packed_qkv_vec4[input_offset];
}

void attn_layout_transform_naive_forward(
    const float* d_packed_qkv,
    float* d_q,
    float* d_k,
    float* d_v,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream) {

    constexpr int THREADS = 256;

    long long q_elements =
        static_cast<long long>(batch_size) *
        num_q_heads *
        seq_len *
        head_dim;

    long long kv_elements =
        static_cast<long long>(batch_size) *
        num_kv_heads *
        seq_len *
        head_dim;

    long long total_output_elements =
        q_elements + 2 * kv_elements;

    int blocks =
        static_cast<int>(
            (total_output_elements + THREADS - 1) / THREADS);

    attn_layout_transform_naive_kernel<<<blocks, THREADS, 0, stream>>>(
        d_packed_qkv,
        d_q,
        d_k,
        d_v,
        batch_size,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim);

    CHECK_CUDA(cudaGetLastError());
}

void attn_layout_transform_float4_forward(
    const float* d_packed_qkv,
    float* d_q,
    float* d_k,
    float* d_v,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    cudaStream_t stream) {

    if (head_dim % 4 != 0) {
        std::fprintf(
            stderr,
            "float4 path requires head_dim %% 4 == 0, got head_dim=%d\n",
            head_dim);
        std::exit(EXIT_FAILURE);
    }

    constexpr int THREADS = 256;

    int head_dim_vec4 = head_dim / 4;

    long long q_vec_elements =
        static_cast<long long>(batch_size) *
        num_q_heads *
        seq_len *
        head_dim_vec4;

    long long kv_vec_elements =
        static_cast<long long>(batch_size) *
        num_kv_heads *
        seq_len *
        head_dim_vec4;

    long long total_output_vec_elements =
        q_vec_elements + 2 * kv_vec_elements;

    int blocks =
        static_cast<int>(
            (total_output_vec_elements + THREADS - 1) / THREADS);

    attn_layout_transform_float4_kernel<<<blocks, THREADS, 0, stream>>>(
        d_packed_qkv,
        d_q,
        d_k,
        d_v,
        batch_size,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim);

    CHECK_CUDA(cudaGetLastError());
}