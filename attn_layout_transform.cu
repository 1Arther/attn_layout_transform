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

// 输入:
// packed_qkv: [B, S, Hq + 2 * Hkv, D]
//
// 输出:
// q: [B, Hq,  S, D]
// k: [B, Hkv, S, D]
// v: [B, Hkv, S, D]
//
// packed head 顺序:
// [Q0 ... Q(Hq-1), K0 ... K(Hkv-1), V0 ... V(Hkv-1)]
//
// v1: 一个线程负责 Q / K / V 输出中的一个元素。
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

    // Q 输出区间。
    if (output_idx < q_elements) {
        output_ptr = q;
        local_idx = output_idx;
        current_num_heads = num_q_heads;
        packed_head_offset = 0;
    }
    // K 输出区间。
    else if (output_idx < q_elements + kv_elements) {
        output_ptr = k;
        local_idx = output_idx - q_elements;
        current_num_heads = num_kv_heads;
        packed_head_offset = num_q_heads;
    }
    // V 输出区间。
    else {
        output_ptr = v;
        local_idx = output_idx - q_elements - kv_elements;
        current_num_heads = num_kv_heads;
        packed_head_offset = num_q_heads + num_kv_heads;
    }

    long long output_offset = local_idx;

    // local_idx 对应输出 BHSD layout:
    // [B, H, S, D]
    int d = static_cast<int>(local_idx % head_dim);
    local_idx /= head_dim;

    int s = static_cast<int>(local_idx % seq_len);
    local_idx /= seq_len;

    int h = static_cast<int>(local_idx % current_num_heads);
    local_idx /= current_num_heads;

    int b = static_cast<int>(local_idx);

    int total_packed_heads =
        num_q_heads + 2 * num_kv_heads;

    // packed_qkv 对应 BSHD layout:
    // [B, S, Hq + 2 * Hkv, D]
    long long input_offset =
        (((static_cast<long long>(b) * seq_len + s) *
          total_packed_heads +
          packed_head_offset + h) *
         head_dim +
         d);

    output_ptr[output_offset] = packed_qkv[input_offset];
}

void attn_layout_transform_forward(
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

    int blocks = static_cast<int>(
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