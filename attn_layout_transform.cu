#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK_CUDA(call)                                                        \
  do {                                                                          \
    cudaError_t err = (call);                                                   \
    if (err != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                   __FILE__, __LINE__, cudaGetErrorString(err));               \
      std::exit(EXIT_FAILURE);                                                  \
    }                                                                           \
  } while (0)

namespace {

// 普通 naive / v1 使用的 block 大小。
constexpr int kThreads = 256;

// NVIDIA GPU 固定一个 warp 有 32 个线程。
constexpr int kWarpSize = 32;

/**
 * v3 的核心配置：
 *
 * 一个 block 包含 4 个 warp。
 * 每个 warp 独立处理一个完整 head row。
 *
 * 对 head_dim = 128：
 *
 * head_dim_vec4 = 128 / 4 = 32
 *
 * 一个 warp 的 32 个 lane，
 * 刚好每个 lane 搬运一个 float4。
 */
constexpr int kWarpsPerBlockV3 = 4;

// ============================================================
// Baseline：naive scalar layout transform
// ============================================================

/**
 * 输入 packed_qkv 的逻辑 shape：
 *
 * [B, S, QH + 2 * KVH, D]
 *
 * 输出：
 *
 * Q: [B, QH, S, D]
 * K: [B, KVH, S, D]
 * V: [B, KVH, S, D]
 *
 * naive 版本：
 *
 * 一个 thread 负责复制一个 float。
 *
 * 因此每个 thread 都需要：
 *
 * 1. 判断当前元素属于 Q / K / V；
 * 2. 将一维 flat index 反解成 b / h / s / d；
 * 3. 重新计算 packed 输入和输出地址。
 */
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

  // 当前 thread 在所有输出元素中的全局编号。
  const long long output_idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  // Q 的元素总数：
  // B * QH * S * D
  const long long q_elements =
      static_cast<long long>(batch_size) *
      num_q_heads *
      seq_len *
      head_dim;

  // 单个 K 或 V 的元素总数：
  // B * KVH * S * D
  const long long kv_elements =
      static_cast<long long>(batch_size) *
      num_kv_heads *
      seq_len *
      head_dim;

  // 总输出元素数：
  // Q + K + V
  const long long total_output_elements =
      q_elements + 2 * kv_elements;

  if (output_idx >= total_output_elements) {
    return;
  }

  /**
   * 根据 output_idx 判断当前 thread 对应：
   *
   * Q / K / V 中的哪一个输出。
   */
  float* output_ptr = nullptr;
  long long local_idx = 0;

  // 当前输出张量的 head 数。
  int current_num_heads = 0;

  // 当前 Q/K/V 在 packed_qkv 中的 head 偏移。
  int packed_head_offset = 0;

  if (output_idx < q_elements) {
    // Q 区域。
    output_ptr = q;
    local_idx = output_idx;
    current_num_heads = num_q_heads;
    packed_head_offset = 0;
  } else if (output_idx < q_elements + kv_elements) {
    // K 区域。
    output_ptr = k;
    local_idx = output_idx - q_elements;
    current_num_heads = num_kv_heads;
    packed_head_offset = num_q_heads;
  } else {
    // V 区域。
    output_ptr = v;
    local_idx = output_idx - q_elements - kv_elements;
    current_num_heads = num_kv_heads;
    packed_head_offset = num_q_heads + num_kv_heads;
  }

  // 输出本身是一维连续存储，因此 flat offset 就是 local_idx。
  const long long output_offset = local_idx;

  /**
   * 将 flat 输出索引反解为：
   *
   * [B, H, S, D]
   *
   * local_idx:
   *   -> d
   *   -> s
   *   -> h
   *   -> b
   */
  const int d = static_cast<int>(local_idx % head_dim);
  local_idx /= head_dim;

  const int s = static_cast<int>(local_idx % seq_len);
  local_idx /= seq_len;

  const int h = static_cast<int>(local_idx % current_num_heads);
  local_idx /= current_num_heads;

  const int b = static_cast<int>(local_idx);

  // packed_qkv 的 head 总数：
  // QH + KVH + KVH
  const int total_packed_heads =
      num_q_heads + 2 * num_kv_heads;

  /**
   * packed_qkv 的逻辑 layout：
   *
   * [B, S, packed_heads, D]
   *
   * 即：
   *
   * input[b, s, packed_head_offset + h, d]
   */
  const long long input_offset =
      (((static_cast<long long>(b) * seq_len + s) *
            total_packed_heads +
        packed_head_offset + h) *
           head_dim +
       d);

  output_ptr[output_offset] = packed_qkv[input_offset];
}

// ============================================================
// v1：float4 flat mapping
// ============================================================

/**
 * v1 的想法：
 *
 * 每个 thread 从搬运一个 float，
 * 改成每个 thread 搬运一个 float4。
 *
 * 一个 float4 = 4 个 float = 16 bytes。
 *
 * 但是 v1 仍然采用全局 flat index 映射：
 *
 * output_vec_idx
 *   -> Q/K/V 判断
 *   -> b/h/s/d4 反解
 *   -> 地址计算
 *
 * 所以它减少了 load/store 指令数量，
 * 但没有根本消除复杂的逐元素索引反解。
 */
__global__ void attn_layout_transform_float4_flat_kernel(
    const float* __restrict__ packed_qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {

  // float4 粒度下，每个 head 的元素数。
  const int head_dim_vec4 = head_dim / 4;

  // 当前 thread 对应的全局 float4 输出编号。
  const long long output_vec_idx =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

  // Q 的 float4 元素数。
  const long long q_vec_elements =
      static_cast<long long>(batch_size) *
      num_q_heads *
      seq_len *
      head_dim_vec4;

  // 单个 K / V 的 float4 元素数。
  const long long kv_vec_elements =
      static_cast<long long>(batch_size) *
      num_kv_heads *
      seq_len *
      head_dim_vec4;

  const long long total_output_vec_elements =
      q_vec_elements + 2 * kv_vec_elements;

  if (output_vec_idx >= total_output_vec_elements) {
    return;
  }

  float4* output_ptr = nullptr;
  long long local_vec_idx = 0;
  int current_num_heads = 0;
  int packed_head_offset = 0;

  // 判断当前 float4 属于 Q / K / V。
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
    local_vec_idx = output_vec_idx - q_vec_elements - kv_vec_elements;
    current_num_heads = num_kv_heads;
    packed_head_offset = num_q_heads + num_kv_heads;
  }

  const long long output_offset = local_vec_idx;

  /**
   * 将 float4 的 flat index 反解为：
   *
   * [B, H, S, D/4]
   */
  const int d4 =
      static_cast<int>(local_vec_idx % head_dim_vec4);
  local_vec_idx /= head_dim_vec4;

  const int s =
      static_cast<int>(local_vec_idx % seq_len);
  local_vec_idx /= seq_len;

  const int h =
      static_cast<int>(local_vec_idx % current_num_heads);
  local_vec_idx /= current_num_heads;

  const int b = static_cast<int>(local_vec_idx);

  const int total_packed_heads =
      num_q_heads + 2 * num_kv_heads;

  /**
   * packed 输入也以 float4 方式解释：
   *
   * [B, S, packed_heads, D/4]
   */
  const long long input_offset =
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

// ============================================================
// v2：一个 warp 对应一个完整 head row
// ============================================================

/**
 * v2 的映射：
 *
 * 一个 block = 一个 [b, s, packed_head, :]
 *
 * 对 head_dim = 128：
 *
 * D / 4 = 32 个 float4
 *
 * block = 32 threads
 *
 * 一个 warp 的 32 个 lane，
 * 刚好每个 lane 处理一个 float4。
 *
 * 优点：
 *
 * - Q / K / V 的判断在 head-row 粒度进行；
 * - 不需要每个 float4 都反解 b/h/s；
 * - 一个 warp 内连续读写 float4。
 *
 * 缺点：
 *
 * - 一个 block 只有一个 warp；
 * - block 太小；
 * - occupancy 和 CTA 利用率偏低。
 */
__global__ void attn_layout_transform_float4_headrow_kernel(
    const float* __restrict__ packed_qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {

  // blockIdx.x 对应 sequence 位置。
  const int s = blockIdx.x;

  const int total_packed_heads =
      num_q_heads + 2 * num_kv_heads;

  /**
   * blockIdx.y 对应：
   *
   * b * total_packed_heads + packed_head
   */
  const int batch_and_packed_head = blockIdx.y;

  const int b =
      batch_and_packed_head / total_packed_heads;

  const int packed_head =
      batch_and_packed_head % total_packed_heads;

  if (b >= batch_size || s >= seq_len) {
    return;
  }

  // 这里 lane 即 threadIdx.x，范围为 [0, 31]。
  const int lane = threadIdx.x;

  const int head_dim_vec4 = head_dim / 4;

  const float4* packed_qkv_vec4 =
      reinterpret_cast<const float4*>(packed_qkv);

  float4* output_ptr = nullptr;
  long long output_base = 0;

  /**
   * packed_head 语义：
   *
   * [0, QH)              -> Q
   * [QH, QH + KVH)       -> K
   * [QH + KVH, QH + 2KVH)-> V
   */
  if (packed_head < num_q_heads) {
    const int q_head = packed_head;

    output_ptr = reinterpret_cast<float4*>(q);

    // Q 输出 layout：[B, QH, S, D/4]
    output_base =
        (((static_cast<long long>(b) * num_q_heads + q_head) *
              seq_len +
          s) *
         head_dim_vec4);

  } else if (packed_head < num_q_heads + num_kv_heads) {
    const int kv_head = packed_head - num_q_heads;

    output_ptr = reinterpret_cast<float4*>(k);

    // K 输出 layout：[B, KVH, S, D/4]
    output_base =
        (((static_cast<long long>(b) * num_kv_heads + kv_head) *
              seq_len +
          s) *
         head_dim_vec4);

  } else {
    const int kv_head =
        packed_head - num_q_heads - num_kv_heads;

    output_ptr = reinterpret_cast<float4*>(v);

    // V 输出 layout：[B, KVH, S, D/4]
    output_base =
        (((static_cast<long long>(b) * num_kv_heads + kv_head) *
              seq_len +
          s) *
         head_dim_vec4);
  }

  // 输入 packed layout：[B, S, packed_heads, D/4]
  const long long input_base =
      (((static_cast<long long>(b) * seq_len + s) *
            total_packed_heads +
        packed_head) *
       head_dim_vec4);

  /**
   * 对 D=128：
   *
   * head_dim_vec4 = 32
   *
   * 每个 lane 只循环一次：
   *
   * lane 0 -> d4 = 0
   * lane 1 -> d4 = 1
   * ...
   * lane 31 -> d4 = 31
   */
  for (int d4 = lane;
       d4 < head_dim_vec4;
       d4 += blockDim.x) {
    output_ptr[output_base + d4] =
        packed_qkv_vec4[input_base + d4];
  }
}

// ============================================================
// v3：一个 block 处理多个 head row
// ============================================================

/**
 * v3 的目标：
 *
 * 保留 v2 的优点：
 *
 * - 一个 warp 对应一个完整 head row；
 * - 每个 lane 连续搬运一个 float4；
 * - Q/K/V 判断只按 head-row 做一次；
 *
 * 修复 v2 的问题：
 *
 * - v2 一个 block 只有一个 warp；
 * - block size = 32；
 * - occupancy 很低；
 *
 * v3 的 block：
 *
 * block.x = 32
 * block.y = 4
 *
 * 即：
 *
 * 一个 block = 4 个 warp = 128 threads
 *
 * 每个 warp 独立处理一个 head row。
 *
 * 映射：
 *
 * threadIdx.y -> 当前 block 中第几个 warp / head row
 * threadIdx.x -> 当前 head row 中第几个 float4
 */
__global__ void attn_layout_transform_float4_multirow_kernel(
    const float* __restrict__ packed_qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim) {

  // blockIdx.x 仍然对应 sequence position。
  const int s = blockIdx.x;

  // 一个 warp 内的 lane 编号：[0, 31]。
  const int lane = threadIdx.x;

  /**
   * block 内第几个 warp。
   *
   * 因为 block.y = 4，
   * warp_in_block 范围为 [0, 3]。
   */
  const int warp_in_block = threadIdx.y;

  const int total_packed_heads =
      num_q_heads + 2 * num_kv_heads;

  /**
   * blockIdx.y 表示第几个“head row group”。
   *
   * 一个 group 有 4 个 head row。
   *
   * global_head_row：
   *
   * [0, batch_size * total_packed_heads)
   *
   * 再反解为：
   *
   * b
   * packed_head
   */
  const int global_head_row =
      blockIdx.y * blockDim.y + warp_in_block;

  const int b =
      global_head_row / total_packed_heads;

  const int packed_head =
      global_head_row % total_packed_heads;

  // 最后一个 group 可能不足 4 行，需要边界判断。
  if (b >= batch_size || s >= seq_len) {
    return;
  }

  const int head_dim_vec4 = head_dim / 4;

  const float4* packed_qkv_vec4 =
      reinterpret_cast<const float4*>(packed_qkv);

  float4* output_ptr = nullptr;
  long long output_base = 0;

  /**
   * 一个 warp 的所有线程：
   *
   * packed_head 都相同，
   * 因此 Q/K/V 分支在 warp 内没有 divergence。
   */
  if (packed_head < num_q_heads) {
    const int q_head = packed_head;

    output_ptr = reinterpret_cast<float4*>(q);

    output_base =
        (((static_cast<long long>(b) * num_q_heads + q_head) *
              seq_len +
          s) *
         head_dim_vec4);

  } else if (packed_head < num_q_heads + num_kv_heads) {
    const int kv_head = packed_head - num_q_heads;

    output_ptr = reinterpret_cast<float4*>(k);

    output_base =
        (((static_cast<long long>(b) * num_kv_heads + kv_head) *
              seq_len +
          s) *
         head_dim_vec4);

  } else {
    const int kv_head =
        packed_head - num_q_heads - num_kv_heads;

    output_ptr = reinterpret_cast<float4*>(v);

    output_base =
        (((static_cast<long long>(b) * num_kv_heads + kv_head) *
              seq_len +
          s) *
         head_dim_vec4);
  }

  const long long input_base =
      (((static_cast<long long>(b) * seq_len + s) *
            total_packed_heads +
        packed_head) *
       head_dim_vec4);

  /**
   * 对 D = 128：
   *
   * head_dim_vec4 = 32
   *
   * 一个 warp 的 32 个线程正好一次完成。
   *
   * 对更大的 D，例如 D = 256：
   *
   * head_dim_vec4 = 64
   *
   * 每个 lane 处理两个 float4：
   *
   * d4 = lane
   * d4 = lane + 32
   */
  for (int d4 = lane;
       d4 < head_dim_vec4;
       d4 += kWarpSize) {
    output_ptr[output_base + d4] =
        packed_qkv_vec4[input_base + d4];
  }
}

// ============================================================
// Host-side helper
// ============================================================

/**
 * float4 路径必须满足：
 *
 * head_dim % 4 == 0
 *
 * 因为每次按四个 float 读取和写入。
 *
 * 当前 standalone benchmark 的内存由 cudaMalloc 分配，
 * 起始地址天然满足 float4 的 16-byte 对齐要求。
 */
void check_float4_shape(int head_dim) {
  if (head_dim % 4 != 0) {
    std::fprintf(
        stderr,
        "float4 path requires head_dim %% 4 == 0, got %d\n",
        head_dim);
    std::exit(EXIT_FAILURE);
  }
}

}  // namespace

// ============================================================
// Host wrappers
// ============================================================

/**
 * naive wrapper。
 */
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

  const long long q_elements =
      static_cast<long long>(batch_size) *
      num_q_heads *
      seq_len *
      head_dim;

  const long long kv_elements =
      static_cast<long long>(batch_size) *
      num_kv_heads *
      seq_len *
      head_dim;

  const long long total_output_elements =
      q_elements + 2 * kv_elements;

  const int blocks =
      static_cast<int>(
          (total_output_elements + kThreads - 1) / kThreads);

  attn_layout_transform_naive_kernel<<<
      blocks,
      kThreads,
      0,
      stream>>>(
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

/**
 * v1 float4-flat wrapper。
 */
void attn_layout_transform_float4_flat_forward(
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

  check_float4_shape(head_dim);

  const int head_dim_vec4 = head_dim / 4;

  const long long q_vec_elements =
      static_cast<long long>(batch_size) *
      num_q_heads *
      seq_len *
      head_dim_vec4;

  const long long kv_vec_elements =
      static_cast<long long>(batch_size) *
      num_kv_heads *
      seq_len *
      head_dim_vec4;

  const long long total_output_vec_elements =
      q_vec_elements + 2 * kv_vec_elements;

  const int blocks =
      static_cast<int>(
          (total_output_vec_elements + kThreads - 1) / kThreads);

  attn_layout_transform_float4_flat_kernel<<<
      blocks,
      kThreads,
      0,
      stream>>>(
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

/**
 * v2 float4 head-row wrapper。
 *
 * grid:
 *
 * x -> sequence position
 * y -> b * packed_heads + packed_head
 *
 * block:
 *
 * 32 threads = 1 warp
 */
void attn_layout_transform_float4_headrow_forward(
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

  check_float4_shape(head_dim);

  const int total_packed_heads =
      num_q_heads + 2 * num_kv_heads;

  const dim3 block(kWarpSize);

  const dim3 grid(
      seq_len,
      batch_size * total_packed_heads);

  attn_layout_transform_float4_headrow_kernel<<<
      grid,
      block,
      0,
      stream>>>(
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

/**
 * v3 float4 multi-row wrapper。
 *
 * 一个 block 内有 4 个 warp：
 *
 * block = [32, 4]
 *
 * grid.x:
 *
 * sequence position
 *
 * grid.y:
 *
 * 每个 block 覆盖 4 个 head row，
 * 所以是：
 *
 * ceil(B * packed_heads / 4)
 */
void attn_layout_transform_float4_multirow_forward(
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

  check_float4_shape(head_dim);

  const int total_packed_heads =
      num_q_heads + 2 * num_kv_heads;

  const int head_row_groups =
      (batch_size * total_packed_heads +
       kWarpsPerBlockV3 - 1) /
      kWarpsPerBlockV3;

  /**
   * block.x = 32：
   *   一个 warp 内的 lane。
   *
   * block.y = 4：
   *   一个 block 中的 4 个 warp / 4 条 head row。
   */
  const dim3 block(
      kWarpSize,
      kWarpsPerBlockV3);

  const dim3 grid(
      seq_len,
      head_row_groups);

  attn_layout_transform_float4_multirow_kernel<<<
      grid,
      block,
      0,
      stream>>>(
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