#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#define CHECK_CUDA(call)                                                        \
  do {                                                                          \
    cudaError_t err = (call);                                                   \
    if (err != cudaSuccess) {                                                   \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                         \
                   __FILE__, __LINE__, cudaGetErrorString(err));               \
      std::exit(EXIT_FAILURE);                                                  \
    }                                                                           \
  } while (0)

// ============================================================
// CUDA wrapper declarations
// ============================================================

/**
 * 所有 wrapper 的输入输出 layout：
 *
 * input:
 *
 * packed_qkv: [B, S, QH + 2 * KVH, D]
 *
 * output:
 *
 * Q: [B, QH, S, D]
 * K: [B, KVH, S, D]
 * V: [B, KVH, S, D]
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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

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
    cudaStream_t stream);

// ============================================================
// Benchmark helper types
// ============================================================

/**
 * 所有 layout transform wrapper 统一的函数指针类型。
 */
using AttnLayoutForwardFunc = void (*)(
    const float*,
    float*,
    float*,
    float*,
    int,
    int,
    int,
    int,
    int,
    cudaStream_t);

/**
 * 一个 kernel 版本的结果。
 */
struct BenchmarkResult {
  float avg_ms = 0.0f;

  // 基于逻辑读写量计算出的有效带宽。
  double logical_bandwidth_gbs = 0.0;

  float q_error = 0.0f;
  float k_error = 0.0f;
  float v_error = 0.0f;

  float max_error = 0.0f;
};

// ============================================================
// Utility helpers
// ============================================================

void print_usage(const char* program) {
  std::cout
      << "Usage:\n"
      << "  " << program
      << " [batch_size seq_len num_q_heads num_kv_heads head_dim]\n\n"
      << "Examples:\n"
      << "  " << program << "\n"
      << "  " << program << " 1 128 32 8 128\n"
      << "  " << program << " 1 512 32 8 128\n"
      << "  " << program << " 1 1 32 8 128\n";
}

/**
 * BHSD layout 的一维索引。
 *
 * tensor shape:
 *
 * [B, H, S, D]
 */
size_t get_bhsd_index(
    int b,
    int h,
    int s,
    int d,
    int num_heads,
    int seq_len,
    int head_dim) {

  return (((static_cast<size_t>(b) * num_heads + h) *
               seq_len +
           s) *
              head_dim +
          d);
}

/**
 * BSHD layout 的一维索引。
 *
 * tensor shape:
 *
 * [B, S, H, D]
 */
size_t get_bshd_index(
    int b,
    int s,
    int h,
    int d,
    int total_heads,
    int seq_len,
    int head_dim) {

  return (((static_cast<size_t>(b) * seq_len + s) *
               total_heads +
           h) *
              head_dim +
          d);
}

/**
 * 计算两个 Host vector 的最大绝对误差。
 */
float compute_max_abs_error(
    const std::vector<float>& output,
    const std::vector<float>& reference) {

  float max_error = 0.0f;

  for (size_t i = 0; i < output.size(); ++i) {
    max_error = std::max(
        max_error,
        std::fabs(output[i] - reference[i]));
  }

  return max_error;
}

// ============================================================
// Benchmark
// ============================================================

/**
 * 对单个 kernel 版本：
 *
 * 1. warmup；
 * 2. CUDA Event 计时；
 * 3. 拷回 Q/K/V；
 * 4. 对齐 CPU reference；
 * 5. 计算逻辑带宽。
 */
BenchmarkResult benchmark_kernel(
    AttnLayoutForwardFunc forward_func,
    const float* d_packed_qkv,
    float* d_q,
    float* d_k,
    float* d_v,
    int batch_size,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    size_t packed_qkv_bytes,
    size_t q_bytes,
    size_t kv_bytes,
    const std::vector<float>& h_q_reference,
    const std::vector<float>& h_k_reference,
    const std::vector<float>& h_v_reference,
    std::vector<float>& h_q_output,
    std::vector<float>& h_k_output,
    std::vector<float>& h_v_output) {

  constexpr int kWarmupIters = 20;
  constexpr int kBenchIters = 500;

  // ----------------------------------------------------------
  // Warmup
  // ----------------------------------------------------------
  for (int i = 0; i < kWarmupIters; ++i) {
    forward_func(
        d_packed_qkv,
        d_q,
        d_k,
        d_v,
        batch_size,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        0);
  }

  CHECK_CUDA(cudaDeviceSynchronize());

  // ----------------------------------------------------------
  // CUDA Event timing
  // ----------------------------------------------------------
  cudaEvent_t start;
  cudaEvent_t stop;

  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));

  CHECK_CUDA(cudaEventRecord(start));

  for (int i = 0; i < kBenchIters; ++i) {
    forward_func(
        d_packed_qkv,
        d_q,
        d_k,
        d_v,
        batch_size,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        0);
  }

  CHECK_CUDA(cudaEventRecord(stop));
  CHECK_CUDA(cudaEventSynchronize(stop));

  float total_ms = 0.0f;

  CHECK_CUDA(cudaEventElapsedTime(
      &total_ms,
      start,
      stop));

  // ----------------------------------------------------------
  // Copy output back to host for correctness validation
  // ----------------------------------------------------------
  CHECK_CUDA(cudaMemcpy(
      h_q_output.data(),
      d_q,
      q_bytes,
      cudaMemcpyDeviceToHost));

  CHECK_CUDA(cudaMemcpy(
      h_k_output.data(),
      d_k,
      kv_bytes,
      cudaMemcpyDeviceToHost));

  CHECK_CUDA(cudaMemcpy(
      h_v_output.data(),
      d_v,
      kv_bytes,
      cudaMemcpyDeviceToHost));

  const float q_error =
      compute_max_abs_error(
          h_q_output,
          h_q_reference);

  const float k_error =
      compute_max_abs_error(
          h_k_output,
          h_k_reference);

  const float v_error =
      compute_max_abs_error(
          h_v_output,
          h_v_reference);

  const float max_error =
      std::max(
          q_error,
          std::max(k_error, v_error));

  const float avg_ms =
      total_ms / static_cast<float>(kBenchIters);

  /**
   * Layout transform 的逻辑访存量：
   *
   * 读：
   * packed_qkv 一次
   *
   * 写：
   * Q 一次
   * K 一次
   * V 一次
   *
   * 注意：
   *
   * 这是 logical bandwidth，
   * 不是 NCU 统计的真实 DRAM transaction 带宽。
   */
  const double logical_bytes =
      static_cast<double>(packed_qkv_bytes) +
      static_cast<double>(q_bytes) +
      2.0 * static_cast<double>(kv_bytes);

  const double logical_bandwidth_gbs =
      logical_bytes /
      (static_cast<double>(avg_ms) * 1e6);

  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));

  return {
      avg_ms,
      logical_bandwidth_gbs,
      q_error,
      k_error,
      v_error,
      max_error};
}

/**
 * 输出一个 benchmark 结果表格行。
 */
void print_result_row(
    const std::string& name,
    const BenchmarkResult& result) {

  std::cout
      << std::left
      << std::setw(24) << name
      << std::setw(16) << result.avg_ms
      << std::setw(20) << result.logical_bandwidth_gbs
      << std::setw(16) << result.q_error
      << std::setw(16) << result.k_error
      << std::setw(16) << result.v_error
      << (result.max_error == 0.0f ? "PASS" : "FAIL")
      << "\n";
}

// ============================================================
// Main
// ============================================================

int main(int argc, char** argv) {
  /**
   * 默认 shape：
   *
   * GQA 场景：
   *
   * B  = 1
   * S  = 128
   * QH = 32
   * KVH = 8
   * D  = 128
   */
  int batch_size = 1;
  int seq_len = 128;
  int num_q_heads = 32;
  int num_kv_heads = 8;
  int head_dim = 128;

  /**
   * 支持命令行传参：
   *
   * ./attn_layout_transform B S QH KVH D
   */
  if (argc == 6) {
    batch_size = std::atoi(argv[1]);
    seq_len = std::atoi(argv[2]);
    num_q_heads = std::atoi(argv[3]);
    num_kv_heads = std::atoi(argv[4]);
    head_dim = std::atoi(argv[5]);
  } else if (argc != 1) {
    print_usage(argv[0]);
    return EXIT_FAILURE;
  }

  if (batch_size <= 0 ||
      seq_len <= 0 ||
      num_q_heads <= 0 ||
      num_kv_heads <= 0 ||
      head_dim <= 0) {
    std::cerr << "All arguments must be positive.\n";
    return EXIT_FAILURE;
  }

  /**
   * GQA 要求：
   *
   * Q heads 必须能被 KV heads 整除。
   *
   * 例如：
   *
   * QH = 32
   * KVH = 8
   *
   * 每个 KV head 服务 4 个 Q head。
   */
  if (num_q_heads % num_kv_heads != 0) {
    std::cerr
        << "num_q_heads must be divisible by num_kv_heads.\n";
    return EXIT_FAILURE;
  }

  /**
   * 配合：
   *
   * CUDA_VISIBLE_DEVICES=2
   *
   * 物理 GPU 2 在进程内会映射为 logical GPU 0。
   */
  CHECK_CUDA(cudaSetDevice(0));

  const int total_packed_heads =
      num_q_heads + 2 * num_kv_heads;

  const int q_heads_per_kv_head =
      num_q_heads / num_kv_heads;

  /**
   * float4 要求：
   *
   * D 能被 4 整除。
   *
   * D=128 时满足。
   */
  const bool float4_enabled =
      (head_dim % 4 == 0);

  // packed_qkv: [B, S, QH + 2*KVH, D]
  const size_t packed_qkv_elements =
      static_cast<size_t>(batch_size) *
      seq_len *
      total_packed_heads *
      head_dim;

  // Q: [B, QH, S, D]
  const size_t q_elements =
      static_cast<size_t>(batch_size) *
      num_q_heads *
      seq_len *
      head_dim;

  // K / V: [B, KVH, S, D]
  const size_t kv_elements =
      static_cast<size_t>(batch_size) *
      num_kv_heads *
      seq_len *
      head_dim;

  const size_t packed_qkv_bytes =
      packed_qkv_elements * sizeof(float);

  const size_t q_bytes =
      q_elements * sizeof(float);

  const size_t kv_bytes =
      kv_elements * sizeof(float);

  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

  std::cout << "=== Attention Layout Transform Benchmark ===\n";
  std::cout << "GPU             : " << prop.name << "\n";
  std::cout << "batch_size      : " << batch_size << "\n";
  std::cout << "seq_len         : " << seq_len << "\n";
  std::cout << "num_q_heads     : " << num_q_heads << "\n";
  std::cout << "num_kv_heads    : " << num_kv_heads << "\n";
  std::cout << "head_dim        : " << head_dim << "\n";
  std::cout << "q_per_kv_head   : "
            << q_heads_per_kv_head
            << "\n";
  std::cout << "packed_heads    : "
            << total_packed_heads
            << "\n";
  std::cout << "float4 path     : "
            << (float4_enabled ? "enabled" : "disabled")
            << "\n\n";

  // ----------------------------------------------------------
  // Host memory
  // ----------------------------------------------------------

  std::vector<float> h_packed_qkv(
      packed_qkv_elements);

  std::vector<float> h_q_reference(
      q_elements,
      0.0f);

  std::vector<float> h_k_reference(
      kv_elements,
      0.0f);

  std::vector<float> h_v_reference(
      kv_elements,
      0.0f);

  std::vector<float> h_q_output(
      q_elements,
      0.0f);

  std::vector<float> h_k_output(
      kv_elements,
      0.0f);

  std::vector<float> h_v_output(
      kv_elements,
      0.0f);

  /**
   * 构造固定输入。
   *
   * 不使用随机数，便于重复调试。
   */
  for (size_t i = 0; i < packed_qkv_elements; ++i) {
    const int value =
        static_cast<int>(i % 10007) - 5003;

    h_packed_qkv[i] =
        static_cast<float>(value) * 0.001f;
  }

  // ----------------------------------------------------------
  // CPU reference
  // ----------------------------------------------------------

  /**
   * 输入：
   *
   * packed_qkv[b, s, packed_head, d]
   *
   * 输出：
   *
   * q[b, q_head, s, d]
   * k[b, kv_head, s, d]
   * v[b, kv_head, s, d]
   */
  for (int b = 0; b < batch_size; ++b) {
    for (int s = 0; s < seq_len; ++s) {
      // Q 部分。
      for (int h = 0; h < num_q_heads; ++h) {
        for (int d = 0; d < head_dim; ++d) {
          const size_t input_idx =
              get_bshd_index(
                  b,
                  s,
                  h,
                  d,
                  total_packed_heads,
                  seq_len,
                  head_dim);

          const size_t output_idx =
              get_bhsd_index(
                  b,
                  h,
                  s,
                  d,
                  num_q_heads,
                  seq_len,
                  head_dim);

          h_q_reference[output_idx] =
              h_packed_qkv[input_idx];
        }
      }

      // K / V 部分。
      for (int h = 0; h < num_kv_heads; ++h) {
        for (int d = 0; d < head_dim; ++d) {
          const size_t k_input_idx =
              get_bshd_index(
                  b,
                  s,
                  num_q_heads + h,
                  d,
                  total_packed_heads,
                  seq_len,
                  head_dim);

          const size_t v_input_idx =
              get_bshd_index(
                  b,
                  s,
                  num_q_heads + num_kv_heads + h,
                  d,
                  total_packed_heads,
                  seq_len,
                  head_dim);

          const size_t output_idx =
              get_bhsd_index(
                  b,
                  h,
                  s,
                  d,
                  num_kv_heads,
                  seq_len,
                  head_dim);

          h_k_reference[output_idx] =
              h_packed_qkv[k_input_idx];

          h_v_reference[output_idx] =
              h_packed_qkv[v_input_idx];
        }
      }
    }
  }

  // ----------------------------------------------------------
  // Device memory
  // ----------------------------------------------------------

  float* d_packed_qkv = nullptr;
  float* d_q = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;

  CHECK_CUDA(cudaMalloc(
      &d_packed_qkv,
      packed_qkv_bytes));

  CHECK_CUDA(cudaMalloc(
      &d_q,
      q_bytes));

  CHECK_CUDA(cudaMalloc(
      &d_k,
      kv_bytes));

  CHECK_CUDA(cudaMalloc(
      &d_v,
      kv_bytes));

  CHECK_CUDA(cudaMemcpy(
      d_packed_qkv,
      h_packed_qkv.data(),
      packed_qkv_bytes,
      cudaMemcpyHostToDevice));

  // ----------------------------------------------------------
  // Run naive baseline
  // ----------------------------------------------------------

  const BenchmarkResult naive_result =
      benchmark_kernel(
          attn_layout_transform_naive_forward,
          d_packed_qkv,
          d_q,
          d_k,
          d_v,
          batch_size,
          seq_len,
          num_q_heads,
          num_kv_heads,
          head_dim,
          packed_qkv_bytes,
          q_bytes,
          kv_bytes,
          h_q_reference,
          h_k_reference,
          h_v_reference,
          h_q_output,
          h_k_output,
          h_v_output);

  BenchmarkResult v1_result{};
  BenchmarkResult v2_result{};
  BenchmarkResult v3_result{};

  // ----------------------------------------------------------
  // Run float4 variants
  // ----------------------------------------------------------

  if (float4_enabled) {
    v1_result = benchmark_kernel(
        attn_layout_transform_float4_flat_forward,
        d_packed_qkv,
        d_q,
        d_k,
        d_v,
        batch_size,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        packed_qkv_bytes,
        q_bytes,
        kv_bytes,
        h_q_reference,
        h_k_reference,
        h_v_reference,
        h_q_output,
        h_k_output,
        h_v_output);

    v2_result = benchmark_kernel(
        attn_layout_transform_float4_headrow_forward,
        d_packed_qkv,
        d_q,
        d_k,
        d_v,
        batch_size,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        packed_qkv_bytes,
        q_bytes,
        kv_bytes,
        h_q_reference,
        h_k_reference,
        h_v_reference,
        h_q_output,
        h_k_output,
        h_v_output);

    v3_result = benchmark_kernel(
        attn_layout_transform_float4_multirow_forward,
        d_packed_qkv,
        d_q,
        d_k,
        d_v,
        batch_size,
        seq_len,
        num_q_heads,
        num_kv_heads,
        head_dim,
        packed_qkv_bytes,
        q_bytes,
        kv_bytes,
        h_q_reference,
        h_k_reference,
        h_v_reference,
        h_q_output,
        h_k_output,
        h_v_output);
  }

  // ----------------------------------------------------------
  // Print results
  // ----------------------------------------------------------

  std::cout << std::fixed << std::setprecision(4);

  std::cout << "=== Result ===\n";

  std::cout
      << std::left
      << std::setw(24) << "kernel"
      << std::setw(16) << "latency(ms)"
      << std::setw(20) << "logical BW(GB/s)"
      << std::setw(16) << "Q error"
      << std::setw(16) << "K error"
      << std::setw(16) << "V error"
      << "status\n";

  print_result_row(
      "main_naive",
      naive_result);

  if (float4_enabled) {
    print_result_row(
        "v1_float4_flat",
        v1_result);

    print_result_row(
        "v2_float4_headrow",
        v2_result);

    print_result_row(
        "v3_float4_multirow",
        v3_result);
  } else {
    std::cout
        << "float4 paths disabled: "
        << "head_dim % 4 != 0\n";
  }

  // ----------------------------------------------------------
  // Print speedup
  // ----------------------------------------------------------

  std::cout << "\n=== Speedup vs Main Naive ===\n";

  if (float4_enabled) {
    std::cout
        << "v1_float4_flat      : "
        << naive_result.avg_ms / v1_result.avg_ms
        << "x\n";

    std::cout
        << "v2_float4_headrow   : "
        << naive_result.avg_ms / v2_result.avg_ms
        << "x\n";

    std::cout
        << "v3_float4_multirow  : "
        << naive_result.avg_ms / v3_result.avg_ms
        << "x\n";
  }

  // ----------------------------------------------------------
  // Cleanup
  // ----------------------------------------------------------

  CHECK_CUDA(cudaFree(d_packed_qkv));
  CHECK_CUDA(cudaFree(d_q));
  CHECK_CUDA(cudaFree(d_k));
  CHECK_CUDA(cudaFree(d_v));

  /**
   * 当前是纯 copy 算子，
   * 理论上 float 完全一致，因此要求误差为 0。
   */
  bool pass =
      (naive_result.max_error == 0.0f);

  if (float4_enabled) {
    pass =
        pass &&
        (v1_result.max_error == 0.0f) &&
        (v2_result.max_error == 0.0f) &&
        (v3_result.max_error == 0.0f);
  }

  return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}