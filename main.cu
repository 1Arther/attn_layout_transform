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
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n",                  \
                         __FILE__, __LINE__, cudaGetErrorString(err));          \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                       \
    } while (0)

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

struct BenchmarkResult {
    float avg_ms;
    double logical_bandwidth_gbs;
    float q_error;
    float k_error;
    float v_error;
    float max_error;
};

static void print_usage(const char* program) {
    std::cout
        << "Usage:\n"
        << "  " << program
        << " [batch_size seq_len num_q_heads num_kv_heads head_dim]\n\n"
        << "Example:\n"
        << "  " << program << "\n"
        << "  " << program << " 1 128 32 8 128\n"
        << "  " << program << " 1 1 32 8 128\n";
}

static size_t get_bhsd_index(
    int b,
    int h,
    int s,
    int d,
    int num_heads,
    int seq_len,
    int head_dim) {

    return
        (((static_cast<size_t>(b) * num_heads + h) *
          seq_len +
          s) *
         head_dim +
         d);
}

static size_t get_bshd_index(
    int b,
    int s,
    int h,
    int d,
    int total_heads,
    int seq_len,
    int head_dim) {

    return
        (((static_cast<size_t>(b) * seq_len + s) *
          total_heads +
          h) *
         head_dim +
         d);
}

static float compute_max_abs_error(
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

static BenchmarkResult benchmark_kernel(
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

    constexpr int WARMUP_ITERS = 20;
    constexpr int BENCH_ITERS = 500;

    for (int i = 0; i < WARMUP_ITERS; ++i) {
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

    cudaEvent_t start;
    cudaEvent_t stop;

    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start));

    for (int i = 0; i < BENCH_ITERS; ++i) {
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
    CHECK_CUDA(cudaEventElapsedTime(&total_ms, start, stop));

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

    float q_error =
        compute_max_abs_error(h_q_output, h_q_reference);

    float k_error =
        compute_max_abs_error(h_k_output, h_k_reference);

    float v_error =
        compute_max_abs_error(h_v_output, h_v_reference);

    float max_error =
        std::max(q_error, std::max(k_error, v_error));

    float avg_ms = total_ms / BENCH_ITERS;

    double logical_bytes =
        static_cast<double>(packed_qkv_bytes) +
        static_cast<double>(q_bytes) +
        static_cast<double>(kv_bytes) * 2.0;

    double logical_bandwidth_gbs =
        logical_bytes / (avg_ms * 1e6);

    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    return {
        avg_ms,
        logical_bandwidth_gbs,
        q_error,
        k_error,
        v_error,
        max_error
    };
}

static void print_result_row(
    const std::string& name,
    const BenchmarkResult& result) {

    std::cout
        << std::left
        << std::setw(22) << name
        << std::setw(16) << result.avg_ms
        << std::setw(18) << result.logical_bandwidth_gbs
        << std::setw(16) << result.q_error
        << std::setw(16) << result.k_error
        << std::setw(16) << result.v_error
        << (result.max_error == 0.0f ? "PASS" : "FAIL")
        << "\n";
}

int main(int argc, char** argv) {
    int batch_size = 1;
    int seq_len = 128;
    int num_q_heads = 32;
    int num_kv_heads = 8;
    int head_dim = 128;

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

    if (num_q_heads % num_kv_heads != 0) {
        std::cerr
            << "num_q_heads must be divisible by num_kv_heads.\n";
        return EXIT_FAILURE;
    }

    const int total_packed_heads =
        num_q_heads + 2 * num_kv_heads;

    const int q_heads_per_kv_head =
        num_q_heads / num_kv_heads;

    const bool float4_enabled =
        (head_dim % 4 == 0);

    const size_t packed_qkv_elements =
        static_cast<size_t>(batch_size) *
        seq_len *
        total_packed_heads *
        head_dim;

    const size_t q_elements =
        static_cast<size_t>(batch_size) *
        num_q_heads *
        seq_len *
        head_dim;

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

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));

    std::cout << "=== Attention Layout Transform Benchmark ===\n";
    std::cout << "GPU             : " << prop.name << "\n";
    std::cout << "batch_size      : " << batch_size << "\n";
    std::cout << "seq_len         : " << seq_len << "\n";
    std::cout << "num_q_heads     : " << num_q_heads << "\n";
    std::cout << "num_kv_heads    : " << num_kv_heads << "\n";
    std::cout << "head_dim        : " << head_dim << "\n";
    std::cout << "q_per_kv_head   : " << q_heads_per_kv_head << "\n";
    std::cout << "packed_heads    : " << total_packed_heads << "\n";
    std::cout << "float4 path     : "
              << (float4_enabled ? "enabled" : "disabled")
              << "\n\n";

    std::vector<float> h_packed_qkv(packed_qkv_elements);

    std::vector<float> h_q_reference(q_elements, 0.0f);
    std::vector<float> h_k_reference(kv_elements, 0.0f);
    std::vector<float> h_v_reference(kv_elements, 0.0f);

    std::vector<float> h_q_output(q_elements, 0.0f);
    std::vector<float> h_k_output(kv_elements, 0.0f);
    std::vector<float> h_v_output(kv_elements, 0.0f);

    for (size_t i = 0; i < packed_qkv_elements; ++i) {
        int value = static_cast<int>(i % 10007) - 5003;
        h_packed_qkv[i] =
            static_cast<float>(value) * 0.001f;
    }

    for (int b = 0; b < batch_size; ++b) {
        for (int s = 0; s < seq_len; ++s) {
            for (int h = 0; h < num_q_heads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    size_t input_idx = get_bshd_index(
                        b,
                        s,
                        h,
                        d,
                        total_packed_heads,
                        seq_len,
                        head_dim);

                    size_t output_idx = get_bhsd_index(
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

            for (int h = 0; h < num_kv_heads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    size_t k_input_idx = get_bshd_index(
                        b,
                        s,
                        num_q_heads + h,
                        d,
                        total_packed_heads,
                        seq_len,
                        head_dim);

                    size_t v_input_idx = get_bshd_index(
                        b,
                        s,
                        num_q_heads + num_kv_heads + h,
                        d,
                        total_packed_heads,
                        seq_len,
                        head_dim);

                    size_t output_idx = get_bhsd_index(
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

    float* d_packed_qkv = nullptr;
    float* d_q = nullptr;
    float* d_k = nullptr;
    float* d_v = nullptr;

    CHECK_CUDA(cudaMalloc(&d_packed_qkv, packed_qkv_bytes));
    CHECK_CUDA(cudaMalloc(&d_q, q_bytes));
    CHECK_CUDA(cudaMalloc(&d_k, kv_bytes));
    CHECK_CUDA(cudaMalloc(&d_v, kv_bytes));

    CHECK_CUDA(cudaMemcpy(
        d_packed_qkv,
        h_packed_qkv.data(),
        packed_qkv_bytes,
        cudaMemcpyHostToDevice));

    BenchmarkResult main_naive_result = benchmark_kernel(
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

    BenchmarkResult v1_float4_flat_result{};
    BenchmarkResult v2_float4_headrow_result{};

    if (float4_enabled) {
        v1_float4_flat_result = benchmark_kernel(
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

        v2_float4_headrow_result = benchmark_kernel(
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
    }

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "=== Result ===\n";

    std::cout
        << std::left
        << std::setw(22) << "kernel"
        << std::setw(16) << "latency(ms)"
        << std::setw(18) << "logical BW(GB/s)"
        << std::setw(16) << "Q error"
        << std::setw(16) << "K error"
        << std::setw(16) << "V error"
        << "status\n";

    print_result_row("main_naive", main_naive_result);

    if (float4_enabled) {
        print_result_row("v1_float4_flat", v1_float4_flat_result);
        print_result_row("v2_float4_headrow", v2_float4_headrow_result);
    } else {
        std::cout
            << "float4 paths disabled: head_dim % 4 != 0\n";
    }

    std::cout << "\n=== Speedup vs Main Naive ===\n";

    if (float4_enabled) {
        std::cout
            << "v1_float4_flat    : "
            << main_naive_result.avg_ms /
               v1_float4_flat_result.avg_ms
            << "x\n";

        std::cout
            << "v2_float4_headrow : "
            << main_naive_result.avg_ms /
               v2_float4_headrow_result.avg_ms
            << "x\n";
    }

    CHECK_CUDA(cudaFree(d_packed_qkv));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_v));

    bool pass =
        (main_naive_result.max_error == 0.0f);

    if (float4_enabled) {
        pass =
            pass &&
            (v1_float4_flat_result.max_error == 0.0f) &&
            (v2_float4_headrow_result.max_error == 0.0f);
    }

    return pass ? EXIT_SUCCESS : EXIT_FAILURE;
}