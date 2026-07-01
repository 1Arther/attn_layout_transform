cat > README.md <<'EOF'
# CUDA Attention Layout Transform

基于 CUDA 实现 LLM Attention 中的 QKV 拆分与数据布局转换算子。

该算子接收 QKV GEMM 输出的 packed tensor，将其拆分为 Q、K、V，并完成从 `BSHD` 到 `BHSD` 的布局转换，供后续 RoPE、Attention Score、KV Cache 等模块使用。

---

## 1. 算子功能

QKV GEMM 的输出通常是一个连续的 packed tensor：

```text
packed_qkv: [B, S, (Hq + 2 * Hkv) * D]

逻辑上可以看作：

packed_qkv: [B, S, Hq + 2 * Hkv, D]

其中 packed head 顺序为：

[Q0, Q1, ..., Q(Hq-1), K0, K1, ..., K(Hkv-1), V0, V1, ..., V(Hkv-1)]

经过 Layout Transform 后：

Q: [B, Hq,  S, D]
K: [B, Hkv, S, D]
V: [B, Hkv, S, D]

参数含义：

符号	含义
B	Batch Size
S	Sequence Length
Hq	Query Head 数量
Hkv	Key / Value Head 数量
D	Head Dimension

该项目默认采用 GQA 配置：

Hq = 32
Hkv = 8
D = 128

因此：

hidden_size = Hq × D = 32 × 128 = 4096

每个 KV Head 对应：

Hq / Hkv = 4

个 Query Head。

2. Transformer 中的位置

Attention 子层的主要数据流如下：

Input Hidden States
        ↓
QKV GEMM
        ↓
Packed QKV: [B, S, (Hq + 2Hkv) * D]
        ↓
Attention Layout Transform
        ↓
Q: [B, Hq, S, D]
K: [B, Hkv, S, D]
V: [B, Hkv, S, D]
        ↓
RoPE on Q / K
        ↓
Q × K^T
        ↓
Softmax
        ↓
Attention × V

在 Decode 阶段，K 和 V 会进一步写入 KV Cache。

3. 算子本质

该算子不是简单 reshape。

[B, S, H, D] -> [B, H, S, D]

交换了 S 和 H 的内存顺序，因此不能只修改 shape metadata，必须进行真实的数据搬运。

更准确地说，该算子包含：

QKV Split
+
BSHD -> BHSD Transpose-like Layout Transform
4. 项目结构
attn_layout_transform/
├── main.cu
├── attn_layout_transform.cu
└── README.md
文件	作用
main.cu	CPU Reference、正确性校验、Benchmark、命令行参数解析
attn_layout_transform.cu	CUDA Kernel 实现
README.md	项目说明与测试结果
5. Kernel 实现
v1: Naive Layout Transform

一个线程负责 Q、K、V 输出张量中的一个元素。

输出元素先被展平为一维：

long long output_idx =
    (long long)blockIdx.x * blockDim.x + threadIdx.x;

随后根据元素所属区间判断其属于 Q、K 或 V：

Q region
K region
V region

再将一维索引反解为：

b, h, s, d

最后计算 packed QKV 输入位置：

packed_qkv[b, s, packed_head, d]

并写入对应的输出：

Q[b, h, s, d]
K[b, h, s, d]
V[b, h, s, d]
6. 编译

NVIDIA A40：

nvcc -O3 -std=c++17 -arch=sm_86 main.cu attn_layout_transform.cu -o attn_layout_transform

RTX 4090：

nvcc -O3 -std=c++17 -arch=sm_89 main.cu attn_layout_transform.cu -o attn_layout_transform
7. 运行

命令格式：

./attn_layout_transform [batch_size seq_len num_q_heads num_kv_heads head_dim]

默认配置：

B   = 1
S   = 128
Hq  = 32
Hkv = 8
D   = 128

标准 GQA Prefill：

./attn_layout_transform 1 128 32 8 128

长 Prefill：

./attn_layout_transform 1 512 32 8 128
./attn_layout_transform 1 2048 32 8 128

Decode：

./attn_layout_transform 1 1 32 8 128
8. 正确性验证

CPU Reference 按照以下逻辑生成：

packed_qkv [B, S, Hq + 2Hkv, D]
        ↓
Q [B, Hq, S, D]
K [B, Hkv, S, D]
V [B, Hkv, S, D]

GPU 输出与 CPU Reference 比较：

max_abs_error = max(|gpu_output - cpu_reference|)

所有测试结果：

Q max abs error = 0.0
K max abs error = 0.0
V max abs error = 0.0
status = PASS
9. 性能测试环境
GPU: NVIDIA A40
dtype: float32
batch_size: 1
num_q_heads: 32
num_kv_heads: 8
head_dim: 128
10. Benchmark 结果
Prefill: B=1, S=128
Latency(ms)	Logical BW(GB/s)	Max Abs Error
0.0136	463.6981	0.0000
Prefill: B=1, S=512
Latency(ms)	Logical BW(GB/s)	Max Abs Error
0.0874	287.8763	0.0000
Long Prefill: B=1, S=2048
Latency(ms)	Logical BW(GB/s)	Max Abs Error
0.3153	319.2984	0.0000
Decode: B=1, S=1
Latency(ms)	Logical BW(GB/s)	Max Abs Error
0.0023	21.3808	0.0000
11. 结果分析

该算子属于典型的 Memory-Bound Layout Transform。

与 Embedding Lookup 不同，Embedding Lookup 主要是连续行拷贝；而 Attention Layout Transform 需要完成：

BSHD -> BHSD

输入和输出的数据连续方向不同，属于 transpose-like memory movement，因此访存局部性较差。

在 Decode 场景：

B = 1
S = 1

数据规模较小，延迟主要由 CUDA Kernel Launch 开销主导，因此 Logical Bandwidth 较低是正常现象。

在长 Prefill 场景：

S = 512 / 2048

数据搬运量上升，Kernel 更接近实际带宽受限行为。

12. 后续优化方向
float4 向量化读取与写回；
当 head_dim % 4 == 0 时启用向量化路径；
分别测试单 Kernel 与 Q/K/V 三个独立 Kernel；
融合 RoPE，减少 Q/K 中间结果的读写；
融合 K/V 写入 KV Cache；
支持 FP16 / BF16；
支持 MHA、GQA、MQA 等不同 Attention 配置。
13. 总结

本项目完成了 Attention Layout Transform v1：

Packed QKV:
[B, S, Hq + 2Hkv, D]

↓ QKV Split + BSHD -> BHSD

Q:
[B, Hq, S, D]

K / V:
[B, Hkv, S, D]

当前版本已完成：

CUDA Kernel 实现
CPU Reference 校验
Q / K / V 全部正确
A40 Benchmark
GQA Layout 支持
Prefill / Decode 测试