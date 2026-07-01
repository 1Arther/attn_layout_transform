# CUDA Attention Layout Transform

基于 CUDA 实现 LLM Attention 中的 QKV 拆分与布局转换算子。

该项目将 QKV GEMM 输出的 packed tensor 拆分为 Q、K、V，并完成从 `BSHD` 到 `BHSD` 的数据布局转换，为后续 RoPE、Attention、KV Cache 等模块提供输入。

---

## 1. 算子功能

QKV GEMM 的输出通常为：

```text
packed_qkv: [B, S, (Hq + 2 * Hkv) * D]

逻辑上可视为：

packed_qkv: [B, S, Hq + 2 * Hkv, D]

其中 packed head 顺序为：

[Q0 ... Q(Hq-1), K0 ... K(Hkv-1), V0 ... V(Hkv-1)]

输出布局：

Q: [B, Hq,  S, D]
K: [B, Hkv, S, D]
V: [B, Hkv, S, D]

参数含义：

参数	含义
B	Batch Size
S	Sequence Length
Hq	Query Head 数
Hkv	Key / Value Head 数
D	Head Dimension

默认测试使用 LLaMA 风格 GQA 配置：

B   = 1
Hq  = 32
Hkv = 8
D   = 128

对应：

hidden_size = Hq × D = 4096
q_heads_per_kv_head = Hq / Hkv = 4
2. Transformer 中的位置
Input Hidden States
        ↓
QKV GEMM
        ↓
Packed QKV [B, S, (Hq + 2Hkv) * D]
        ↓
Attention Layout Transform
        ↓
Q [B, Hq, S, D]
K [B, Hkv, S, D]
V [B, Hkv, S, D]
        ↓
RoPE on Q / K
        ↓
Q × Kᵀ
        ↓
Softmax
        ↓
Attention × V

在 Decode 阶段，K/V 会继续写入 KV Cache。

3. 算子本质

该算子不只是 reshape。

[B, S, H, D] → [B, H, S, D]

交换了 S 与 H 的内存顺序，必须进行真实的数据搬运。

因此其语义为：

QKV Split
+
BSHD → BHSD Transpose-like Layout Transform
4. 项目结构
attn_layout_transform/
├── main.cu
├── attn_layout_transform.cu
├── README.md
└── .gitignore
文件	作用
main.cu	CPU Reference、正确性校验、Benchmark、命令行参数
attn_layout_transform.cu	CUDA Kernel 实现
README.md	项目说明与性能结果
5. Kernel 版本
main：Naive Baseline

一个线程负责一个 float 元素。

一个线程：
packed_qkv[b, s, packed_head, d]
        ↓
Q / K / V[b, h, s, d]

特点：

逻辑直接；
作为正确性与性能 baseline；
一个线程只搬运一个 float；
每个线程需要进行较多索引分解与地址计算。
v1：Float4 Vectorized

当：

head_dim % 4 == 0

时启用。

一个线程一次搬运连续的四个 float：

float4 value = packed_qkv_vec4[input_offset];
output_vec4[output_offset] = value;

对于默认配置：

head_dim = 128
head_dim / 4 = 32

每个线程处理的数据从：

4 Byte

提升为：

16 Byte

目标是减少 load/store 指令与索引计算开销。

6. 编译

A40：

nvcc -O3 -std=c++17 -arch=sm_86 main.cu attn_layout_transform.cu -o attn_layout_transform

RTX 4090：

nvcc -O3 -std=c++17 -arch=sm_89 main.cu attn_layout_transform.cu -o attn_layout_transform
7. 运行方式
./attn_layout_transform [batch_size seq_len num_q_heads num_kv_heads head_dim]

标准 GQA Prefill：

./attn_layout_transform 1 128 32 8 128

较长 Prefill：

./attn_layout_transform 1 512 32 8 128
./attn_layout_transform 1 2048 32 8 128

Decode：

./attn_layout_transform 1 1 32 8 128
8. 正确性验证

CPU Reference 完成：

packed_qkv [B, S, Hq + 2Hkv, D]
        ↓
Q [B, Hq, S, D]
K [B, Hkv, S, D]
V [B, Hkv, S, D]

比较 GPU 输出与 CPU Reference：

max_abs_error = max(|gpu_output - cpu_reference|)

所有测试中：

Q error = 0.0
K error = 0.0
V error = 0.0
status = PASS
9. 性能测试环境
GPU: NVIDIA A40
dtype: float32
batch_size: 1
num_q_heads: 32
num_kv_heads: 8
head_dim: 128
10. Benchmark 结果
Prefill：B=1, S=128
Kernel	Latency(ms)	Logical BW(GB/s)	Speedup vs Main
main naive	0.0140	450.2748	1.0000x
v1 float4	0.0060	1042.2392	2.3147x
Prefill：B=1, S=512
Kernel	Latency(ms)	Logical BW(GB/s)	Speedup vs Main
main naive	0.0480	524.7918	1.0000x
v1 float4	0.0535	470.4891	0.8965x
Long Prefill：B=1, S=2048
Kernel	Latency(ms)	Logical BW(GB/s)	Speedup vs Main
main naive	0.2518	399.7642	1.0000x
v1 float4	0.2369	424.9514	1.0630x
Decode：B=1, S=1
Kernel	Latency(ms)	Logical BW(GB/s)	Speedup vs Main
main naive	0.0023	21.3808	1.0000x
v1 float4	0.0077	6.3534	0.2972x
11. 结果分析

float4 向量化并非在所有 shape 下都稳定领先：

S = 128：显著加速，约 2.31x
S = 512：慢约 10%
S = 2048：快约 6%
S = 1：明显变慢

原因是 v1 使用全局展平的一维 float4 索引方式。

在 Decode 场景：

B = 1
S = 1

总数据量很小，Kernel Launch 开销和可用并行度会主导延迟；向量化减少了线程数量，也可能降低 GPU 并行度，因此性能反而下降。

S=128 的 Logical Bandwidth 超过 A40 的真实显存带宽，主要是因为 benchmark 重复访问同一批数据，数据可能命中 L2 Cache。长 Prefill 的结果更能反映真实访存行为。

12. 后续优化方向
设计按 [b, s, packed_head] 划分 block 的 head-row layout；
提升 Decode 场景下的 block 并行度；
将 Q/K 的 Layout Transform 与 RoPE 融合；
将 K/V Layout Transform 与 KV Cache 写入融合；
支持 FP16 / BF16；
支持 MHA、GQA、MQA 等不同 Attention 配置。
13. 总结

当前项目完成：

main:
    Naive Attention Layout Transform baseline

v1:
    Float4 Vectorized Attention Layout Transform

v1 在部分 Prefill shape 下可以降低指令开销并带来加速，但 Decode 和部分中等序列长度下性能不稳定。

下一步将优化 block 划分与并行度，重点改善 Decode 场景。