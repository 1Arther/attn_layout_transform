# CUDA Attention Layout Transform

基于 CUDA 实现 LLM Attention 中的 QKV 拆分与布局转换算子。

该算子接收 QKV GEMM 输出的 packed tensor，将其拆分为 Q、K、V，并完成从 `BSHD` 到 `BHSD` 的数据布局转换，为后续 RoPE、Attention Score、KV Cache 等模块提供输入。

---

## 1. 算子功能

QKV GEMM 输出：

```text
packed_qkv: [B, S, (Hq + 2 * Hkv) * D]

逻辑上可视为：

packed_qkv: [B, S, Hq + 2 * Hkv, D]

Packed Head 的排列顺序：

[Q0 ... Q(Hq-1), K0 ... K(Hkv-1), V0 ... V(Hkv-1)]

输出：

Q: [B, Hq,  S, D]
K: [B, Hkv, S, D]
V: [B, Hkv, S, D]

参数说明：

参数	含义
B	Batch Size
S	Sequence Length
Hq	Query Head 数量
Hkv	Key / Value Head 数量
D	Head Dimension

默认测试采用 LLaMA 风格 GQA：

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
Q × K^T
        ↓
Softmax
        ↓
Attention × V

Decode 阶段中，K 和 V 会继续写入 KV Cache。

3. 算子本质

该算子不是单纯 reshape。

[B, S, H, D] → [B, H, S, D]

交换了 S 与 H 的内存顺序，因此需要实际的数据搬运。

其语义可以概括为：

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
main.cu	CPU Reference、正确性校验、Benchmark、命令行参数解析
attn_layout_transform.cu	CUDA Kernel 实现
README.md	项目说明、性能结果与分析
5. Kernel 版本
main：Naive Baseline

一个线程搬运一个 float：

packed_qkv[b, s, packed_head, d]
        ↓
Q / K / V[b, h, s, d]

特点：

实现简单；
作为正确性和性能 baseline；
每个线程只处理一个元素；
每个线程需要完成较多索引分解和地址计算。
v1：Float4 Flat Vectorized

要求：

head_dim % 4 == 0

一个线程一次搬运连续四个 float：

float4 value = packed_qkv_vec4[input_offset];
output_vec4[output_offset] = value;

线程通过将 Q、K、V 输出整体展平为一维来分配工作。

特点：

每线程搬运 16 Byte；
减少 load/store 指令；
保持较高的 block 数量；
在短 Prefill 下有明显收益；
在 Decode 和中长 Prefill 下提升不稳定。
v2：Float4 Head-Row

v2 按完整 Head 向量划分 block：

一个 block
    ↓
一个 [b, s, packed_head, :]

对于默认配置：

head_dim = 128
head_dim / 4 = 32 个 float4

因此一个 block 使用 32 个线程时，正好一个 warp 各自搬运一个 float4。

Grid 组织方式：

grid.x = seq_len
grid.y = batch_size × packed_heads

特点：

同一个 block 读取连续的 Head 向量；
Decode 时有 B × (Hq + 2Hkv) 个 block；
长 Prefill 下有一定优化潜力；
中等长度 Prefill 可能因 block 粒度和调度开销退化。
6. 编译

NVIDIA A40：

nvcc -O3 -std=c++17 -arch=sm_86 main.cu attn_layout_transform.cu -o attn_layout_transform

RTX 4090：

nvcc -O3 -std=c++17 -arch=sm_89 main.cu attn_layout_transform.cu -o attn_layout_transform
7. 运行

命令格式：

./attn_layout_transform [batch_size seq_len num_q_heads num_kv_heads head_dim]

标准 GQA Prefill：

./attn_layout_transform 1 128 32 8 128

中长 Prefill：

./attn_layout_transform 1 512 32 8 128
./attn_layout_transform 1 2048 32 8 128

Decode：

./attn_layout_transform 1 1 32 8 128
8. 正确性验证

CPU Reference 按如下数据流生成：

packed_qkv [B, S, Hq + 2Hkv, D]
        ↓
Q [B, Hq, S, D]
K [B, Hkv, S, D]
V [B, Hkv, S, D]

GPU 输出与 CPU Reference 比较：

max_abs_error = max(|gpu_output - cpu_reference|)

所有测试中：

Q error = 0.0
K error = 0.0
V error = 0.0
status = PASS
9. 测试环境
GPU: NVIDIA A40
dtype: float32
batch_size: 1
num_q_heads: 32
num_kv_heads: 8
head_dim: 128
10. Benchmark 结果
Prefill：B=1, S=128
Kernel	Latency(ms)	Logical BW(GB/s)	Speedup vs Main
main naive	0.0115	544.9707	1.0000x
v1 float4 flat	0.0062	1018.2301	1.8684x
v2 float4 head-row	0.0066	951.9678	1.7468x
Prefill：B=1, S=512
Kernel	Latency(ms)	Logical BW(GB/s)	Speedup vs Main
main naive	0.0481	522.6712	1.0000x
v1 float4 flat	0.0477	528.0392	1.0103x
v2 float4 head-row	0.0678	371.2163	0.7102x
Long Prefill：B=1, S=2048
Kernel	Latency(ms)	Logical BW(GB/s)	Speedup vs Main
main naive	0.2202	457.2237	1.0000x
v1 float4 flat	0.2193	458.9613	1.0038x
v2 float4 head-row	0.2146	469.0345	1.0258x
Decode：B=1, S=1
Kernel	Latency(ms)	Logical BW(GB/s)	Speedup vs Main
main naive	0.0029	16.9014	1.0000x
v1 float4 flat	0.0029	16.8539	0.9972x
v2 float4 head-row	0.0029	17.0334	1.0078x
11. 结果分析
v1：短 Prefill 有明显收益

v1_float4_flat 在 S=128 下达到：

1.8684x speedup

但此时数据规模较小，Benchmark 重复访问相同数据，部分数据可能命中 L2 Cache，因此 Logical Bandwidth 不代表真实 HBM 带宽。

在 S=512 和 S=2048 下，v1 与 naive 基本持平，说明该算子逐渐进入带宽和 layout transform 限制区域。

v2：长 Prefill 略有潜力，但不稳定

v2_float4_headrow 在 S=2048 下有：

1.0258x speedup

但在 S=512 下退化到：

0.7102x

说明按照完整 Head 划分 block 的方案并不稳定，当前不能作为默认实现。

Decode 主要受 Launch 开销影响

当：

B = 1
S = 1

时，数据规模非常小，三种 kernel 延迟都约为：

0.0029 ms

这表明 Decode 场景主要受到 CUDA Kernel Launch 与调度开销影响，单独优化 Layout Transform 的收益有限。

12. 当前结论
main:
    Naive baseline，作为稳定正确性参考。

v1:
    Float4 flat vectorized。
    短 Prefill 下效果较好，
    中长 Prefill 与 naive 基本持平。

v2:
    Float4 head-row。
    长 Prefill 有小幅收益潜力，
    但中等序列长度退化明显。

当前没有一个版本能够在全部 Prefill 与 Decode shape 下稳定领先。

13. 后续方向

单独优化 Layout Transform 的收益有限，更有价值的方向是减少中间张量落地：

Packed QKV
    ↓
Layout Transform
    ↓
Q / K
    ↓
RoPE

融合为：

Packed QKV
    ↓
Fused Layout Transform + RoPE
    ↓
Rotated Q / K

后续还可以：

融合 K/V Layout Transform 与 KV Cache 写入；
支持 FP16 / BF16；
支持 MHA、GQA、MQA；
研究 Prefill 与 Decode 的不同 kernel 策略。