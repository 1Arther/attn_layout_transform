# CUDA Attention Layout Transform

基于 CUDA C++ 实现 Attention 中 QKV 的拆分与布局转换。

该算子接收 QKV Projection 的 packed 输出，将其拆分为 Q、K、V，并完成从 token-major 到 head-major 的数据重排，为后续 RoPE 与 Attention 计算准备连续的 `[B, H, S, D]` 布局。

## 算子语义

输入为 GQA 风格 packed QKV：

```text
packed_qkv:
[B, S, (QH + 2 * KVH) * D]

逻辑上可理解为：

[B, S, QH + 2 * KVH, D]

其中 packed head 的顺序为：

[Q0, Q1, ..., Q(QH-1),
 K0, K1, ..., K(KVH-1),
 V0, V1, ..., V(KVH-1)]

输出为：

Q: [B, QH,  S, D]
K: [B, KVH, S, D]
V: [B, KVH, S, D]

这不是单纯 reshape。

输入是 token-major：

[B, S, H, D]

输出是 head-major：

[B, H, S, D]

因此需要实际完成 BSHD → BHSD 的数据搬运。

GQA 示例

当前默认测试 shape：

B   = 1
S   = 128
QH  = 32
KVH = 8
D   = 128

此时：

q_per_kv_head = QH / KVH = 4
packed_heads  = QH + 2 * KVH = 48

即每 4 个 Query head 对应一组共享的 Key / Value head。

实现版本
main_naive

标量版本。

每个线程处理一个 float 元素，直接完成 packed QKV 到 Q/K/V 的索引映射与拷贝。

v1_float4_flat

扁平化 float4 向量化版本。

当 D % 4 == 0 且地址满足对齐要求时，一个线程一次搬运连续 4 个 float。

该版本使用连续 flat index 映射，减少标量读写与索引开销。

v2_float4_headrow

按 head-row 组织的 float4 向量化版本。

一个 block 负责部分 [batch, sequence, packed_head, :] 行，通过更细粒度的 head-row 映射完成向量化搬运。

工程结构
.
├── main.cu                    # correctness 与 benchmark 入口
├── attn_layout_transform.cu   # naive / float4 CUDA kernel
└── README.md
A40 测试环境
项目	配置
GPU	NVIDIA A40
Compute Capability	8.6
编译架构	sm_86
Conda 环境	cnncuda131
数据类型	FP32
编译与运行
conda activate cnncuda131

nvcc -O3 -std=c++17 -arch=sm_86 \
  main.cu attn_layout_transform.cu \
  -o attn_layout_transform

./attn_layout_transform

默认运行 shape：

B=1, S=128, QH=32, KVH=8, D=128
A40 Benchmark 结果

测试 shape：

B=1, S=128, QH=32, KVH=8, D=128

logical BW 为按输入输出逻辑数据量计算的有效带宽。

Kernel	Latency (ms)	Logical BW (GB/s)	Speedup vs Naive	Q/K/V Error	Status
main_naive	0.0118	534.54	1.0000x	0	PASS
v1_float4_flat	0.0063	1006.22	1.8824x	0	PASS
v2_float4_headrow	0.0068	923.91	1.7284x	0	PASS
结论
在 NVIDIA A40、B=1, S=128, QH=32, KVH=8, D=128 条件下，float4 向量化明显优于标量 naive 实现。
v1_float4_flat 是当前已测 A40 shape 下的最快版本，相比 naive 获得 1.8824x 加速。
v2_float4_headrow 同样优于 naive，但当前 shape 下略慢于 v1。
所有版本的 Q、K、V 输出均与参考结果完全一致。
本 README 中的性能数据仅对应 NVIDIA A40 / sm_86；不同 GPU、sequence length、head_dim 与 batch size 下的最优实现可能不同。
后续方向
在 A40 上补测 S=512 / 2048 与 B=4, S=512。
对比不同 block size、rows-per-block 与 float4 dispatch 策略。
重新验证 multirow / v3 版本在 A40 上的正确性和性能。
将该算子的 dispatch 策略接入 Mini LLaMA Transformer Prefill Block。