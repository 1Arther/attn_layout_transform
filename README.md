cat > README.md <<'EOF'
# CUDA Attention Layout Transform

面向 GQA（Grouped Query Attention）的 CUDA QKV layout transform 实现与优化实验。

该算子将 QKV projection 的 packed 输出从 `[B, S, H, D]` 风格布局，拆分并转换为 Attention 更常用的 `[B, H, S, D]` 布局：

```text
输入 packed_qkv:
[B, S, QH + 2 * KVH, D]

其中 packed head 顺序:
[Q0, Q1, ..., Q(QH-1), K0, ..., K(KVH-1), V0, ..., V(KVH-1)]

输出:
Q: [B, QH,  S, D]
K: [B, KVH, S, D]
V: [B, KVH, S, D]

这里：

B   : batch size
S   : sequence length
QH  : num_q_heads
KVH : num_kv_heads
D   : head_dim

以 LLaMA 风格 GQA 为例：

B=1, S=512, QH=32, KVH=8, D=128

则每个 KV head 对应：

QH / KVH = 4

个 Q head。

1. 为什么需要这个算子

QKV Linear Projection 通常输出 packed tensor：

[B, S, QH + 2*KVH, D]

但 Attention 计算通常希望 Q、K、V 分别按 head 维度连续组织：

Q: [B, QH,  S, D]
K: [B, KVH, S, D]
V: [B, KVH, S, D]

因此该算子完成两件事：

1. Split：
   从 packed_qkv 中拆出 Q、K、V。

2. Layout Transform：
   将 BSHD 布局转为 BHSD 布局。

它不是单纯 reshape，因为 sequence 维度和 head 维度发生交换，必须实际搬运数据。

2. 实现版本
main_naive：Scalar Flat Mapping
一个 thread 搬运一个 float。

每个 thread 需要：

flat output index
→ 判断当前属于 Q / K / V
→ 反解为 b / h / s / d
→ 计算 packed 输入地址
→ 写入 Q / K / V 输出

优点是实现直接、通用。

不足是每个元素都需要重复进行索引反解和 Q/K/V 分支判断。

v1_float4_flat：Float4 Flat Mapping
一个 thread 搬运一个 float4。

要求：

head_dim % 4 == 0

对于 D=128：

128 float = 32 float4

相比 scalar 版本，v1 减少了 load/store 指令数量。

但它仍然使用全局 flat index 映射：

output_vec_idx
→ Q / K / V
→ b / h / s / d4
→ input / output address

因此每个 float4 仍需要做较多索引反解。

v2_float4_headrow：One Warp Per Head Row

v2 改变映射方式：

一个 block = 一个 [b, s, packed_head, :]

对于 D=128：

D / 4 = 32 个 float4
block = 32 threads

因此：

一个 warp 的 32 个 lane
刚好各搬运一个 float4。

优点：

- Q/K/V 判断按 head-row 粒度完成；
- 同一个 warp 内的线程访问连续 float4；
- 避免 v1 中逐元素反解 b/h/s 的大部分开销。

不足：

一个 block 只有一个 warp，即 32 threads/block。

CTA 粒度过小，实际 occupancy 和 warp-level latency hiding 受到限制。

v3_float4_multirow：Multi-Warp / Multi-Head-Row Block

v3 保留 v2 的 head-row 映射，但将多个 head row 打包进同一个 block：

block.x = 32
block.y = 4

一个 block = 128 threads = 4 warps
一个 warp = 一个完整 head row

映射关系：

threadIdx.x : warp 内 lane，负责当前 head row 中第几个 float4
threadIdx.y : 当前 block 内第几个 warp / head row

对于 D=128：

一个 head row = 32 个 float4
一个 warp 正好完成一条完整 head row 的读写。

v3 同时具备：

- float4 向量化读写；
- head-row 粒度的 Q/K/V 判断；
- 连续、合并的 warp 访存；
- 更合理的 CTA 粒度；
- 比 v2 更高的并行度与 occupancy。
3. 目录结构
.
├── attn_layout_transform.cu   # 四个 CUDA kernel 与 host wrapper
├── main.cu                    # CPU reference、正确性验证、benchmark
└── README.md
4. 编译

当前测试环境：

GPU            : NVIDIA GeForce RTX 5090
CUDA Toolkit    : 13.2
CUDA Arch       : sm_120
Data Type       : FP32

编译命令：

conda activate mini-llm-cuda

nvcc -O3 -lineinfo -std=c++17 -arch=sm_120 \
  -ccbin "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" \
  main.cu attn_layout_transform.cu \
  -o attn_layout_transform
5. 运行

默认 shape：

CUDA_VISIBLE_DEVICES=2 ./attn_layout_transform

手动指定 shape：

CUDA_VISIBLE_DEVICES=2 \
./attn_layout_transform \
1 512 32 8 128

参数顺序：

./attn_layout_transform B S QH KVH D

常用测试：

CUDA_VISIBLE_DEVICES=2 ./attn_layout_transform 1 128 32 8 128
CUDA_VISIBLE_DEVICES=2 ./attn_layout_transform 1 512 32 8 128
CUDA_VISIBLE_DEVICES=2 ./attn_layout_transform 1 2048 32 8 128
CUDA_VISIBLE_DEVICES=2 ./attn_layout_transform 4 512 32 8 128

说明：

CUDA_VISIBLE_DEVICES=2

会将物理 GPU 2 映射为进程内的逻辑 GPU 0。

6. 正确性验证

main.cu 在 CPU 端构造 reference：

packed_qkv[b, s, packed_head, d]

并逐元素生成：

q[b, q_head, s, d]
k[b, kv_head, s, d]
v[b, kv_head, s, d]

每个 CUDA kernel 的 Q、K、V 输出都会与 CPU reference 比较最大绝对误差。

该算子是纯数据搬运，因此当前要求：

Q error = 0
K error = 0
V error = 0
7. Benchmark 方法

计时流程：

Warmup:    20 iterations
Benchmark: 500 iterations
Timing:    CUDA Event

逻辑带宽按以下数据量计算：

packed_qkv 读取一次
Q 输出写一次
K 输出写一次
V 输出写一次

即：

logical_bytes = input_bytes + Q_bytes + K_bytes + V_bytes

README 中的 logical BW(GB/s) 是逻辑读写带宽，用于同一 benchmark 内不同版本之间的比较，不等同于 Nsight Compute 统计的真实 DRAM transaction 带宽。

8. Benchmark 结果

测试环境：

GPU         : NVIDIA GeForce RTX 5090
Data Type   : FP32
QH          : 32
KVH         : 8
D           : 128

所有测试中：

Q error = 0
K error = 0
V error = 0
status  = PASS
B=1, S=128, QH=32, KVH=8, D=128

该 shape 已接近 kernel launch overhead，四个版本差异很小。

Kernel	Latency (ms)	Logical BW (GB/s)	Speedup vs Naive
main_naive	0.0051	1232.68	1.0000x
v1_float4_flat	0.0051	1230.14	0.9979x
v2_float4_headrow	0.0051	1230.23	0.9980x
v3_float4_multirow	0.0051	1236.57	1.0032x
B=1, S=512, QH=32, KVH=8, D=128
Kernel	Latency (ms)	Logical BW (GB/s)	Speedup vs Naive
main_naive	0.0121	2083.85	1.0000x
v1_float4_flat	0.0054	4693.88	2.2525x
v2_float4_headrow	0.0124	2035.98	0.9770x
v3_float4_multirow	0.0053	4783.65	2.2956x
B=1, S=2048, QH=32, KVH=8, D=128
Kernel	Latency (ms)	Logical BW (GB/s)	Speedup vs Naive
main_naive	0.0494	2036.29	1.0000x
v1_float4_flat	0.0237	4239.02	2.0817x
v2_float4_headrow	0.0476	2112.92	1.0376x
v3_float4_multirow	0.0236	4268.30	2.0961x
B=4, S=512, QH=32, KVH=8, D=128
Kernel	Latency (ms)	Logical BW (GB/s)	Speedup vs Naive
main_naive	0.0496	2027.67	1.0000x
v1_float4_flat	0.0238	4232.97	2.0876x
v2_float4_headrow	0.0476	2112.82	1.0420x
v3_float4_multirow	0.0236	4263.41	2.1026x
9. 结论
1. Float4 向量化在中长序列下有效

在 S=512、S=2048 和 B=4,S=512 等场景下，float4 版本相比 scalar naive 达到约：

2.08x ~ 2.30x

加速。

2. v2 的 head-row 映射是正确方向，但 block 太小

v2 使用：

block = 32 threads = 1 warp

虽然减少了逐元素索引反解，但 CTA 粒度过细，导致性能接近 naive。

3. v3 是当前最佳版本

v3 使用：

block = [32, 4] = 128 threads = 4 warps

每个 warp 仍处理一条完整 head row，同时避免 v2 的 one-warp-per-block 限制。

在测试 shape 中：

v3_float4_multirow

稳定达到约：

2.10x ~ 2.35x

的 scalar baseline 加速，并略优于 v1 float4-flat。

10. 后续优化方向
针对不同 head_dim 自动选择 warp 数，例如 2 / 4 / 8 warps per block；
针对 D=64 / 128 / 256 做专用 dispatch；
支持 FP16 / BF16 layout transform；
将 layout transform 与 QKV projection 或 RoPE 融合，减少中间 tensor 读写；
使用 Nsight Compute 重新 profile 当前 v1 / v2 / v3，比较：
Achieved Occupancy
Eligible Warps Per Cycle
Long Scoreboard Stall
Executed Instructions
Memory Throughput
将该 GQA layout transform 接入 Mini LLaMA Prefill Block。