# Sink Attention：8 个 Sink Token 的前向计算

> 目标 GPU：**H20**。本题只评测前向，考察 sink token 融入变长 causal attention 的计算与融合。

## 任务

将 8 个 sink token 融入 causal、变长序列的 attention 前向计算。每个 KV head 有 8 个额外的 sink key，所有序列共享；sink 始终可见，value 为零。

对 query head h，使用 KV head `g(h) = h // (Hq / Hkv)`。序列内 query i 只能访问普通 key 中满足 `j <= i + Lk - Lq` 的位置，即右下对齐 causal mask。令

$$
A_{ij}=\frac{q_i^T k_j}{\sqrt D},\qquad
T_{ir}=\frac{q_i^T k_{sink,r}}{\sqrt D},\qquad r=0,\ldots,7.
$$

需要计算：

$$
Z_i=\sum_{j\,\mathrm{visible}}e^{A_{ij}}+\sum_{r=0}^{7}e^{T_{ir}},\qquad
O_i=\frac{\sum_{j\,\mathrm{visible}}e^{A_{ij}}v_j}{Z_i},\qquad
LSE_i=\log Z_i.
$$

LSE 使用自然对数。sink 恒可见，因此分母永不为零：没有可见普通 key 时，O 为零，LSE 由 8 个 sink 分数计算。本题不涉及 dropout、softcap 与 backward。

## 接口

```cpp
#include <cuda_bf16.h>
extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key, const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d,
    int max_seqlen_q, int max_seqlen_k);
```

```python
def solution(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
             batch: int, total_q: int, total_k: int, hq: int, hkv: int, d: int,
             max_seqlen_q: int, max_seqlen_k: int):
    ...
```

评测器预分配 out、lse，实现必须原地写满全部元素，不返回新张量。参数顺序为输入、输出、32-bit 标量。输入只读，所有张量位于同一 CUDA 设备、连续且互不别名。

| 张量 | 形状 | dtype |
|---|---|---|
| q | `[total_q, Hq, D]` | BF16 |
| k / v | `[total_k, Hkv, D]` | BF16 |
| sink_key | `[Hkv, 8, D]` | BF16 |
| cu_seqlens_q / cu_seqlens_k | `[batch + 1]` | int32 |
| out | `[total_q, Hq, D]` | BF16 |
| lse | `[Hq, total_q]` | FP32 |

`batch` 为序列数；`cu_seqlens` 给出各序列在 packed 张量中的起止位置，`total_q/total_k` 为 packed token 总数，`max_seqlen_q/k` 为对应最大序列长度。`Hq` 能被 `Hkv` 整除，支持 MHA、GQA、MQA；D 为 64、128 或 256。规模约束：单序列长度不超过 8192，`batch <= 64`，单次调用的 Q/K token 总数各不超过 8192，`Hq <= 48`、`Hkv <= 8`；允许单条序列为空、K 总数为零。

允许平台支持的 CUDA C++、Triton 和 CuTe DSL 提交，遵守平台全局限制：不得使用 PyTorch 计算、动态导入/执行、文件与子进程调用、Thrust，或被禁用的排序/TopK 接口。

## 正确性

评测器以实际输入值计算 FP32 数学参考（完整实现见题目末尾），再将 out 转换为 BF16、lse 保持 FP32。每个元素使用固定阈值检查：

```text
abs(out - out_ref) <= 5e-3 + 2e-2 * abs(out_ref)
abs(lse - lse_ref) <= 1e-3 + 1e-3 * abs(lse_ref)
```

阈值不随实现精度放宽。输出的 shape、dtype 和连续布局必须符合接口，且元素均为有限值。任一用例精度不达标，提交判定失败，不进入有效排名。

## 性能用例

Submit 共检查十二个场景：下面六个性能用例，加六个只判正确性的边界场景。边界检查覆盖空 KV、零 sink key、强 sink、零 Q/零分数、变长与尾块，以及 MHA/GQA/MQA head 映射；任一失败均使整次提交无效。全部通过后，只对六个性能用例计时，边界场景不产生性能分。

六个性能用例均固定 `Hq/Hkv=48/8`、8 个 sink key，sink 强度为 1；每组 Q/K 长度相同：

| 用例 | D | Q/K 长度列表 |
|---|---:|---|
| prefill_b64_s128_d64 | 64 | [128] × 64 |
| prefill_b64_short_varlen_d64 | 64 | [63, 65, 191, 193] × 16 |
| prefill_b1_s4096_d128 | 128 | [4096] |
| prefill_b1_s8192_d128 | 128 | [8192] |
| prefill_b1_s4097_d256 | 256 | [4097] |
| prefill_b1_s8191_d256 | 256 | [8191] |

表中 `× n` 表示将长度列表依次重复 n 次；两组 D=64 用例均为 64 条序列、8192 个 token，继续使用 packed varlen 接口。D=64 的短序列组合考察 sink 融合与减少中间张量读写的收益，并覆盖规则长度和非对齐尾块；D=128/256 的四组长序列考察 attention 吞吐。

## 计时与排名

每个性能用例在预热后采集 100 个 GPU 时间样本，取中位数作为实测耗时。CUDA Event 测量一次提交调用的 GPU 时间跨度，覆盖普通 attention、sink 计算、结果合并及两路输出写回。输入生成、数学参考、输出预分配、编译、预热和排队不计时。不提供额外的输入转换或预处理接口。

评测器只预分配 `out/lse`。融合实现可以把 sink 分数纳入 online softmax 的归一化统计量，输出分子仍只累加普通 value 的贡献。分两步时可以暂存普通 attention 的输出与 LSE，再与 sink 的 LSE 合并。没有可见普通 key 的行直接写零输出和 sink 的 LSE。

实现自行管理所需的 workspace，可在预热时按容量分配，并跨调用复用存储和仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。由 `cu_seqlens_q/cu_seqlens_k` 等设备输入内容派生的序列调度和 attention 中间值须在当次调用内生成，即使相关字段在相邻样本间取值相同。GPU 上的 workspace 初始化和中间数据读写均计时。

各用例的计分基准 `baselineMs` 由主办方测定并公布为固定值，计分方式见下节。

## 计分

本题基础分为 **1000 分**，上限 **1500 分**。六个性能用例各分配 `1000/6` 基础分（约 166.67 分），单个用例上限为 `250` 分。

对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：

```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t
```

- `totalPoints`：本题基础总分，本题为 `1000`。
- `N`：参与计分的 case 数，本题为 `6`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的固定计分基准，单位为毫秒。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时中位数，单位为毫秒。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：

```text
Score = round_half_up((1000 / 6) * Σ_i min(1.5, b_i / t_i), 4)
```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1000 分，均达到 1.5 倍加速时得 1500 分。
计算时使用精确的 `1000/6`，不提前舍入为 166.67。

## 样例

Run 只检查样例，不计入成绩。手算例子：Q、K、sink key 全零，某序列两个普通 KV 的 value 分别为全 1、全 3。第一个 causal query 可见 1 个普通 key 加 8 个 sink，共 9 个相等分数，输出各元素为 `1/9`、LSE 为 `log(9)`；第二个 query 可见 2 个普通 key，输出各元素为 `(1+3)/10 = 4/10`、LSE 为 `log(10)`。

## 参考实现

下面是完整的 PyTorch FP32 参考实现，逐序列、逐 head 直算，包含变长序列、右下对齐 causal mask、GQA 映射和 8 个 sink key，用于理解数值语义。它不满足性能要求，且 PyTorch 代码不能作为实现直接提交。

```python
import math

import torch


@torch.inference_mode()
def solution(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse,
             batch, total_q, total_k, hq, hkv, d,
             max_seqlen_q, max_seqlen_k):
    group = hq // hkv
    scale = 1.0 / math.sqrt(d)
    cq, ck = cu_seqlens_q.cpu().tolist(), cu_seqlens_k.cpu().tolist()
    for qs, qe, ks, ke in zip(cq[:-1], cq[1:], ck[:-1], ck[1:]):
        lq, lk = qe - qs, ke - ks
        rows = torch.arange(lq, device=q.device)[:, None]
        cols = torch.arange(lk, device=q.device)[None, :]
        invisible = cols > rows + (lk - lq)                # 右下对齐 causal mask
        for h in range(hq):
            g = h // group
            qq = q[qs:qe, h].float()                       # [Lq, D]
            kk = k[ks:ke, g].float()                       # [Lk, D]
            scores = (qq @ kk.T * scale).masked_fill(invisible, -math.inf)
            sink = qq @ sink_key[g].float().T * scale      # [Lq, 8]，sink 始终可见
            z = torch.cat((scores, sink), dim=1)
            weights = z.softmax(dim=1)                     # sink 的 value 为零
            out[qs:qe, h] = (weights[:, :lk] @ v[ks:ke, g].float()).bfloat16()
            lse[h, qs:qe] = z.logsumexp(dim=1)
```

## 参考实现

```python
def reference_solution(self, q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k):
    if any(t.dtype != torch.bfloat16 for t in (q, k, v, sink_key)):
        raise ValueError("Q/K/V/sink_key must be native BF16")
    if any(t.dtype != torch.int32 for t in (cu_seqlens_q, cu_seqlens_k)):
        raise ValueError("Cumulative sequence lengths must be int32")
    if not all(t.is_contiguous() for t in (q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k)):
        raise ValueError("Inputs must be contiguous")
    cq, ck = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    maxq = max(b-a for a,b in zip(cq[:-1],cq[1:]))
    maxk = max(b-a for a,b in zip(ck[:-1],ck[1:]))
    data = (q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, maxq, maxk)
    fp32 = sink_attention_packed_fp32(*data)
    # The final conversion defines the output ABI, not the error threshold.
    return fp32[0].bfloat16().contiguous(), fp32[1].float().contiguous()
```
