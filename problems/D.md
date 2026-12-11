# Batch-invariant GQA

在 H20 上实现 causal GQA forward。vLLM 的连续组批下，同一个请求可能单独执行，也可能与其他 prefill、decode 请求一起执行；较长的 prefill 还会被切成多轮，每轮只处理其中一段连续 query（chunked prefill）。本题要求：同一个逻辑 query 无论以哪种方式执行，O 与 LSE 都逐位一致；在满足一致性与数学精度的前提下，优化低并发下各种请求组合的性能。

## 输入与接口

所有张量位于同一 CUDA 设备，连续、row-major、packed varlen 布局，输入只读。head 维固定 `D=128`，Q/K/V 为 BF16，GQA 比例固定 6:1。性能用例使用 `Hq/Hkv=48/8`，正确性检查还包含 `6/1`。

| 输入 | shape | dtype | 含义 |
| --- | --- | --- | --- |
| Q | `[total_q,Hq,128]` | BF16 | query |
| K / V | `[total_k,Hkv,128]` | BF16 | 各请求的 KV |
| cu_q / cu_k | `[batch+1]` | INT32 | 各请求起止偏移 |
| q_pos | `[total_q]` | INT32 | query 在所属请求中的绝对 token 位置 |
| is_decode | `[batch]` | INT32 | 调度器给出的请求阶段：1=decode，0=prefill |

规模约束：单请求 query 长度不超过 8192，KV 长度不超过 65536；`batch <= 7`、`total_q <= 8196`、`total_k <= 262144`。`cu_q/cu_k` 非递减，首项为 0，末项分别等于 `total_q/total_k`。空 KV 与负 `q_pos` 均为合法输入。

`is_decode` 给出每个请求的调度阶段：真正的 decode 为 1，prefill 的所有 chunk（包括单 token 尾段）为 0，因此阶段不能只凭 `seq_q=1` 推断。它是只读的提示信息，不改变 attention 的数学定义；实现可以按阶段选择不同的执行策略，但输出仍须满足全部一致性要求。同一逻辑 query 在所有一致性比较中保持相同阶段。

评测器预分配连续的 BF16 `o[total_q,Hq,128]` 与 FP32 `lse[total_q,Hq]`，实现必须写满两路输出。入口签名：

```cpp
#include <cuda_bf16.h>
extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const int* cu_q, const int* cu_k, const int* q_pos, const int* is_decode,
    __nv_bfloat16* o, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d);
```

```python
def solution(q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
             batch: int, total_q: int, total_k: int,
             hq: int, hkv: int, d: int):
    # Write the supplied o and lse buffers.
    ...
```

## 计算定义

对 query 行 t 与 head h，设其所属请求的 KV 段长度为 `Lk`、j 为段内 key 下标，令 `g=h//6`：

```text
visible = { j | 0 <= j < Lk, j <= q_pos[t] }
s[j] = dot(Q[t,h], K[j,g]) / sqrt(128)
O[t,h] = sum_j softmax(s)[j] * V[j,g]
LSE[t,h] = log(sum_j exp(s[j]))
```

LSE 使用自然对数。`q_pos` 是 query 在源请求中的绝对位置，与 packed 偏移无关；可见集为空时统一输出 `O=0`、`LSE=-inf`。本题不涉及 sink、dropout、backward、滑动窗口、paged KV 与 AppendKV。

## 逐位一致性

评测器固定目标请求的 Q、可见 K/V 的原始位模式与逻辑顺序、绝对位置、scale 和 head 映射，只改变同伴请求的数量、prefill/decode 构成、请求顺序和 packed 偏移。此时每个逻辑 query 的 O 与 LSE，必须与同一实现单独执行完整源请求得到的对应行逐字节相同。比较区分 `+0/-0`，没有 ULP 容差；只要求与自身一致，不要求复现任何参考实现的位模式。

chunked prefill 的各片段保留源请求的 Q、绝对位置和阶段信息，并提供该片段所需的 KV 前缀；同一个 query 的可见 K/V 及其顺序保持不变，其 O 和 LSE 必须与完整源请求的对应行逐字节相同。检查覆盖不同长度的首段、中间段和尾段，尾段可能只有一个 query；片段同样会与其他请求组批并改变顺序。

## 数学精度

逐位一致不能代替数学正确性。评测器以实际输入值计算 FP64 参考，再将 O 转换为 BF16、LSE 转换为 FP32，对有限元素检查：

```text
abs(O - O_ref) <= 5e-3 + 2e-2 * abs(O_ref)
abs(LSE - LSE_ref) <= 1e-3 + 1e-3 * abs(LSE_ref)
```

另外检查输出形状、dtype、连续布局、O 为有限值、空行 LSE 的位置、重复执行结果一致，以及输入原始字节不被修改。任一数学精度、一致性或输入只读检查失败，提交均不进入有效排名。

## 八个性能用例

下表中的请求均使用 `Hq/Hkv=48/8、D=128`，`K` 表示 1024 个 token。64K decode 与 8K-query prefill 还会出现在其他组批与一致性场景中。一致性校验对同一逻辑 query 保持 Q 和可见 K/V 的位模式一致。全部用例满足低并发 `batch < 8`。

| 名称 | 组批内容 |
| --- | --- |
| decode_b2_k512 | B=2、各 Q=1、KV=512 |
| decode_b1_k8192 | B=1、Q=1、KV=8K |
| decode_b1_k65536 | B=1、Q=1、KV=64K |
| decode_b4_varlen | B=4、各 Q=1、KV=4K/16K/32K/64K |
| mixed_decode_prefill4096 | 同一条 64K decode＋Q=4096、KV=8K chunked prefill |
| mixed_decode_dominant | 上述四条不同 KV 长度的 decode＋Q=16、KV=512 的 prefill 尾段 |
| prefill_b1_q8192 | B=1、Q=KV=8192；完整初始 prefill |
| prefill_b4_q2048 | B=4、各 Q=2048、KV=8K |

八个性能用例等分分数预算，按数学精度、逐位一致性与实测性能评判，不限制实现策略。

## 八个一致性与边界场景

本题共十六个命名场景：上面八个性能用例，加下表八个正确性场景。一致性比较所需的"单独执行完整源请求"锚点调用与重复执行调用只用于关系校验，不新增用例或分数预算。

| 场景类型 | 检查内容 |
| --- | --- |
| 请求换序 | prefill 与 decode 交换在 packed batch 中的位置 |
| decode 的同伴变化 | 同一 decode 与多个 prefill 组批 |
| prefill 的同伴变化 | 同一 prefill 与多个 decode 组批 |
| 空行与短序列 | 6/1 GQA 的空 KV、负位置、全 mask 行与短序列尾块 |
| 不同 KV 长度 | 多种长度的请求共同组批 |
| prefill 首段 | 使用对应 KV 前缀，与 decode 组批 |
| prefill 中间段 | 保留绝对位置，与 decode 组批并换序 |
| prefill 尾段 | 包含单 query 尾段，并与 decode 组批 |

全部十六个场景及关系校验通过后，才对八个性能用例计时；八个正确性场景只作准入，不贡献性能分。

## 计时与排名

每个性能用例在预热后采集 100 个样本，取中位数作为实测耗时。每次采样前刷新 Q/K/V 的值，请求布局和阶段标记保持不变。CUDA Event 测量一次提交调用的 GPU 时间跨度，覆盖调用发起的 GPU 元数据处理、attention 计算、partial 写回与归并、workspace 操作和 O/LSE 写回。若调用内的同步推迟了后续 GPU 工作入队，两次 Event 之间的等待也会计入。评测器的输入准备、输出预分配、L2 刷新、数学参考和校验，以及编译、预热和排队均在计时区间外。

各用例的计分基准 `baselineMs` 由主办方测定并公布为固定值，计分方式见下节。

允许跨调用复用 workspace 存储和仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。由设备输入内容（如 `cu_q/cu_k`、`q_pos`、`is_decode`）派生的调度元数据，以及 attention 的中间值和结果，须在当次调用内生成，即使相关字段在相邻样本间取值相同。

## 计分

本题基础分为 **1500 分**，上限 **2250 分**。八个性能用例各分配 `1500/8=187.5` 基础分，单个用例上限为 `281.25` 分。

对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：

```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t
```

- `totalPoints`：本题基础总分，本题为 `1500`。
- `N`：参与计分的 case 数，本题为 `8`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的最优 baseline GPU 耗时，单位为毫秒，作为该 case 的固定计分基准。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时，单位为毫秒，按平台计时协议取中位数。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：

```text
Score = round_half_up((1500 / 8) * Σ_i min(1.5, b_i / t_i), 4)
```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1500 分，均达到 1.5 倍加速时得 2250 分。

## 样例

Run 使用 `Lq=1、Lk=127、Hq/Hkv=6/1` 的随机 decode 样例，不计入成绩。

下面的手算例子用于说明可见集合与空行输出。设 `batch=1、Hq=6、Hkv=1、D=128`，Q、K 全零：

```text
cu_q = [0, 2]
cu_k = [0, 2]
q_pos = [-1, 1]
V[0,0,:] = 1
V[1,0,:] = 3
```

对全部 6 个 query head：

- 第 0 行的 `q_pos=-1`，没有可见 key，因此 `O[0,h,:]=0`、`LSE[0,h]=-inf`。
- 第 1 行可见 key 0、1，两者分数均为 0，softmax 权重各为 1/2，因此 `O[1,h,:]=2`、`LSE[1,h]=ln(2)`，后者存为 FP32，约为 `0.69314718`。

## 参考实现

下面是完整的 PyTorch FP32 参考实现，用于理解数学定义，不满足性能要求，不能原样提交。

```python
import math

import torch


@torch.inference_mode()
def attention(q, k, v, cu_q, cu_k, q_pos, *, dtype=torch.float32):
    q_offsets, k_offsets = cu_q.cpu().tolist(), cu_k.cpu().tolist()
    positions = q_pos.cpu().tolist()
    total_q, hq, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    output = torch.zeros((total_q, hq, d), dtype=dtype, device=q.device)
    lse = torch.full((total_q, hq), -math.inf, dtype=dtype, device=q.device)
    scale = 1.0 / math.sqrt(d)
    for b in range(len(q_offsets) - 1):
        k_start, k_end = k_offsets[b:b + 2]
        for row in range(q_offsets[b], q_offsets[b + 1]):
            visible = max(0, min(k_end - k_start, positions[row] + 1))
            if not visible:
                continue
            for head in range(hkv):
                heads = slice(head * group, (head + 1) * group)
                qq = q[row, heads].to(dtype).contiguous()
                kk = k[k_start:k_start + visible, head].to(dtype).contiguous()
                vv = v[k_start:k_start + visible, head].to(dtype).contiguous()
                scores = (qq @ kk.T) * scale
                output[row, heads] = scores.softmax(-1) @ vv
                lse[row, heads] = scores.logsumexp(-1)
    return output, lse


def forward(q, k, v, cu_q, cu_k, q_pos):
    output, lse = attention(q, k, v, cu_q, cu_k, q_pos)
    return output.bfloat16().contiguous(), lse.float().contiguous()


def solution(q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse,
             batch, total_q, total_k, hq, hkv, d):
    output, logs = forward(q, k, v, cu_q, cu_k, q_pos)
    o.copy_(output)
    lse.copy_(logs)
```

## 参考实现

```python
def reference_solution(self, q, k, v, cu_q, cu_k, q_pos, is_decode):
    return oracle(q, k, v, cu_q, cu_k, q_pos)
```
