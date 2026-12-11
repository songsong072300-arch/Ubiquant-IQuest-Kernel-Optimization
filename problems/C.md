# ISA Block-Mean Indexer：稀疏选择的打分与 Top-K

> 目标 GPU：**H20**。本题考察完整的 indexer 计算与选择流程。

## 背景

Indexer-based Sparse Attention（ISA）是一类长上下文稀疏 attention 结构：一个轻量的 **Indexer** 先对历史位置打分，为每个 query 选出 top-k 个该读的 KV 位置；主 attention 再用自己的 Q/K/V 只在选中的位置上计算输出。

本题**只考察 Indexer**，不涉及主 attention。稀疏粒度为 **Block Mean**（按块均值打分）；选择结果为 **shared top-k**：每个 query 只产生一份 token 选择列表，供主 attention 的所有 head 共用。

## 任务

给定若干新 token 的 hidden states，以及这些 token 之前已缓存的**原始** indexer key，为每个 query 计算它应当选中的 token id 列表。

"原始"指 **norm 和 RoPE 之前**的 indexer key。这是必须的：块均值要在归一化之前做，所以缓存里不能存归一化后的 key。

### 符号

| 符号 | 含义 | 取值 |
|---|---|---|
| `B` | batch 中的序列数 | 见用例 |
| `Tq` | 每条序列的新 token 数（即 query 数） | 见用例 |
| `Tc` | 每条序列已缓存的 token 数 | 见用例 |
| `E` | hidden size | 3072 |
| `H` | indexer head 数 | 8 |
| `D` | indexer head dim | 128 |
| `Bk` | 逻辑选择块大小 | 4 |
| `K` | top-k 预算（token 槽位数） | 2176 |

本题所有序列**等长**，KV **连续存放**（不分页）。`K / Bk = 544`：每个 query 固定保留最近 32 个可见块，再从这段后缀之外按分数选择最多 512 个块。

### 计算流程

**1）投影。** 对新 token 的 hidden states `x`（`[Tq, E]`）：

```
iq     = x @ Wq^T   →  [Tq, H, D]
ik_new = x @ Wk^T   →  [Tq, D]      # 每个 token 只有一个 indexer key，不分 head
ik     = concat(cached_ik, ik_new)  →  [Tc+Tq, D]    # 原始，未 norm 未 RoPE
```

**2）Query 侧。** query `i` 的绝对位置是 `p = Tc + i`，它可见的 key 范围是 `[0, p]`。

```
iq = partial_rope(rmsnorm(iq, q_norm_w), p)
```

**3）块均值与 Key 侧。** 逻辑块 `n` 覆盖 token `[n·Bk, n·Bk + Bk)`。对 query `i`：

```
end  = min(n·Bk + Bk, p + 1)
cnt  = max(end - n·Bk, 1)
mean = (Σ_{t=n·Bk}^{end-1} ik[t]) / cnt       # FP32 累加
mean = bf16(mean)                             # 除法后强制回舍一次 BF16
key  = partial_rope(rmsnorm(mean, k_norm_w), n·Bk)
```

**4）打分。**

```
score[i][n] = (Σ_h relu(iq[i,h] · key_n)) · D^(-1/2)
score[i][n] = -inf    若 n·Bk > p            # 该块尚不可见
```

各 head 权重固定为 1，不含逐 head 加权投影，也不额外乘 `H^(-1/2)`；保留上式中的 `D^(-1/2)`。

**5）Top-k 选择与展开。** top-k 在**块**粒度进行，每个 query 的块预算为 `K / Bk = 544`：最近 32 个可见块构成固定后缀，其余 512 个名额由分数竞争产生。先确定固定后缀：

```
visible_blocks = floor(p / Bk) + 1
suffix_start   = max(0, visible_blocks - 32)
forced_blocks  = [suffix_start, visible_blocks)
competitive    = [0, suffix_start)
```

`forced_blocks` 全部必选；再对 `competitive` 中的块按 `score[i][n]` 取 top-`min(512, suffix_start)`，**同分时块索引小的优先**。固定后缀不占用这 512 个竞争名额，不会与竞争块重复。可见块不超过 544 个时全选。

每个选中的块展开为可见 token：块 `n` 贡献 `[n·Bk, min(n·Bk+Bk, p+1))`。
最后**按 token id 升序**排列，不足 `K` 个用 `-1` 补齐。

### 固定常量

```
rope_dim    = D × 0.5 = 64           # partial RoPE，只旋转前 64 维，其余原样保留
rope_base   = 1e4                     # 与主 attention 的 RoPE 相互独立
norm_eps    = 1e-5                    # q_norm 与 k_norm 共用
fixed_suffix_blocks = 32              # 必选的最近可见块数
```

**RMSNorm**：`x · rsqrt(mean(x²) + eps) · weight`，方差在 FP32 下计算。

**Partial RoPE**：设 `inv_freq[j] = rope_base^(-2j/rope_dim)`，`j = 0..rope_dim/2-1`；
`freqs = outer(pos, inv_freq)`，`emb = cat(freqs, freqs)`；对前 `rope_dim` 维做
`x·cos(emb) + rotate_half(x)·sin(emb)`，其中 `rotate_half(x) = cat(-x[half:], x[:half])`、`half = rope_dim/2`；第 `rope_dim` 维之后的通道**不旋转、原样拼回**。

三处容易写错的地方：

- **块均值是按 query 因果截断的**。含 `p` 的那个块只平均可见部分，所以它的 key 依赖于 `i`；而更早的块与 query 无关。这正是"整块均值 + 块内前缀均值"两张表值得拆开算的原因。
- **均值在 FP32 除法后要回舍一次 BF16**。
- **Key 的 RoPE 用块起点位置 `n·Bk`，不是 token 位置**；Query 的 RoPE 用它自己的绝对位置 `p`。

## 接口

```cpp
#include <cuda_runtime.h>
#include <cuda_bf16.h>

extern "C" void solution(
    const __nv_bfloat16* hidden_new,   // [B, Tq, E]
    const __nv_bfloat16* cached_ik,    // [B, Tc, D]   原始 indexer key
    const __nv_bfloat16* w_q,          // [H*D, E]
    const __nv_bfloat16* w_k,          // [D, E]
    const __nv_bfloat16* q_norm_w,     // [D]
    const __nv_bfloat16* k_norm_w,     // [D]
    int* out,                          // [B, Tq, K]
    int batch, int t_q, int t_c, int hidden, int n_heads, int head_dim,
    int block_size, int topk);
```

```python
def solution(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w, out,
             batch: int, t_q: int, t_c: int, hidden: int, n_heads: int,
             head_dim: int, block_size: int, topk: int):
    ...
```

评测器预分配 `out`，实现必须原地写满全部元素，不返回新张量。参数顺序为输入、输出、32-bit 标量。输入只读，所有张量位于同一 CUDA 设备、连续且互不别名。权重为全 batch 共享。

| 张量 | 形状 | dtype |
|---|---|---|
| hidden_new | `[B, Tq, 3072]` | BF16 |
| cached_ik | `[B, Tc, 128]` | BF16 |
| w_q / w_k | `[1024, 3072]` / `[128, 3072]` | BF16 |
| q_norm_w / k_norm_w | `[128]` | BF16 |
| out | `[B, Tq, 2176]` | INT32 |

允许平台支持的 CUDA C++、Triton 和 CuTe DSL 提交，遵守平台库白名单。
输入值均有限；固定参数采用本题配置，不要求对应某个模型 checkpoint。

## 正确性

评测器的规范参考将输入 BF16 的实际值提升到 FP32，投影、RMSNorm、RoPE、点积及 head 求和均在
FP32 下计算，关闭 TF32 和 autocast。唯一强制的低精度中间回舍是步骤 3 的块均值：
FP32 均值转 BF16（round-to-nearest-even）后再提升为 FP32。
Norm 的权重乘法、RoPE 的三角函数值及投影结果不额外回舍 BF16。

实现内部可以使用 BF16、FP8 等任意精度，但均按同一固定标准判定，不因计算精度放宽容差。
判定分三步：

**1）结构检查。** `out` 每行必须满足：

- 按 token id 严格升序，`-1` 只出现在尾部；除合法 token id 外只允许出现 `-1` 填充；
- 所有非 `-1` 的 id 落在 `[0, p]` 内；
- id 恰好构成若干**完整的可见块**：若块 `n` 出现，则 `[n·Bk, min(n·Bk+Bk, p+1))` 的 token 必须全部出现，不能只出现一部分；
- 不同块的个数等于 `min(544, floor(p/Bk) + 1)`；
- 最近 `min(32, floor(p/Bk) + 1)` 个可见块全部出现，不能用其他块替代。

**2）块集合比对。** 由 id 反推出块集合，与参考的块集合完全一致则通过。

**3）截断带豁免。** 若存在差异，则对称差中的每个块 `n` 必须满足

```
|score[n] - score_cutoff| <= 1e-2 + 1e-2 · max|score_visible|
```

其中 `score_cutoff` 是**后缀之外竞争块**中参考选中的最低分（即第 512 名分数）；固定后缀不参与截断位的确定。
可竞争块不足 512 个时全选。`max|score_visible|` 是该 query **所有可见块**参考分数的最大绝对值，包含固定后缀和按因果前缀计算的当前块。

容差带用于容纳低精度实现对选择边界的扰动。它只约束最终的选择集合，不等于承认内部每一步
分数都正确——分数仍以上面的 FP32 规范参考为准。

参考选择按块编号打破同分。若该 query 所有可见块的参考分数完全相同，必须与参考集合完全一致，
不使用容差带豁免：例如所有分数均为零时，应保留固定后缀，并从后缀之外优先选择编号最小的最多 512 个可见块。
其余 query 按上述容差带判断，包括截断位附近的部分同分——舍入可能改变某些点积经过 ReLU 后是否为零。

**注意**：含 `p` 的最后一个可见块属于固定后缀，因此必选，但仍只能展开到 `p`。
每行的有效 token 数由可见块数、块预算和末块长度共同决定；判定始终在**块**粒度进行，并检查每个已选块是否完整展开。

## 性能用例

下列四个正式用例均检查正确性并参与计时。权重在 batch 内共享。
投影、块 key 准备、打分、选择、排序及写出结果均包含在调用计时内，不提供任何预计算的 indexer 数据。

| 用例 | B | Tq | Tc | 场景 |
|---|---|---|---|---|
| prefill_8k | 1 | 8192 | 0 | 整段 prefill，seq_kv = 8k |
| prefill_chunk_8k_32k | 1 | 8192 | 24576 | chunked prefill，seq_kv = 32k，偏移 24k |
| decode_b8_16k | 8 | 8 | 16384 | 低并发 decode，每序列 8 个 query（多 token 预测） |
| decode_b32_128k | 32 | 8 | 131072 | 长上下文 decode，每序列 8 个 query（多 token 预测） |

`prefill_8k` 中位置 0..2175 的 query 可见块不超过 544 个，按规则全选；从位置 2176 起才需要筛掉部分竞争块。

另有不计时的正确性检查：非 4 对齐的历史长度、544 块总预算边界、固定后缀必选、全同分行（零分与非零同分），以及带符号的 norm 权重。
正式用例与这些附加检查均在计时外校验输入原始字节不被修改。

## 计时与排名

每个性能用例在预热后采集 100 个 GPU 时间样本，取中位数作为实测耗时。CUDA Event 测量一次提交调用的 GPU 时间跨度，覆盖投影、块 key 准备、打分、选择、排序与结果写出。输入生成、规范参考、输出预分配、编译、预热和排队不计时。

评测器只预分配最终的 `out`。块均值可按通道在寄存器内完成，再接续 RMSNorm 和 RoPE。若把块 key 准备、打分或选择拆到不同 kernel，实现自行管理所需的 workspace，可在预热时按容量分配，并跨调用复用存储和仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。块 key、分数、选择结果和依赖设备输入内容的元数据须在当次调用内生成，即使相关字段在相邻样本间取值相同。相关的 GPU 计算、workspace 初始化和中间数据读写均属于当次调用的计时工作。

各用例的计分基准 `baselineMs` 由主办方测定并公布为固定值，计分方式见下节。

## 计分

本题基础分为 **1000 分**，上限 **1500 分**。四个性能用例各分配 `1000/4=250` 基础分，单个用例上限为 `375` 分。

对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：

```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t
```

- `totalPoints`：本题基础总分，本题为 `1000`。
- `N`：参与计分的 case 数，本题为 `4`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的固定计分基准，单位为毫秒。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时中位数，单位为毫秒。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：

```text
Score = round_half_up((1000 / 4) * Σ_i min(1.5, b_i / t_i), 4)
```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1000 分，均达到 1.5 倍加速时得 1500 分。

## 样例

Run 使用 `B=1、Tq=3、Tc=5` 的随机样例，不计入成绩。三个 query 的绝对位置分别为 5、6、7，可见块均不超过 544 个，按规则全选：输出三行分别为 `0..5`、`0..6`、`0..7` 的连续 token id，随后用 `-1` 补齐到 2176。

## 参考实现

下面是完整的 PyTorch FP32 参考实现，逐 query 直算，用于理解数学定义与选择规则（选择结果与评测器的规范参考逐位一致）。它不满足性能要求，不能原样提交。

```python
import torch


def rms_norm(x, weight, eps=1e-5):
    variance = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(variance + eps) * weight


def partial_rope(x, position, rope_dim=64, base=1e4):
    j = torch.arange(0, rope_dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / base ** (j / rope_dim)
    freqs = position * inv_freq
    emb = torch.cat((freqs, freqs))
    half = rope_dim // 2
    rotary, rest = x[..., :rope_dim], x[..., rope_dim:]
    rotated = torch.cat((-rotary[..., half:], rotary[..., :half]), dim=-1)
    return torch.cat((rotary * emb.cos() + rotated * emb.sin(), rest), dim=-1)


@torch.inference_mode()
def indexer_one(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w,
                block_size=4, topk=2176, n_suffix=32, n_competitive=512):
    hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w = (
        t.float() for t in (hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w))
    head_dim = w_k.shape[0]
    n_heads = w_q.shape[0] // head_dim
    t_q = hidden_new.shape[0]
    t_c = cached_ik.shape[0]

    ik = torch.cat((cached_ik, hidden_new @ w_k.T))                # 原始 key，未 norm 未 RoPE
    iq_all = (hidden_new @ w_q.T).view(t_q, n_heads, head_dim)
    out = torch.full((t_q, topk), -1, dtype=torch.int32)
    for i in range(t_q):
        p = t_c + i                                                # query 的绝对位置
        iq = partial_rope(rms_norm(iq_all[i], q_norm_w), p)        # [H, D]
        num_blocks = p // block_size + 1                           # 可见块数
        scores = torch.empty(num_blocks)
        for n in range(num_blocks):
            start = n * block_size
            end = min(start + block_size, p + 1)                   # 含 p 的块按因果截断
            mean = ik[start:end].mean(dim=0)                       # FP32 累加
            mean = mean.bfloat16().float()                         # 除法后回舍一次 BF16
            key = partial_rope(rms_norm(mean, k_norm_w), start)    # 位置用块起点
            scores[n] = (iq @ key).relu().sum() * head_dim ** -0.5
        suffix_start = max(0, num_blocks - n_suffix)
        order = sorted(range(suffix_start), key=lambda n: (-scores[n], n))
        chosen = sorted(order[:n_competitive] + list(range(suffix_start, num_blocks)))
        ids = [t for n in chosen
               for t in range(n * block_size, min(n * block_size + block_size, p + 1))]
        out[i, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return out


def solution(hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w, out,
             batch, t_q, t_c, hidden, n_heads, head_dim, block_size, topk):
    for b in range(batch):
        out[b] = indexer_one(hidden_new[b], cached_ik[b], w_q, w_k,
                             q_norm_w, k_norm_w, block_size, topk)
```

## 参考实现

```python
def reference_solution(self, hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w):
    """FP32 projection, normalization, RoPE and scores; only means round to BF16.

    The Worker disables TF32 and autocast around this trusted reference.
    Scores are retained on CPU only for the subsequent cutoff-band check;
    the returned INT32 tensor defines the sole contestant output allocation.
    """
    self._verification = None
    batch, t_q, hidden = hidden_new.shape
    t_c = cached_ik.shape[1]
    tensors = (hidden_new, cached_ik, w_q, w_k, q_norm_w, k_norm_w)
    shapes = ((batch, t_q, HIDDEN), (batch, t_c, HEAD_DIM),
              (N_HEADS * HEAD_DIM, HIDDEN), (HEAD_DIM, HIDDEN),
              (HEAD_DIM,), (HEAD_DIM,))
    if hidden != HIDDEN or any(t.shape != shape or t.dtype != torch.bfloat16
            or not t.is_contiguous() or t.device != hidden_new.device
            for t, shape in zip(tensors, shapes)):
        raise ValueError("Invalid indexer input shape, dtype, layout or device")
    nb = (t_c + t_q + BLOCK_SIZE - 1) // BLOCK_SIZE
    cpu_scores = torch.empty((batch, t_q, nb), dtype=torch.float32)
    out = torch.empty((batch, t_q, TOPK), device=hidden_new.device, dtype=torch.int32)
    for b in range(batch):
        sc = block_scores_one(hidden_new[b], cached_ik[b], w_q, w_k, q_norm_w, k_norm_w)
        out[b] = select_topk_one(sc, t_c)
        cpu_scores[b].copy_(sc.cpu())
    self._verification = (t_c, cpu_scores)
    return out
```
