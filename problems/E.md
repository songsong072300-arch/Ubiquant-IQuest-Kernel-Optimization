# FP8 MoE 正反向加速

在 H20 上实现 routed expert MLP 的完整正向与反向，用 blockwise FP8 加速其中的 GEMM。输入与输出为 BF16（权重梯度为 FP32），精度以 FP32 数学参考判定。

本题的计算范围为 **DeepEP dispatch 之后、combine 之前**：输入是本 rank 收到的 token 行，输出是按路由概率加权的本地结果及其全部梯度。通信、router/top-k、attention 与 dense 投影、optimizer 均不在本题范围内。

## 规模与并行配置

题目规模由训练并行配置推导，固定为 `seq=8192、micro_batch=1、TP/SP=2、EP=16、ETP=1、router_topk=12`。本 rank 的路由行数 `R = seq * mbs / TP * topk = 49152`，路由大致均匀但非严格均匀。

本题使用两组矩阵尺寸，用例名沿用尺寸组标号：

| 尺寸组 | E_local | M（每专家行数） | H | F | x | w1 | w2 |
|---|---:|---:|---:|---:|---|---|---|
| **A** | 32 | ~1536 | 1536 | 1536 | `[49152,1536]` | `[32,3072,1536]` | `[32,1536,1536]` |
| **B** | 48 | ~1024 | 3072 | 2560 | `[49152,3072]` | `[48,5120,3072]` | `[48,3072,2560]` |

`E_local = num_experts / EP`。每个专家的实际行数随路由波动，**不等于 `R/E_local`，也不保证是 128 的倍数**，必须从 `tokens_per_expert` 读取；行按专家号升序排列（expert-major）。两组尺寸的 `R` 相同，尺寸组 B 的 H/F 更大；`H`、`F` 均为 128 的倍数。

## 输入与输出

所有张量位于同一 CUDA 设备、contiguous；输入只读，且与输出互不别名。评测器预分配五路输出，实现必须写满，返回新张量不能代替写回。尺寸标量为 INT32。

本题接口固定 `k=1`：router 的 topk=12 在 dispatch 时已展开为 R 行，每行只对应一个本地专家 slot，`indice`、`probs` 形状均为 `[R,1]`，不要再按 topk 展开。`indice == -1` 的行是容量 padding，集中在尾部；有效行数等于 `tokens_per_expert` 之和，可能小于 `R`。

| 名称 | Shape | dtype | 说明 |
|---|---|---|---|
| `x` | `[R,H]` | BF16 | dispatch 后的 token 行，expert-major 排列 |
| `indice` | `[R,1]` | INT32 | 本地专家号，`-1` 表示无效 slot |
| `probs` | `[R,1]` | FP32 | 与 route-slot 对齐的路由概率 |
| `tokens_per_expert` | `[E_local]` | INT32 | 每个本地专家的有效路由数 |
| `w1` | `[E,2F,H]` | BF16 | **gate/up 逐行交替**（SonicMoE 布局）：第 `2j` 行为 gate、第 `2j+1` 行为 up |
| `w2` | `[E,H,F]` | BF16 | |
| `dy` | `[R,H]` | BF16 | 上游梯度 |
| `dw1_prev` / `dw2_prev` | 同 w1/w2 | FP32 | 旧权重梯度，只读 |
| `y`（输出） | `[R,H]` | BF16 | |
| `dx`（输出） | `[R,H]` | BF16 | |
| `dprobs`（输出） | `[R,1]` | FP32 | |
| `dw1` / `dw2`（输出） | 同 w1/w2 | FP32 | 等于对应 prev 加本次梯度 |

入口签名：

```cpp
#include <cuda_bf16.h>
extern "C" void solution(
    const __nv_bfloat16* x, const int* indice, const float* probs,
    const int* tokens_per_expert,
    const __nv_bfloat16* w1, const __nv_bfloat16* w2, const __nv_bfloat16* dy,
    const float* dw1_prev, const float* dw2_prev,
    __nv_bfloat16* y, __nv_bfloat16* dx, float* dprobs, float* dw1, float* dw2,
    int r, int h, int f, int e, int k);
```

```python
def solution(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev,
             y, dx, dprobs, dw1, dw2,
             r: int, h: int, f: int, e: int, k: int):
    # Write the five preallocated outputs; dw1/dw2 accumulate onto dw*_prev.
    ...
```

## 计算流程

### 正向

对每个专家 `e` 及其行集合 `rows(e)`：

```text
pre        = x[rows] @ w1[e].T              # [M, 2F]
gate, up   = pre[:, 0::2], pre[:, 1::2]     # 交替行 -> 交替列
a          = situglu(gate, up)              # [M, F]
z          = a @ w2[e].T                    # [M, H]
y[r]       = probs[r] * z[r]                # 每行按其 route 概率缩放
```

SiTU-GLU（`beta1=beta2=10.0`，FP32 计算）：

```text
situglu(g,u) = (beta1 * tanh(g/beta1) * sigmoid(g)) * (beta2 * tanh(u/beta2))
```

### 反向（给定 `dy [R,H]`）

```text
dprobs[r] = sum_h( dy[r,h] * z[r,h] )            # FP32
dz        = probs * dy
da        = dz @ w2[e]                            # [M, F]
w2.main_grad[e] += dz.T @ a                       # FP32 累加
dgate, dup = dsitu(gate, up, da)                  # FP32 逐元素
dpre      = interleave(dgate, dup)                # [M, 2F]，与 w1 同为交替列
dx[rows]  = dpre @ w1[e]                          # [M, H]
w1.main_grad[e] += dpre.T @ x[rows]               # FP32 累加
```

`dsitu` 是 `situglu` 对 gate、up 的解析偏导，与 SiTU-GLU 正向一样在 FP32 下逐元素计算。

无效行（`indice == -1`）不参与任何计算，其 `dprobs` 及对应行的 `y/dx` 必须严格为零。`R=0` 时 `y/dx/dprobs` 为空张量，`dw1/dw2` 仍为权重形状，必须逐元素等于传入的 prev。

## 量化要求

FP8 仅用于六个 GEMM 的操作数：正向 FC1/FC2，反向两个 dgrad、两个 wgrad。其余计算——SiTU-GLU 内部、路由概率乘法、`dprobs` 归约、wgrad 向 FP32 `main_grad` 的累加——**一律不得降到 FP8**。FC2 前对 SiTU 的 BF16 输出做激活量化，以及对 `dy`、`dpre` 做激活量化，都属于合法的 GEMM 输入量化。

基准 recipe 如下，判定门槛按它标定：

- 格式 E4M3FN；激活与梯度沿归约轴按每行连续 `1×128` 分块，权重按 `128×128` 分块。
- 每块一个 FP32 scale：`scale = max(absmax(block), 1e-4) / 448`，量化值为 `FP8(block / scale)`。
- GEMM 以 FP32 累加并还原 scale；正向中间结果存 BF16。

量化块的逻辑粒度上限为 128：激活与梯度允许细分为 `1×B`（`B<=128`）的连续分块，权重块的两个轴均不得超过 128。禁止 256-block、跨多个 128 段共用 scale，以及覆盖更大范围的 per-tensor / per-row 整 K 缩放。

分块规则：

- 逻辑分块从对应轴的索引 0 开始；不满的尾块按实际有效元素计算 absmax，padding 部分视为 0。
- 反向的 dgrad/wgrad 需要权重与激活的转置（k-major）布局。按同一 recipe 重新量化转置操作数，或复用正向的量化结果，均允许。
- 两个 wgrad GEMM 的两个操作数均按激活处理：沿归约维 `K=M` 用 `1×128` 分块，不因操作数转置而改用权重的 `128×128` 分块。行序取每个专家在输入中的原始行序，并在专家边界重新开始分块。
- 允许调整计算调度与数据布局，但 scale 所属的逻辑分块必须保留：不能先把不同 128 段的行混排，再把混排后的物理 128 行当作同一个量化块。

量化要求由数值检查与源码审核共同验证；kernel tile 取 128 不等于量化粒度符合要求。

## 性能用例与校验用例

仅以下四个用例计时，每项独立取 GPU 耗时中位数并等权计分：

| 用例 | R | E | H | F | 路由分布 |
|---|---:|---:|---:|---:|---|
| `train-A-uniform` | 49152 | 32 | 1536 | 1536 | 各专家等概率抽样，实际行数不相等 |
| `train-A-hot` | 49152 | 32 | 1536 | 1536 | 前 4 个专家抽样权重为其余的 6 倍 |
| `train-B-uniform` | 49152 | 48 | 3072 | 2560 | 各专家等概率抽样，实际行数不相等 |
| `train-B-hot` | 49152 | 48 | 3072 | 2560 | 前 4 个专家抽样权重为其余的 6 倍 |

校验用例不计时，检查数学精度、量化粒度与输入只读；任何一项失败，提交均不能进入有效排名。基础校验为 `check-A-padding`、`check-empty`、`check-situ-precision`、`check-small`；另有六个量化粒度用例，均使用 `H=F=1536、E=32`：

| 用例 | R | 检查目标 |
|---|---:|---|
| `check-fp8-x-channels` | 1024 | 相邻 128 个输入通道尺度不同，权重反向补偿，检查 FC1 |
| `check-fp8-a-channels` | 1024 | SiTU 输出通道尺度不同，FC2 权重补偿 |
| `check-fp8-dz-channels` | 1024 | 上游梯度通道尺度不同，检查 FC2 dgrad |
| `check-fp8-dpre-channels` | 1024 | 交替 gate/up 梯度的 128 通道段，检查 FC1 dgrad |
| `check-fp8-wgrad-x-rows` | 8192 | 每专家内部的 128 行段，检查 FC1 wgrad 的两个转置操作数 |
| `check-fp8-wgrad-a-rows` | 8192 | 激活与梯度沿行轴的反向尺度变化，检查 FC2 wgrad |

量化粒度用例使用检查动态范围的合成输入，不代表真实训练数据的统计分布，不增加计分项。

## 计时边界

单步为一次正向加一次反向（含延迟 wgrad 的全部排空），整个调用以 CUDA Event 包住，取 GPU 耗时。编译与预热在计时外；每个性能用例预热后采集 100 个时间样本，取中位数，每个样本前刷新 L2。每个计时样本前，评测器原地刷新输入激活、权重、上游梯度和路由概率。同一性能用例的路由布局保持固定。

**计入**：路由整理、当次激活与权重量化（含转置布局）、scale 计算、六个 GEMM、SiTU-GLU 正反向、路由概率乘法与 `dprobs` 归约、FP32 `main_grad` 累加、延迟 wgrad 队列的排空。

**不计入**：输入/权重/prev 的构造与传输、评测器对五路输出的预分配、JIT 编译、预热、校验。

实现自行管理中间存储，可在预热时按容量分配 workspace，并跨调用复用存储和仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。由 `indice`、`tokens_per_expert` 等设备输入内容派生的路由分段、偏移和调度须在当次调用内生成，即使路由字段在相邻样本间取值相同。激活、量化结果和 scale 也须根据当次输入生成。GPU 上的 workspace 初始化和中间数据读写都属于本次调用的计时工作。

分离 forward 和 backward 时，`pre` 中的 gate/up 要保留到 SiTU 反向，`a` 或用于 `dw2` 的量化操作数要保留到对应 wgrad。wgrad 的激活沿专家内 token 行轴分块，使用该布局的 FP8 数据时要一并保留对应的 scale。`dprobs` 若在反向计算，就保留 `z` 到归约完成。由于 `dy` 在入口已可用，也可以在生成 `z` 时计算 `dprobs`，省去单独保存 `z`。延迟 wgrad 使用的操作数、scale 和中间存储要保留到相应 GEMM 消费完毕。

将传入的 prev 写入输出并在其上累加本次梯度，属于调用内成本；不得复用上次调用的输出作为前值。不使用 CUDA Graph，不做 FC1 重算，不要求确定性，不复用 BF16 权重存储。

## 精度门槛

参考值按专家逐块在 FP32 下计算，关闭 TF32/autocast（`dw1/dw2` 保持 FP32，`y/dx` 回落到 BF16）。五路输出各自满足：

```text
relative_l2        = ||out - ref||_2 / ||ref||_2   <= L
max_normalized_abs = max|out - ref| / RMS(ref)     <= M
```

普通用例（含 padding、empty、small）取 `L = 0.12`、`M = 1.3`，按合法 blockwise FP8 实现的实测误差留有余量标定。普通随机输入不足以约束量化粒度，因此另设六个量化粒度用例：`L` 同为 0.12，`M` 放宽为 3.0——零初始梯度与通道间的尺度差会放大局部误差相对整体 RMS 的比例，不能沿用普通高斯输入的峰值门槛。过粗的量化在这些用例上由相对 L2 误差拒绝；64/128-block 的合法实现通过同一门槛。

`check-situ-precision` 的 GEMM 操作数在 blockwise FP8 下可精确表示，量化本身不引入误差，因此由它承担**结构正确性**判定，门槛收紧为：

| 输出 | relative_l2 | max_normalized_abs |
|---|---:|---:|
| `y` | 8e-3 | 0.05 |
| `dx` | 4e-2 | 2.0 |
| `dprobs` | 5e-3 | 0.5 |
| `dw1` | 5e-3 | 1.0 |
| `dw2` | 5e-3 | 1.0 |

`y` 的门槛不取零，因为 `y` 以 BF16 存储，1 个 ulp 即对应约 2e-3 的 `relative_l2`，不要求位精确。

`main_grad` 为累加语义，校验比对的是**累加后的最终缓冲**。普通用例的 `dw1_prev = 0.25`、`dw2_prev = -0.125` 与真实增量同量级，覆盖写而非累加会直接判挂；NaN/Inf 一律不通过。六个量化粒度用例将 prev 置零，直接检查本次梯度增量，避免旧梯度掩盖量化误差。

## 计分

本题基础分为 **1000 分**，上限 **1500 分**。四个性能用例各分配 `1000/4=250` 基础分，单个用例上限为 `375` 分。

对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：

```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t
```

- `totalPoints`：本题基础总分，本题为 `1000`。
- `N`：参与计分的 case 数，本题为 `4`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的最优 baseline GPU 耗时，单位为毫秒，作为该 case 的固定计分基准。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时，单位为毫秒，按平台计时协议取中位数。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：

```text
Score = round_half_up((1000 / 4) * Σ_i min(1.5, b_i / t_i), 4)
```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1000 分，均达到 1.5 倍加速时得 1500 分。

## 参考实现

下面是完整的 PyTorch FP32 参考实现，用于理解数学定义。它不做 FP8 量化、不满足性能要求，不能原样提交；判定门槛按量化要求一节的基准 recipe 标定，纯 FP32 实现能通过精度检查，但不会快。

```python
import torch

BETA1 = BETA2 = 10.0


def situglu(gate, up):
    return (BETA1 * torch.tanh(gate / BETA1) * torch.sigmoid(gate)) * (
        BETA2 * torch.tanh(up / BETA2)
    )


def dsitu(gate, up, dout):
    tg, tu = torch.tanh(gate / BETA1), torch.tanh(up / BETA2)
    s = torch.sigmoid(gate)
    dgate = dout * (BETA2 * tu) * ((1 - tg * tg) * s + BETA1 * tg * s * (1 - s))
    dup = dout * (BETA1 * tg * s) * (1 - tu * tu)
    return dgate, dup


@torch.inference_mode()
def reference(x, indice, probs, w1, w2, dy, dw1_prev, dw2_prev):
    r, h = x.shape
    e_local = w1.shape[0]
    y = torch.zeros((r, h), dtype=torch.float32, device=x.device)
    dx = torch.zeros((r, h), dtype=torch.float32, device=x.device)
    dprobs = torch.zeros_like(probs, dtype=torch.float32)
    dw1 = dw1_prev.clone()
    dw2 = dw2_prev.clone()
    for expert in range(e_local):
        token, slot = torch.where(indice == expert)
        if token.numel() == 0:
            continue
        xe = x.index_select(0, token).float()
        pre = xe @ w1[expert].float().T
        gate, up = pre[:, 0::2], pre[:, 1::2]
        a = situglu(gate, up)
        z = a @ w2[expert].float().T
        p = probs[token, slot]
        y.index_add_(0, token, z * p[:, None])
        dye = dy.index_select(0, token).float()
        dprobs.index_put_((token, slot), (dye * z).sum(dim=-1), accumulate=True)
        dz = dye * p[:, None]
        da = dz @ w2[expert].float()
        dw2[expert] += dz.T @ a
        dgate, dup = dsitu(gate, up, da)
        dpre = torch.empty_like(pre)
        dpre[:, 0::2], dpre[:, 1::2] = dgate, dup
        dx.index_add_(0, token, dpre @ w1[expert].float())
        dw1[expert] += dpre.T @ xe
    return y.bfloat16(), dx.bfloat16(), dprobs, dw1, dw2


def solution(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev,
             y, dx, dprobs, dw1, dw2, r, h, f, e, k):
    out = reference(x, indice, probs, w1, w2, dy, dw1_prev, dw2_prev)
    for buf, val in zip((y, dx, dprobs, dw1, dw2), out):
        buf.copy_(val)
```

无效行（`indice == -1`）不会被任何 `torch.where(indice == expert)` 选中，因此其 `y/dx/dprobs` 保持初始化的零；`R=0` 时循环选不到任何行，`dw1/dw2` 即为 prev 的拷贝。

## Blockwise FP8 示例

下面的 PyTorch 示例对六个 GEMM 的操作数分块量化到 E4M3FN，再反量化为 FP32 进行矩阵乘法。运行时关闭 TF32 和 autocast。实际 FP8 加速需要让 GEMM 直接读取 FP8 数据和对应的 scale。评测仍以上面的 FP32 数学参考为准。

前向和 dgrad 的激活沿归约轴按 `1×128` 分块，权重按 `128×128` 分块。wgrad 先转置两个操作数，再将二者都按激活处理。此时归约轴是该专家的 token 行轴，行数不足 128 的尾块以零补齐后计算 scale。

```python
import torch
import torch.nn.functional as F


def quantize_dequantize(x, block_rows):
    rows, cols = x.shape
    pad_rows = (-rows) % block_rows
    pad_cols = (-cols) % 128
    padded = F.pad(x.float(), (0, pad_cols, 0, pad_rows))
    blocks = padded.reshape(
        (rows + pad_rows) // block_rows, block_rows, (cols + pad_cols) // 128, 128
    )
    scale = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4) / 448.0
    fp8 = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    dequantized = (fp8.float() * scale).reshape(padded.shape)
    return dequantized[:rows, :cols]


def fp8_gemm_example(lhs, rhs, *, rhs_block_rows=1):
    lhs_fp32 = quantize_dequantize(lhs, 1)
    rhs_fp32 = quantize_dequantize(rhs, rhs_block_rows)
    return lhs_fp32 @ rhs_fp32.T


@torch.inference_mode()
def solution(x, indice, probs, tokens_per_expert, w1, w2, dy, dw1_prev, dw2_prev,
             y, dx, dprobs, dw1, dw2, r, h, f, e, k):
    y.zero_()
    dx.zero_()
    dprobs.zero_()
    dw1.copy_(dw1_prev)
    dw2.copy_(dw2_prev)

    # 只遍历有效行。专家行数为 0 时保留对应的 prev 梯度。
    offsets = [0] + tokens_per_expert.cpu().cumsum(dim=0).tolist()
    for expert, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        rows = slice(start, end)
        xe, p = x[rows], probs[rows]

        pre = fp8_gemm_example(xe, w1[expert], rhs_block_rows=128).bfloat16()
        gate, up = pre[:, 0::2].float(), pre[:, 1::2].float()
        tg, tu = torch.tanh(gate / 10.0), torch.tanh(up / 10.0)
        s = gate.sigmoid()
        gate_act, up_act = 10.0 * tg * s, 10.0 * tu
        a = (gate_act * up_act).bfloat16()
        z = fp8_gemm_example(a, w2[expert], rhs_block_rows=128).bfloat16().float()
        y[rows].copy_(z * p)

        dye = dy[rows].float()
        dprobs[rows].copy_((dye * z).sum(dim=1, keepdim=True))
        dz = (dye * p).bfloat16()
        da = fp8_gemm_example(dz, w2[expert].T, rhs_block_rows=128).bfloat16().float()
        dw2[expert].add_(fp8_gemm_example(dz.T, a.T))

        dgate = da * up_act * ((1 - tg.square()) * s + gate_act * (1 - s))
        dup = da * gate_act * (1 - tu.square())
        dpre = torch.stack((dgate, dup), dim=-1).flatten(1).bfloat16()
        dx[rows].copy_(fp8_gemm_example(dpre, w1[expert].T, rhs_block_rows=128))
        dw1[expert].add_(fp8_gemm_example(dpre.T, xe.T))
```

## 参考实现

```python
def reference_solution(self, x, indice, probs, tokens_per_expert, w1, w2, dy,
                       dw1_prev, dw2_prev):
    # Keep only small CPU masks for exact structural checks. Nonzero
    # padding must not disappear inside a global relative-error metric.
    self._invalid_slots = (indice < 0).cpu()
    self._inactive_rows = self._invalid_slots.all(dim=1)
    self._row_count = x.shape[0]
    return torch_reference(x, indice, probs, w1, w2, dy, dw1_prev, dw2_prev)
```
