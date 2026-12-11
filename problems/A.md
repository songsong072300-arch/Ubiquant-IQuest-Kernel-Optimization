# Grouped GEMM + SwiGLU 反向融合：计算 dP 与 dU

> 目标 GPU：**H20**。本题考察 MoE 反向中 FC2 输入梯度与 SwiGLU 反向的单 kernel 融合。

## 任务

输入 token 已按专家排列。请在一个 GPU 计算 kernel 中完成各专家 FC2 的输入梯度 GEMM 与 SwiGLU 反向，写入两块独立的 dP、dU 输出。不计算权重梯度或 FC1 输入梯度。

专家 e 对应 `lo=cu_seqlens[e]`、`hi=cu_seqlens[e+1]`：

```text
D_e = dy[lo:hi] @ wd[e].T
S   = sigmoid(p[lo:hi])
V   = p[lo:hi] * S
dp[lo:hi] = D_e * u[lo:hi] * (S + V * (1-S))
du[lo:hi] = D_e * V
```

`@` 是矩阵乘，`*` 是逐元素乘。输入和输出使用 BF16；GEMM 使用 FP32 累加，后处理使用 FP32，中间 D、S、V 不额外舍入至 BF16，最终输出再舍入。

## 接口

提交语言支持 CUDA C++、Triton 和 CuTe DSL。所有张量位于同一 CUDA 设备，连续存储：

```text
dy          BF16 [M,H]       row-major
wd          BF16 [E,I,H]     各专家独立权重，row-major
p, u        BF16 [M,I]       两个独立输入
cu_seqlens  int32 [E+1]      GPU 专家累计行偏移
dp, du      BF16 [M,I]       两个独立、预分配的输出
```

```cpp
extern "C" void solution(
    const __nv_bfloat16* dy, const __nv_bfloat16* wd,
    const __nv_bfloat16* p, const __nv_bfloat16* u,
    const int* cu_seqlens,
    __nv_bfloat16* dp, __nv_bfloat16* du,
    int m, int h, int i, int e);
```

```python
def solution(dy, wd, p, u, cu_seqlens, dp, du,
             m: int, h: int, i: int, e: int):
    ...
```

`cu_seqlens[0]=0`、`cu_seqlens[E]=M`，偏移单调不减。允许空专家、单行专家、不对齐边界以及 M=0。输入只读，输入与输出、两个输出之间均不别名。不能假定专家长度相等。

## 融合要求

- 每次非空调用只启动一个计算 kernel；空输入可不启动 kernel。
- GEMM 的 D 及其部分结果只在片上保存，禁止全局 D workspace、把输出当中间缓存或对输出做部分结果原子累加。
- 禁止把 GPU 专家偏移复制到 CPU 后逐专家启动。
- 全部数据相关计算和输出写回须在当次调用内完成。即使 `cu_seqlens` 在相邻样本间取值相同，由它派生的专家分段和调度也须在当次调用的计算 kernel 内生成。允许跨调用复用仅由公开形状、题目常量、张量地址或 stride 决定的描述信息。
- 数值通过后仍须满足融合要求，主办方通过源码和 GPU launch 复核。

实现可以把一个 `D` tile 的 FP32 累加结果留在片上，在同一 kernel 的 epilogue 读取对应的 `p/u`，计算 `S/V` 和梯度，再将最终的 BF16 `dp/du` 写入评测器预分配的输出。

## 性能用例

固定单卡 32 个本地专家，使用两组矩阵尺寸：尺寸组 A 的 H/I=1536/1536，尺寸组 B 的 H/I=3072/2560。激活函数为 SwiGLU，本题不涉及跨卡路由。

| 尺寸组 | H | I | 专家分布 | 平均 tokens/专家 | M |
| --- | ---: | ---: | --- | ---: | ---: |
| A | 1536 | 1536 | 接近均匀 | 256 | 8192 |
| A | 1536 | 1536 | 接近均匀 | 2048 | 65536 |
| A | 1536 | 1536 | 严重倾斜 | 256 | 8192 |
| A | 1536 | 1536 | 严重倾斜 | 2048 | 65536 |
| B | 3072 | 2560 | 接近均匀 | 256 | 8192 |
| B | 3072 | 2560 | 接近均匀 | 2048 | 65536 |
| B | 3072 | 2560 | 严重倾斜 | 256 | 8192 |
| B | 3072 | 2560 | 严重倾斜 | 2048 | 65536 |

接近均匀：各专家长度在平均值约 ±10% 内波动，精确保持总行数。严重倾斜：4 个热专家承载 floor(80%×M) 行，4 个空专家，4 个专家长度为 1/7/17/63，其余专家分配剩余行；专家顺序随机打乱。

## 正确性

评测器将实际 BF16 输入提升至 FP64，逐专家计算数学参考，最终舍入 BF16。dP、dU 的全部元素均须满足：

```text
abs(actual-reference) <= 0.01 + 0.01*abs(reference)
```

同时检查输出 shape、BF16 dtype、连续布局和有限值。额外检查输入不可变与结构性零梯度：零权重列、预置零 dY 行应输出零；P=0 时 dU=0，U=0 时 dP=0。

另有两组 H/I × 12 类边界 × 2 个种子共 48 个不计时的精度用例，覆盖空输入、空专家、单行、尾块、单热专家、四类零分支、饱和 gate、不同数值尺度、点积抵消和专家排列；每个性能 case 还会检查两组不同数值与不同专家偏移的输入。只对八个性能用例计时，附加检查不计性能分，任一正确性检查失败均不得分。

## 计时与排名

每个性能用例在预热后采集 100 个 GPU 时间样本，取中位数作为实测耗时。CUDA Event 测量一次提交调用的 GPU 时间跨度，覆盖 GEMM、SwiGLU 反向及 `dp/du` 写回。输入生成、数学参考、输出预分配、编译、预热和排队不计时。

各用例的计分基准 `baselineMs` 由主办方测定并公布为固定值，计分方式见下节。

## 计分

本题基础分为 **1000 分**，上限 **1500 分**。八个性能用例各分配 `1000/8=125` 基础分，单个用例上限为 `187.5` 分。

对第 `t` 个计分 case（`t=1,...,N`），先计算该 case 的得分，再求和得到本题总分：

```text
score_t = totalPoints / N * min(1.5, baselineMs_t / runTime_t)
score = Σ score_t
```

- `totalPoints`：本题基础总分，本题为 `1000`。
- `N`：参与计分的 case 数，本题为 `8`；额外的正确性检查不参与计分。
- `baselineMs_t`：主办方公布的第 `t` 个 case 的固定计分基准，单位为毫秒。
- `runTime_t`：本次提交在同一个 case 上的实测 GPU 耗时中位数，单位为毫秒。

各 case 等权分配基础分。代入本题参数，并令 `b_i = baselineMs_i`、`t_i = runTime_i`，最终分数的等价公式为：

```text
Score = round_half_up((1000 / 8) * Σ_i min(1.5, b_i / t_i), 4)
```

`b_i / t_i` 表示第 i 个用例的加速比。先对每个用例的加速比封顶为 1.5，再按相同预算相加；`round_half_up(..., 4)` 表示最后只四舍五入一次，保留 4 位小数。所有用例均与基准同速时得 1000 分，均达到 1.5 倍加速时得 1500 分。

## 样例

Run 使用尺寸组 A 的 H/I，三个专家分别有 1、0、2 行，`cu_seqlens=[0,1,1,3]`。输出的每一行使用其所属专家的 Wd，空专家不产生输出行。样例不计入性能成绩。

## 参考实现

下面是完整的非融合 PyTorch 参考实现，逐专家直算，用于理解数学定义。它在调用内完成全部计算，但不满足上面的单 kernel 融合要求，也不满足性能要求，不能原样提交。

```python
import torch


def solution(dy, wd, p, u, cu_seqlens, dp, du,
             m: int, h: int, i: int, e: int):
    offsets = cu_seqlens.cpu().tolist()
    for expert, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        if lo == hi:
            continue
        d = dy[lo:hi].float() @ wd[expert].float().T
        gate, up = p[lo:hi].float(), u[lo:hi].float()
        s = gate.sigmoid()
        v = gate * s
        dp[lo:hi].copy_((d * up * (s + v * (1-s))).bfloat16())
        du[lo:hi].copy_((d * v).bfloat16())
```

## 参考实现

```python
def reference_solution(self, dy, wd, p, u, cu_seqlens):
    offsets = self.validate_inputs(dy, wd, p, u, cu_seqlens)
    dp, du = torch.empty_like(p), torch.empty_like(u)
    # Stream FP64 row tiles: never materialize [total_M,I] in FP64.
    for expert, (start, stop) in enumerate(zip(offsets, offsets[1:])):
        if start == stop:
            continue
        weight = wd[expert].double().T
        for lo in range(start, stop, 128):
            hi = min(lo + 128, stop)
            d = dy[lo:hi].double() @ weight
            gate, up = p[lo:hi].double(), u[lo:hi].double()
            s = gate.sigmoid()
            v = gate * s
            dp[lo:hi] = (d * up * (s + v * (1 - s))).bfloat16()
            du[lo:hi] = (d * v).bfloat16()
    return dp, du
```
