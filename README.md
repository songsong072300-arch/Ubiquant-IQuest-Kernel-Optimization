# 九坤投资大模型优化挑战赛（IQuest Competition · 初赛）

本仓库整理了**九坤投资大模型优化挑战赛（preliminary-round）**五道 CUDA 算子优化赛题的题面与对应最优 / 次优实现（目标 GPU：**NVIDIA H20 / Hopper `sm_90a`**）。

- **参赛账号**：`@szm0929`
- **初赛排名**：第 **34** 名（排行榜时间：`2026-11-29 17:29:30.234`）
- **初赛总分**：**5824.8358**

## 成绩总览

| 题号 | 赛题名称 | 赛题文档 | 官方总分（`you` 行） | 提交次数 / 达成时间 | 最优解（`best1`） | 次优解（`best2`） |
| --- | --- | --- | ---: | --- | --- | --- |
| A | Grouped GEMM + SwiGLU 反向融合 | [A.md](problems/A.md) | **977.9978** | 9 attempts · 3:03 | [best1.cu](solutions/A/best1.cu) | [best2.cu](solutions/A/best2.cu) |
| B | Sink Attention 前向计算 | [B.md](problems/B.md) | **1044.4447** | 16 attempts · 6:19 | [best1.cu](solutions/B/best1.cu) | — |
| C | ISA Block-Mean Indexer | [C.md](problems/C.md) | **1427.0431** | 21 attempts · 6:56 | [best1.cu](solutions/C/best1.cu) | [best2.cu](solutions/C/best2.cu) |
| D | Batch-invariant GQA | [D.md](problems/D.md) | **1050.4600** | 19 attempts · 7:16 | [best1.cu](solutions/D/best1.cu) | [best2.cu](solutions/D/best2.cu) |
| E | FP8 MoE 正反向加速 | [E.md](problems/E.md) | **1324.8902** | 15 attempts · 7:29 | [best1.cu](solutions/E/best1.cu) | [best2.cu](solutions/E/best2.cu) |

> 完整用例级评测数据见 [solutions/成绩汇总.md](solutions/成绩汇总.md)。其中 A、C 的 `best1.cu` 与排行榜分数一致；B、D 为本地保留的最优源码（B 本地记录 `787.0634`，D 平台回填 `938.5869`）；E 已提升为本地最优 `dx_token_quant.cu`（`best1.cu`，H20 实测 `73.82 ms` / 估分 `1344.11`）与 `panel_scale.cu`（`best2.cu`，H20 实测 `74.82 ms` / 估分 `1324.40`）。

---

## 各赛题分析与最优实现优化思路

### A. Grouped GEMM + SwiGLU 反向融合（[赛题](problems/A.md) · [最优解](solutions/A/best1.cu)）

**赛题要求**：在单个计算 kernel 内完成 MoE 反向 FC2 的输入梯度 GEMM（$D_e = dy[lo:hi] \cdot wd[e]^T$）与 SwiGLU 反向逐元素计算，并直接写回 BF16 的 `dp`、`du`；禁止使用全局 D workspace，且由 `cu_seqlens` 派生的调度须在当次 kernel 内完成，兼顾均匀分布与严重倾斜分布（存在空专家、单行及 1/7/17/63 等非对齐尾块）。

**核心优化思路（`solutions/A/best1.cu`）**：
1. **单 kernel Warp-Specialized TMA + WGMMA 流水线**：使用 1 个 producer warp 配合 2 个 consumer warpgroup（`NCW=2`），通过 `cuTensorMapEncodeTiled` 构造 128B swizzle 的 2D TMA 描述符与双缓冲 `mbarrier` 流水线（`STAGES=2`），将 HBM 搬运与 `wgmma.mma_async` 重叠。
2. **Swap-AB 矩阵角色置换（`128 × 80` tile）**：令权重维 `I`（128 行，2 个 warpgroup 各 64 行）作为 WGMMA 的 M 维，token 维（最大 `BT=80`）作为 WGMMA 的 N 维，按 `nv` 向上取整到 8 的倍数静态分发 `wgmma_n8` ~ `wgmma_n80`，使严重倾斜场景下的短专家 / 尾块只消耗 `round8(rows)` 的计算量。
3. **片内调度与零全局 Workspace**：Host 仅按上界启动网格，每个 CTA 在片内依据 `cu_seqlens` 重建专家前缀表并解码 `(expert, token_tile, i_tile)`，多余 CTA 直接退出。
4. **L2 预取与共享内存转置 Epilogue**：Producer 在完成 TMA 发射后用 `prefetch.global.L2` 预热当前 tile 的 `p`/`u`；GEMM 完成后通过共享内存对 FP32 累加结果做转置，在寄存器内用 FP32 完成 SwiGLU 反向并打包为 16 字节向量写回 `dp`/`du`。

---

### B. Sink Attention 前向计算（[赛题](problems/B.md) · [最优解](solutions/B/best1.cu)）

**赛题要求**：在变长 packed causal GQA/MHA/MQA（`D=64/128/256`、`Hq/Hkv=48/8`）中融入每 KV head 8 个始终可见、value 为零的共享 `sink_key`，输出 BF16 `out` 与 FP32 `lse`。

**核心优化思路（`solutions/B/best1.cu`）**：
1. **Sink 融入 Online Softmax**：无需额外合并 kernel，在进入普通 KV 循环之前先用 `m64n8k16` HGMMA 计算 $Q \cdot K_{\text{sink}}^T / \sqrt{D}$，直接以此初始化 online softmax 的行最大值 `m` 与指数和 `l`（sink 的 value 为零，故输出累加器 `O` 从 0 起算），自然保证无可见普通 key 时 `O=0` 且 `LSE = logsumexp(sink)`。
2. **按头维度 `D` 分级定制架构（零寄存器溢出）**：
   - **`D=64` 短序列（`max_seqlen_k <= 256`）**：单 warpgroup（128 线程），单个 CTA 将整段 `K/V` 一次性加载进共享内存并由 4 个连续 Q tile 复用，按 Hopper 227 KB 动态共享内存容量做 occupancy 感知的双缓冲 Q 选择（`DBL_Q`）。
   - **`D=128`**：3 个 warpgroup（384 线程，`BQ=192, BK=64`，约 167 regs/线程），配合 114 KB 的 2K/2V 128B-swizzle 环形缓冲与独立 `sSINK` 区域。
   - **`D=256` 与 `D=64` 长序列**：2 个 warpgroup（256 线程，`BQ=128, BK=64`），在 `D=256` 下直接调用单条 `wgmma.m64n256k16` 完成 PV 乘法（HGMMA 指令数减半）。
3. **FA3 级计算/访存交错与 PTX 指令调优**：采用 `cp.async.cg.shared.global.L2::256B` 预取、`QK[it]` 与 `O_rescale + PV[it-1]` 交错调度（配合 `CS2R` 时钟围栏避免 `ptxas` 序列化 WGMMA）、`ex2.approx` / `lg2.approx` / `rcp.approx` 快速超越函数，以及 LPT 调度（长 causal 块优先）与 `st.global.cs.v4.u32` 流式写回。

---

### C. ISA Block-Mean Indexer（[赛题](problems/C.md) · [最优解](solutions/C/best1.cu)）

**赛题要求**：完成 Indexer 投影（`Wq`/`Wk`）、基于因果截断的块均值（`Bk=4`，除法后强制回舍 BF16）、RMSNorm、前 64 维 Partial RoPE、ReLU 多头累加打分，以及固定最近 32 块 + 前面竞争块 Top-512（同分小块优先，展开并升序输出，不足补 `-1`）。

**核心优化思路（`solutions/C/best1.cu`）**：
1. **Prefill 与 Decode 双路径分流**：针对短 decode（`decode_b8_16k`）、长 decode（`decode_b32_128k`）与 prefill（`prefill_8k` / `prefill_chunk_8k_32k`）分别设计专用流水线。
2. **Decode 路径**：
   - 短 decode 采用单 kernel TMA-WS 全秩 split-K Q 投影（`k_projc_f16`，64 CTA 不占满 78 SM），通过 Hopper **PDL（Programmatic Dependent Launch）** 重叠下游 `1-WG BN=32` 内联 RoPE 打分 kernel（在 `pdl_wait` 前先流式预取 `cached_ik` 构建共享内存 key）。
   - 长 decode 在辅助流并发构建 RoPE 查找表，主路径通过 `Split-K Q -> Reduce+Norm+RoPE -> 2-WG FP16 WGMMA` 计算得分（写回带 `L2::evict_last` 固定），再由寄存器缓存的 `FP16x2` SIMD 基数选择 `k_sel_reg_emit` 输出结果。
3. **Prefill 路径（INT8 粗筛 + FP16 精确精排）**：
   - 利用 1-WG `BM=64, BN=128` 1-sync BF16 WGMMA 完成 Q 投影（同时在无 SMEM 竞争的辅助流上填充必定全选的早期 query 行），并采用 `Block-Mean Split-K` 归约计算新块原始 key 均值后做 RHT（随机 Hadamard 变换）+ INT8 量化。
   - 打分阶段使用 **2-WG TMA + `286 TOP/s` INT8 `wgmma.m64n128k32`** 极速计算粗略分数。
   - 随后通过寄存器缓存 SIMD 粗筛 `k_k1_reg_simd` 按截断带余量（`0.0060 * max + 0.0030`）划分“必选块”与“边界候选块”，最后仅对边界候选块用 `1-warp-per-row` FP16 Tensor Core 精确复核并排序输出，在严格满足截断带容差的前提下获得高倍加速。

---

### D. Batch-invariant GQA（[赛题](problems/D.md) · [最优解](solutions/D/best1.cu)）

**赛题要求**：在低并发连续组批（prefill / decode / chunked prefill 混排）下实现 causal GQA（`Hq/Hkv=48/8`, `D=128`），要求同一逻辑 query 无论与何种请求组批、换序或切分 chunk，其 `O`（BF16）和 `LSE`（FP32）均保持**逐位一致**，并满足 FP64 参考精度门槛。

**核心优化思路（`solutions/D/best1.cu`）**：
1. **确定性固定分块保障 Batch Invariance**：
   - Decode 按 `visible_keys` 确定 split 大小（`<=1024` 单块直算、`<=16384` 按 896 key 分块、更长按 3584 key 分块），Prefill 按每个请求自身局部位置从 `0` 起按固定 `kBN=128` / `kBF16Keys=64` 切块，避免组批同伴或请求顺序改变浮点归约树结构。
2. **W8 三半级自归并 Decode（`phase1_kernel`）**：8 warp（256 线程、96 KB SMEM、2 CTA/SM）使用 `kDecKeys=16` 三缓冲执行精确 BF16 attention，并通过全局原子计数完成同请求 split 的顺序化自我归并，减少单独归并 kernel 开销；极短请求（`total_k <= 1024`）则直接合入单次 `prefill_kernel<true>` 发射。
3. **2-Warpgroup 乒乓 INT8 WGMMA Prefill + 异常值双层护栏**：
   - 在 `Phase 1` 空闲 SM 上顺带执行满足条件（`lk >= 1280`）的 KV tile 量化与异常值检查，并通过 **Hopper PDL** 与 `prefill_kernel` 重叠。
   - Prefill 对通过异常值检查（`max_abs`、均方能量 `tile_msq`、均值偏移 `mean_sq`）且满足安全长度的 tile 使用 **3 级流水 `wgmma.m64n128k32` INT8** 加速（算力接近 BF16 的 2 倍），否则自动回退至 BF16 路径。
   - **Epilogue Spike Guard**：若某一行的 softmax 分母过小（`sum < 42.0f`，意味着权重高度集中于少数尖峰 key、量化误差敏感），则在 epilogue 记录并在共享内存内用 **纯 FP32 精确重算**该行，既守住 FP64 精度门槛，又保持 99%+ 场景的高吞吐。
4. **线程级持久化 Workspace 与属性缓存**：宿主线程内缓存可复用的 workspace 与动态共享内存属性，避免重复分配和驱动查询开销。

---

### E. FP8 MoE 正反向加速（[赛题](problems/E.md) · [最优解](solutions/E/best1.cu)）

**赛题要求**：在 H20 上实现 MoE 专家 MLP（`FC1 -> SiTU-GLU -> FC2 -> route_probs` 及其完整反向 `dprobs / dz / da / dpre / dx / dw2 / dw1`），要求六个 GEMM 严格遵循 `1×128`（激活/梯度及 wgrad 转置操作数）与 `128×128`（权重）的 E4M3FN blockwise 量化粒度，其余非线性、概率乘法与 `main_grad` 累加保持 FP32，且支持任意专家分布与非 128 倍数行数。

**核心优化思路（`solutions/E/best1.cu`）**：
1. **片上路由构建与紧凑 Tile 调度**：`build_routes` 单 warp/专家在片上直接完成 `tokens_per_expert` 前缀和并生成行向 tile（`TileM=64`）与 K 向 128 行量化块列表（`BlockK=128`）；`grouped_gemm` 按分组行主序（`rows_per_group=2` 或 `8`）访问 tile，提高权重的 L2 命中率。
2. **三缓冲异步流水 + FP8 WGMMA + Scale 随板预取**：
   - 使用 `mbarrier` 与 `cp.async.bulk`（TMA 1D bulk copy）在 3 级共享内存缓冲中同时预取 A/B FP8 面板及对应的 A 行 scale（wgrad 同时预取 B 列 scale），每个 128B K 面板仅构建一次 WGMMA 描述符，后续 `k=32/64/96` 直接复用并累加偏移。
   - 大尺寸 GEMM（如 `DA`、`DW`）开启双寄存器分片 `Overlap=true`，实现“发射第 `kk+1` 组 WGMMA”与“等待第 `kk` 组并做 FP32 scale 累加”的指令级重叠；`wgrad` 在循环前直接将 `dw*_prev` 预加载到寄存器累加器，结束时通过共享内存 swizzle 合并为 `float4` 向量写回。
3. **多层算子与量化融合，消去冗余访存与 Kernel**：
   - **权重量化特化**：对 128 对齐的权重矩阵启用向量化共享内存转置路径 `quant_weight_aligned`（同时产出正/反向双布局与 `128×128` scale）。
   - **激活双布局量化与缓冲复用**：一次读取 BF16 激活同时生成前向/反向所需的 row-wise 与 token-wise FP8 布局及 scale，并通过 `BufferLayout` 复用过期缓冲区（`dpre` 原地覆盖 `pre`、`rows_dz` 复用 `a`、`rows_dpre` 复用前向 `weight` 缓冲）。
   - **FC1 融合 SiTU-GLU**：GEMM epilogue 直接消费交替 gate/up 列计算 FP32 SiTU-GLU 并写出 BF16 `a`。
   - **FC2 融合路由加权、`dprobs` 部分和与 `dz` 双布局量化**：一次写出 `y`、行级 `dprobs` 部分和，并直接完成 `dz = probs * dy` 的正反向 FP8 量化。
   - **DA 融合 SiTU 反向与 `dpre` 行量化**、**DX 融合 `dpre` token 轴转置量化**（当 `F % 64 == 0` 时，DX 中选中 CTA 在完成 WGMMA 后复用共享内存直接生成 `DW1` 所需的 token-wise FP8 `dpre` 与独立 scale，消去独立的 `dpre` token 量化 kernel）。

---

## 目录结构

```text
.
├── README.md                  # 项目总览、成绩汇总与各题优化思路
├── problems/                  # 初赛 A-E 五道赛题说明
│   ├── A.md
│   ├── B.md
│   ├── C.md
│   ├── D.md
│   └── E.md
└── solutions/                 # 各题最优解 (best1) 与次优解 (best2)
    ├── 成绩汇总.md
    ├── A/{best1.cu, best1.md, best2.cu, best2.md}
    ├── B/{best1.cu, best1.md}
    ├── C/{best1.cu, best1.md, best2.cu, best2.md}
    ├── D/{best1.cu, best2.cu}
    └── E/{best1.cu, best2.cu}
```
