// ============================================================================
// 11-29 Problem B: Sink Attention Forward - Native Hopper FA3 (sm_90a / H20)
//
// Architecture (register-file & SMEM tailored per head dimension, 0 spills):
//   1. D=64 short-sequence (max_seqlen_k <= 256):
//        kernel_d64_smem_kv<GRP_STATIC, T_PER_CTA=4, DBL_Q>
//        - 1 warpgroup (128 threads, BQ=64 flattened GQA rows, BK=32)
//        - Full-rate sm_90a HGMMA (m64n8k16 sink, m64n32k16 QK, m64n64k16 RS PV)
//        - Shared SMEM K+V loaded once per CTA across 4 consecutive Q-tiles
//        - Split Group-0/1 prologue (T + QK[0] overlapped with rest of K+V)
//        - Occupancy-aware DBL_Q selection (5 CTAs/SM D0 for Lk<=128, 3 CTAs/SM D1 for Lk<=256)
//        - LPT scheduling (longest causal blocks first), L2::256B prefetch,
//          0-bank-conflict swizzled sO, streaming st.global.cs.v4.u32 on OUT
//   2. D=128:
//        kernel_d128_3wg<GRP_STATIC>
//        - 3 warpgroups (384 threads, BQ=192, BK=64, 167 regs = 97.8% SM RF, 0 spills)
//        - 2K/2V 128B-swizzled ring buffer + separate sSINK (114 KB SMEM)
//        - FA3 interleaved QK[it] + O_rescale + PV[it-1] + CS2R scheduling fence
//        - L2::256B prefetch, 0-bank-conflict swizzled sO, streaming st.global.cs
//   3. D=256 (and D=64 fallback when max_seqlen_k > 256):
//        kernel_fa3_2wg<D, GRP_STATIC>
//        - 2 warpgroups (256 threads, BQ=128, BK=64, 244 regs = 95.3% SM RF on D=256, 0 spills)
//        - Native single-instruction wgmma.m64n256k16 RS PV for D=256 (4 HGMMAs vs 8)
//        - 2K/2V 128B-swizzled ring buffer (196 KB on D=256, 49 KB on D=64)
//        - FA3 interleaved QK[it] + O_rescale + PV[it-1] + CS2R scheduling fence
//        - L2::256B prefetch, 0-bank-conflict swizzled sO, streaming st.global.cs
// ============================================================================
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace sink_fa3 {

using u32 = uint32_t;
using u64 = uint64_t;

constexpr float LOG2E = 1.44269504088896340736f;
constexpr float LN2   = 0.69314718055994530942f;

__device__ __forceinline__ u32 smem_u32(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ u64 make_desc_128b(u32 smem_addr, u32 lbo_bytes, u32 sbo_bytes) {
    u64 d = 0;
    d |= (u64)((smem_addr & 0x3FFFFu) >> 4);
    d |= (u64)((lbo_bytes & 0x3FFFFu) >> 4) << 16;
    d |= (u64)((sbo_bytes & 0x3FFFFu) >> 4) << 32;
    d |= (u64)(1ULL) << 62;
    return d;
}

__device__ __forceinline__ u32 swiz128_c8(int row, int c8_in_64) {
    int c16 = c8_in_64 ^ (row & 7);
    return (u32)(row * 128 + (c16 << 4));
}

__device__ __forceinline__ void cp_async16_cg_256b(u32 dst_smem, const void* src_gmem) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(dst_smem), "l"(src_gmem) : "memory");
}

__device__ __forceinline__ void cp_async16_cg_z(u32 dst_smem, const void* src_gmem, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst_smem), "l"(src_gmem), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ void st_global_v4_cs(void* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

// 1-cycle CS2R (SR_CLOCKLO) ptxas scheduling fence anchoring unpredicated wait<0>
// strictly after Softmax MUFU.EX2 while avoiding C7514/C7518 WGMMA serialization.
__device__ __forceinline__ void wgmma_wait0_after(u32& sched_sink) {
    u32 clk;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(clk) :: "memory");
    sched_sink ^= clk;
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

__device__ __forceinline__ float ex2_fast(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float lg2_fast(float x) {
    float r;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float rcp_fast(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ u32 pack_bf16x2(float a, float b) {
    u32 r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

template <int GRP_STATIC>
__device__ __forceinline__ void divmod_grp(int r, int grp_dyn, int& q, int& rem) {
    if constexpr (GRP_STATIC > 0) {
        q = r / GRP_STATIC;
        rem = r - q * GRP_STATIC;
    } else {
        q = r / grp_dyn;
        rem = r - q * grp_dyn;
    }
}

// ---- Hopper sm_90a WGMMA wrappers ----
template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n8k16(float d[4], u64 desc_a, u64 desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, %4, %5, %6, 1, 1, 0, 0;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n32k16(float d[16], u64 desc_a, u64 desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%16, %17, %18, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_ss_m64n64k16(float d[32], u64 desc_a, u64 desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, %34, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_rs_m64n64k16_tnspB(
    float d[32], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, %37, 1, 1, 1;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_rs_m64n128k16_tnspB(
    float d[64], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%64,%65,%66,%67}, %68, %69, 1, 1, 1;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_rs_m64n256k16_tnspB(
    float d[128], u32 a0, u32 a1, u32 a2, u32 a3, u64 desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
        "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
        "%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,"
        "%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, "
        "{%128,%129,%130,%131}, %132, %133, 1, 1, 1;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
          "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
          "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
          "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
          "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
          "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
          "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
          "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
          "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(SCALE_D));
}

template <int D>
__device__ __forceinline__ void load_kv_fast_2wg(
    u32 dst_slot_plus_off0, const __nv_bfloat16* __restrict__ src_ptr0, size_t gmem_step)
{
    constexpr int C8_PER_ROW = D / 8;
    constexpr int ROW_STEP   = 256 / C8_PER_ROW;
    constexpr int N_LOADS    = 64 / ROW_STEP;
    constexpr u32 SMEM_STEP  = (u32)(ROW_STEP * 128);
    #pragma unroll
    for (int k = 0; k < N_LOADS; ++k) {
        cp_async16_cg_256b(dst_slot_plus_off0 + (u32)(k * SMEM_STEP), src_ptr0 + k * gmem_step);
    }
}

template <int D>
__device__ __forceinline__ void load_kv_masked_2wg(
    u32 dst_slot_plus_off0, const __nv_bfloat16* __restrict__ base_c8,
    size_t stride_kv, int start_row, int r0, int lk)
{
    constexpr int C8_PER_ROW = D / 8;
    constexpr int ROW_STEP   = 256 / C8_PER_ROW;
    constexpr int N_LOADS    = 64 / ROW_STEP;
    constexpr u32 SMEM_STEP  = (u32)(ROW_STEP * 128);
    #pragma unroll
    for (int k = 0; k < N_LOADS; ++k) {
        int r = start_row + r0 + k * ROW_STEP;
        int valid = (r < lk);
        int r_safe = valid ? r : 0;
        cp_async16_cg_z(dst_slot_plus_off0 + (u32)(k * SMEM_STEP),
                        base_c8 + (size_t)r_safe * stride_kv, valid ? 16 : 0);
    }
}

// ============================================================================
// Path 1: D=64 Short-Sequence 1-WG Multi-Q Shared-SMEM-KV Kernel (Lk <= 256)
// ============================================================================
template <int GRP_STATIC, int T_PER_CTA, int DBL_Q>
__global__ __launch_bounds__(128, 3)
void kernel_d64_smem_kv(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ SINK,
    const int* __restrict__ CUQ,
    const int* __restrict__ CUK,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE,
    int batch, int total_q, int hq, int hkv, int grp_dyn, int nblk, int lk_pad_stride)
{
    constexpr int D = 64;
    constexpr int BQ = 64;
    constexpr int BK = 32;
    constexpr u64 DESC_KV_STEP = (u64)(BK * 128 >> 4);
    constexpr float SCALE_LOG2E = 0.125f * LOG2E;
    const int grp = (GRP_STATIC > 0) ? GRP_STATIC : grp_dyn;

    // LPT grid: (batch * hkv, nblk) with blk = nblk - 1 - blockIdx.y (longest causal blocks first!)
    const int bx = blockIdx.x;
    const int seq = bx / hkv;
    const int g = bx - seq * hkv;
    const int blk = nblk - 1 - blockIdx.y;

    const int qs = CUQ[seq];
    const int lq = CUQ[seq + 1] - qs;
    const int m_seq = lq * grp;
    const int cta_base_tile = blk * T_PER_CTA;
    if (cta_base_tile * BQ >= m_seq) return;

    const int ks = CUK[seq];
    const int lk = CUK[seq + 1] - ks;
    const int off = lk - lq;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_in_wg0 = warp * 16 + (lane >> 2);
    const int r_in_wg1 = r_in_wg0 + 8;
    const int c_pair = (lane & 3) * 2;
    const int wg_r0 = tid >> 3; // 0..15
    const int wg_c8 = tid & 7;  // 0..7
    const u32 q_swiz_off0 = swiz128_c8(wg_r0, wg_c8);

    int max_tok_cta, dummy_hl;
    int r_max_cta = min(m_seq - 1, (cta_base_tile + T_PER_CTA) * BQ - 1);
    divmod_grp<GRP_STATIC>(r_max_cta, grp, max_tok_cta, dummy_hl);
    const int hi_cta_max = min(lk, max_tok_cta + off + 1);
    const int hi_pad_max = (hi_cta_max > 0) ? (((hi_cta_max + BK - 1) / BK) * BK) : 0;

    extern __shared__ __align__(1024) char smem[];
    constexpr int Q_SLOT_BYTES = 64 * 128;
    const u32 sQ_base    = smem_u32(smem);
    const u32 sSINK_base = sQ_base + (u32)((DBL_Q ? 2 : 1) * Q_SLOT_BYTES);
    const u32 sK_base    = sSINK_base + (u32)(8 * 128);
    const u32 sV_base    = sK_base + (u32)(lk_pad_stride * 128);

    auto load_q_tile = [&](u32 dst_base, int start_r_tile) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int row_wg = wg_r0 + k * 16;
            int r_abs = start_r_tile + row_wg;
            int valid = (r_abs < m_seq);
            int tok = 0, hl = 0;
            if (valid) divmod_grp<GRP_STATIC>(r_abs, grp, tok, hl);
            int h = g * grp + hl;
            u32 dst = dst_base + (u32)(k * 16 * 128) + q_swiz_off0;
            cp_async16_cg_z(dst, Q + ((size_t)(qs + tok) * hq + h) * D + (wg_c8 << 3), valid ? 16 : 0);
        }
    };

    const size_t stride_kv = (size_t)hkv * D;
    const size_t step_kv = (size_t)16 * stride_kv;
    const __nv_bfloat16* K_seq_c8 = K + (size_t)ks * stride_kv + g * D + (wg_c8 << 3);
    const __nv_bfloat16* V_seq_c8 = V + (size_t)ks * stride_kv + g * D + (wg_c8 << 3);

    // Split Prologue: Group 0 = Q[0] + SINK + K[0..31]; Group 1 = V[0..hi] + K[32..hi]
    {
        load_q_tile(sQ_base, cta_base_tile * BQ);
        if (tid < 64) {
            cp_async16_cg_256b(sSINK_base + q_swiz_off0, SINK + ((size_t)g * 8 + wg_r0) * D + (wg_c8 << 3));
        }
        if (hi_pad_max > 0) {
            int r0 = wg_r0;
            int v0 = (r0 < lk);
            cp_async16_cg_z(sK_base + q_swiz_off0,
                            K_seq_c8 + (size_t)(v0 ? r0 : 0) * stride_kv, v0 ? 16 : 0);
            int r1 = wg_r0 + 16;
            int v1 = (r1 < lk);
            cp_async16_cg_z(sK_base + (u32)(16 * 128) + q_swiz_off0,
                            K_seq_c8 + (size_t)(v1 ? r1 : 0) * stride_kv, v1 ? 16 : 0);
        }
        cp_async_commit(); // Group 0

        const __nv_bfloat16* V_ptr = V_seq_c8 + (size_t)wg_r0 * stride_kv;
        u32 v_off = q_swiz_off0;
        int r = wg_r0;
        int full_limit = lk - 15;
        for (; r < full_limit && r < hi_pad_max; r += 16) {
            cp_async16_cg_256b(sV_base + v_off, V_ptr);
            V_ptr += step_kv;
            v_off += 16 * 128;
        }
        for (; r < hi_pad_max; r += 16) {
            int vld = (r < lk);
            cp_async16_cg_z(sV_base + v_off, V_seq_c8 + (size_t)(vld ? r : 0) * stride_kv, vld ? 16 : 0);
            v_off += 16 * 128;
        }
        const __nv_bfloat16* K_ptr = K_seq_c8 + (size_t)(32 + wg_r0) * stride_kv;
        u32 k_off = (u32)(32 * 128) + q_swiz_off0;
        r = 32 + wg_r0;
        for (; r < full_limit && r < hi_pad_max; r += 16) {
            cp_async16_cg_256b(sK_base + k_off, K_ptr);
            K_ptr += step_kv;
            k_off += 16 * 128;
        }
        for (; r < hi_pad_max; r += 16) {
            int vld = (r < lk);
            cp_async16_cg_z(sK_base + k_off, K_seq_c8 + (size_t)(vld ? r : 0) * stride_kv, vld ? 16 : 0);
            k_off += 16 * 128;
        }
        cp_async_commit(); // Group 1
    }

    cp_async_wait<1>();
    __syncthreads();

    const u64 desc_sk = make_desc_128b(sSINK_base, 16, 1024);
    const u64 desc_k0 = make_desc_128b(sK_base, 16, 1024);
    const u64 desc_v0 = make_desc_128b(sV_base, 16, 1024);
    u32 sched_sink = 0;

    auto issue_qk = [&](float S[16], u64 dq, u64 dk) {
        wgmma_ss_m64n32k16<0>(S, dq + 0, dk + 0);
        wgmma_ss_m64n32k16<1>(S, dq + 2, dk + 2);
        wgmma_ss_m64n32k16<1>(S, dq + 4, dk + 4);
        wgmma_ss_m64n32k16<1>(S, dq + 6, dk + 6);
    };
    auto issue_pv = [&](float O[32], const u32 p_reg[2][4], u64 dv) {
        wgmma_rs_m64n64k16_tnspB<1>(O, p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv);
        wgmma_rs_m64n64k16_tnspB<1>(O, p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv + 128);
    };
    auto pack_p = [&](const float S[16], u32 p_reg[2][4]) {
        p_reg[0][0] = pack_bf16x2(S[0], S[1]);  p_reg[0][1] = pack_bf16x2(S[2], S[3]);
        p_reg[0][2] = pack_bf16x2(S[4], S[5]);  p_reg[0][3] = pack_bf16x2(S[6], S[7]);
        p_reg[1][0] = pack_bf16x2(S[8], S[9]);  p_reg[1][1] = pack_bf16x2(S[10], S[11]);
        p_reg[1][2] = pack_bf16x2(S[12], S[13]); p_reg[1][3] = pack_bf16x2(S[14], S[15]);
    };

    for (int t = 0; t < T_PER_CTA; ++t) {
        const int tile_idx = cta_base_tile + t;
        const int start_r = tile_idx * BQ;
        if (start_r >= m_seq) break;

        const int cur_slot = DBL_Q ? (t & 1) : 0;
        const u32 sQ_cur = sQ_base + (u32)(cur_slot * Q_SLOT_BYTES);

        if constexpr (T_PER_CTA > 1) {
            if (t > 0) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        const u64 desc_q = make_desc_128b(sQ_cur, 16, 1024);
        const int r_glob0 = start_r + r_in_wg0;
        const int r_glob1 = start_r + r_in_wg1;
        int tok0, hl0, tok1, hl1;
        divmod_grp<GRP_STATIC>(r_glob0, grp, tok0, hl0);
        divmod_grp<GRP_STATIC>(r_glob1, grp, tok1, hl1);

        int min_tok_t, max_tok_t;
        divmod_grp<GRP_STATIC>(start_r, grp, min_tok_t, dummy_hl);
        divmod_grp<GRP_STATIC>(min(m_seq - 1, start_r + BQ - 1), grp, max_tok_t, dummy_hl);
        const int hi_t = min(lk, max_tok_t + off + 1);
        const int full_end_t = min(lk, min_tok_t + off + 1);
        const int n_full = (full_end_t > 0) ? (full_end_t / BK) : 0;
        const int n_total = (hi_t > 0) ? ((hi_t + BK - 1) / BK) : 0;

        float T[4], O[32];
        float S[16] = {0.f};
        #pragma unroll
        for (int i = 0; i < 32; ++i) O[i] = 0.0f;

        const bool has_nxt = (t + 1 < T_PER_CTA) && ((tile_idx + 1) * BQ < m_seq);
        if constexpr (DBL_Q && T_PER_CTA > 1) {
            if (has_nxt) {
                load_q_tile(sQ_base + (u32)((1 - cur_slot) * Q_SLOT_BYTES), (tile_idx + 1) * BQ);
                cp_async_commit();
            }
        }

        float m0 = 0.f, m1 = 0.f, l0 = 0.f, l1 = 0.f;

        auto softmax32 = [&](float& alpha0, float& alpha1, bool& changed) {
            float rm0 = S[0], rm1 = S[2];
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                rm0 = fmaxf(rm0, fmaxf(S[4 * nb + 0], S[4 * nb + 1]));
                rm1 = fmaxf(rm1, fmaxf(S[4 * nb + 2], S[4 * nb + 3]));
            }
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
            float m0_new = fmaxf(m0, rm0 * SCALE_LOG2E);
            float m1_new = fmaxf(m1, rm1 * SCALE_LOG2E);
            changed = __any_sync(0xffffffff, (m0_new > m0) | (m1_new > m1));
            alpha0 = 1.0f; alpha1 = 1.0f;
            if (changed) {
                alpha0 = ex2_fast(m0 - m0_new); alpha1 = ex2_fast(m1 - m1_new);
                l0 *= alpha0; l1 *= alpha1; m0 = m0_new; m1 = m1_new;
            }
            float rs0 = 0.0f, rs1 = 0.0f;
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                float p0 = ex2_fast(fmaf(S[4 * nb + 0], SCALE_LOG2E, -m0));
                float p1 = ex2_fast(fmaf(S[4 * nb + 1], SCALE_LOG2E, -m0));
                float p2 = ex2_fast(fmaf(S[4 * nb + 2], SCALE_LOG2E, -m1));
                float p3 = ex2_fast(fmaf(S[4 * nb + 3], SCALE_LOG2E, -m1));
                S[4 * nb + 0] = p0; S[4 * nb + 1] = p1; S[4 * nb + 2] = p2; S[4 * nb + 3] = p3;
                rs0 += p0 + p1; rs1 += p2 + p3;
            }
            rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
            rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
            l0 += rs0; l1 += rs1;
        };

        auto mask_tail32 = [&](int start_n) {
            const int lim0 = min(lk - 1, tok0 + off);
            const int lim1 = min(lk - 1, tok1 + off);
            #pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                int k0 = start_n + nb * 8 + c_pair;
                int k1 = k0 + 1;
                if (k0 > lim0) S[4 * nb + 0] = -INFINITY;
                if (k1 > lim0) S[4 * nb + 1] = -INFINITY;
                if (k0 > lim1) S[4 * nb + 2] = -INFINITY;
                if (k1 > lim1) S[4 * nb + 3] = -INFINITY;
            }
        };

        if (n_total > 0) {
            wgmma_fence();
            wgmma_ss_m64n8k16<0>(T, desc_q + 0, desc_sk + 0);
            wgmma_ss_m64n8k16<1>(T, desc_q + 2, desc_sk + 2);
            wgmma_ss_m64n8k16<1>(T, desc_q + 4, desc_sk + 4);
            wgmma_ss_m64n8k16<1>(T, desc_q + 6, desc_sk + 6);
            wgmma_commit();

            wgmma_fence();
            issue_qk(S, desc_q, desc_k0);
            wgmma_commit();

            wgmma_wait<1>();
            m0 = fmaxf(T[0], T[1]) * SCALE_LOG2E;
            m1 = fmaxf(T[2], T[3]) * SCALE_LOG2E;
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
            l0 = ex2_fast(fmaf(T[0], SCALE_LOG2E, -m0)) + ex2_fast(fmaf(T[1], SCALE_LOG2E, -m0));
            l1 = ex2_fast(fmaf(T[2], SCALE_LOG2E, -m1)) + ex2_fast(fmaf(T[3], SCALE_LOG2E, -m1));
            l0 += __shfl_xor_sync(0xffffffff, l0, 1);
            l0 += __shfl_xor_sync(0xffffffff, l0, 2);
            l1 += __shfl_xor_sync(0xffffffff, l1, 1);
            l1 += __shfl_xor_sync(0xffffffff, l1, 2);

            wgmma_wait0_after(sched_sink);
            if (0 >= n_full) mask_tail32(0);
            float alpha0 = 1.0f, alpha1 = 1.0f;
            bool changed = false;
            softmax32(alpha0, alpha1, changed);
            u32 p_reg[2][4];
            pack_p(S, p_reg);

            // Wait for Group 1 (V + K[32..]) once on tile 0!
            if (t == 0) {
                if constexpr (DBL_Q && T_PER_CTA > 1) {
                    if (has_nxt) cp_async_wait<1>();
                    else cp_async_wait<0>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
            }

            u64 dk = desc_k0 + DESC_KV_STEP;
            u64 dv = desc_v0;

            for (int it = 1; it < n_full; ++it) {
                wgmma_fence();
                issue_qk(S, desc_q, dk);
                wgmma_commit();
                if (changed && it > 1) {
                    #pragma unroll
                    for (int nb = 0; nb < 8; ++nb) {
                        O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                        O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
                    }
                }
                wgmma_fence();
                issue_pv(O, p_reg, dv);
                wgmma_commit();
                wgmma_wait<1>();
                softmax32(alpha0, alpha1, changed);
                wgmma_wait0_after(sched_sink);
                pack_p(S, p_reg);
                dk += DESC_KV_STEP; dv += DESC_KV_STEP;
            }

            int tail_start = max(1, n_full);
            for (int it = tail_start; it < n_total; ++it) {
                wgmma_fence();
                issue_qk(S, desc_q, dk);
                wgmma_commit();
                if (changed && it > 1) {
                    #pragma unroll
                    for (int nb = 0; nb < 8; ++nb) {
                        O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                        O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
                    }
                }
                wgmma_fence();
                issue_pv(O, p_reg, dv);
                wgmma_commit();
                wgmma_wait<1>();
                mask_tail32(it * BK);
                softmax32(alpha0, alpha1, changed);
                wgmma_wait0_after(sched_sink);
                pack_p(S, p_reg);
                dk += DESC_KV_STEP; dv += DESC_KV_STEP;
            }

            if (changed && n_total > 1) {
                #pragma unroll
                for (int nb = 0; nb < 8; ++nb) {
                    O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                    O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
                }
            }
            wgmma_fence();
            issue_pv(O, p_reg, dv);
            wgmma_commit();
            wgmma_wait<0>();
        } else {
            wgmma_fence();
            wgmma_ss_m64n8k16<0>(T, desc_q + 0, desc_sk + 0);
            wgmma_ss_m64n8k16<1>(T, desc_q + 2, desc_sk + 2);
            wgmma_ss_m64n8k16<1>(T, desc_q + 4, desc_sk + 4);
            wgmma_ss_m64n8k16<1>(T, desc_q + 6, desc_sk + 6);
            wgmma_commit();
            wgmma_wait<0>();
            m0 = fmaxf(T[0], T[1]) * SCALE_LOG2E;
            m1 = fmaxf(T[2], T[3]) * SCALE_LOG2E;
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
            l0 = ex2_fast(fmaf(T[0], SCALE_LOG2E, -m0)) + ex2_fast(fmaf(T[1], SCALE_LOG2E, -m0));
            l1 = ex2_fast(fmaf(T[2], SCALE_LOG2E, -m1)) + ex2_fast(fmaf(T[3], SCALE_LOG2E, -m1));
            l0 += __shfl_xor_sync(0xffffffff, l0, 1);
            l0 += __shfl_xor_sync(0xffffffff, l0, 2);
            l1 += __shfl_xor_sync(0xffffffff, l1, 1);
            l1 += __shfl_xor_sync(0xffffffff, l1, 2);
            if (t == 0) {
                if constexpr (DBL_Q && T_PER_CTA > 1) {
                    if (has_nxt) cp_async_wait<1>();
                    else cp_async_wait<0>();
                } else {
                    cp_async_wait<0>();
                }
                __syncthreads();
            }
        }

        const float inv_l0 = rcp_fast(l0);
        const float inv_l1 = rcp_fast(l1);
        if ((lane & 3) == 0) {
            if (r_glob0 < m_seq) LSE[(size_t)(g * grp + hl0) * total_q + (qs + tok0)] = (m0 + lg2_fast(l0)) * LN2;
            if (r_glob1 < m_seq) LSE[(size_t)(g * grp + hl1) * total_q + (qs + tok1)] = (m1 + lg2_fast(l1)) * LN2;
        }

        __syncthreads();
        __nv_bfloat16* sO_wg = reinterpret_cast<__nv_bfloat16*>(smem + cur_slot * Q_SLOT_BYTES);
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            u32 v0 = pack_bf16x2(O[4 * nb + 0] * inv_l0, O[4 * nb + 1] * inv_l0);
            u32 v1 = pack_bf16x2(O[4 * nb + 2] * inv_l1, O[4 * nb + 3] * inv_l1);
            *reinterpret_cast<u32*>(sO_wg + r_in_wg0 * D + (nb ^ (r_in_wg0 & 7)) * 8 + c_pair) = v0;
            *reinterpret_cast<u32*>(sO_wg + r_in_wg1 * D + (nb ^ (r_in_wg1 & 7)) * 8 + c_pair) = v1;
        }
        __syncthreads();

        uint4 oval[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int row_wg = wg_r0 + k * 16;
            oval[k] = *reinterpret_cast<const uint4*>(sO_wg + row_wg * D + ((wg_c8 ^ (row_wg & 7)) << 3));
        }

        if constexpr (!DBL_Q && T_PER_CTA > 1) {
            if (has_nxt) {
                __syncthreads();
                load_q_tile(sQ_base, (tile_idx + 1) * BQ);
                cp_async_commit();
            }
        }

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int row_wg = wg_r0 + k * 16;
            int r_abs = start_r + row_wg;
            if (r_abs < m_seq) {
                int tok, hl;
                divmod_grp<GRP_STATIC>(r_abs, grp, tok, hl);
                int h = g * grp + hl;
                st_global_v4_cs(OUT + ((size_t)(qs + tok) * hq + h) * D + (wg_c8 << 3), oval[k]);
            }
        }
    }
    if (sched_sink == 0x7fffffffu && total_q < 0) LSE[0] = 0.0f;
}

// ============================================================================
// Path 2: D=128 3-Warpgroup (384 thr, BQ=192, BK=64) Hopper FA3 Kernel
//         167 regs/thr -> 97.8% SM RF utilization, 0 spills, 114 KB SMEM!
// ============================================================================
template <int GRP_STATIC>
__global__ __launch_bounds__(384, 1)
void kernel_d128_3wg(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ SINK,
    const int* __restrict__ CUQ,
    const int* __restrict__ CUK,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE,
    int total_q, int hq, int hkv, int grp_dyn, int nblk)
{
    constexpr int D = 128;
    constexpr int BQ = 192;
    constexpr int BK = 64;
    constexpr float SCALE_LOG2E = 0.08838834764831844f * LOG2E;
    const int grp = (GRP_STATIC > 0) ? GRP_STATIC : grp_dyn;

    const int g = blockIdx.x;
    const int pid = blockIdx.y;
    const int seq = pid / nblk;
    const int blk = nblk - 1 - (pid - seq * nblk);

    const int qs = CUQ[seq];
    const int lq = CUQ[seq + 1] - qs;
    const int m_seq = lq * grp;
    const int start_r = blk * BQ;
    if (start_r >= m_seq) return;

    const int ks = CUK[seq];
    const int lk = CUK[seq + 1] - ks;
    const int off = lk - lq;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;

    const int r_in_wg0 = warp * 16 + (lane >> 2);
    const int r_in_wg1 = r_in_wg0 + 8;
    const int r_glob0 = start_r + wg * 64 + r_in_wg0;
    const int r_glob1 = start_r + wg * 64 + r_in_wg1;
    int tok0, hl0, tok1, hl1;
    divmod_grp<GRP_STATIC>(r_glob0, grp, tok0, hl0);
    divmod_grp<GRP_STATIC>(r_glob1, grp, tok1, hl1);
    const int c_pair = (lane & 3) * 2;

    extern __shared__ __align__(1024) char smem[];
    constexpr int Q_WG_BYTES     = 64 * D * 2;
    constexpr int KV_STAGE_BYTES = BK * D * 2;
    const u32 sQ_base    = smem_u32(smem);
    const u32 sQ_wg_base = sQ_base + (u32)(wg * Q_WG_BYTES);
    const u32 sK_base    = sQ_base + (u32)(3 * Q_WG_BYTES);
    const u32 sV_base    = sK_base + (u32)(2 * KV_STAGE_BYTES);
    const u32 sSINK_base = sV_base + (u32)(2 * KV_STAGE_BYTES);

    const int q_r0 = tid_wg >> 4;
    const int q_c8 = tid_wg & 15;
    const u32 q_smem_off0 = (u32)((q_c8 >> 3) * 64 * 128) + swiz128_c8(q_r0, q_c8 & 7);

    const int kv_v_r0 = tid >> 4;
    const int kv_v_c8 = tid & 15;
    const u32 kv_v_off0 = (u32)((kv_v_c8 >> 3) * 64 * 128) + swiz128_c8(kv_v_r0, kv_v_c8 & 7);

    const int kv_k_tid = tid - 128;
    const int kv_k_r0 = kv_k_tid >> 4;
    const int kv_k_c8 = kv_k_tid & 15;
    const u32 kv_k_off0 = (u32)((kv_k_c8 >> 3) * 64 * 128) + swiz128_c8(kv_k_r0, kv_k_c8 & 7);

    const size_t stride_kv = (size_t)hkv * D;
    const size_t kv_step16 = (size_t)16 * stride_kv;
    const size_t kv_blk_step = (size_t)BK * stride_kv;
    const __nv_bfloat16* V_seq_c8 = V + (size_t)ks * stride_kv + g * D + (kv_v_c8 << 3);
    const __nv_bfloat16* V_ptr0   = V_seq_c8 + (size_t)kv_v_r0 * stride_kv;
    const __nv_bfloat16* K_seq_c8 = K + (size_t)ks * stride_kv + g * D + (kv_k_c8 << 3);
    const __nv_bfloat16* K_ptr0   = K_seq_c8 + (size_t)kv_k_r0 * stride_kv;

    auto load_v_fast = [&](u32 dst_slot, const __nv_bfloat16* src) {
        if (tid < 256) {
            u32 dst = dst_slot + kv_v_off0;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                cp_async16_cg_256b(dst + (u32)(k * 16 * 128), src + k * kv_step16);
        }
    };
    auto load_v_mask = [&](u32 dst_slot, int start_row) {
        if (tid < 256) {
            u32 dst = dst_slot + kv_v_off0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int r = start_row + kv_v_r0 + k * 16;
                int vld = (r < lk);
                cp_async16_cg_z(dst + (u32)(k * 16 * 128),
                                V_seq_c8 + (size_t)(vld ? r : 0) * stride_kv, vld ? 16 : 0);
            }
        }
    };
    auto load_k_fast = [&](u32 dst_slot, const __nv_bfloat16* src) {
        if (tid >= 128) {
            u32 dst = dst_slot + kv_k_off0;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                cp_async16_cg_256b(dst + (u32)(k * 16 * 128), src + k * kv_step16);
        }
    };
    auto load_k_mask = [&](u32 dst_slot, int start_row) {
        if (tid >= 128) {
            u32 dst = dst_slot + kv_k_off0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int r = start_row + kv_k_r0 + k * 16;
                int vld = (r < lk);
                cp_async16_cg_z(dst + (u32)(k * 16 * 128),
                                K_seq_c8 + (size_t)(vld ? r : 0) * stride_kv, vld ? 16 : 0);
            }
        }
    };

    const u64 desc_q0   = make_desc_128b(sQ_wg_base, 16, 1024);
    const u64 desc_q1   = make_desc_128b(sQ_wg_base + (u32)(64 * 128), 16, 1024);
    const u64 desc_k_s0 = make_desc_128b(sK_base, 16, 1024);
    const u64 desc_k_s1 = make_desc_128b(sK_base + (u32)KV_STAGE_BYTES, 16, 1024);
    const u64 desc_v_s0 = make_desc_128b(sV_base, BK * 128, 1024);
    const u64 desc_v_s1 = make_desc_128b(sV_base + (u32)KV_STAGE_BYTES, BK * 128, 1024);

    // 1. Load Q[192, 128] + SINK[8, 128]
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int row_wg = q_r0 + k * 8;
        int r_abs = start_r + wg * 64 + row_wg;
        int vld = (r_abs < m_seq);
        int tok = 0, hl = 0;
        if (vld) divmod_grp<GRP_STATIC>(r_abs, grp, tok, hl);
        int h = g * grp + hl;
        cp_async16_cg_z(sQ_wg_base + (u32)(k * 8 * 128) + q_smem_off0,
                        Q + ((size_t)(qs + tok) * hq + h) * D + (q_c8 << 3), vld ? 16 : 0);
    }
    if (tid < 128) {
        u32 dst = sSINK_base + (u32)((q_c8 >> 3) * 8 * 128) + swiz128_c8(q_r0, q_c8 & 7);
        cp_async16_cg_256b(dst, SINK + ((size_t)g * 8 + q_r0) * D + (q_c8 << 3));
    }
    cp_async_commit();

    int min_tok_cta, max_tok_cta, dummy_hl;
    divmod_grp<GRP_STATIC>(start_r, grp, min_tok_cta, dummy_hl);
    divmod_grp<GRP_STATIC>(min(m_seq - 1, start_r + BQ - 1), grp, max_tok_cta, dummy_hl);
    const int hi_cta = min(lk, max_tok_cta + off + 1);
    const int full_end_cta = min(lk, min_tok_cta + off + 1);
    const int n_full = (full_end_cta > 0) ? (full_end_cta / BK) : 0;
    const int n_total = (hi_cta > 0) ? ((hi_cta + BK - 1) / BK) : 0;

    if (n_total > 0) {
        if (0 < n_full) load_k_fast(sK_base, K_ptr0);
        else load_k_mask(sK_base, 0);
        cp_async_commit();
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    // 2. Sink T = Q @ SINK^T
    float T[4];
    u64 db_sk0 = make_desc_128b(sSINK_base, 16, 1024);
    u64 db_sk1 = make_desc_128b(sSINK_base + (u32)(8 * 128), 16, 1024);
    wgmma_fence();
    wgmma_ss_m64n8k16<0>(T, desc_q0 + 0, db_sk0 + 0);
    wgmma_ss_m64n8k16<1>(T, desc_q0 + 2, db_sk0 + 2);
    wgmma_ss_m64n8k16<1>(T, desc_q0 + 4, db_sk0 + 4);
    wgmma_ss_m64n8k16<1>(T, desc_q0 + 6, db_sk0 + 6);
    wgmma_ss_m64n8k16<1>(T, desc_q1 + 0, db_sk1 + 0);
    wgmma_ss_m64n8k16<1>(T, desc_q1 + 2, db_sk1 + 2);
    wgmma_ss_m64n8k16<1>(T, desc_q1 + 4, db_sk1 + 4);
    wgmma_ss_m64n8k16<1>(T, desc_q1 + 6, db_sk1 + 6);
    wgmma_commit();
    wgmma_wait<0>();

    float m0 = fmaxf(T[0], T[1]) * SCALE_LOG2E;
    float m1 = fmaxf(T[2], T[3]) * SCALE_LOG2E;
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
    float l0 = ex2_fast(fmaf(T[0], SCALE_LOG2E, -m0)) + ex2_fast(fmaf(T[1], SCALE_LOG2E, -m0));
    float l1 = ex2_fast(fmaf(T[2], SCALE_LOG2E, -m1)) + ex2_fast(fmaf(T[3], SCALE_LOG2E, -m1));
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);

    float O[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) O[i] = 0.0f;
    u32 sched_sink = 0;

    auto issue_qk = [&](float S[32], u64 db_base) {
        u64 db1 = db_base + (u64)(64 * 128 >> 4);
        wgmma_ss_m64n64k16<0>(S, desc_q0 + 0, db_base + 0);
        wgmma_ss_m64n64k16<1>(S, desc_q0 + 2, db_base + 2);
        wgmma_ss_m64n64k16<1>(S, desc_q0 + 4, db_base + 4);
        wgmma_ss_m64n64k16<1>(S, desc_q0 + 6, db_base + 6);
        wgmma_ss_m64n64k16<1>(S, desc_q1 + 0, db1 + 0);
        wgmma_ss_m64n64k16<1>(S, desc_q1 + 2, db1 + 2);
        wgmma_ss_m64n64k16<1>(S, desc_q1 + 4, db1 + 4);
        wgmma_ss_m64n64k16<1>(S, desc_q1 + 6, db1 + 6);
    };
    auto issue_pv = [&](const u32 p_reg[4][4], u64 dv_base) {
        #pragma unroll
        for (int ks_i = 0; ks_i < 4; ++ks_i)
            wgmma_rs_m64n128k16_tnspB<1>(
                O, p_reg[ks_i][0], p_reg[ks_i][1], p_reg[ks_i][2], p_reg[ks_i][3],
                dv_base + ks_i * 128);
    };
    auto softmax_blk = [&](float S[32], float& alpha0, float& alpha1, bool& changed) {
        float rm0 = S[0], rm1 = S[2];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            rm0 = fmaxf(rm0, fmaxf(S[4 * nb + 0], S[4 * nb + 1]));
            rm1 = fmaxf(rm1, fmaxf(S[4 * nb + 2], S[4 * nb + 3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
        float m0_new = fmaxf(m0, rm0 * SCALE_LOG2E);
        float m1_new = fmaxf(m1, rm1 * SCALE_LOG2E);
        changed = __any_sync(0xffffffff, (m0_new > m0) | (m1_new > m1));
        alpha0 = 1.0f; alpha1 = 1.0f;
        if (changed) {
            alpha0 = ex2_fast(m0 - m0_new); alpha1 = ex2_fast(m1 - m1_new);
            l0 *= alpha0; l1 *= alpha1; m0 = m0_new; m1 = m1_new;
        }
        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float p0 = ex2_fast(fmaf(S[4 * nb + 0], SCALE_LOG2E, -m0));
            float p1 = ex2_fast(fmaf(S[4 * nb + 1], SCALE_LOG2E, -m0));
            float p2 = ex2_fast(fmaf(S[4 * nb + 2], SCALE_LOG2E, -m1));
            float p3 = ex2_fast(fmaf(S[4 * nb + 3], SCALE_LOG2E, -m1));
            S[4 * nb + 0] = p0; S[4 * nb + 1] = p1; S[4 * nb + 2] = p2; S[4 * nb + 3] = p3;
            rs0 += p0 + p1; rs1 += p2 + p3;
        }
        rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
        rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
        l0 += rs0; l1 += rs1;
    };
    auto pack_p = [&](const float S[32], u32 p_reg[4][4]) {
        #pragma unroll
        for (int ks_i = 0; ks_i < 4; ++ks_i) {
            int b = ks_i * 8;
            p_reg[ks_i][0] = pack_bf16x2(S[b + 0], S[b + 1]);
            p_reg[ks_i][1] = pack_bf16x2(S[b + 2], S[b + 3]);
            p_reg[ks_i][2] = pack_bf16x2(S[b + 4], S[b + 5]);
            p_reg[ks_i][3] = pack_bf16x2(S[b + 6], S[b + 7]);
        }
    };
    auto mask_tail = [&](float S[32], int start_n) {
        const int lim0 = min(lk - 1, tok0 + off);
        const int lim1 = min(lk - 1, tok1 + off);
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int k0 = start_n + nb * 8 + c_pair, k1 = k0 + 1;
            if (k0 > lim0) S[4 * nb + 0] = -INFINITY;
            if (k1 > lim0) S[4 * nb + 1] = -INFINITY;
            if (k0 > lim1) S[4 * nb + 2] = -INFINITY;
            if (k1 > lim1) S[4 * nb + 3] = -INFINITY;
        }
    };

    if (n_total > 0) {
        cp_async_wait<0>();
        __syncthreads();
        float S[32];
        wgmma_fence(); issue_qk(S, desc_k_s0); wgmma_commit();
        if (0 < n_full) load_v_fast(sV_base, V_ptr0);
        else load_v_mask(sV_base, 0);
        if (1 < n_total) {
            if (1 < n_full) load_k_fast(sK_base + KV_STAGE_BYTES, K_ptr0 + kv_blk_step);
            else load_k_mask(sK_base + KV_STAGE_BYTES, BK);
        }
        cp_async_commit();
        wgmma_wait<0>();
        if (0 >= n_full) mask_tail(S, 0);
        float alpha0 = 1.0f, alpha1 = 1.0f; bool changed = false;
        softmax_blk(S, alpha0, alpha1, changed);
        u32 p_reg[4][4]; pack_p(S, p_reg);

        u64 dk_cur = desc_k_s1, dk_nxt = desc_k_s0;
        u32 sk_nxt = sK_base, sk_cur = sK_base + KV_STAGE_BYTES;
        u64 dv_prv = desc_v_s0, dv_cur = desc_v_s1;
        u32 sv_cur = sV_base + KV_STAGE_BYTES, sv_prv = sV_base;
        const __nv_bfloat16* V_it = V_ptr0 + kv_blk_step;
        const __nv_bfloat16* K_nx = K_ptr0 + 2 * kv_blk_step;

        for (int it = 1; it < n_full; ++it) {
            cp_async_wait<0>();
            __syncthreads();
            wgmma_fence(); issue_qk(S, dk_cur); wgmma_commit();
            if (changed && it > 1) {
                #pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                    O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
                }
            }
            wgmma_fence(); issue_pv(p_reg, dv_prv); wgmma_commit();
            load_v_fast(sv_cur, V_it);
            if (it + 1 < n_full) load_k_fast(sk_nxt, K_nx);
            else if (it + 1 < n_total) load_k_mask(sk_nxt, (it + 1) * BK);
            cp_async_commit();
            wgmma_wait<1>();
            softmax_blk(S, alpha0, alpha1, changed);
            wgmma_wait0_after(sched_sink);
            pack_p(S, p_reg);
            u64 tk = dk_cur; dk_cur = dk_nxt; dk_nxt = tk;
            u32 tsk = sk_cur; sk_cur = sk_nxt; sk_nxt = tsk;
            u64 tv = dv_prv; dv_prv = dv_cur; dv_cur = tv;
            u32 tsv = sv_prv; sv_prv = sv_cur; sv_cur = tsv;
            V_it += kv_blk_step; K_nx += kv_blk_step;
        }
        int tail_start = max(1, n_full);
        for (int it = tail_start; it < n_total; ++it) {
            int kc = it & 1, kn = (it + 1) & 1, vp = (it - 1) & 1, vc = it & 1;
            cp_async_wait<0>();
            __syncthreads();
            wgmma_fence(); issue_qk(S, kc ? desc_k_s1 : desc_k_s0); wgmma_commit();
            if (changed && it > 1) {
                #pragma unroll
                for (int nb = 0; nb < 16; ++nb) {
                    O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                    O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
                }
            }
            wgmma_fence(); issue_pv(p_reg, vp ? desc_v_s1 : desc_v_s0); wgmma_commit();
            load_v_mask(sV_base + (u32)(vc * KV_STAGE_BYTES), it * BK);
            if (it + 1 < n_total) load_k_mask(sK_base + (u32)(kn * KV_STAGE_BYTES), (it + 1) * BK);
            cp_async_commit();
            wgmma_wait<1>();
            mask_tail(S, it * BK);
            softmax_blk(S, alpha0, alpha1, changed);
            wgmma_wait0_after(sched_sink);
            pack_p(S, p_reg);
        }
        cp_async_wait<0>();
        __syncthreads();
        if (changed && n_total > 1) {
            #pragma unroll
            for (int nb = 0; nb < 16; ++nb) {
                O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
            }
        }
        wgmma_fence();
        issue_pv(p_reg, ((n_total - 1) & 1) ? desc_v_s1 : desc_v_s0);
        wgmma_commit();
        wgmma_wait<0>();
    }

    if (sched_sink == 0x7fffffffu && total_q < 0) LSE[0] = 0.0f;
    const float inv_l0 = rcp_fast(l0);
    const float inv_l1 = rcp_fast(l1);
    if ((lane & 3) == 0) {
        if (r_glob0 < m_seq) LSE[(size_t)(g * grp + hl0) * total_q + (qs + tok0)] = (m0 + lg2_fast(l0)) * LN2;
        if (r_glob1 < m_seq) LSE[(size_t)(g * grp + hl1) * total_q + (qs + tok1)] = (m1 + lg2_fast(l1)) * LN2;
    }
    __syncthreads();
    __nv_bfloat16* sO_wg = reinterpret_cast<__nv_bfloat16*>(smem + wg * Q_WG_BYTES);
    #pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
        u32 v0 = pack_bf16x2(O[4 * nb + 0] * inv_l0, O[4 * nb + 1] * inv_l0);
        u32 v1 = pack_bf16x2(O[4 * nb + 2] * inv_l1, O[4 * nb + 3] * inv_l1);
        int dc = nb >> 3, nb_in = nb & 7;
        *reinterpret_cast<u32*>(sO_wg + dc * 64 * 64 + r_in_wg0 * 64 + (nb_in ^ (r_in_wg0 & 7)) * 8 + c_pair) = v0;
        *reinterpret_cast<u32*>(sO_wg + dc * 64 * 64 + r_in_wg1 * 64 + (nb_in ^ (r_in_wg1 & 7)) * 8 + c_pair) = v1;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int row_wg = q_r0 + k * 8;
        int r_abs = start_r + wg * 64 + row_wg;
        if (r_abs < m_seq) {
            int tok, hl;
            divmod_grp<GRP_STATIC>(r_abs, grp, tok, hl);
            int h = g * grp + hl;
            int dc = q_c8 >> 3, c8_in = q_c8 & 7;
            uint4 val = *reinterpret_cast<const uint4*>(sO_wg + dc * 64 * 64 + row_wg * 64 + ((c8_in ^ (row_wg & 7)) << 3));
            st_global_v4_cs(OUT + ((size_t)(qs + tok) * hq + h) * D + (q_c8 << 3), val);
        }
    }
}

// ============================================================================
// Path 3: D=256 (and D=64 Lk>256 fallback) 2-Warpgroup (256 thr, BQ=128, BK=64)
//         Native wgmma.m64n256k16 RS PV for D=256 (244 regs, 0 spills, 196 KB)!
// ============================================================================
template <int D, int GRP_STATIC>
__global__ __launch_bounds__(256, 1)
void kernel_fa3_2wg(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ SINK,
    const int* __restrict__ CUQ,
    const int* __restrict__ CUK,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ LSE,
    int total_q, int hq, int hkv, int grp_dyn, int nblk)
{
    constexpr int BQ = 128;
    constexpr int BK = 64;
    constexpr int D_CHUNKS = D / 64;
    constexpr int O_REGS = D / 2;
    constexpr int C8_PER_ROW = D / 8;
    constexpr int ROW_STEP = 256 / C8_PER_ROW;
    constexpr float SCALE_LOG2E = (D == 64 ? 0.125f : 0.0625f) * LOG2E;
    const int grp = (GRP_STATIC > 0) ? GRP_STATIC : grp_dyn;

    const int g = blockIdx.x;
    const int pid = blockIdx.y;
    const int seq = pid / nblk;
    const int blk = nblk - 1 - (pid - seq * nblk);

    const int qs = CUQ[seq];
    const int lq = CUQ[seq + 1] - qs;
    const int m_seq = lq * grp;
    const int start_r = blk * BQ;
    if (start_r >= m_seq) return;

    const int ks = CUK[seq];
    const int lk = CUK[seq + 1] - ks;
    const int off = lk - lq;

    const int tid = threadIdx.x;
    const int wg = tid >> 7;
    const int tid_wg = tid & 127;
    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;

    const int r_in_wg0 = warp * 16 + (lane >> 2);
    const int r_in_wg1 = r_in_wg0 + 8;
    const int r_glob0 = start_r + wg * 64 + r_in_wg0;
    const int r_glob1 = start_r + wg * 64 + r_in_wg1;
    int tok0, hl0, tok1, hl1;
    divmod_grp<GRP_STATIC>(r_glob0, grp, tok0, hl0);
    divmod_grp<GRP_STATIC>(r_glob1, grp, tok1, hl1);
    const int c_pair = (lane & 3) * 2;

    extern __shared__ __align__(1024) char smem[];
    constexpr int Q_WG_BYTES     = 64 * D * 2;
    constexpr int KV_STAGE_BYTES = BK * D * 2;
    const u32 sQ_base    = smem_u32(smem);
    const u32 sQ_wg_base = sQ_base + (u32)(wg * Q_WG_BYTES);
    const u32 sK_base    = sQ_base + (u32)(2 * Q_WG_BYTES);
    const u32 sV_base    = sK_base + (u32)(2 * KV_STAGE_BYTES);
    const u32 sSINK_base = sV_base + (u32)(2 * KV_STAGE_BYTES);

    const int kv_r0 = tid / C8_PER_ROW;
    const int kv_c8 = tid - kv_r0 * C8_PER_ROW;
    const u32 kv_smem_off0 = (u32)((kv_c8 >> 3) * BK * 128) + swiz128_c8(kv_r0, kv_c8 & 7);
    const size_t stride_kv = (size_t)hkv * D;
    const size_t kv_gmem_step = (size_t)ROW_STEP * stride_kv;
    const size_t kv_blk_step  = (size_t)BK * stride_kv;
    const __nv_bfloat16* K_seq_c8 = K + (size_t)ks * stride_kv + g * D + (kv_c8 << 3);
    const __nv_bfloat16* V_seq_c8 = V + (size_t)ks * stride_kv + g * D + (kv_c8 << 3);
    const __nv_bfloat16* K_ptr0 = K_seq_c8 + (size_t)kv_r0 * stride_kv;
    const __nv_bfloat16* V_ptr0 = V_seq_c8 + (size_t)kv_r0 * stride_kv;

    u64 desc_q_chunk[D_CHUNKS];
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {
        desc_q_chunk[dc] = make_desc_128b(sQ_wg_base + (u32)(dc * 64 * 128), 16, 1024);
    }
    const u64 desc_k_s0 = make_desc_128b(sK_base, 16, 1024);
    const u64 desc_k_s1 = make_desc_128b(sK_base + (u32)KV_STAGE_BYTES, 16, 1024);
    const u64 desc_v_s0 = make_desc_128b(sV_base, BK * 128, 1024);
    const u64 desc_v_s1 = make_desc_128b(sV_base + (u32)KV_STAGE_BYTES, BK * 128, 1024);

    // 1. Load Q + SINK
    {
        constexpr int Q_N_LOADS = (BQ * C8_PER_ROW) / 256;
        #pragma unroll
        for (int k = 0; k < Q_N_LOADS; ++k) {
            int row_cta = kv_r0 + k * ROW_STEP;
            int r_abs = start_r + row_cta;
            int valid = (r_abs < m_seq);
            int row_wg = row_cta & 63;
            int w_id = row_cta >> 6;
            u32 dst = sQ_base + (u32)(w_id * Q_WG_BYTES + (kv_c8 >> 3) * 64 * 128) + swiz128_c8(row_wg, kv_c8 & 7);
            int tok = 0, hl = 0;
            if (valid) divmod_grp<GRP_STATIC>(r_abs, grp, tok, hl);
            int h = g * grp + hl;
            cp_async16_cg_z(dst, Q + ((size_t)(qs + tok) * hq + h) * D + (kv_c8 << 3), valid ? 16 : 0);
        }
        constexpr int SK_TOTAL_C8 = 8 * C8_PER_ROW;
        if (tid < SK_TOTAL_C8) {
            u32 dst = sSINK_base + (u32)((kv_c8 >> 3) * 8 * 128) + swiz128_c8(kv_r0, kv_c8 & 7);
            cp_async16_cg_256b(dst, SINK + ((size_t)g * 8 + kv_r0) * D + (kv_c8 << 3));
        }
        cp_async_commit();
    }

    int min_tok_cta, max_tok_cta, dummy_hl;
    divmod_grp<GRP_STATIC>(start_r, grp, min_tok_cta, dummy_hl);
    divmod_grp<GRP_STATIC>(min(m_seq - 1, start_r + BQ - 1), grp, max_tok_cta, dummy_hl);
    const int hi_cta = min(lk, max_tok_cta + off + 1);
    const int full_end_cta = min(lk, min_tok_cta + off + 1);
    const int n_full = (full_end_cta > 0) ? (full_end_cta / BK) : 0;
    const int n_total = (hi_cta > 0) ? ((hi_cta + BK - 1) / BK) : 0;

    if (n_total > 0) {
        u32 k0_dst = sK_base + kv_smem_off0;
        if (0 < n_full) load_kv_fast_2wg<D>(k0_dst, K_ptr0, kv_gmem_step);
        else load_kv_masked_2wg<D>(k0_dst, K_seq_c8, stride_kv, 0, kv_r0, lk);
        cp_async_commit();
        cp_async_wait<1>();
    } else {
        cp_async_wait<0>();
    }
    __syncthreads();

    // 2. Sink T = Q @ SINK^T
    float T[4];
    wgmma_fence();
    #pragma unroll
    for (int dc = 0; dc < D_CHUNKS; ++dc) {
        u64 da = desc_q_chunk[dc];
        u64 db = make_desc_128b(sSINK_base + (u32)(dc * 8 * 128), 16, 1024);
        if (dc == 0) {
            wgmma_ss_m64n8k16<0>(T, da + 0, db + 0);
            wgmma_ss_m64n8k16<1>(T, da + 2, db + 2);
            wgmma_ss_m64n8k16<1>(T, da + 4, db + 4);
            wgmma_ss_m64n8k16<1>(T, da + 6, db + 6);
        } else {
            wgmma_ss_m64n8k16<1>(T, da + 0, db + 0);
            wgmma_ss_m64n8k16<1>(T, da + 2, db + 2);
            wgmma_ss_m64n8k16<1>(T, da + 4, db + 4);
            wgmma_ss_m64n8k16<1>(T, da + 6, db + 6);
        }
    }
    wgmma_commit();
    wgmma_wait<0>();

    float m0 = fmaxf(T[0], T[1]) * SCALE_LOG2E;
    float m1 = fmaxf(T[2], T[3]) * SCALE_LOG2E;
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1)); m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
    float l0 = ex2_fast(fmaf(T[0], SCALE_LOG2E, -m0)) + ex2_fast(fmaf(T[1], SCALE_LOG2E, -m0));
    float l1 = ex2_fast(fmaf(T[2], SCALE_LOG2E, -m1)) + ex2_fast(fmaf(T[3], SCALE_LOG2E, -m1));
    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);

    float O[O_REGS];
    #pragma unroll
    for (int i = 0; i < O_REGS; ++i) O[i] = 0.0f;
    u32 sched_sink = 0;

    auto issue_qk = [&](float S[32], u64 db_base) {
        #pragma unroll
        for (int dc = 0; dc < D_CHUNKS; ++dc) {
            u64 da = desc_q_chunk[dc];
            u64 db = db_base + (u64)(dc * (BK * 128 >> 4));
            if (dc == 0) {
                wgmma_ss_m64n64k16<0>(S, da + 0, db + 0);
                wgmma_ss_m64n64k16<1>(S, da + 2, db + 2);
                wgmma_ss_m64n64k16<1>(S, da + 4, db + 4);
                wgmma_ss_m64n64k16<1>(S, da + 6, db + 6);
            } else {
                wgmma_ss_m64n64k16<1>(S, da + 0, db + 0);
                wgmma_ss_m64n64k16<1>(S, da + 2, db + 2);
                wgmma_ss_m64n64k16<1>(S, da + 4, db + 4);
                wgmma_ss_m64n64k16<1>(S, da + 6, db + 6);
            }
        }
    };

    auto issue_pv = [&](const u32 p_reg[4][4], u64 dv_base) {
        if constexpr (D == 64) {
            #pragma unroll
            for (int kstep = 0; kstep < 4; ++kstep)
                wgmma_rs_m64n64k16_tnspB<1>(
                    O, p_reg[kstep][0], p_reg[kstep][1], p_reg[kstep][2], p_reg[kstep][3],
                    dv_base + kstep * 128);
        } else {
            #pragma unroll
            for (int kstep = 0; kstep < 4; ++kstep)
                wgmma_rs_m64n256k16_tnspB<1>(
                    O, p_reg[kstep][0], p_reg[kstep][1], p_reg[kstep][2], p_reg[kstep][3],
                    dv_base + kstep * 128);
        }
    };

    auto softmax_blk = [&](float S[32], float& alpha0, float& alpha1, bool& changed) {
        float rm0 = S[0], rm1 = S[2];
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            rm0 = fmaxf(rm0, fmaxf(S[4 * nb + 0], S[4 * nb + 1]));
            rm1 = fmaxf(rm1, fmaxf(S[4 * nb + 2], S[4 * nb + 3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 1)); rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffff, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 1)); rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffff, rm1, 2));
        float m0_new = fmaxf(m0, rm0 * SCALE_LOG2E);
        float m1_new = fmaxf(m1, rm1 * SCALE_LOG2E);
        changed = __any_sync(0xffffffff, (m0_new > m0) | (m1_new > m1));
        alpha0 = 1.0f; alpha1 = 1.0f;
        if (changed) {
            alpha0 = ex2_fast(m0 - m0_new); alpha1 = ex2_fast(m1 - m1_new);
            l0 *= alpha0; l1 *= alpha1; m0 = m0_new; m1 = m1_new;
        }
        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float p0 = ex2_fast(fmaf(S[4 * nb + 0], SCALE_LOG2E, -m0));
            float p1 = ex2_fast(fmaf(S[4 * nb + 1], SCALE_LOG2E, -m0));
            float p2 = ex2_fast(fmaf(S[4 * nb + 2], SCALE_LOG2E, -m1));
            float p3 = ex2_fast(fmaf(S[4 * nb + 3], SCALE_LOG2E, -m1));
            S[4 * nb + 0] = p0; S[4 * nb + 1] = p1; S[4 * nb + 2] = p2; S[4 * nb + 3] = p3;
            rs0 += p0 + p1; rs1 += p2 + p3;
        }
        rs0 += __shfl_xor_sync(0xffffffff, rs0, 1); rs0 += __shfl_xor_sync(0xffffffff, rs0, 2);
        rs1 += __shfl_xor_sync(0xffffffff, rs1, 1); rs1 += __shfl_xor_sync(0xffffffff, rs1, 2);
        l0 += rs0; l1 += rs1;
    };

    auto pack_p = [&](const float S[32], u32 p_reg[4][4]) {
        #pragma unroll
        for (int kstep = 0; kstep < 4; ++kstep) {
            int b = kstep * 8;
            p_reg[kstep][0] = pack_bf16x2(S[b + 0], S[b + 1]);
            p_reg[kstep][1] = pack_bf16x2(S[b + 2], S[b + 3]);
            p_reg[kstep][2] = pack_bf16x2(S[b + 4], S[b + 5]);
            p_reg[kstep][3] = pack_bf16x2(S[b + 6], S[b + 7]);
        }
    };

    auto mask_tail = [&](float S[32], int start_n) {
        const int lim0 = min(lk - 1, tok0 + off);
        const int lim1 = min(lk - 1, tok1 + off);
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int k0 = start_n + nb * 8 + c_pair, k1 = k0 + 1;
            if (k0 > lim0) S[4 * nb + 0] = -INFINITY;
            if (k1 > lim0) S[4 * nb + 1] = -INFINITY;
            if (k0 > lim1) S[4 * nb + 2] = -INFINITY;
            if (k1 > lim1) S[4 * nb + 3] = -INFINITY;
        }
    };

    if (n_total > 0) {
        cp_async_wait<0>();
        __syncthreads();

        float S[32];
        wgmma_fence(); issue_qk(S, desc_k_s0); wgmma_commit();

        if (0 < n_full) load_kv_fast_2wg<D>(sV_base + kv_smem_off0, V_ptr0, kv_gmem_step);
        else load_kv_masked_2wg<D>(sV_base + kv_smem_off0, V_seq_c8, stride_kv, 0, kv_r0, lk);
        if (1 < n_total) {
            u32 k1_dst = sK_base + (u32)KV_STAGE_BYTES + kv_smem_off0;
            if (1 < n_full) load_kv_fast_2wg<D>(k1_dst, K_ptr0 + kv_blk_step, kv_gmem_step);
            else load_kv_masked_2wg<D>(k1_dst, K_seq_c8, stride_kv, BK, kv_r0, lk);
        }
        cp_async_commit();

        wgmma_wait<0>();
        if (0 >= n_full) mask_tail(S, 0);
        float alpha0 = 1.0f, alpha1 = 1.0f; bool changed = false;
        softmax_blk(S, alpha0, alpha1, changed);
        u32 p_reg[4][4]; pack_p(S, p_reg);

        u64 dk_cur = desc_k_s1, dk_nxt = desc_k_s0;
        u32 sk_nxt = sK_base + kv_smem_off0, sk_cur = sK_base + (u32)KV_STAGE_BYTES + kv_smem_off0;
        u64 dv_prv = desc_v_s0, dv_cur = desc_v_s1;
        u32 sv_cur = sV_base + (u32)KV_STAGE_BYTES + kv_smem_off0, sv_prv = sV_base + kv_smem_off0;
        const __nv_bfloat16* V_it = V_ptr0 + kv_blk_step;
        const __nv_bfloat16* K_nx = K_ptr0 + 2 * kv_blk_step;

        for (int it = 1; it < n_full; ++it) {
            cp_async_wait<0>();
            __syncthreads();

            wgmma_fence(); issue_qk(S, dk_cur); wgmma_commit();
            if (changed && it > 1) {
                #pragma unroll
                for (int nb = 0; nb < D / 8; ++nb) {
                    O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                    O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
                }
            }
            wgmma_fence(); issue_pv(p_reg, dv_prv); wgmma_commit();

            load_kv_fast_2wg<D>(sv_cur, V_it, kv_gmem_step);
            if (it + 1 < n_full) load_kv_fast_2wg<D>(sk_nxt, K_nx, kv_gmem_step);
            else if (it + 1 < n_total) load_kv_masked_2wg<D>(sk_nxt, K_seq_c8, stride_kv, (it + 1) * BK, kv_r0, lk);
            cp_async_commit();

            wgmma_wait<1>();
            softmax_blk(S, alpha0, alpha1, changed);
            wgmma_wait0_after(sched_sink);
            pack_p(S, p_reg);

            u64 tk = dk_cur; dk_cur = dk_nxt; dk_nxt = tk;
            u32 tsk = sk_cur; sk_cur = sk_nxt; sk_nxt = tsk;
            u64 tv = dv_prv; dv_prv = dv_cur; dv_cur = tv;
            u32 tsv = sv_prv; sv_prv = sv_cur; sv_cur = tsv;
            V_it += kv_blk_step; K_nx += kv_blk_step;
        }

        int tail_start = max(1, n_full);
        for (int it = tail_start; it < n_total; ++it) {
            int kc = it & 1, kn = (it + 1) & 1, vp = (it - 1) & 1, vc = it & 1;
            cp_async_wait<0>();
            __syncthreads();
            wgmma_fence(); issue_qk(S, kc ? desc_k_s1 : desc_k_s0); wgmma_commit();
            if (changed && it > 1) {
                #pragma unroll
                for (int nb = 0; nb < D / 8; ++nb) {
                    O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                    O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
                }
            }
            wgmma_fence(); issue_pv(p_reg, vp ? desc_v_s1 : desc_v_s0); wgmma_commit();
            load_kv_masked_2wg<D>(sV_base + (u32)(vc * KV_STAGE_BYTES) + kv_smem_off0, V_seq_c8, stride_kv, it * BK, kv_r0, lk);
            if (it + 1 < n_total)
                load_kv_masked_2wg<D>(sK_base + (u32)(kn * KV_STAGE_BYTES) + kv_smem_off0, K_seq_c8, stride_kv, (it + 1) * BK, kv_r0, lk);
            cp_async_commit();
            wgmma_wait<1>();
            mask_tail(S, it * BK);
            softmax_blk(S, alpha0, alpha1, changed);
            wgmma_wait0_after(sched_sink);
            pack_p(S, p_reg);
        }

        cp_async_wait<0>();
        __syncthreads();
        if (changed && n_total > 1) {
            #pragma unroll
            for (int nb = 0; nb < D / 8; ++nb) {
                O[4 * nb + 0] *= alpha0; O[4 * nb + 1] *= alpha0;
                O[4 * nb + 2] *= alpha1; O[4 * nb + 3] *= alpha1;
            }
        }
        wgmma_fence();
        issue_pv(p_reg, ((n_total - 1) & 1) ? desc_v_s1 : desc_v_s0);
        wgmma_commit();
        wgmma_wait<0>();
    }

    if (sched_sink == 0x7fffffffu && total_q < 0) LSE[0] = 0.0f;
    const float inv_l0 = rcp_fast(l0);
    const float inv_l1 = rcp_fast(l1);
    if ((lane & 3) == 0) {
        if (r_glob0 < m_seq) LSE[(size_t)(g * grp + hl0) * total_q + (qs + tok0)] = (m0 + lg2_fast(l0)) * LN2;
        if (r_glob1 < m_seq) LSE[(size_t)(g * grp + hl1) * total_q + (qs + tok1)] = (m1 + lg2_fast(l1)) * LN2;
    }

    __syncthreads();
    __nv_bfloat16* sO = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* sO_wg = sO + wg * 64 * D;
    #pragma unroll
    for (int nb = 0; nb < D / 8; ++nb) {
        u32 v0 = pack_bf16x2(O[4 * nb + 0] * inv_l0, O[4 * nb + 1] * inv_l0);
        u32 v1 = pack_bf16x2(O[4 * nb + 2] * inv_l1, O[4 * nb + 3] * inv_l1);
        int dc = nb >> 3, nb_in = nb & 7;
        *reinterpret_cast<u32*>(sO_wg + dc * 64 * 64 + r_in_wg0 * 64 + (nb_in ^ (r_in_wg0 & 7)) * 8 + c_pair) = v0;
        *reinterpret_cast<u32*>(sO_wg + dc * 64 * 64 + r_in_wg1 * 64 + (nb_in ^ (r_in_wg1 & 7)) * 8 + c_pair) = v1;
    }
    __syncthreads();

    constexpr int O_N_STORES = (BQ * C8_PER_ROW) / 256;
    #pragma unroll
    for (int k = 0; k < O_N_STORES; ++k) {
        int row_cta = kv_r0 + k * ROW_STEP;
        int r_abs = start_r + row_cta;
        if (r_abs < m_seq) {
            int tok, hl;
            divmod_grp<GRP_STATIC>(r_abs, grp, tok, hl);
            int h = g * grp + hl;
            int w_id = row_cta >> 6, row_wg = row_cta & 63;
            int dc = kv_c8 >> 3, c8_in = kv_c8 & 7;
            uint4 val = *reinterpret_cast<const uint4*>(
                sO + w_id * 64 * D + dc * 64 * 64 + row_wg * 64 + ((c8_in ^ (row_wg & 7)) << 3));
            st_global_v4_cs(OUT + ((size_t)(qs + tok) * hq + h) * D + (kv_c8 << 3), val);
        }
    }
}

// ---- Launchers ----
template <int GRP_STATIC, int T_PER_CTA, int DBL_Q>
static void launch_d64_smem_impl(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key, const int* cu_q, const int* cu_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_q, int lk_pad)
{
    constexpr int Q_SLOTS = DBL_Q ? 2 : 1;
    int smem_bytes = (Q_SLOTS * 64 + 8 + 2 * lk_pad) * 128;
    constexpr int MAX_SMEM = (Q_SLOTS * 64 + 8 + 2 * 256) * 128;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(kernel_d64_smem_kv<GRP_STATIC, T_PER_CTA, DBL_Q>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, MAX_SMEM);
        cudaFuncSetAttribute(kernel_d64_smem_kv<GRP_STATIC, T_PER_CTA, DBL_Q>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    int grp = hq / hkv;
    int nblk = (max_q * grp + T_PER_CTA * 64 - 1) / (T_PER_CTA * 64);
    if (nblk < 1) nblk = 1;
    dim3 grid(batch * hkv, nblk);
    kernel_d64_smem_kv<GRP_STATIC, T_PER_CTA, DBL_Q><<<grid, 128, smem_bytes>>>(
        q, k, v, sink_key, cu_q, cu_k, out, lse,
        batch, total_q, hq, hkv, grp, nblk, lk_pad);
}

template <int GRP_STATIC>
static void launch_d64_short(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key, const int* cu_q, const int* cu_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_q, int max_k)
{
    int lk_pad = ((max_k + 31) / 32) * 32;
    if (lk_pad < 32) lk_pad = 32;
    int smem_d0 = (64 + 8 + 2 * lk_pad) * 128;
    int smem_d1 = (128 + 8 + 2 * lk_pad) * 128;
    // Occupancy-aware selection on Hopper 227 KB opt-in SMEM:
    // Use double-buffered Q whenever it preserves the same CTA/SM occupancy as single-buffered Q.
    constexpr int HOPPER_MAX_SMEM = 227 * 1024;
    int ctas_d0 = HOPPER_MAX_SMEM / smem_d0;
    int ctas_d1 = HOPPER_MAX_SMEM / smem_d1;
    if (ctas_d1 >= ctas_d0 && smem_d1 <= HOPPER_MAX_SMEM) {
        launch_d64_smem_impl<GRP_STATIC, 4, 1>(q, k, v, sink_key, cu_q, cu_k, out, lse,
                                               batch, total_q, hq, hkv, max_q, lk_pad);
    } else {
        launch_d64_smem_impl<GRP_STATIC, 4, 0>(q, k, v, sink_key, cu_q, cu_k, out, lse,
                                               batch, total_q, hq, hkv, max_q, lk_pad);
    }
}

template <int GRP_STATIC>
static void launch_d128_impl(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key, const int* cu_q, const int* cu_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_q)
{
    constexpr int SMEM_BYTES = (3 * 64 + 4 * 64 + 8) * 128 * 2; // 114 KB
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(kernel_d128_3wg<GRP_STATIC>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        cudaFuncSetAttribute(kernel_d128_3wg<GRP_STATIC>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    int grp = hq / hkv;
    int nblk = (max_q * grp + 191) / 192;
    if (nblk < 1) nblk = 1;
    dim3 grid(hkv, batch * nblk);
    kernel_d128_3wg<GRP_STATIC><<<grid, 384, SMEM_BYTES>>>(
        q, k, v, sink_key, cu_q, cu_k, out, lse, total_q, hq, hkv, grp, nblk);
}

template <int D, int GRP_STATIC>
static void launch_2wg_impl(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key, const int* cu_q, const int* cu_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int hq, int hkv, int max_q)
{
    constexpr int SMEM_BYTES = (2 * 64 + 4 * 64 + 8) * D * 2;
    static bool cfg = false;
    if (!cfg) {
        cudaFuncSetAttribute(kernel_fa3_2wg<D, GRP_STATIC>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        cudaFuncSetAttribute(kernel_fa3_2wg<D, GRP_STATIC>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cfg = true;
    }
    int grp = hq / hkv;
    int nblk = (max_q * grp + 127) / 128;
    if (nblk < 1) nblk = 1;
    dim3 grid(hkv, batch * nblk);
    kernel_fa3_2wg<D, GRP_STATIC><<<grid, 256, SMEM_BYTES>>>(
        q, k, v, sink_key, cu_q, cu_k, out, lse, total_q, hq, hkv, grp, nblk);
}

} // namespace sink_fa3

extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* sink_key, const int* cu_seqlens_q, const int* cu_seqlens_k,
    __nv_bfloat16* out, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d,
    int max_seqlen_q, int max_seqlen_k)
{
    if (total_q <= 0 || batch <= 0) return;
    const bool is_g6 = (hq == hkv * 6);
    if (d == 64) {
        if (max_seqlen_k <= 256) {
            if (is_g6) sink_fa3::launch_d64_short<6>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q, max_seqlen_k);
            else       sink_fa3::launch_d64_short<0>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q, max_seqlen_k);
        } else {
            if (is_g6) sink_fa3::launch_2wg_impl<64, 6>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
            else       sink_fa3::launch_2wg_impl<64, 0>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        }
    } else if (d == 128) {
        if (is_g6) sink_fa3::launch_d128_impl<6>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        else       sink_fa3::launch_d128_impl<0>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    } else {
        if (is_g6) sink_fa3::launch_2wg_impl<256, 6>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
        else       sink_fa3::launch_2wg_impl<256, 0>(q, k, v, sink_key, cu_seqlens_q, cu_seqlens_k, out, lse, batch, total_q, hq, hkv, max_seqlen_q);
    }
}
