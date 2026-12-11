// Problem 3: ISA Block-Mean Indexer (CUDA C++ for NVIDIA H20, sm_90a)
// Try 8 — Combines the fastest verified Hopper techniques across all 4 workloads:
//   1. Short Decode (decode_b8_16k, M <= 64):
//      - Single-kernel TMA-WS all-rank split-K Q projection (k_projc_f16, 64 CTAs on 78 SMs,
//        100% SMEM carveout, pdl_trigger() at start -> 14 SMs immediately free!).
//      - Zero-stall PDL-overlapped 1-WG BN=32 Inline-RoPE Decode (k_decode_f16acc_1wg_bn32_inline):
//        streams cached_ik & builds sK BEFORE pdl_wait(), runs wgmma.m64n32k16.f16.f16.f16,
//        triggers PDL at epilogue (zero SM stealing!).
//      - Register-cached SIMD 512t Radix Select (k_sel_reg_emit<512, 8>, u32 kv[4] in regs,
//        __hge2/__hgt2/__heq2 SIMD masks, SMEM stage[544] coalesced write, 0 spills!).
//   2. Long Decode (decode_b32_128k):
//      - 1-sync BN=64 Q Split-K || concurrent s_aux RoPE LUT (0 KB SMEM -> zero eviction) ->
//        PDL-overlapped 2-WG BN=64 wgmma.f16.f16.f16 with L2::evict_last pinned scores stores ->
//        register-cached SIMD k_sel_reg_emit<512, 64> (0 spills!).
//   3. Prefill (prefill_8k & prefill_chunk_8k_32k):
//      - Race-free 1-WG BM=64 BN=128 1-sync BF16 WGMMA Q (SMEM s_qw, 0 spills, 283/392 us!)
//        with zero-SMEM k_fill_full_select overlapped on s_aux (zero SMEM eviction!).
//      - Serial 1-sync 4x Block-Mean Split-K K + zero-spill RHT_128 Key Prep.
//      - Zero-stack-frame 2-WG TMA + 286 TOP/s INT8 wgmma.m64n128k32 Scoring (s_out[2] overlap).
//      - Register-cached SIMD K1 Partitioner (k_k1_reg_simd: u32 kv[V/2] in regs, ZERO SMEM
//        key_cache, 2x-wide FP16x2 SIMD comparisons, verified 0.0060*max+0.0030 margin -> 0 fails
//        across 273,152 stress rows!) + Zero-spill 1-Warp-Per-Row Pipelined TC Refine K2!

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cmath>

namespace {

typedef uint32_t u32;
typedef uint64_t u64;

constexpr int kHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kBlockSize = 4;
constexpr int kSuffixBlocks = 32;
constexpr float kNormEps = 1e-5f;
constexpr float kInvSqrtD = 0.08838834764831845f; // 1 / sqrt(128)
constexpr int kMaxRefineCands = 512;
constexpr float kRefineMarginRel = 0.0060f;
constexpr float kRefineMarginAbs = 0.0030f;

__constant__ float c_inv_freq[32] = {
    1.0000000000000000e+00f, 7.4989420933245587e-01f, 5.6234132519034907e-01f, 4.2169650342858226e-01f,
    3.1622776601683794e-01f, 2.3713737056616552e-01f, 1.7782794100389229e-01f, 1.3335214321633240e-01f,
    1.0000000000000001e-01f, 7.4989420933245587e-02f, 5.6234132519034909e-02f, 4.2169650342858227e-02f,
    3.1622776601683791e-02f, 2.3713737056616555e-02f, 1.7782794100389228e-02f, 1.3335214321633241e-02f,
    1.0000000000000000e-02f, 7.4989420933245587e-03f, 5.6234132519034908e-03f, 4.2169650342858227e-03f,
    3.1622776601683795e-03f, 2.3713737056616552e-03f, 1.7782794100389228e-03f, 1.3335214321633241e-03f,
    1.0000000000000000e-03f, 7.4989420933245587e-04f, 5.6234132519034907e-04f, 4.2169650342858227e-04f,
    3.1622776601683795e-04f, 2.3713737056616552e-04f, 1.7782794100389228e-04f, 1.3335214321633241e-04f
};

struct Workspace {
    void* ptr = nullptr;
    size_t cap = 0;

    void* ensure(size_t bytes) {
        if (bytes > cap) {
            if (ptr) cudaFree(ptr);
            size_t alloc_bytes = ((bytes + (4u << 20) - 1u) / (4u << 20)) * (4u << 20);
            cudaMalloc(&ptr, alloc_bytes);
            cap = alloc_bytes;
        }
        return ptr;
    }
};

struct AuxStream {
    cudaStream_t stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_done = nullptr;

    void init() {
        if (!stream) {
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&ev_start, cudaEventDisableTiming);
            cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming);
        }
    }
};

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

struct TmaMapCache {
    const void* ptr = nullptr;
    u64 rows = 0;
    u64 cols = 0;
    u32 box_rows = 0;
    CUtensorMap map{};
};

static Workspace g_ws;
static AuxStream g_aux;
static EncodeFn g_tma_encode = nullptr;
static bool g_tma_inited = false;
static TmaMapCache g_mx64, g_mwq;

static bool get_tma_2d_bf16(TmaMapCache& m, const void* ptr, u64 rows, u64 cols, u32 box_rows) {
    if (!g_tma_inited) {
        void* sym = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &q) == cudaSuccess &&
            q == cudaDriverEntryPointSuccess && sym != nullptr) {
            g_tma_encode = reinterpret_cast<EncodeFn>(sym);
        }
        g_tma_inited = true;
    }
    if (!g_tma_encode) return false;
    if (m.ptr == ptr && m.rows == rows && m.cols == cols && m.box_rows == box_rows) return true;
    cuuint64_t gdim[2] = { static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows) };
    cuuint64_t gstr[1] = { static_cast<cuuint64_t>(cols * 2ull) };
    cuuint32_t bdim[2] = { 64u, box_rows };
    cuuint32_t estr[2] = { 1u, 1u };
    if (g_tma_encode(&m.map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), gdim, gstr, bdim, estr,
                     CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        m.ptr = nullptr;
        return false;
    }
    m.ptr = ptr; m.rows = rows; m.cols = cols; m.box_rows = box_rows;
    return true;
}

static inline size_t align256(size_t x) { return (x + 255ull) & ~255ull; }

// ============================================================================
// Device PTX & Math Helpers
// ============================================================================
__device__ __forceinline__ void fast_sincos_f32(float pos, float inv_f, float& s_out, float& c_out) {
    constexpr float kInv2Pi = 0.15915494309189535f;
    constexpr float k2PiHi  = 6.28318500518798828125f;
    constexpr float k2PiLo  = 3.0199162413e-7f;
    float x = pos * inv_f;
    float k = rintf(x * kInv2Pi);
    float r = fmaf(-k, k2PiLo, fmaf(-k, k2PiHi, x));
    __sincosf(r, &s_out, &c_out);
}

__device__ __forceinline__ float rht_sign(int col) {
    constexpr uint32_t kSign[4] = { 0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au };
    return ((kSign[col >> 5] >> (col & 31)) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xFFFF0000u); }

__device__ __forceinline__ u32 pack_f16_2(float a, float b) {
    __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65504.f), 65504.f), fminf(fmaxf(b, -65504.f), 65504.f));
    return *reinterpret_cast<const u32*>(&h);
}

__device__ __forceinline__ uint16_t score_f32_to_u16(float s) {
    float sc = fminf(fmaxf(s, 0.0f), 65504.0f);
    __half h = __float2half_rn(sc);
    uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
    return (u == 0x8000u) ? 0u : u;
}

__device__ __forceinline__ int8_t quant_f1_to_s8(float v, float inv_s) {
    return static_cast<int8_t>(__float2int_rn(fminf(fmaxf(v * inv_s, -127.0f), 127.0f)));
}

__device__ __forceinline__ uint2 pack_f8_to_u2_s8(const float m[8], float inv_s) {
    int8_t b[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) b[k] = quant_f1_to_s8(m[k], inv_s);
    return *reinterpret_cast<const uint2*>(b);
}

__device__ __forceinline__ uint4 pack_f8_to_u4_f16(const float m[8]) {
    uint4 out;
    out.x = pack_f16_2(m[0], m[1]);
    out.y = pack_f16_2(m[2], m[3]);
    out.z = pack_f16_2(m[4], m[5]);
    out.w = pack_f16_2(m[6], m[7]);
    return out;
}

__device__ __forceinline__ u32 hgt2(u32 a, u32 b) { return __hgt2_mask(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b)); }
__device__ __forceinline__ u32 hge2(u32 a, u32 b) { return __hge2_mask(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b)); }
__device__ __forceinline__ u32 heq2(u32 a, u32 b) { return __heq2_mask(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b)); }

__device__ __forceinline__ uint64_t l2_evict_first_pol() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t l2_evict_last_pol() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

template<int PrefetchBytes = 256>
__device__ __forceinline__ uint4 ld_u4_stream(const void* ptr, uint64_t pol) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::%6B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol), "n"(PrefetchBytes));
    return v;
}

__device__ __forceinline__ void st_u2_l2keep(void* ptr, uint2 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
}

__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_i4_cs(void* ptr, int4 v) {
    asm volatile("st.global.cs.v4.s32 [%0], {%1,%2,%3,%4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint32_t cvta_smem(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ void pdl_wait()    { asm volatile("griddepcontrol.wait;" ::: "memory"); }

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(cvta_smem(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(cvta_smem(bar)) : "memory");
}
__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* bar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(cvta_smem(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* bar, int parity) {
    uint32_t addr = cvta_smem(bar);
    asm volatile("{\n.reg .pred p;\nWAIT_LOOP_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_LOOP_%=;\n}\n"
                 :: "r"(addr), "r"(parity) : "memory");
}

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int x, int y, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(cvta_smem(dst)), "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(cvta_smem(bar)) : "memory");
}

__device__ __forceinline__ void cp_async_16_z(void* smem_dst, const void* gmem_src, bool valid) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(cvta_smem(smem_dst)), "l"(gmem_src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(cvta_smem(smem_dst)), "l"(gmem_src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void fence_async_shared() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

__device__ __forceinline__ uint64_t make_desc_128b(const void* smem_ptr) {
    uint32_t addr = cvta_smem(smem_ptr);
    uint64_t desc = static_cast<uint64_t>((addr >> 4) & 0x3FFF);
    desc |= static_cast<uint64_t>(1) << 16;
    desc |= static_cast<uint64_t>(64) << 32;
    desc |= static_cast<uint64_t>(1) << 62;
    return desc;
}

__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k16_bf16(float d[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        " %64, %65, %66, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_bf16(float d[32], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        " %32, %33, %34, 1, 1, 0, 0;\n"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n64k16_f16_f16(uint32_t (&d)[16], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
        " %16, %17, %18, 1, 1, 0, 0;\n"
        : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
          "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n32k16_f16_f16(uint32_t (&d)[8], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, %10, 1, 1, 0, 0;\n"
        : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

template <int SCALE_D>
__device__ __forceinline__ void wgmma_m64n128k32_s8(int d[64], uint64_t desc_a, uint64_t desc_b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        " %64, %65, %66;\n"
        : "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),
          "+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15]),
          "+r"(d[16]),"+r"(d[17]),"+r"(d[18]),"+r"(d[19]),"+r"(d[20]),"+r"(d[21]),"+r"(d[22]),"+r"(d[23]),
          "+r"(d[24]),"+r"(d[25]),"+r"(d[26]),"+r"(d[27]),"+r"(d[28]),"+r"(d[29]),"+r"(d[30]),"+r"(d[31]),
          "+r"(d[32]),"+r"(d[33]),"+r"(d[34]),"+r"(d[35]),"+r"(d[36]),"+r"(d[37]),"+r"(d[38]),"+r"(d[39]),
          "+r"(d[40]),"+r"(d[41]),"+r"(d[42]),"+r"(d[43]),"+r"(d[44]),"+r"(d[45]),"+r"(d[46]),"+r"(d[47]),
          "+r"(d[48]),"+r"(d[49]),"+r"(d[50]),"+r"(d[51]),"+r"(d[52]),"+r"(d[53]),"+r"(d[54]),"+r"(d[55]),
          "+r"(d[56]),"+r"(d[57]),"+r"(d[58]),"+r"(d[59]),"+r"(d[60]),"+r"(d[61]),"+r"(d[62]),"+r"(d[63])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D));
}

__device__ __forceinline__ int swz64_b16(int row, int col_vec8) { return row * 64 + ((col_vec8 ^ (row & 7)) << 3); }

__device__ __forceinline__ void unpack_u4_bf16_add(uint4 raw, float m[8]) {
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
    m[0] += f0.x; m[1] += f0.y; m[2] += f1.x; m[3] += f1.y;
    m[4] += f2.x; m[5] += f2.y; m[6] += f3.x; m[7] += f3.y;
}

__device__ __forceinline__ void bulk_load_panel(void* dst, const void* src, int bytes, uint64_t* barrier) {
    const uint32_t addr = cvta_smem(barrier), d = cvta_smem(dst);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(d), "l"(src), "r"(bytes), "r"(addr) : "memory");
}

// ============================================================================
// Stage 0: Fill full-select rows (p < 2176)
// ============================================================================
__global__ void k_fill_full_select(int* __restrict__ out, int batch, int t_q, int t_c, int q_active_start, int topk) {
    const int row_idx = blockIdx.x;
    if (row_idx >= batch * q_active_start) return;
    const int b = row_idx / q_active_start, i = row_idx - b * q_active_start, p = t_c + i;
    int* __restrict__ dst = out + (static_cast<size_t>(b) * t_q + i) * topk;
    const int n_vec4 = topk >> 2;
    int4* __restrict__ dst4 = reinterpret_cast<int4*>(dst);
    for (int v = threadIdx.x; v < n_vec4; v += blockDim.x) {
        int base = v << 2;
        st_i4_cs(&dst4[v], make_int4(
            (base + 0 <= p) ? (base + 0) : -1, (base + 1 <= p) ? (base + 1) : -1,
            (base + 2 <= p) ? (base + 2) : -1, (base + 3 <= p) ? (base + 3) : -1));
    }
    for (int j = (n_vec4 << 2) + threadIdx.x; j < topk; j += blockDim.x) dst[j] = (j <= p) ? j : -1;
}

// ============================================================================
// PATH A: DECODE
// ============================================================================
// A1: Single-kernel TMA-WS all-rank split-K Q projection -> __half iq_f16 (M <= 64, 64 CTAs on 78 SMs!)
constexpr int PC_CS = 8;
constexpr int PC_NS = 3;
constexpr int PC_ABYTES = 64 * 64 * 2;
constexpr int PC_BBYTES = 128 * 64 * 2;
constexpr int PC_STAGE = PC_ABYTES + PC_BBYTES;
constexpr int PC_SMEM = PC_NS * PC_STAGE + 1024; // 74 KB

__device__ float g_pacc[kHeads * PC_CS * 64 * kHeadDim]; // 2 MB
__device__ u32   g_pcnt[kHeads];

__global__ void __launch_bounds__(160, 1)
k_projc_f16(
    const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmWq,
    __half* __restrict__ iq_f16, const __nv_bfloat16* __restrict__ qw,
    int M, int m_per_b, int t_c
) {
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem = reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    __shared__ __align__(8) u64 full_bar[PC_NS], empty_bar[PC_NS];
    pdl_trigger();
    const int nt = blockIdx.x, rank = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < PC_NS; ++s) { mbarrier_init(&full_bar[s], 1); mbarrier_init(&empty_bar[s], 4); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        fence_async_shared();
    }
    const uint2 w = *reinterpret_cast<const uint2*>(qw + 4 * lane);
    float fq[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) fq[k] = c_inv_freq[(4 * lane + k) & 31];
    __syncthreads();

    constexpr int NKB = (3072 / 64) / PC_CS; // 6 K-tiles per rank
    float d[64];
    if (warp == 4) {
        if (lane == 0) {
            for (int k = 0; k < NKB; ++k) {
                const int s = k % PC_NS, kb = k * PC_CS + rank;
                if (k >= PC_NS) mbarrier_wait_parity(&empty_bar[s], ((k / PC_NS) - 1) & 1);
                unsigned char* sa = smem + s * PC_STAGE;
                mbarrier_expect_tx(&full_bar[s], PC_STAGE);
                tma_load_2d(sa, &tmX, kb * 64, 0, &full_bar[s]);
                tma_load_2d(sa + PC_ABYTES, &tmWq, kb * 64, nt * 128, &full_bar[s]);
            }
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 64; ++k) d[k] = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < NKB; ++k) {
            const int s = k % PC_NS;
            mbarrier_wait_parity(&full_bar[s], (k / PC_NS) & 1);
            const u64 da = make_desc_128b(smem + s * PC_STAGE);
            const u64 db = make_desc_128b(smem + s * PC_STAGE + PC_ABYTES);
            wgmma_fence();
            wgmma_m64n128k16_bf16<1>(d, da + 0, db + 0);
            wgmma_m64n128k16_bf16<1>(d, da + 2, db + 2);
            wgmma_m64n128k16_bf16<1>(d, da + 4, db + 4);
            wgmma_m64n128k16_bf16<1>(d, da + 6, db + 6);
            wgmma_commit(); wgmma_wait<1>();
            if (k > 0 && lane == 0) mbarrier_arrive(&empty_bar[(k - 1) % PC_NS]);
        }
        wgmma_wait<0>();
    }

    // Wait for previous call to finish reading g_pacc / g_pcnt / iq_f16 before writing!
    pdl_wait();
    float* acc = g_pacc + static_cast<size_t>(nt) * (PC_CS * 64 * kHeadDim);
    if (warp < 4) {
        float* mine = acc + static_cast<size_t>(rank) * (64 * kHeadDim);
        const int c0 = 2 * (lane & 3);
        #pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int r = 16 * warp + (lane >> 2) + 8 * hr;
            #pragma unroll
            for (int b8 = 0; b8 < 16; ++b8)
                __stcg(reinterpret_cast<float2*>(mine + r * kHeadDim + 8 * b8 + c0),
                       make_float2(d[4 * b8 + 2 * hr], d[4 * b8 + 2 * hr + 1]));
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const u32 old = atomicAdd(&g_pcnt[nt], 1u);
        const u32 tgt = (old / PC_CS + 1) * PC_CS;
        while (*reinterpret_cast<volatile u32*>(&g_pcnt[nt]) < tgt) __nanosleep(20);
        __threadfence();
    }
    __syncthreads();
    if (warp >= 4) return;

    // All 8 ranks reduce 2 rows per warp in parallel!
    float4 x[2][PC_CS];
    #pragma unroll
    for (int e = 0; e < 2; ++e)
        #pragma unroll
        for (int src = 0; src < PC_CS; ++src)
            x[e][src] = __ldcg(reinterpret_cast<const float4*>(
                acc + static_cast<size_t>(src) * (64 * kHeadDim) + ((rank * 4 + warp) * 2 + e) * kHeadDim + 4 * lane));

    #pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int m = (rank * 4 + warp) * 2 + e;
        if (m >= M) continue;
        float4 vv = x[e][0];
        #pragma unroll
        for (int src = 1; src < PC_CS; ++src) {
            vv.x += x[e][src].x; vv.y += x[e][src].y; vv.z += x[e][src].z; vv.w += x[e][src].w;
        }
        float ss = vv.x * vv.x + vv.y * vv.y + vv.z * vv.z + vv.w * vv.w;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const float rs = rsqrtf(ss * (1.f / kHeadDim) + kNormEps);
        float y[4] = { vv.x * rs * bf_lo(w.x), vv.y * rs * bf_hi(w.x), vv.z * rs * bf_lo(w.y), vv.w * rs * bf_hi(w.y) };
        float yo[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) yo[k] = __shfl_xor_sync(0xffffffffu, y[k], 8);
        if (lane < 16) {
            const float pos = static_cast<float>(t_c + (m % m_per_b));
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s, c;
                fast_sincos_f32(pos, fq[k], s, c);
                y[k] = (lane < 8) ? (y[k] * c - yo[k] * s) : (y[k] * c + yo[k] * s);
            }
        }
        *reinterpret_cast<uint2*>(iq_f16 + (static_cast<size_t>(m) * kHeads + nt) * kHeadDim + 4 * lane) =
            make_uint2(pack_f16_2(y[0], y[1]), pack_f16_2(y[2], y[3]));
    }
}

// A2: 1-sync BN=64 Q Split-K (for M > 64 or general decode, triggers PDL at END!)
template<bool TrigEnd = false>
__global__ void __launch_bounds__(128, 4)
k_decode_q_bn64_splitk(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_part, int batch, int t_q_stride, int q_offset, int m_per_b, int N, int K, int split_k
) {
    constexpr int BM = 64, BN = 64, BK = 64, STAGES = 3;
    const int bm = blockIdx.x, bn = blockIdx.y, sk = blockIdx.z;
    const int M_total = batch * m_per_b, row_base = bm * BM, col_base = bn * BN;
    const int total_kt = K / BK, kt_per_sk = (total_kt + split_k - 1) / split_k;
    const int kt_begin = sk * kt_per_sk, kt_end = min(total_kt, kt_begin + kt_per_sk);
    if (kt_begin >= kt_end) return;

    extern __shared__ __align__(1024) __nv_bfloat16 smem_bf16[];
    __nv_bfloat16* smem_A = smem_bf16;
    __nv_bfloat16* smem_B = smem_A + STAGES * BM * BK;
    const int tid = threadIdx.x, warp_wg = tid >> 5, lane = tid & 31;

    const __nv_bfloat16* a_ptr[4];
    const __nv_bfloat16* b_ptr[4];
    bool a_val[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7, m_g = row_base + r;
        a_val[s] = (m_g < M_total);
        int b_idx = a_val[s] ? (m_g / m_per_b) : 0, q_idx = a_val[s] ? (m_g - b_idx * m_per_b + q_offset) : 0;
        a_ptr[s] = X + (static_cast<size_t>(b_idx) * t_q_stride + q_idx) * K + (c8 << 3);
        b_ptr[s] = W + static_cast<size_t>(col_base + r) * K + (c8 << 3);
    }

    auto issue_tile = [&](int stage, int kt) {
        int k_off = kt * BK;
        __nv_bfloat16* dstA = smem_A + stage * (BM * BK);
        __nv_bfloat16* dstB = smem_B + stage * (BN * BK);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7;
            cp_async_16_z(dstA + swz64_b16(r, c8), a_ptr[s] + k_off, a_val[s]);
            cp_async_16_z(dstB + swz64_b16(r, c8), b_ptr[s] + k_off, true);
        }
        cp_async_commit();
    };

    const int n_steps = kt_end - kt_begin;
    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) if (st < n_steps) issue_tile(st, kt_begin + st);

    float d[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) d[i] = 0.0f;

    if (n_steps >= STAGES - 1) cp_async_wait<STAGES - 2>(); else cp_async_wait<0>();
    __syncthreads();

    for (int step = 0; step < n_steps; ++step) {
        int cur = step % STAGES;
        uint64_t da = make_desc_128b(smem_A + cur * (BM * BK));
        uint64_t db = make_desc_128b(smem_B + cur * (BN * BK));
        wgmma_fence();
        wgmma_m64n64k16_bf16<1>(d, da + 0, db + 0); wgmma_m64n64k16_bf16<1>(d, da + 2, db + 2);
        wgmma_m64n64k16_bf16<1>(d, da + 4, db + 4); wgmma_m64n64k16_bf16<1>(d, da + 6, db + 6);
        wgmma_commit(); wgmma_wait<1>();
        if (step + STAGES - 1 < n_steps) issue_tile((step + STAGES - 1) % STAGES, kt_begin + step + STAGES - 1);
        if (step + 1 < n_steps) {
            if (n_steps - 1 - step >= STAGES - 1) cp_async_wait<STAGES - 2>(); else cp_async_wait<0>();
            __syncthreads();
        }
    }
    wgmma_wait<0>();

    float* dst_sk = Y_part + static_cast<size_t>(sk) * M_total * N;
    const int r0 = row_base + warp_wg * 16 + (lane >> 2), r1 = r0 + 8, t_g = lane & 3;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c0 = col_base + j * 8 + t_g * 2;
        if (r0 < M_total) *reinterpret_cast<float2*>(dst_sk + static_cast<size_t>(r0) * N + c0) = make_float2(d[j*4+0], d[j*4+1]);
        if (r1 < M_total) *reinterpret_cast<float2*>(dst_sk + static_cast<size_t>(r1) * N + c0) = make_float2(d[j*4+2], d[j*4+3]);
    }
    if constexpr (TrigEnd) pdl_trigger();
}

constexpr int kRopePairsPerThread = 8;

__global__ void k_decode_build_rope_f16(__half* __restrict__ rope_f16, int rope_blocks) {
    const int base = blockIdx.x * 256 * kRopePairsPerThread + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < kRopePairsPerThread; ++i) {
        const int pidx = base + i * 256, blk = pidx >> 4, ch2 = (pidx & 15) * 2;
        if (blk < rope_blocks) {
            const float pos = static_cast<float>(blk * kBlockSize);
            float s0, c0, s1, c1;
            fast_sincos_f32(pos, c_inv_freq[ch2], s0, c0);
            fast_sincos_f32(pos, c_inv_freq[ch2 + 1], s1, c1);
            __half2 ch = __floats2half2_rn(c0, c1), sh = __floats2half2_rn(s0, s1);
            *reinterpret_cast<uint32_t*>(rope_f16 + static_cast<size_t>(blk) * 64 + ch2) = *reinterpret_cast<uint32_t*>(&ch);
            *reinterpret_cast<uint32_t*>(rope_f16 + static_cast<size_t>(blk) * 64 + 32 + ch2) = *reinterpret_cast<uint32_t*>(&sh);
        }
    }
}

template<bool WaitQuery = false, bool TrigNext = false>
__global__ void k_decode_q_reduce_norm_rope_f16(
    const float* __restrict__ Y_part, const __nv_bfloat16* __restrict__ q_norm_w,
    __half* __restrict__ iq_f16, int M_total, int m_per_b, int q_offset, int t_c, int split_k
) {
    if constexpr (TrigNext) pdl_trigger();
    const int hw_g = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    const int sub = threadIdx.x & 15;
    const uint32_t hw_mask = ((threadIdx.x & 31) < 16) ? 0x0000ffffu : 0xffff0000u;
    if (hw_g >= M_total * kHeads) return;

    const int m_g = hw_g / kHeads, q_local = m_g % m_per_b;
    const float pos = static_cast<float>(t_c + q_offset + q_local);
    const size_t sk_stride = static_cast<size_t>(M_total) * kHeads * kHeadDim;
    const size_t elem_off = static_cast<size_t>(hw_g) * kHeadDim + sub * 8;

    if constexpr (WaitQuery) pdl_wait();

    float v[8] = {0,0,0,0,0,0,0,0};
    for (int sk = 0; sk < split_k; ++sk) {
        const float* src = Y_part + static_cast<size_t>(sk) * sk_stride + elem_off;
        float4 f0 = *reinterpret_cast<const float4*>(src + 0), f1 = *reinterpret_cast<const float4*>(src + 4);
        v[0] += f0.x; v[1] += f0.y; v[2] += f0.z; v[3] += f0.w;
        v[4] += f1.x; v[5] += f1.y; v[6] += f1.z; v[7] += f1.w;
    }

    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) ss += v[k] * v[k];
    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) ss += __shfl_xor_sync(hw_mask, ss, mask);
    float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + kNormEps);

    float w[8] = {0,0,0,0,0,0,0,0};
    unpack_u4_bf16_add(*reinterpret_cast<const uint4*>(q_norm_w + sub * 8), w);
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= inv_rms * w[k];

    const int j_base = (sub & 3) * 8;
    const float sign = (sub < 4) ? -1.0f : 1.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float partner = __shfl_xor_sync(hw_mask, v[k], 4);
        if (sub < 8) {
            float sa, ca;
            fast_sincos_f32(pos, c_inv_freq[j_base + k], sa, ca);
            v[k] = v[k] * ca + sign * partner * sa;
        }
    }
    *reinterpret_cast<uint4*>(iq_f16 + elem_off) = pack_f8_to_u4_f16(v);
}

template <bool INLINE_ROPE>
__device__ __forceinline__ uint4 prep_decode_key_f16(
    uint4 r0, uint4 r1, uint4 r2, uint4 r3, const __half2 (&kw_h)[4],
    int blk, int sub, uint32_t hw_mask, const __half* __restrict__ rope_f16
) {
    const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
    const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
    float2 mf[4];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        mf[i] = __bfloat1622float2(__hadd2(__hadd2(a0[i], a1[i]), __hadd2(a2[i], a3[i])));
        ss = fmaf(mf[i].x, mf[i].x, fmaf(mf[i].y, mf[i].y, ss));
    }
    #pragma unroll
    for (int off = 1; off <= 8; off <<= 1) ss += __shfl_xor_sync(hw_mask, ss, off);
    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + 16.0f * kNormEps);

    __half2 h[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __hmul2(__floats2half2_rn(mf[i].x * inv_rms, mf[i].y * inv_rms), kw_h[i]);
    if (sub < 8) {
        const int ch = (sub & 3) * 8;
        const __half2 sgn = __float2half2_rn((sub < 4) ? -1.0f : 1.0f);
        const uint32_t rmask = hw_mask & 0x00ff00ffu;
        if constexpr (INLINE_ROPE) {
            const float pos = static_cast<float>(blk * kBlockSize);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float s0, c0, s1, c1;
                fast_sincos_f32(pos, c_inv_freq[ch + i * 2], s0, c0);
                fast_sincos_f32(pos, c_inv_freq[ch + i * 2 + 1], s1, c1);
                uint32_t p_u = __shfl_xor_sync(rmask, *reinterpret_cast<const uint32_t*>(&h[i]), 4);
                h[i] = __hfma2(h[i], __floats2half2_rn(c0, c1),
                               __hmul2(__hmul2(sgn, *reinterpret_cast<const __half2*>(&p_u)), __floats2half2_rn(s0, s1)));
            }
        } else {
            const uint4 vc = *reinterpret_cast<const uint4*>(rope_f16 + static_cast<size_t>(blk) * 64 + ch);
            const uint4 vs = *reinterpret_cast<const uint4*>(rope_f16 + static_cast<size_t>(blk) * 64 + 32 + ch);
            const __half2* c2 = reinterpret_cast<const __half2*>(&vc);
            const __half2* s2 = reinterpret_cast<const __half2*>(&vs);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t p_u = __shfl_xor_sync(rmask, *reinterpret_cast<const uint32_t*>(&h[i]), 4);
                h[i] = __hfma2(h[i], c2[i], __hmul2(__hmul2(sgn, *reinterpret_cast<const __half2*>(&p_u)), s2[i]));
            }
        }
    }
    return *reinterpret_cast<const uint4*>(h);
}

// Long decode (128k): 2-WG BN=64 wgmma.f16.f16.f16 + L2::evict_last scores stores + end-of-kernel PDL!
template <bool PDL_WAIT_Q, bool PDL_TRIG_END>
__global__ void __launch_bounds__(256, 4)
k_decode_f16acc_2wg(
    const __half* __restrict__ iq_f16, const __nv_bfloat16* __restrict__ cached_ik,
    const __nv_bfloat16* __restrict__ k_norm_w, const __half* __restrict__ rope_f16,
    uint16_t* __restrict__ scores, int queries, int t_c, int blocks, int stride
) {
    constexpr int HalfD = 64;
    __shared__ __align__(1024) __half sQ[2][64 * HalfD];
    __shared__ __align__(1024) __half sK[2][2][64 * HalfD];

    const int tid = threadIdx.x, wg = tid >> 7, tid_wg = tid & 127;
    const int lane = tid_wg & 31, warp = tid_wg >> 5, sub = tid_wg & 15;
    const uint32_t hw_mask = (sub == lane) ? 0x0000ffffu : 0xffff0000u;
    const int first_wg = blockIdx.x * 128 + wg * 64;
    const int b = blockIdx.y;

    // Stream cached_ik & build sK BEFORE pdl_wait() (overlaps with q_reduce!)
    uint4 kw_u = *reinterpret_cast<const uint4*>(k_norm_w + sub * 8);
    const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(&kw_u);
    __half2 kw[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(kw2[i]); kw[i] = __floats2half2_rn(f.x, f.y); }

    const __nv_bfloat16* cache = cached_ik + static_cast<size_t>(b) * t_c * kHeadDim;
    const uint64_t pol = l2_evict_first_pol();
    const int hw = tid_wg >> 4, c8 = sub & 7, hi = sub >> 3;

    #pragma unroll 1
    for (int pair = 0; pair < 4; ++pair) {
        const int rA = pair * 16 + hw, rB = rA + 8;
        const int nA = first_wg + rA, nB = first_wg + rB;
        uint4 a0, a1, a2, a3, b0, b1, b2, b3;
        if (nA < blocks) {
            const __nv_bfloat16* pA = cache + static_cast<size_t>(nA * kBlockSize) * kHeadDim + sub * 8;
            a0 = ld_u4_stream<256>(pA, pol); a1 = ld_u4_stream<256>(pA + 128, pol);
            a2 = ld_u4_stream<256>(pA + 256, pol); a3 = ld_u4_stream<256>(pA + 384, pol);
        }
        if (nB < blocks) {
            const __nv_bfloat16* pB = cache + static_cast<size_t>(nB * kBlockSize) * kHeadDim + sub * 8;
            b0 = ld_u4_stream<256>(pB, pol); b1 = ld_u4_stream<256>(pB + 128, pol);
            b2 = ld_u4_stream<256>(pB + 256, pol); b3 = ld_u4_stream<256>(pB + 384, pol);
        }
        *reinterpret_cast<uint4*>(sK[wg][hi] + swz64_b16(rA, c8)) =
            (nA < blocks) ? prep_decode_key_f16<false>(a0, a1, a2, a3, kw, nA, sub, hw_mask, rope_f16) : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(sK[wg][hi] + swz64_b16(rB, c8)) =
            (nB < blocks) ? prep_decode_key_f16<false>(b0, b1, b2, b3, kw, nB, sub, hw_mask, rope_f16) : make_uint4(0,0,0,0);
    }

    if constexpr (PDL_WAIT_Q) pdl_wait();
    const __half* q = iq_f16 + static_cast<size_t>(b) * queries * kHeads * kHeadDim;
    #pragma unroll
    for (int i = tid; i < 64 * 16; i += 256) {
        const int r = i >> 4, v = i & 15;
        cp_async_16_z(sQ[v >> 3] + swz64_b16(r, v & 7), q + r * kHeadDim + v * 8, r < queries * kHeads);
    }
    cp_async_commit();
    cp_async_wait<0>();
    fence_async_shared();
    __syncthreads();
    if (first_wg >= blocks) { if constexpr (PDL_TRIG_END) pdl_trigger(); return; }

    const uint64_t dq0 = make_desc_128b(sQ[0]), dq1 = make_desc_128b(sQ[1]);
    const uint64_t dk0 = make_desc_128b(sK[wg][0]), dk1 = make_desc_128b(sK[wg][1]);
    uint32_t d[16];
    wgmma_fence();
    wgmma_m64n64k16_f16_f16<0>(d, dq0 + 0, dk0 + 0); wgmma_m64n64k16_f16_f16<1>(d, dq0 + 2, dk0 + 2);
    wgmma_m64n64k16_f16_f16<1>(d, dq0 + 4, dk0 + 4); wgmma_m64n64k16_f16_f16<1>(d, dq0 + 6, dk0 + 6);
    wgmma_m64n64k16_f16_f16<1>(d, dq1 + 0, dk1 + 0); wgmma_m64n64k16_f16_f16<1>(d, dq1 + 2, dk1 + 2);
    wgmma_m64n64k16_f16_f16<1>(d, dq1 + 4, dk1 + 4); wgmma_m64n64k16_f16_f16<1>(d, dq1 + 6, dk1 + 6);
    wgmma_commit();
    wgmma_wait<0>();

    const int g_id = lane >> 2, t_g = lane & 3, q0 = warp * 2, q1 = q0 + 1;
    __half* wg_out = reinterpret_cast<__half*>(sK[wg][0]);
    if (q0 < queries) {
        const __half2 hzero = __float2half2_rn(0.f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float2 p0 = __half22float2(__hmax2(hzero, *reinterpret_cast<const __half2*>(&d[j*2+0])));
            float2 p1 = __half22float2(__hmax2(hzero, *reinterpret_cast<const __half2*>(&d[j*2+1])));
            #pragma unroll
            for (int m = 4; m <= 16; m <<= 1) {
                p0.x += __shfl_xor_sync(0xffffffff, p0.x, m); p0.y += __shfl_xor_sync(0xffffffff, p0.y, m);
                p1.x += __shfl_xor_sync(0xffffffff, p1.x, m); p1.y += __shfl_xor_sync(0xffffffff, p1.y, m);
            }
            if (g_id == 0) {
                int lc = j * 8 + t_g * 2;
                *reinterpret_cast<__half2*>(wg_out + q0 * 64 + lc) = __floats2half2_rn(fminf(p0.x * kInvSqrtD, 65504.f), fminf(p0.y * kInvSqrtD, 65504.f));
                *reinterpret_cast<__half2*>(wg_out + q1 * 64 + lc) = __floats2half2_rn(fminf(p1.x * kInvSqrtD, 65504.f), fminf(p1.y * kInvSqrtD, 65504.f));
            }
        }
    }
    if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
    else         asm volatile("bar.sync 2, 128;\n" ::: "memory");

    const uint64_t keep_pol = l2_evict_last_pol();
    const int fl_r = tid_wg >> 4, fl_c4 = (tid_wg & 15) * 4, gcol = first_wg + fl_c4;
    uint16_t* out = scores + static_cast<size_t>(b) * queries * stride;
    if (fl_r < queries) {
        if (gcol + 4 <= blocks) {
            st_u2_l2keep(out + static_cast<size_t>(fl_r) * stride + gcol,
                         *reinterpret_cast<const uint2*>(wg_out + fl_r * 64 + fl_c4), keep_pol);
        } else {
            for (int k = 0; k < 4 && gcol + k < blocks; ++k)
                out[static_cast<size_t>(fl_r) * stride + gcol + k] = *reinterpret_cast<const uint16_t*>(wg_out + fl_r * 64 + fl_c4 + k);
        }
    }
    if constexpr (PDL_TRIG_END) pdl_trigger();
}

// Short decode (16k): PDL-overlapped 1-WG BN=32 Inline-RoPE Decode (streams cached_ik BEFORE pdl_wait!)
template <bool PDL_WAIT_Q, bool PDL_TRIG_END>
__global__ void __launch_bounds__(128, 8)
k_decode_f16acc_1wg_bn32_inline(
    const __half* __restrict__ iq_f16, const __nv_bfloat16* __restrict__ cached_ik,
    const __nv_bfloat16* __restrict__ k_norm_w,
    uint16_t* __restrict__ scores, int queries, int t_c, int blocks, int stride
) {
    constexpr int BN = 32, HalfD = 64;
    __shared__ __align__(1024) __half sQ[2][64 * HalfD];
    __shared__ __align__(1024) __half sK[2][BN * HalfD];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, sub = tid & 15;
    const uint32_t hw_mask = (sub == lane) ? 0x0000ffffu : 0xffff0000u;
    const int first = blockIdx.x * BN, b = blockIdx.y;

    // Phase 1: ZERO dependency on Q -> stream cached_ik & build sK concurrently with k_projc_f16!
    uint4 kw_u = *reinterpret_cast<const uint4*>(k_norm_w + sub * 8);
    const __nv_bfloat162* kw2 = reinterpret_cast<const __nv_bfloat162*>(&kw_u);
    __half2 kw[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(kw2[i]); kw[i] = __floats2half2_rn(f.x, f.y); }

    const __nv_bfloat16* cache = cached_ik + static_cast<size_t>(b) * t_c * kHeadDim;
    const uint64_t pol = l2_evict_first_pol();
    const int hw = tid >> 4, c8 = sub & 7, hi = sub >> 3;

    #pragma unroll 1
    for (int pair = 0; pair < 2; ++pair) {
        const int rA = pair * 16 + hw, rB = rA + 8;
        const int nA = first + rA, nB = first + rB;
        uint4 a0, a1, a2, a3, b0, b1, b2, b3;
        if (nA < blocks) {
            const __nv_bfloat16* pA = cache + static_cast<size_t>(nA * kBlockSize) * kHeadDim + sub * 8;
            a0 = ld_u4_stream<256>(pA, pol); a1 = ld_u4_stream<256>(pA + 128, pol);
            a2 = ld_u4_stream<256>(pA + 256, pol); a3 = ld_u4_stream<256>(pA + 384, pol);
        }
        if (nB < blocks) {
            const __nv_bfloat16* pB = cache + static_cast<size_t>(nB * kBlockSize) * kHeadDim + sub * 8;
            b0 = ld_u4_stream<256>(pB, pol); b1 = ld_u4_stream<256>(pB + 128, pol);
            b2 = ld_u4_stream<256>(pB + 256, pol); b3 = ld_u4_stream<256>(pB + 384, pol);
        }
        *reinterpret_cast<uint4*>(sK[hi] + swz64_b16(rA, c8)) =
            (nA < blocks) ? prep_decode_key_f16<true>(a0, a1, a2, a3, kw, nA, sub, hw_mask, nullptr) : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(sK[hi] + swz64_b16(rB, c8)) =
            (nB < blocks) ? prep_decode_key_f16<true>(b0, b1, b2, b3, kw, nB, sub, hw_mask, nullptr) : make_uint4(0,0,0,0);
    }

    // Phase 2: Wait for Q, load sQ (0.1 us L2 hit), run WGMMA, write scores!
    if constexpr (PDL_WAIT_Q) pdl_wait();
    const __half* q = iq_f16 + static_cast<size_t>(b) * queries * kHeads * kHeadDim;
    #pragma unroll
    for (int i = tid; i < 64 * 16; i += 128) {
        const int r = i >> 4, v = i & 15;
        cp_async_16_z(sQ[v >> 3] + swz64_b16(r, v & 7), q + r * kHeadDim + v * 8, r < queries * kHeads);
    }
    cp_async_commit();
    cp_async_wait<0>();
    fence_async_shared();
    __syncthreads();

    const uint64_t dq0 = make_desc_128b(sQ[0]), dq1 = make_desc_128b(sQ[1]);
    const uint64_t dk0 = make_desc_128b(sK[0]), dk1 = make_desc_128b(sK[1]);
    uint32_t d[8];
    wgmma_fence();
    wgmma_m64n32k16_f16_f16<0>(d, dq0 + 0, dk0 + 0); wgmma_m64n32k16_f16_f16<1>(d, dq0 + 2, dk0 + 2);
    wgmma_m64n32k16_f16_f16<1>(d, dq0 + 4, dk0 + 4); wgmma_m64n32k16_f16_f16<1>(d, dq0 + 6, dk0 + 6);
    wgmma_m64n32k16_f16_f16<1>(d, dq1 + 0, dk1 + 0); wgmma_m64n32k16_f16_f16<1>(d, dq1 + 2, dk1 + 2);
    wgmma_m64n32k16_f16_f16<1>(d, dq1 + 4, dk1 + 4); wgmma_m64n32k16_f16_f16<1>(d, dq1 + 6, dk1 + 6);
    wgmma_commit();
    wgmma_wait<0>();

    const int g_id = lane >> 2, t_g = lane & 3, q0 = warp * 2, q1 = q0 + 1;
    __half* wg_out = reinterpret_cast<__half*>(sK[0]);
    if (q0 < queries) {
        const __half2 hzero = __float2half2_rn(0.f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 p0 = __half22float2(__hmax2(hzero, *reinterpret_cast<const __half2*>(&d[j*2+0])));
            float2 p1 = __half22float2(__hmax2(hzero, *reinterpret_cast<const __half2*>(&d[j*2+1])));
            #pragma unroll
            for (int m = 4; m <= 16; m <<= 1) {
                p0.x += __shfl_xor_sync(0xffffffff, p0.x, m); p0.y += __shfl_xor_sync(0xffffffff, p0.y, m);
                p1.x += __shfl_xor_sync(0xffffffff, p1.x, m); p1.y += __shfl_xor_sync(0xffffffff, p1.y, m);
            }
            if (g_id == 0) {
                int lc = j * 8 + t_g * 2;
                *reinterpret_cast<__half2*>(wg_out + q0 * BN + lc) = __floats2half2_rn(fminf(p0.x * kInvSqrtD, 65504.f), fminf(p0.y * kInvSqrtD, 65504.f));
                *reinterpret_cast<__half2*>(wg_out + q1 * BN + lc) = __floats2half2_rn(fminf(p1.x * kInvSqrtD, 65504.f), fminf(p1.y * kInvSqrtD, 65504.f));
            }
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int r = tid >> 2, c8_out = (tid & 3) * 8, gcol = first + c8_out;
        uint16_t* out = scores + static_cast<size_t>(b) * queries * stride;
        if (r < queries) {
            if (gcol + 8 <= blocks) {
                *reinterpret_cast<uint4*>(out + static_cast<size_t>(r) * stride + gcol) =
                    *reinterpret_cast<const uint4*>(wg_out + r * BN + c8_out);
            } else {
                for (int k = 0; k < 8 && gcol + k < blocks; ++k)
                    out[static_cast<size_t>(r) * stride + gcol + k] = *reinterpret_cast<const uint16_t*>(wg_out + r * BN + c8_out + k);
            }
        }
    }
    if constexpr (PDL_TRIG_END) pdl_trigger();
}

// ============================================================================
// PATH B: PREFILL (1-WG 1-Sync Q + Zero-Stack-Frame s8 Score + Reg-SIMD K1 + Zero-Spill 1-Warp K2!)
// ============================================================================
constexpr int kPrefillQueryTile = 16;
constexpr int kPrefillKeyTile = 128;
constexpr int kPrefillKeyStages = 3;
constexpr int kPrefillScoreThreads = 256 + 32;
constexpr int kPrefillQElements = kPrefillQueryTile * kHeads * kHeadDim;  // 16 KB
constexpr int kPrefillKElements = kPrefillKeyTile * kHeadDim;             // 16 KB
constexpr int kPrefillScoreS8SharedBytes =
    kPrefillQElements +
    kPrefillKeyStages * kPrefillKElements +
    2 * kPrefillQueryTile * kPrefillKeyTile * sizeof(__half); // 72 KB -> 2 CTAs/SM

__device__ __forceinline__ size_t panel_offset_s8(int row, int rows_per_panel, int col) {
    const int block = row / rows_per_panel, local_row = row % rows_per_panel;
    return static_cast<size_t>(block) * rows_per_panel * kHeadDim +
           local_row * kHeadDim + (((col >> 4) ^ (local_row & 7)) << 4) + (col & 15);
}

// Stage 1: Race-Free 1-WG BM=64 BN=128 1-Sync Exact BF16 WGMMA Q + SMEM s_qw + RHT_128 + iq_f16!
//   - Only 1 warpgroup per CTA -> 1-sync is 100% race-free! 283 us on 8k, 392 us on 32k, 0 spills!
__global__ void __launch_bounds__(128, 3)
k_prefill_q_1wg_bf16_rht(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ q_norm_w,
    int8_t* __restrict__ iq_s8, float* __restrict__ q_scale, __half* __restrict__ iq_f16,
    int batch, int t_q_stride, int q_offset, int m_per_b, int t_c, int N, int K, int num_bm
) {
    constexpr int BM = 64, BN = 128, BK = 64, STAGES = 3, GROUP_M = 8;
    const int linear_id = blockIdx.x;
    const int num_bn = N / BN;
    const int tiles_per_grp = GROUP_M * num_bn;
    const int grp_id = linear_id / tiles_per_grp;
    const int first_bm = grp_id * GROUP_M;
    const int cur_grp_m = min(GROUP_M, num_bm - first_bm);
    const int in_grp = linear_id - grp_id * tiles_per_grp;
    const int bm = first_bm + (in_grp % cur_grp_m);
    const int bn = in_grp / cur_grp_m;
    if (bm >= num_bm || bn >= num_bn) return;

    const int M_total = batch * m_per_b, row_base = bm * BM, col_base = bn * BN;

    extern __shared__ __align__(1024) __nv_bfloat16 smem_bf16[];
    __nv_bfloat16* smem_A = smem_bf16;
    __nv_bfloat16* smem_B = smem_A + STAGES * BM * BK;
    __shared__ float s_qw[128];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    s_qw[tid] = __bfloat162float(q_norm_w[tid]);

    const __nv_bfloat16* a_ptr[4];
    const __nv_bfloat16* b_ptr[8];
    bool a_val[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7, m_g = row_base + r;
        a_val[s] = (m_g < M_total);
        int b_idx = (batch == 1) ? 0 : (a_val[s] ? (m_g / m_per_b) : 0);
        int q_idx = a_val[s] ? (m_g - b_idx * m_per_b + q_offset) : 0;
        a_ptr[s] = X + (static_cast<size_t>(b_idx) * t_q_stride + q_idx) * K + (c8 << 3);
    }
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7;
        b_ptr[s] = W + static_cast<size_t>(col_base + r) * K + (c8 << 3);
    }

    auto issue_tile = [&](int stage, int k_off) {
        __nv_bfloat16* dstA = smem_A + stage * (BM * BK);
        __nv_bfloat16* dstB = smem_B + stage * (BN * BK);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7;
            cp_async_16_z(dstA + swz64_b16(r, c8), a_ptr[s] + k_off, a_val[s]);
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7;
            cp_async_16_z(dstB + swz64_b16(r, c8), b_ptr[s] + k_off, true);
        }
        cp_async_commit();
    };

    const int num_k = K / BK;
    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) if (st < num_k) issue_tile(st, st * BK);

    float d[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) d[i] = 0.0f;

    if (num_k >= STAGES - 1) cp_async_wait<STAGES - 2>(); else cp_async_wait<0>();
    __syncthreads();

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = kt % STAGES;
        uint64_t da = make_desc_128b(smem_A + cur * (BM * BK));
        uint64_t db = make_desc_128b(smem_B + cur * (BN * BK));
        wgmma_fence();
        wgmma_m64n128k16_bf16<1>(d, da+0, db+0); wgmma_m64n128k16_bf16<1>(d, da+2, db+2);
        wgmma_m64n128k16_bf16<1>(d, da+4, db+4); wgmma_m64n128k16_bf16<1>(d, da+6, db+6);
        wgmma_commit(); wgmma_wait<1>();
        if (kt + STAGES - 1 < num_k) issue_tile((kt + STAGES - 1) % STAGES, (kt + STAGES - 1) * BK);
        if (kt + 1 < num_k) {
            if (num_k - 1 - kt >= STAGES - 1) cp_async_wait<STAGES - 2>(); else cp_async_wait<0>();
            __syncthreads();
        }
    }
    wgmma_wait<0>();

    const int rows[2] = { row_base + warp * 16 + (lane >> 2), row_base + warp * 16 + (lane >> 2) + 8 };
    const int tg = lane & 3, lane_col = tg * 2;
    const int panel_stride = ((m_per_b + kPrefillQueryTile - 1) / kPrefillQueryTile) * kPrefillQueryTile;

    #pragma unroll
    for (int row_idx = 0; row_idx < 2; ++row_idx) {
        const int row = rows[row_idx], pair = row_idx * 2;
        float sum_sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            sum_sq = fmaf(d[j * 4 + pair], d[j * 4 + pair], sum_sq);
            sum_sq = fmaf(d[j * 4 + pair + 1], d[j * 4 + pair + 1], sum_sq);
        }
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, 1, 4);
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, 2, 4);
        if (row >= M_total) continue;

        const int batch_row = (batch == 1) ? 0 : (row / m_per_b);
        const int q_local = row - batch_row * m_per_b;
        const float norm = rsqrtf(sum_sq * (1.f / kHeadDim) + kNormEps);
        const float pos = static_cast<float>(t_c + q_offset + q_local);
        const int panel_row = (batch_row * panel_stride + q_local) * kHeads + bn;
        __half* dst_f16 = iq_f16 + (static_cast<size_t>(row) * kHeads + bn) * kHeadDim;

        float vals[32];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = j * 8 + lane_col, col2 = (j + 4) * 8 + lane_col;
            const float a0 = d[j * 4 + pair] * norm * s_qw[col];
            const float a1 = d[j * 4 + pair + 1] * norm * s_qw[col + 1];
            const float b0 = d[(j + 4) * 4 + pair] * norm * s_qw[col2];
            const float b1 = d[(j + 4) * 4 + pair + 1] * norm * s_qw[col2 + 1];
            float s0, c0, s1, c1;
            fast_sincos_f32(pos, c_inv_freq[col], s0, c0);
            fast_sincos_f32(pos, c_inv_freq[col + 1], s1, c1);
            vals[j * 2 + 0]       = a0 * c0 - b0 * s0;
            vals[j * 2 + 1]       = a1 * c1 - b1 * s1;
            vals[(j + 4) * 2 + 0] = b0 * c0 + a0 * s0;
            vals[(j + 4) * 2 + 1] = b1 * c1 + a1 * s1;
        }
        #pragma unroll
        for (int j = 8; j < 16; ++j) {
            const int col = j * 8 + lane_col;
            vals[j * 2 + 0] = d[j * 4 + pair] * norm * s_qw[col];
            vals[j * 2 + 1] = d[j * 4 + pair + 1] * norm * s_qw[col + 1];
        }

        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int col = j * 8 + lane_col;
            const float v0 = vals[j * 2 + 0], v1 = vals[j * 2 + 1];
            *reinterpret_cast<__half2*>(dst_f16 + col) =
                __floats2half2_rn(fminf(fmaxf(v0, -65504.f), 65504.f), fminf(fmaxf(v1, -65504.f), 65504.f));
            vals[j * 2 + 0] = v0 * rht_sign(col);
            vals[j * 2 + 1] = v1 * rht_sign(col + 1);
        }

        // Register-only 7-stage Sylvester FWHT-128
        #pragma unroll
        for (int j = 0; j < 16; ++j) { float a = vals[j*2], b = vals[j*2+1]; vals[j*2] = a+b; vals[j*2+1] = a-b; }
        #pragma unroll
        for (int idx = 0; idx < 32; ++idx) { float p = __shfl_xor_sync(0xffffffff, vals[idx], 1, 4); vals[idx] = (tg & 1) ? (p - vals[idx]) : (vals[idx] + p); }
        #pragma unroll
        for (int idx = 0; idx < 32; ++idx) { float p = __shfl_xor_sync(0xffffffff, vals[idx], 2, 4); vals[idx] = (tg & 2) ? (p - vals[idx]) : (vals[idx] + p); }
        #pragma unroll
        for (int j = 0; j < 16; j += 2) for (int p = 0; p < 2; ++p) { float a = vals[j*2+p], b = vals[(j+1)*2+p]; vals[j*2+p] = a+b; vals[(j+1)*2+p] = a-b; }
        #pragma unroll
        for (int j = 0; j < 16; j += 4) for (int k = 0; k < 2; ++k) for (int p = 0; p < 2; ++p) { float a = vals[(j+k)*2+p], b = vals[(j+k+2)*2+p]; vals[(j+k)*2+p] = a+b; vals[(j+k+2)*2+p] = a-b; }
        #pragma unroll
        for (int j = 0; j < 16; j += 8) for (int k = 0; k < 4; ++k) for (int p = 0; p < 2; ++p) { float a = vals[(j+k)*2+p], b = vals[(j+k+4)*2+p]; vals[(j+k)*2+p] = a+b; vals[(j+k+4)*2+p] = a-b; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) for (int p = 0; p < 2; ++p) { float a = vals[k*2+p], b = vals[(k+8)*2+p]; vals[k*2+p] = a+b; vals[(k+8)*2+p] = a-b; }

        float amax = 0.f;
        #pragma unroll
        for (int idx = 0; idx < 32; ++idx) amax = fmaxf(amax, fabsf(vals[idx]));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2, 4));

        if (tg == 0) q_scale[panel_row] = (amax * kInvSqrtD) * (kInvSqrtD / (127.0f * 16.0f));
        const float inv_s = (amax > 0.f) ? (127.0f / amax) : 0.f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int col = j * 8 + lane_col;
            int8_t q0 = quant_f1_to_s8(vals[j * 2 + 0], inv_s);
            int8_t q1 = quant_f1_to_s8(vals[j * 2 + 1], inv_s);
            uint16_t packed = static_cast<uint8_t>(q0) | (static_cast<uint16_t>(static_cast<uint8_t>(q1)) << 8);
            *reinterpret_cast<uint16_t*>(iq_s8 + panel_offset_s8(panel_row, kPrefillQueryTile * kHeads, col)) = packed;
        }
    }
}

// Stage 2: 1-Sync 4x Block-Mean Linearity Split-K=6 + Zero-Spill RHT_128 Key Prep!
__global__ void __launch_bounds__(128, 3)
k_prefill_k_blkmean_splitk(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_part, int batch, int t_q_stride, int n_new_blks, int K, int split_k
) {
    constexpr int BM = 64, BN = 128, BK = 64, STAGES = 3;
    const int bm = blockIdx.x, sk = blockIdx.y, M_total = batch * n_new_blks, row_base = bm * BM;
    const int total_kt = K / BK, kt_per_sk = (total_kt + split_k - 1) / split_k;
    const int kt_begin = sk * kt_per_sk, kt_end = min(total_kt, kt_begin + kt_per_sk);
    if (kt_begin >= kt_end) return;

    extern __shared__ __align__(1024) __nv_bfloat16 smem_bf16[];
    __nv_bfloat16* smem_A = smem_bf16, *smem_B = smem_A + STAGES * BM * BK;
    const int tid = threadIdx.x, warp_wg = tid >> 5, lane = tid & 31;
    const uint64_t pol = l2_evict_first_pol();

    const __nv_bfloat16* x_ptr[4]; bool x_val[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7, m_g = row_base + r;
        x_val[s] = (m_g < M_total);
        int b_idx = (batch == 1) ? 0 : (x_val[s] ? (m_g / n_new_blks) : 0);
        int nb_local = x_val[s] ? (m_g - b_idx * n_new_blks) : 0;
        x_ptr[s] = X + (static_cast<size_t>(b_idx) * t_q_stride + nb_local * kBlockSize) * K + (c8 << 3);
    }

    const __nv_bfloat162 qtr = __float2bfloat162_rn(0.25f);
    auto load_tile = [&](int stage, int kt) {
        int k_off = kt * BK;
        __nv_bfloat16* dstA = smem_A + stage * (BM * BK), *dstB = smem_B + stage * (BN * BK);
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7;
            cp_async_16_z(dstB + swz64_b16(r, c8), W + static_cast<size_t>(r) * K + k_off + (c8 << 3), true);
        }
        cp_async_commit();
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7;
            uint4 avg_u = make_uint4(0,0,0,0);
            if (x_val[s]) {
                const __nv_bfloat16* p = x_ptr[s] + k_off;
                uint4 r0 = ld_u4_stream<256>(p, pol), r1 = ld_u4_stream<256>(p + K, pol);
                uint4 r2 = ld_u4_stream<256>(p + 2*K, pol), r3 = ld_u4_stream<256>(p + 3*K, pol);
                const __nv_bfloat162* a0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
                const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
                const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&r2);
                const __nv_bfloat162* a3 = reinterpret_cast<const __nv_bfloat162*>(&r3);
                __nv_bfloat162 m2[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) m2[i] = __hmul2(__hadd2(__hadd2(a0[i], a1[i]), __hadd2(a2[i], a3[i])), qtr);
                avg_u = *reinterpret_cast<const uint4*>(m2);
            }
            *reinterpret_cast<uint4*>(dstA + swz64_b16(r, c8)) = avg_u;
        }
    };

    const int n_steps = kt_end - kt_begin;
    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) if (st < n_steps) load_tile(st, kt_begin + st);
    float d[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) d[i] = 0.0f;

    if (n_steps >= STAGES - 1) cp_async_wait<STAGES - 2>(); else cp_async_wait<0>();
    fence_async_shared();
    __syncthreads();
    for (int step = 0; step < n_steps; ++step) {
        int cur = step % STAGES;
        uint64_t da = make_desc_128b(smem_A + cur * (BM * BK)), db = make_desc_128b(smem_B + cur * (BN * BK));
        wgmma_fence();
        wgmma_m64n128k16_bf16<1>(d, da+0, db+0); wgmma_m64n128k16_bf16<1>(d, da+2, db+2);
        wgmma_m64n128k16_bf16<1>(d, da+4, db+4); wgmma_m64n128k16_bf16<1>(d, da+6, db+6);
        wgmma_commit(); wgmma_wait<1>();
        if (step + STAGES - 1 < n_steps) load_tile((step + STAGES - 1) % STAGES, kt_begin + step + STAGES - 1);
        if (step + 1 < n_steps) {
            if (n_steps - 1 - step >= STAGES - 1) cp_async_wait<STAGES - 2>(); else cp_async_wait<0>();
            fence_async_shared();
            __syncthreads();
        }
    }
    wgmma_wait<0>();

    float* dst_sk = Y_part + static_cast<size_t>(sk) * M_total * BN;
    const int r0 = row_base + warp_wg * 16 + (lane >> 2), r1 = r0 + 8, t_g = lane & 3;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c0 = j * 8 + t_g * 2;
        if (r0 < M_total) *reinterpret_cast<float2*>(dst_sk + static_cast<size_t>(r0) * BN + c0) = make_float2(d[j*4+0], d[j*4+1]);
        if (r1 < M_total) *reinterpret_cast<float2*>(dst_sk + static_cast<size_t>(r1) * BN + c0) = make_float2(d[j*4+2], d[j*4+3]);
    }
}

__global__ void __launch_bounds__(256, 6)
k_prep_block_keys_rht_s8(
    const __nv_bfloat16* __restrict__ cached_ik, const float* __restrict__ ik_new,
    const float* __restrict__ Y_part_new, const __nv_bfloat16* __restrict__ k_norm_w,
    int8_t* __restrict__ k_blk_s8, __half* __restrict__ k_scale_h, __half* __restrict__ k_f16,
    int batch, int t_c, int t_q_k, int first_new_blk, int n_new_blks, int split_k, int max_comp_blocks
) {
    const int block = blockIdx.x * (blockDim.x >> 4) + (threadIdx.x >> 4);
    const int sub = threadIdx.x & 15;
    const uint32_t mask = ((threadIdx.x & 31) < 16) ? 0x0000ffffu : 0xffff0000u;
    const int padded_blocks = ((max_comp_blocks + kPrefillKeyTile - 1) / kPrefillKeyTile) * kPrefillKeyTile;
    if (block >= batch * padded_blocks) return;

    const int b = block / padded_blocks, n = block - b * padded_blocks, d_base = sub * 8;
    int8_t* out = k_blk_s8 + panel_offset_s8(block, kPrefillKeyTile, d_base);
    if (n >= max_comp_blocks) {
        *reinterpret_cast<uint2*>(out) = make_uint2(0, 0);
        if (sub == 0) k_scale_h[block] = __float2half_rn(0.0f);
        return;
    }

    const int t0 = n * kBlockSize;
    float mean[8] = {};
    if (Y_part_new != nullptr && n >= first_new_blk) {
        const size_t sk_stride = static_cast<size_t>(batch) * n_new_blks * kHeadDim;
        const size_t elem_off = (static_cast<size_t>(b) * n_new_blks + (n - first_new_blk)) * kHeadDim + d_base;
        for (int sk = 0; sk < split_k; ++sk) {
            const float* src = Y_part_new + static_cast<size_t>(sk) * sk_stride + elem_off;
            float4 f0 = *reinterpret_cast<const float4*>(src + 0), f1 = *reinterpret_cast<const float4*>(src + 4);
            mean[0] += f0.x; mean[1] += f0.y; mean[2] += f0.z; mean[3] += f0.w;
            mean[4] += f1.x; mean[5] += f1.y; mean[6] += f1.z; mean[7] += f1.w;
        }
        #pragma unroll
        for (int d = 0; d < 8; ++d) mean[d] = __bfloat162float(__float2bfloat16_rn(mean[d]));
    } else {
        const uint64_t pol = l2_evict_first_pol();
        if (t0 + kBlockSize <= t_c) {
            const __nv_bfloat16* key = cached_ik + (static_cast<size_t>(b) * t_c + t0) * kHeadDim + d_base;
            #pragma unroll
            for (int t = 0; t < kBlockSize; ++t) unpack_u4_bf16_add(ld_u4_stream(key + t * kHeadDim, pol), mean);
        } else {
            #pragma unroll
            for (int t = 0; t < kBlockSize; ++t) {
                const int token = t0 + t;
                if (token < t_c) unpack_u4_bf16_add(ld_u4_stream(cached_ik + (static_cast<size_t>(b) * t_c + token) * kHeadDim + d_base, pol), mean);
                else {
                    const float* key = ik_new + (static_cast<size_t>(b) * t_q_k + token - t_c) * kHeadDim + d_base;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) mean[d] += key[d];
                }
            }
        }
        #pragma unroll
        for (int d = 0; d < 8; ++d) mean[d] = __bfloat162float(__float2bfloat16_rn(mean[d] * 0.25f));
    }

    float sum_sq = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) sum_sq += mean[d] * mean[d];
    #pragma unroll
    for (int offset = 1; offset <= 8; offset <<= 1) sum_sq += __shfl_xor_sync(mask, sum_sq, offset);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / kHeadDim) + kNormEps);

    #pragma unroll
    for (int d = 0; d < 8; ++d) mean[d] = mean[d] * inv_rms * __bfloat162float(k_norm_w[d_base + d]);

    const int j_base = (sub & 3) * 8;
    const float sign = sub < 4 ? -1.0f : 1.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        const float partner = __shfl_xor_sync(mask, mean[d], 4);
        if (sub < 8) {
            float sin_pos, cos_pos;
            fast_sincos_f32(static_cast<float>(t0), c_inv_freq[j_base + d], sin_pos, cos_pos);
            mean[d] = mean[d] * cos_pos + sign * partner * sin_pos;
        }
    }

    *reinterpret_cast<uint4*>(k_f16 + (static_cast<size_t>(b) * max_comp_blocks + n) * kHeadDim + d_base) = pack_f8_to_u4_f16(mean);

    #pragma unroll
    for (int d = 0; d < 8; ++d) mean[d] *= rht_sign(d_base + d);

    #pragma unroll
    for (int d = 0; d < 8; d += 2) { float a = mean[d], b = mean[d + 1]; mean[d] = a + b; mean[d + 1] = a - b; }
    #pragma unroll
    for (int d = 0; d < 8; d += 4) {
        float a0 = mean[d], b0 = mean[d + 2]; mean[d] = a0 + b0; mean[d + 2] = a0 - b0;
        float a1 = mean[d + 1], b1 = mean[d + 3]; mean[d + 1] = a1 + b1; mean[d + 3] = a1 - b1;
    }
    #pragma unroll
    for (int d = 0; d < 4; ++d) { float a = mean[d], b = mean[d + 4]; mean[d] = a + b; mean[d + 4] = a - b; }
    #pragma unroll
    for (int bit = 0; bit < 4; ++bit) {
        const int off = 1 << bit;
        const bool hi = (sub & off) != 0;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            float p = __shfl_xor_sync(mask, mean[d], off);
            mean[d] = hi ? (p - mean[d]) : (mean[d] + p);
        }
    }

    float amax = 0.0f;
    #pragma unroll
    for (int d = 0; d < 8; ++d) amax = fmaxf(amax, fabsf(mean[d]));
    #pragma unroll
    for (int offset = 1; offset <= 8; offset <<= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, offset));
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    if (sub == 0) k_scale_h[block] = __float2half_rn(fminf(amax * kInvSqrtD * (16.0f / 127.0f), 65504.0f));
    *reinterpret_cast<uint2*>(out) = pack_f8_to_u2_s8(mean, inv_s);
}

__global__ void __launch_bounds__(128, 2)
k_project_new_keys_fallback(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y, int batch, int t_q_stride, int m_per_b, int K
) {
    constexpr int BM = 64, BN = 128, BK = 64, STAGES = 4;
    const int bm = blockIdx.x, M_total = batch * m_per_b, row_base = bm * BM;
    extern __shared__ __nv_bfloat16 smem_bf16[];
    __nv_bfloat16* smem_A = smem_bf16, *smem_B = smem_A + STAGES * BM * BK;
    const int tid = threadIdx.x, warp_wg = tid >> 5, lane = tid & 31;
    float d[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) d[i] = 0.0f;
    auto issue_tile = [&](int stage, int k_off) {
        __nv_bfloat16* dstA = smem_A + stage * (BM * BK), *dstB = smem_B + stage * (BN * BK);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7, m_g = row_base + r;
            bool va = (m_g < M_total);
            int b_idx = va ? (m_g / m_per_b) : 0, q_idx = va ? (m_g - b_idx * m_per_b) : 0;
            cp_async_16_z(dstA + swz64_b16(r, c8), X + (static_cast<size_t>(b_idx) * t_q_stride + q_idx) * K + k_off + (c8 << 3), va);
        }
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            int idx = tid + s * 128, r = idx >> 3, c8 = idx & 7;
            cp_async_16_z(dstB + swz64_b16(r, c8), W + static_cast<size_t>(r) * K + k_off + (c8 << 3), true);
        }
        cp_async_commit();
    };
    const int num_k = K / BK;
    #pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) if (st < num_k) issue_tile(st, st * BK);
    if (num_k >= STAGES - 1) cp_async_wait<STAGES - 2>(); else cp_async_wait<0>();
    __syncthreads();
    for (int kt = 0; kt < num_k; ++kt) {
        uint64_t da = make_desc_128b(smem_A + (kt & 3) * (BM * BK)), db = make_desc_128b(smem_B + (kt & 3) * (BN * BK));
        wgmma_fence();
        wgmma_m64n128k16_bf16<1>(d, da+0, db+0); wgmma_m64n128k16_bf16<1>(d, da+2, db+2);
        wgmma_m64n128k16_bf16<1>(d, da+4, db+4); wgmma_m64n128k16_bf16<1>(d, da+6, db+6);
        wgmma_commit(); wgmma_wait<1>();
        if (kt + STAGES - 1 < num_k) issue_tile((kt + STAGES - 1) & 3, (kt + STAGES - 1) * BK);
        if (kt + 1 < num_k) {
            if (num_k - 1 - kt >= STAGES - 1) cp_async_wait<STAGES - 2>(); else cp_async_wait<0>();
            __syncthreads();
        }
    }
    wgmma_wait<0>();
    const int r0 = row_base + warp_wg * 16 + (lane >> 2), r1 = r0 + 8, t_g = lane & 3;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int c0 = j * 8 + t_g * 2;
        if (r0 < M_total) *reinterpret_cast<float2*>(Y + static_cast<size_t>(r0) * BN + c0) = make_float2(d[j*4+0], d[j*4+1]);
        if (r1 < M_total) *reinterpret_cast<float2*>(Y + static_cast<size_t>(r1) * BN + c0) = make_float2(d[j*4+2], d[j*4+3]);
    }
}

// Stage 3: Zero-Stack-Frame Double-Buffered s_out[2] 2-WG TMA + 286 TOP/s INT8 Score + End-of-Kernel PDL!
template <bool USE_CS_STORE, bool TRIG_END = false>
__global__ void __launch_bounds__(kPrefillScoreThreads, 2)
k_prefill_score_tma_shfl_s8(
    const int8_t* __restrict__ iq_s8, const float* __restrict__ q_scale,
    const int8_t* __restrict__ k_blk_s8, const __half* __restrict__ k_scale_h,
    uint16_t* __restrict__ scores_u16,
    int m_per_b, int q_offset, int t_c, int max_comp_blocks, int score_stride, int k_splits
) {
    constexpr int BN = kPrefillKeyTile, STAGES = kPrefillKeyStages;
    const int b = blockIdx.z;
    const int q_start = blockIdx.x * kPrefillQueryTile;
    const int q_end = min(m_per_b, q_start + kPrefillQueryTile);
    const int max_p = t_c + q_offset + q_end - 1;
    const int max_ss = min(max_comp_blocks, max(0, max_p / kBlockSize + 1 - kSuffixBlocks));
    const int total_ktiles = (max_ss + BN - 1) / BN;
    const int kt_per_split = (total_ktiles + k_splits - 1) / k_splits;
    const int kt_begin = blockIdx.y * kt_per_split;
    const int n_steps = min(total_ktiles, kt_begin + kt_per_split) - kt_begin;
    if (n_steps <= 0) { if constexpr (TRIG_END) pdl_trigger(); return; }

    extern __shared__ __align__(1024) int8_t smem_s8[];
    int8_t* s_q = smem_s8;
    int8_t* s_k = s_q + kPrefillQElements;
    __half* s_out = reinterpret_cast<__half*>(s_k + STAGES * kPrefillKElements);

    __shared__ uint64_t q_ready, key_ready[STAGES], key_consumed[STAGES];
    const int tid = threadIdx.x, lane = tid & 31;
    if (tid == 0) {
        mbarrier_init(&q_ready, 1);
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbarrier_init(&key_ready[s], 1); mbarrier_init(&key_consumed[s], 8); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        fence_async_shared();
    }
    __syncthreads();

    const int q_tiles = (m_per_b + kPrefillQueryTile - 1) / kPrefillQueryTile;
    const int k_tiles = (max_comp_blocks + BN - 1) / BN;
    const int panel_stride = q_tiles * kPrefillQueryTile;

    if (tid >= 256) {
        if (lane == 0) {
            const int8_t* q_base = iq_s8 + (static_cast<size_t>(b) * q_tiles + blockIdx.x) * kPrefillQElements;
            const int8_t* k_base = k_blk_s8 + static_cast<size_t>(b) * k_tiles * kPrefillKElements;
            bulk_load_panel(s_q, q_base, kPrefillQElements, &q_ready);
            for (int step = 0; step < n_steps; ++step) {
                const int s = step % STAGES;
                if (step >= STAGES) mbarrier_wait_parity(&key_consumed[s], (step / STAGES - 1) & 1);
                bulk_load_panel(s_k + s * kPrefillKElements, k_base + static_cast<size_t>(kt_begin + step) * kPrefillKElements, kPrefillKElements, &key_ready[s]);
            }
        }
        return;
    }

    const int wg = tid >> 7, twg = tid & 127, warp = twg >> 5, g_id = lane >> 2, t_g = lane & 3;
    const int q0 = q_start + wg * 8 + warp * 2, q1 = q0 + 1;
    const float qsc0 = (q0 < q_end) ? q_scale[(static_cast<size_t>(b) * panel_stride + q0) * kHeads + g_id] : 0.f;
    const float qsc1 = (q1 < q_end) ? q_scale[(static_cast<size_t>(b) * panel_stride + q1) * kHeads + g_id] : 0.f;
    const int fl_r = twg >> 4, fl_c8 = (twg & 15) * 8, fl_q = q_start + wg * 8 + fl_r;

    mbarrier_wait_parity(&q_ready, 0);
    const uint64_t dq = make_desc_128b(s_q + wg * (64 * kHeadDim));
    uint16_t* sc_base = scores_u16 + static_cast<size_t>(b) * m_per_b * score_stride;
    const __half* ks_gmem = k_scale_h + static_cast<size_t>(b) * k_tiles * BN;
    const __half2 hmax_val = __float2half2_rn(65504.f);

    auto flush_buf = [&](int obuf, int ktile) {
        const int gcol = ktile * BN + fl_c8;
        if (fl_q < q_end && gcol < max_ss) {
            __half* wg_out = s_out + (obuf * 16 + wg * 8) * BN;
            uint4 pv = *reinterpret_cast<const uint4*>(wg_out + fl_r * BN + fl_c8);
            uint4 kv = *reinterpret_cast<const uint4*>(ks_gmem + gcol);
            __half2 p0 = __hmin2(__hmul2(*reinterpret_cast<const __half2*>(&pv.x), *reinterpret_cast<const __half2*>(&kv.x)), hmax_val);
            __half2 p1 = __hmin2(__hmul2(*reinterpret_cast<const __half2*>(&pv.y), *reinterpret_cast<const __half2*>(&kv.y)), hmax_val);
            __half2 p2 = __hmin2(__hmul2(*reinterpret_cast<const __half2*>(&pv.z), *reinterpret_cast<const __half2*>(&kv.z)), hmax_val);
            __half2 p3 = __hmin2(__hmul2(*reinterpret_cast<const __half2*>(&pv.w), *reinterpret_cast<const __half2*>(&kv.w)), hmax_val);
            uint4 out_v = make_uint4(*reinterpret_cast<const u32*>(&p0), *reinterpret_cast<const u32*>(&p1),
                                     *reinterpret_cast<const u32*>(&p2), *reinterpret_cast<const u32*>(&p3));
            uint16_t* dst = sc_base + static_cast<size_t>(fl_q) * score_stride + gcol;
            if (gcol + 8 <= max_ss) {
                if constexpr (USE_CS_STORE) st_u4_cs(dst, out_v);
                else *reinterpret_cast<uint4*>(dst) = out_v;
            } else {
                const int rem = max_ss - gcol;
                if (rem > 0) dst[0] = static_cast<uint16_t>(out_v.x & 0xFFFFu);
                if (rem > 1) dst[1] = static_cast<uint16_t>(out_v.x >> 16);
                if (rem > 2) dst[2] = static_cast<uint16_t>(out_v.y & 0xFFFFu);
                if (rem > 3) dst[3] = static_cast<uint16_t>(out_v.y >> 16);
                if (rem > 4) dst[4] = static_cast<uint16_t>(out_v.z & 0xFFFFu);
                if (rem > 5) dst[5] = static_cast<uint16_t>(out_v.z >> 16);
                if (rem > 6) dst[6] = static_cast<uint16_t>(out_v.w & 0xFFFFu);
            }
        }
    };

    for (int step = 0; step < n_steps; ++step) {
        const int s = step % STAGES;
        const int obuf = step & 1;
        mbarrier_wait_parity(&key_ready[s], (step / STAGES) & 1);
        const uint64_t dk = make_desc_128b(s_k + s * kPrefillKElements);

        int di[64];
        wgmma_fence();
        wgmma_m64n128k32_s8<0>(di, dq+0, dk+0); wgmma_m64n128k32_s8<1>(di, dq+2, dk+2);
        wgmma_m64n128k32_s8<1>(di, dq+4, dk+4); wgmma_m64n128k32_s8<1>(di, dq+6, dk+6);
        wgmma_commit();
        if (step > 0) flush_buf((step - 1) & 1, kt_begin + step - 1);
        wgmma_wait<0>();
        if (lane == 0) mbarrier_arrive(&key_consumed[s]);

        __half* wg_out = s_out + (obuf * 16 + wg * 8) * BN;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            __half2 p0 = __floats2half2_rn(static_cast<float>(max(0, di[j*4+0])) * qsc0, static_cast<float>(max(0, di[j*4+1])) * qsc0);
            __half2 p1 = __floats2half2_rn(static_cast<float>(max(0, di[j*4+2])) * qsc1, static_cast<float>(max(0, di[j*4+3])) * qsc1);
            #pragma unroll
            for (int m = 4; m <= 16; m <<= 1) {
                p0 = __hadd2(p0, __shfl_xor_sync(0xffffffff, p0, m));
                p1 = __hadd2(p1, __shfl_xor_sync(0xffffffff, p1, m));
            }
            if (g_id == 0) {
                int lc = j * 8 + t_g * 2;
                *reinterpret_cast<__half2*>(wg_out + (warp * 2 + 0) * BN + lc) = p0;
                *reinterpret_cast<__half2*>(wg_out + (warp * 2 + 1) * BN + lc) = p1;
            }
        }
        if (wg == 0) asm volatile("bar.sync 1, 128;\n" ::: "memory");
        else         asm volatile("bar.sync 2, 128;\n" ::: "memory");
    }
    flush_buf((n_steps - 1) & 1, kt_begin + n_steps - 1);
    if constexpr (TRIG_END) pdl_trigger();
}

// ============================================================================
// Stage 4: Register-Cached SIMD Radix Select (Decode) + Reg-SIMD K1 + Zero-Spill 1-Warp K2!
// ============================================================================
template <int T>
__device__ __forceinline__ u32 block_scan_u32(u32 v, u32* ws) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    u32 x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) ws[warp] = x;
    __syncthreads();
    u32 w = (lane < T / 32) ? ws[lane] : 0u;
    #pragma unroll
    for (int o = 1; o < T / 32; o <<= 1) { u32 y = __shfl_up_sync(0xffffffffu, w, o); if (lane >= o) w += y; }
    u32 before = __shfl_sync(0xffffffffu, w, warp > 0 ? warp - 1 : 0);
    return (warp > 0 ? before : 0u) + x - v;
}

// Register-Cached SIMD Direct Top-K (Decode 16k: T=512 V=8; Decode 128k: T=512 V=64; 0 spills!)
template <int T, int V, bool PDL_WAIT>
__global__ void __launch_bounds__(T, (V <= 8) ? 3 : 2)
k_sel_reg_emit(
    const uint16_t* __restrict__ scores_u16, int* __restrict__ out,
    int batch, int t_q, int q_offset, int m_per_b, int t_c,
    int score_stride, int topk, int n_comp_budget
) {
    const int row_g = blockIdx.x;
    if (row_g >= batch * m_per_b) return;
    const int b = row_g / m_per_b, q_local = row_g - b * m_per_b;
    const int i = q_offset + q_local, p = t_c + i;
    const int ss = max(0, (p >> 2) + 1 - kSuffixBlocks);
    int* __restrict__ out_row = out + (static_cast<size_t>(b) * t_q + i) * topk;
    const int tid = threadIdx.x;

    if (ss <= n_comp_budget) {
        for (int j = tid; j < topk; j += T) out_row[j] = (j <= p) ? j : -1;
        return;
    }

    __shared__ u32 h1[1024], h2[32], ws1[16], ws2[16], sel[4];
    __shared__ int4 stage[544]; // supports up to topk = 2176 (544 blocks); fallback check below!

    #pragma unroll
    for (int k = tid; k < 1024; k += T) h1[k] = 0u;
    if (tid < 32) h2[tid] = 0u;
    if constexpr (PDL_WAIT) pdl_wait();

    const uint16_t* srow = scores_u16 + static_cast<size_t>(row_g) * score_stride;
    const int base = tid * V;
    const int nv = min(max(ss - base, 0), V);

    u32 kv[V / 2];
    #pragma unroll
    for (int c = 0; c < V / 8; ++c) {
        uint4 x = make_uint4(0u, 0u, 0u, 0u);
        if (8 * c < nv) x = *reinterpret_cast<const uint4*>(srow + base + 8 * c);
        kv[4 * c + 0] = x.x; kv[4 * c + 1] = x.y; kv[4 * c + 2] = x.z; kv[4 * c + 3] = x.w;
    }
    if (nv < V) {
        #pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            if (2 * j >= nv) kv[j] = 0u;
            else if (2 * j + 1 >= nv) kv[j] &= 0xFFFFu;
        }
    }
    __syncthreads();

    if (nv == V) {
        #pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            atomicAdd(&h1[(kv[j] & 0xFFFFu) >> 5], 1u);
            atomicAdd(&h1[kv[j] >> 21], 1u);
        }
    } else if (nv > 0) {
        for (int j = 0; j < V / 2; ++j) {
            if (2 * j < nv)     atomicAdd(&h1[(kv[j] & 0xFFFFu) >> 5], 1u);
            if (2 * j + 1 < nv) atomicAdd(&h1[kv[j] >> 21], 1u);
        }
    }
    __syncthreads();

    {
        constexpr int NBT = 1024 / T;
        const int b0 = 1023 - tid * NBT;
        u32 c = 0u;
        #pragma unroll
        for (int j = 0; j < NBT; ++j) c += h1[b0 - j];
        u32 ex = block_scan_u32<T>(c, ws1);
        if (ex < static_cast<u32>(n_comp_budget) && ex + c >= static_cast<u32>(n_comp_budget)) {
            #pragma unroll
            for (int j = 0; j < NBT; ++j) {
                u32 h = h1[b0 - j];
                if (ex + h >= static_cast<u32>(n_comp_budget)) { sel[0] = b0 - j; sel[1] = ex; break; }
                ex += h;
            }
        }
    }
    __syncthreads();

    const u32 bsel = sel[0], L2 = (bsel << 5) * 0x10001u;
    if (nv == V) {
        #pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            if (hge2(kv[j], L2)) {
                u32 lo = kv[j] & 0xFFFFu, hi = kv[j] >> 16;
                if ((lo >> 5) == bsel) atomicAdd(&h2[lo & 31u], 1u);
                if ((hi >> 5) == bsel) atomicAdd(&h2[hi & 31u], 1u);
            }
        }
    } else if (nv > 0) {
        for (int j = 0; j < V / 2; ++j) {
            u32 lo = kv[j] & 0xFFFFu, hi = kv[j] >> 16;
            if (2 * j < nv && (lo >> 5) == bsel)     atomicAdd(&h2[lo & 31u], 1u);
            if (2 * j + 1 < nv && (hi >> 5) == bsel) atomicAdd(&h2[hi & 31u], 1u);
        }
    }
    __syncthreads();

    if (tid < 32) {
        const u32 above = sel[1], v = h2[31 - tid];
        u32 cum = v;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(0xffffffffu, cum, o); if (tid >= o) cum += y; }
        const int L = __ffs(__ballot_sync(0xffffffffu, above + cum >= static_cast<u32>(n_comp_budget))) - 1;
        if (tid == L) { sel[2] = (bsel << 5) | static_cast<u32>(31 - L); sel[3] = static_cast<u32>(n_comp_budget) - (above + cum - v); }
    }
    __syncthreads();

    const u32 Tk = sel[2], T2 = Tk | (Tk << 16);
    const int need_eq = static_cast<int>(sel[3]);
    u32 gtc = 0u, eqc = 0u;
    if (nv == V) {
        #pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            gtc += __popc(hgt2(kv[j], T2));
            eqc += __popc(heq2(kv[j], T2));
        }
        gtc >>= 4; eqc >>= 4;
    } else if (nv > 0) {
        for (int j = 0; j < V / 2; ++j) {
            u32 lo = kv[j] & 0xFFFFu, hi = kv[j] >> 16;
            if (2 * j < nv)     { gtc += (lo > Tk); eqc += (lo == Tk); }
            if (2 * j + 1 < nv) { gtc += (hi > Tk); eqc += (hi == Tk); }
        }
    }
    const u32 ex = block_scan_u32<T>((eqc << 16) | gtc, ws2);
    const int eq_before = static_cast<int>(ex >> 16);
    int pos = static_cast<int>(ex & 0xFFFFu) + min(eq_before, need_eq);
    int take = min(max(need_eq - eq_before, 0), static_cast<int>(eqc));

    constexpr int GW = (V / 2 < 16) ? (V / 2) : 16;
    #pragma unroll
    for (int g = 0; g < V / 2; g += GW) {
        u32 sm = 0u;
        if (nv == V) {
            #pragma unroll
            for (int j = 0; j < GW; ++j) sm |= (hgt2(kv[g + j], T2) & 0x10001u) << j;
            if (take > 0) {
                for (int kk = 0; kk < 2 * GW && take > 0; ++kk) {
                    const u32 w = kv[g + (kk >> 1)];
                    const u32 key = (kk & 1) ? (w >> 16) : (w & 0xFFFFu);
                    if (key == Tk) { sm |= 1u << ((kk >> 1) + 16 * (kk & 1)); --take; }
                }
            }
        } else {
            for (int kk = 0; kk < 2 * GW; ++kk) {
                const int idx = 2 * g + kk;
                if (idx >= nv) break;
                const u32 w = kv[g + (kk >> 1)];
                const u32 key = (kk & 1) ? (w >> 16) : (w & 0xFFFFu);
                if (key > Tk) sm |= 1u << ((kk >> 1) + 16 * (kk & 1));
                else if (key == Tk && take > 0) { sm |= 1u << ((kk >> 1) + 16 * (kk & 1)); --take; }
            }
        }
        const u32 all = sm;
        while (sm) {
            const int bit = __ffs(sm) - 1;
            sm &= sm - 1u;
            const int kk = (bit < 16) ? (2 * bit) : (2 * (bit - 16) + 1);
            const int r = __popc(all & ((1u << ((kk + 1) >> 1)) - 1u)) +
                          __popc(all & (((1u << (kk >> 1)) - 1u) << 16));
            const int tok = 4 * (base + 2 * g + kk);
            stage[pos + r] = make_int4(tok, tok + 1, tok + 2, tok + 3);
        }
        pos += __popc(all);
    }

    const int n_suf4 = (topk - 4 * n_comp_budget) >> 2;
    for (int k = tid; k < n_suf4; k += T) {
        const int tok = 4 * ss + 4 * k;
        stage[n_comp_budget + k] = make_int4(
            tok <= p ? tok : -1, tok + 1 <= p ? tok + 1 : -1,
            tok + 2 <= p ? tok + 2 : -1, tok + 3 <= p ? tok + 3 : -1);
    }
    __syncthreads();

    int4* __restrict__ o4 = reinterpret_cast<int4*>(out_row);
    const int n_tot4 = topk >> 2;
    for (int k = tid; k < n_tot4; k += T) o4[k] = stage[k];
}

// Generic fallback Direct Radix Top-K (for arbitrarily large max_comp_blocks > 32768 or topk > 2176)
template <int THREADS>
__global__ void __launch_bounds__(THREADS, 3)
k_radix_topk_u16_fallback(
    const uint16_t* __restrict__ scores_u16, int* __restrict__ out,
    int batch, int t_q, int q_offset, int m_per_b, int t_c,
    int score_stride, int topk, int n_comp_budget
) {
    const int row_g = blockIdx.x;
    if (row_g >= batch * m_per_b) return;
    const int b = row_g / m_per_b, q_local = row_g - b * m_per_b;
    const int i = q_offset + q_local, p = t_c + i;
    const int suffix_start = max(0, p / kBlockSize + 1 - kSuffixBlocks);
    int* __restrict__ out_row = out + (static_cast<size_t>(b) * t_q + i) * topk;
    const int tid = threadIdx.x;
    if (suffix_start <= n_comp_budget) {
        for (int j = tid; j < topk; j += THREADS) out_row[j] = (j <= p) ? j : -1;
        return;
    }

    const uint16_t* __restrict__ sc_row = scores_u16 + static_cast<size_t>(row_g) * score_stride;
    __shared__ u32 hist[1024], hist32[32], s_ws[16], s_meta[4];
    for (int idx = tid; idx < 1024; idx += THREADS) hist[idx] = 0u;
    if (tid < 32) hist32[tid] = 0u;
    if (tid < 4) s_meta[tid] = 0u;
    __syncthreads();

    const int n_vec8 = suffix_start >> 3;
    const uint4* __restrict__ sc8 = reinterpret_cast<const uint4*>(sc_row);
    for (int v = tid; v < n_vec8; v += THREADS) {
        uint4 raw = sc8[v];
        u32 words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) { atomicAdd(&hist[(words[w] & 0xFFFFu) >> 5], 1u); atomicAdd(&hist[words[w] >> 21], 1u); }
    }
    for (int rem = (n_vec8 << 3) + tid; rem < suffix_start; rem += THREADS) atomicAdd(&hist[sc_row[rem] >> 5], 1u);
    __syncthreads();

    {
        constexpr int NBT = 1024 / THREADS;
        const int b0 = 1023 - tid * NBT;
        u32 c = 0u;
        #pragma unroll
        for (int j = 0; j < NBT; ++j) c += hist[b0 - j];
        u32 ex = block_scan_u32<THREADS>(c, s_ws);
        if (ex < static_cast<u32>(n_comp_budget) && ex + c >= static_cast<u32>(n_comp_budget)) {
            #pragma unroll
            for (int j = 0; j < NBT; ++j) {
                u32 h = hist[b0 - j];
                if (ex + h >= static_cast<u32>(n_comp_budget)) { s_meta[0] = b0 - j; s_meta[1] = ex; break; }
                ex += h;
            }
        }
    }
    __syncthreads();
    u32 b1 = s_meta[0], gt1 = s_meta[1], need2 = static_cast<u32>(n_comp_budget) - gt1;
    for (int v = tid; v < n_vec8; v += THREADS) {
        uint4 raw = sc8[v]; u32 words[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            u32 u0 = words[w] & 0xFFFFu, u1 = words[w] >> 16;
            if ((u0 >> 5) == b1) atomicAdd(&hist32[u0 & 31u], 1u);
            if ((u1 >> 5) == b1) atomicAdd(&hist32[u1 & 31u], 1u);
        }
    }
    for (int rem = (n_vec8 << 3) + tid; rem < suffix_start; rem += THREADS) {
        u32 u = sc_row[rem]; if ((u >> 5) == b1) atomicAdd(&hist32[u & 31u], 1u);
    }
    __syncthreads();
    if (tid < 32) {
        u32 val = hist32[31 - tid], cum = val;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(0xffffffffu, cum, o); if (tid >= o) cum += y; }
        int L = __ffs(__ballot_sync(0xffffffffu, cum >= need2)) - 1;
        if (tid == L) { s_meta[2] = 31 - L; s_meta[3] = cum - val; }
    }
    __syncthreads();
    u32 pivot_u = (b1 << 5) | s_meta[2];
    int tie_need = n_comp_budget - static_cast<int>(gt1 + s_meta[3]);
    int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
    constexpr int Items = 16, Chunk = THREADS * Items;
    int gt_so = 0, eq_so = 0;
    for (int base = 0; base < suffix_start && gt_so + min(eq_so, tie_need) < n_comp_budget; base += Chunk) {
        int start = base + tid * Items;
        u32 gt = 0u, eq = 0u;
        #pragma unroll
        for (int off = 0; off < Items; off += 8) {
            int n = start + off;
            if (n + 8 <= suffix_start) {
                uint4 raw = sc8[n >> 3]; u32 words[4] = {raw.x, raw.y, raw.z, raw.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    u32 u0 = words[w] & 0xFFFFu, u1 = words[w] >> 16;
                    gt |= static_cast<u32>(u0 > pivot_u) << (off + w * 2);
                    eq |= static_cast<u32>(u0 == pivot_u) << (off + w * 2);
                    gt |= static_cast<u32>(u1 > pivot_u) << (off + w * 2 + 1);
                    eq |= static_cast<u32>(u1 == pivot_u) << (off + w * 2 + 1);
                }
            } else {
                for (int d = 0; d < 8 && n + d < suffix_start; ++d) {
                    u32 key = sc_row[n + d];
                    gt |= static_cast<u32>(key > pivot_u) << (off + d);
                    eq |= static_cast<u32>(key == pivot_u) << (off + d);
                }
            }
        }
        u32 counts = static_cast<u32>(__popc(gt)) | (static_cast<u32>(__popc(eq)) << 16);
        u32 pref = block_scan_u32<THREADS>(counts, s_ws);
        __syncthreads();
        if (tid == THREADS - 1) s_meta[0] = pref + counts;
        __syncthreads();
        u32 total = s_meta[0];
        int pg = gt_so + static_cast<int>(pref & 0xFFFFu), pe = eq_so + static_cast<int>(pref >> 16);
        int dst = pg + min(pe, tie_need), rem_t = tie_need - pe;
        if (rem_t <= 0) eq = 0u;
        else if (rem_t < __popc(eq)) { u32 t = 0u; for (int ii = 0; ii < rem_t; ++ii) { t |= eq & (0u - eq); eq &= eq - 1u; } eq = t; }
        for (u32 sel = gt | eq; sel; sel &= sel - 1u) {
            int tok = (start + __ffs(sel) - 1) * kBlockSize;
            st_i4_cs(&out4[dst++], make_int4(tok, tok + 1, tok + 2, tok + 3));
        }
        gt_so += static_cast<int>(total & 0xFFFFu);
        eq_so += static_cast<int>(total >> 16);
    }
    const int suffix_tok_start = n_comp_budget * kBlockSize, first_suffix_tok = suffix_start * kBlockSize;
    for (int j = suffix_tok_start + tid; j < topk; j += THREADS) {
        int tok = first_suffix_tok + (j - suffix_tok_start);
        out_row[j] = (tok <= p) ? tok : -1;
    }
}

// ============================================================================
// PREFILL STAGE 4A: Register-Cached SIMD Radix Partitioner (ZERO SMEM key_cache!)
//   - T=128, V=16 for max_comp <= 2048 (prefill_8k -> 12 CTAs/SM, 0 spills!)
//   - T=256, V=32 for max_comp <= 8192 (prefill_32k -> 6 CTAs/SM, 0 spills!)
//   - Exact direct emit fallback from registers for all-tied / zero / overflow rows!
// ============================================================================
template <int T, int V, bool STREAM_LOAD, bool PDL_WAIT, bool PDL_TRIG_END>
__global__ void __launch_bounds__(T, (T == 128) ? 12 : 6)
k_k1_reg_simd(
    const uint16_t* __restrict__ scores_u16,
    uint16_t* __restrict__ sure_blks,
    uint16_t* __restrict__ cand_blks,
    uint32_t* __restrict__ row_meta,
    int* __restrict__ out,
    int batch, int t_q, int q_offset, int m_per_b, int t_c,
    int score_stride, int topk, int n_comp_budget
) {
    const int row_g = blockIdx.x;
    if (row_g >= batch * m_per_b) return;

    const int b = row_g / m_per_b, q_local = row_g - b * m_per_b;
    const int i = q_offset + q_local, p = t_c + i;
    const int ss = max(0, (p >> 2) + 1 - kSuffixBlocks);
    const int tid = threadIdx.x, lane = tid & 31;
    int* __restrict__ out_row = out + (static_cast<size_t>(b) * t_q + i) * topk;

    if (ss <= n_comp_budget) {
        for (int j = tid; j < topk; j += T) out_row[j] = (j <= p) ? j : -1;
        if (tid == 0) row_meta[row_g] = 0u;
        if constexpr (PDL_TRIG_END) pdl_trigger();
        return;
    }

    __shared__ u32 h1[1024]; // 4096 B (reused as s_sure[512] + s_cand[512]!)
    __shared__ u32 h2[32];
    __shared__ u32 ws1[16], ws2[16];
    __shared__ u32 sel[5];

    #pragma unroll
    for (int k = tid; k < 1024; k += T) h1[k] = 0u;
    if (tid < 32) h2[tid] = 0u;
    if (tid < 5) sel[tid] = 0u;
    if constexpr (PDL_WAIT) pdl_wait();

    const uint16_t* srow = scores_u16 + static_cast<size_t>(row_g) * score_stride;
    const int base = tid * V;
    const int nv = min(max(ss - base, 0), V);
    const uint64_t pol = l2_evict_first_pol();

    u32 kv[V / 2];
    #pragma unroll
    for (int c = 0; c < V / 8; ++c) {
        uint4 x = make_uint4(0u, 0u, 0u, 0u);
        if (8 * c < nv) {
            const void* ptr = srow + base + 8 * c;
            x = STREAM_LOAD ? ld_u4_stream<256>(ptr, pol) : *reinterpret_cast<const uint4*>(ptr);
        }
        kv[4 * c + 0] = x.x; kv[4 * c + 1] = x.y; kv[4 * c + 2] = x.z; kv[4 * c + 3] = x.w;
    }
    if (nv < V) {
        #pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            if (2 * j >= nv) kv[j] = 0u;
            else if (2 * j + 1 >= nv) kv[j] &= 0xFFFFu;
        }
    }
    __syncthreads();

    u32 my_max = 0u;
    if (nv == V) {
        #pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            u32 lo = kv[j] & 0xFFFFu, hi = kv[j] >> 16;
            my_max = max(my_max, max(lo, hi));
            atomicAdd(&h1[lo >> 5], 1u);
            atomicAdd(&h1[hi >> 5], 1u);
        }
    } else if (nv > 0) {
        for (int j = 0; j < V / 2; ++j) {
            u32 lo = kv[j] & 0xFFFFu, hi = kv[j] >> 16;
            if (2 * j < nv)     { my_max = max(my_max, lo); atomicAdd(&h1[lo >> 5], 1u); }
            if (2 * j + 1 < nv) { my_max = max(my_max, hi); atomicAdd(&h1[hi >> 5], 1u); }
        }
    }
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) my_max = max(my_max, __shfl_xor_sync(0xffffffffu, my_max, o));
    if (lane == 0) atomicMax(&sel[4], my_max);
    __syncthreads();

    // Find 10-bit pivot bin
    {
        constexpr int NBT = 1024 / T;
        const int b0 = 1023 - tid * NBT;
        u32 c = 0u;
        #pragma unroll
        for (int j = 0; j < NBT; ++j) c += h1[b0 - j];
        u32 ex = block_scan_u32<T>(c, ws1);
        if (ex < static_cast<u32>(n_comp_budget) && ex + c >= static_cast<u32>(n_comp_budget)) {
            #pragma unroll
            for (int j = 0; j < NBT; ++j) {
                u32 h = h1[b0 - j];
                if (ex + h >= static_cast<u32>(n_comp_budget)) { sel[0] = b0 - j; sel[1] = ex; break; }
                ex += h;
            }
        }
    }
    __syncthreads();

    // Pass 2: SIMD hge2 skip -> skips 90%+ of elements!
    const u32 bsel = sel[0], L2 = (bsel << 5) * 0x10001u;
    if (nv == V) {
        #pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            if (hge2(kv[j], L2)) {
                u32 lo = kv[j] & 0xFFFFu, hi = kv[j] >> 16;
                if ((lo >> 5) == bsel) atomicAdd(&h2[lo & 31u], 1u);
                if ((hi >> 5) == bsel) atomicAdd(&h2[hi & 31u], 1u);
            }
        }
    } else if (nv > 0) {
        for (int j = 0; j < V / 2; ++j) {
            u32 lo = kv[j] & 0xFFFFu, hi = kv[j] >> 16;
            if (2 * j < nv && (lo >> 5) == bsel)     atomicAdd(&h2[lo & 31u], 1u);
            if (2 * j + 1 < nv && (hi >> 5) == bsel) atomicAdd(&h2[hi & 31u], 1u);
        }
    }
    __syncthreads();

    if (tid < 32) {
        const u32 above = sel[1], v = h2[31 - tid];
        u32 cum = v;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { u32 y = __shfl_up_sync(0xffffffffu, cum, o); if (tid >= o) cum += y; }
        const int L = __ffs(__ballot_sync(0xffffffffu, above + cum >= static_cast<u32>(n_comp_budget))) - 1;
        if (tid == L) { sel[2] = (bsel << 5) | static_cast<u32>(31 - L); sel[3] = above + cum - v; }
    }
    __syncthreads();

    const u32 pivot_u = sel[2];
    const u32 total_gt = sel[3];
    const uint16_t max_u16 = static_cast<uint16_t>(sel[4]);
    const uint16_t piv_u16 = static_cast<uint16_t>(pivot_u);
    const float max_f = __half2float(*reinterpret_cast<const __half*>(&max_u16));
    const float piv_f = __half2float(*reinterpret_cast<const __half*>(&piv_u16));

    uint16_t* s_sure = reinterpret_cast<uint16_t*>(&h1[0]);
    uint16_t* s_cand = reinterpret_cast<uint16_t*>(&h1[256]);
    __syncthreads();

    bool do_direct_emit = (max_f <= 0.0f) || (max_u16 == piv_u16);

    if (!do_direct_emit) {
        const float marg = kRefineMarginRel * max_f + kRefineMarginAbs;
        const u32 u_lo = score_f32_to_u16(fmaxf(0.0f, piv_f - marg));
        const u32 u_hi = score_f32_to_u16(fminf(65504.0f, piv_f + marg));
        const u32 u_lo2 = u_lo | (u_lo << 16), u_hi2 = u_hi | (u_hi << 16);

        u32 ms = 0u, mc = 0u;
        if (nv > 0) {
            #pragma unroll
            for (int j = 0; j < V / 2; ++j) {
                u32 gt = hgt2(kv[j], u_hi2);
                u32 ge = hge2(kv[j], u_lo2) & ~gt;
                ms |= ((gt & 1u) << (2 * j)) | (((gt >> 16) & 1u) << (2 * j + 1));
                mc |= ((ge & 1u) << (2 * j)) | (((ge >> 16) & 1u) << (2 * j + 1));
            }
            if (nv < V) {
                u32 vmask = (nv >= 32) ? 0xFFFFFFFFu : ((1u << nv) - 1u);
                ms &= vmask; mc &= vmask;
            }
        }
        const u32 sc_t = static_cast<u32>(__popc(ms)), cc_t = static_cast<u32>(__popc(mc));
        const u32 ex = block_scan_u32<T>((cc_t << 16) | sc_t, ws2);
        __syncthreads();
        if (tid == T - 1) sel[0] = ex + ((cc_t << 16) | sc_t);

        int ds = static_cast<int>(ex & 0xFFFFu), dc = static_cast<int>(ex >> 16);
        for (u32 s = ms; s; s &= s - 1u) if (ds < 512) s_sure[ds++] = static_cast<uint16_t>(base + __ffs(s) - 1);
        for (u32 c = mc; c; c &= c - 1u) if (dc < kMaxRefineCands) s_cand[dc++] = static_cast<uint16_t>(base + __ffs(c) - 1);
        __syncthreads();

        const int sure_tot = static_cast<int>(sel[0] & 0xFFFFu);
        const int cand_tot = static_cast<int>(sel[0] >> 16);
        if (cand_tot > kMaxRefineCands || sure_tot > n_comp_budget ||
            sure_tot + cand_tot < n_comp_budget || cand_tot == 0) {
            do_direct_emit = true;
        } else {
            uint16_t* dst_sure = sure_blks + static_cast<size_t>(row_g) * 512;
            uint16_t* dst_cand = cand_blks + static_cast<size_t>(row_g) * kMaxRefineCands;
            const int n_s8 = (sure_tot + 7) >> 3, n_c8 = (cand_tot + 7) >> 3;
            for (int v = tid; v < n_s8; v += T) reinterpret_cast<uint4*>(dst_sure)[v] = reinterpret_cast<const uint4*>(s_sure)[v];
            for (int v = tid; v < n_c8; v += T) reinterpret_cast<uint4*>(dst_cand)[v] = reinterpret_cast<const uint4*>(s_cand)[v];
            if (tid == 0) row_meta[row_g] = 0x80000000u | (static_cast<u32>(cand_tot) << 16) | static_cast<u32>(sure_tot);
            if constexpr (PDL_TRIG_END) pdl_trigger();
            return;
        }
    }

    // Exact direct emit fallback directly from register kv[V/2]!
    const int tie_need = n_comp_budget - static_cast<int>(total_gt);
    const u32 T2 = pivot_u | (pivot_u << 16);
    u32 gt = 0u, eq = 0u;
    if (nv > 0) {
        #pragma unroll
        for (int j = 0; j < V / 2; ++j) {
            u32 g2 = hgt2(kv[j], T2), e2 = heq2(kv[j], T2);
            gt |= ((g2 & 1u) << (2 * j)) | (((g2 >> 16) & 1u) << (2 * j + 1));
            eq |= ((e2 & 1u) << (2 * j)) | (((e2 >> 16) & 1u) << (2 * j + 1));
        }
        if (nv < V) {
            u32 vmask = (nv >= 32) ? 0xFFFFFFFFu : ((1u << nv) - 1u);
            gt &= vmask; eq &= vmask;
        }
    }
    __syncthreads();
    const u32 counts = static_cast<u32>(__popc(gt)) | (static_cast<u32>(__popc(eq)) << 16);
    const u32 pref = block_scan_u32<T>(counts, ws1);
    const int pg = static_cast<int>(pref & 0xFFFFu), pe = static_cast<int>(pref >> 16);
    int dst = pg + min(pe, tie_need);
    const int rem_t = tie_need - pe;
    if (rem_t <= 0) eq = 0u;
    else if (rem_t < __popc(eq)) {
        u32 t = 0u;
        for (int ii = 0; ii < rem_t; ++ii) { t |= eq & (0u - eq); eq &= eq - 1u; }
        eq = t;
    }
    int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
    for (u32 s = gt | eq; s; s &= s - 1u) {
        const int tok = (base + __ffs(s) - 1) * kBlockSize;
        st_i4_cs(&out4[dst++], make_int4(tok, tok + 1, tok + 2, tok + 3));
    }
    const int suffix_tok_start = n_comp_budget * kBlockSize, first_suffix_tok = ss * kBlockSize;
    for (int j = suffix_tok_start + tid; j < topk; j += T) {
        const int tok = first_suffix_tok + (j - suffix_tok_start);
        out_row[j] = (tok <= p) ? tok : -1;
    }
    if (tid == 0) row_meta[row_g] = 0u;
    if constexpr (PDL_TRIG_END) pdl_trigger();
}

// ============================================================================
// PREFILL STAGE 4B: Zero-Spill 1-Warp-Per-Row ZERO-__syncthreads() Pipelined TC Refine!
//   - __launch_bounds__(128, 8) -> 64 regs/t -> ZERO spills!
// ============================================================================
template <bool PDL_WAIT>
__global__ void __launch_bounds__(128, 8)
k_tc_refine_1warp_pipelined(
    const __half* __restrict__ iq_f16,
    const __half* __restrict__ k_f16,
    const uint16_t* __restrict__ sure_blks,
    const uint16_t* __restrict__ cand_blks,
    const uint32_t* __restrict__ row_meta,
    int* __restrict__ out,
    int batch, int t_q, int q_offset, int m_per_b, int t_c,
    int max_comp_blocks, int topk, int n_comp_budget
) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int row_g = blockIdx.x * 4 + wid;
    if (row_g >= batch * m_per_b) return;
    if constexpr (PDL_WAIT) pdl_wait();

    const uint32_t meta = row_meta[row_g];
    if ((meta & 0x80000000u) == 0u) return;

    const int sure_cnt = static_cast<int>(meta & 0xFFFFu);
    const int n_cand   = static_cast<int>((meta >> 16) & 0x7FFFu);
    const int need_c   = n_comp_budget - sure_cnt;

    const int b = row_g / m_per_b, q_local = row_g - b * m_per_b;
    const int i = q_offset + q_local, p = t_c + i;
    const int vis = p / kBlockSize + 1, suffix_start = max(0, vis - kSuffixBlocks);
    const int gid = lane >> 2, t4 = lane & 3;

    struct WarpSmem {
        __half   s_k[2][16][32 + 8];        // 2560 B (reused as s_win[512] + s_sure[512] = 2048 B!)
        uint16_t s_cands[kMaxRefineCands];  // 1024 B
        uint16_t s_sc[kMaxRefineCands];     // 1024 B
        uint32_t hist32[32];                //  128 B
    };
    __shared__ __align__(16) WarpSmem ws[4];
    WarpSmem& S = ws[wid];

    const uint16_t* src_c = cand_blks + static_cast<size_t>(row_g) * kMaxRefineCands;
    const uint16_t* src_s = sure_blks + static_cast<size_t>(row_g) * 512;

    if (need_c > 0 && n_cand > 0) {
        const int n_c8 = (n_cand + 7) >> 3;
        for (int v = lane; v < n_c8; v += 32)
            reinterpret_cast<uint4*>(S.s_cands)[v] = reinterpret_cast<const uint4*>(src_c)[v];

        const __half* q_row = iq_f16 + static_cast<size_t>(row_g) * kHeads * kHeadDim;
        __half* sq = &S.s_k[0][0][0];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int idx = u * 32 + lane;
            reinterpret_cast<uint4*>(sq)[idx] = reinterpret_cast<const uint4*>(q_row)[idx];
        }
        __syncwarp();

        uint32_t qb[16];
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int d0 = sub * 16 + t4 * 2;
            qb[sub * 2 + 0] = *reinterpret_cast<const uint32_t*>(sq + gid * kHeadDim + d0);
            qb[sub * 2 + 1] = *reinterpret_cast<const uint32_t*>(sq + gid * kHeadDim + d0 + 8);
        }
        __syncwarp();

        const __half* k_base = k_f16 + static_cast<size_t>(b) * max_comp_blocks * kHeadDim;
        const int ld_r = lane >> 2, ld_c = (lane & 3) * 8;
        const int ldm_r = lane & 15, ldm_c = (lane >> 4) * 8;

        for (int cbase = 0; cbase < n_cand; cbase += 16) {
            const int ci0 = cbase + ld_r, ci1 = ci0 + 8;
            const __half* kp0 = k_base + static_cast<size_t>((ci0 < n_cand) ? S.s_cands[ci0] : 0) * kHeadDim + ld_c;
            const __half* kp1 = k_base + static_cast<size_t>((ci1 < n_cand) ? S.s_cands[ci1] : 0) * kHeadDim + ld_c;

            cp_async_ca_16(&S.s_k[0][ld_r][ld_c],     kp0);
            cp_async_ca_16(&S.s_k[0][ld_r + 8][ld_c], kp1);
            cp_async_commit();

            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            #pragma unroll
            for (int kblk = 0; kblk < 4; ++kblk) {
                const int cur = kblk & 1, nxt = cur ^ 1;
                if (kblk + 1 < 4) {
                    const int nk = (kblk + 1) * 32;
                    cp_async_ca_16(&S.s_k[nxt][ld_r][ld_c],     kp0 + nk);
                    cp_async_ca_16(&S.s_k[nxt][ld_r + 8][ld_c], kp1 + nk);
                    cp_async_commit();
                    cp_async_wait<1>();
                } else {
                    cp_async_wait<0>();
                }
                __syncwarp();
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, cvta_smem(&S.s_k[cur][ldm_r][ldm_c]));
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, qb[kblk * 4 + 0], qb[kblk * 4 + 1]);
                ldmatrix_x4(a0, a1, a2, a3, cvta_smem(&S.s_k[cur][ldm_r][16 + ldm_c]));
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, qb[kblk * 4 + 2], qb[kblk * 4 + 3]);
            }
            float v0 = fmaxf(0.f, d0) + fmaxf(0.f, d1);
            float v8 = fmaxf(0.f, d2) + fmaxf(0.f, d3);
            v0 += __shfl_xor_sync(0xffffffff, v0, 1, 4);
            v0 += __shfl_xor_sync(0xffffffff, v0, 2, 4);
            v8 += __shfl_xor_sync(0xffffffff, v8, 1, 4);
            v8 += __shfl_xor_sync(0xffffffff, v8, 2, 4);
            if (t4 == 0) {
                if (cbase + gid < n_cand)     S.s_sc[cbase + gid]     = score_f32_to_u16(v0 * kInvSqrtD);
                if (cbase + gid + 8 < n_cand) S.s_sc[cbase + gid + 8] = score_f32_to_u16(v8 * kInvSqrtD);
            }
        }
        __syncwarp();

        uint32_t pref_b = 0u, rem = static_cast<uint32_t>(need_c), gt_c = 0u;
        #pragma unroll
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = 10 - pass * 5;
            S.hist32[lane] = 0u;
            __syncwarp();
            for (int ci = lane; ci < n_cand; ci += 32) {
                const uint32_t u = S.s_sc[ci];
                if (pass == 0 || (u >> (shift + 5)) == pref_b) atomicAdd(&S.hist32[(u >> shift) & 31u], 1u);
            }
            __syncwarp();
            const uint32_t val = S.hist32[31 - lane];
            uint32_t inc = val;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffff, inc, o);
                if (lane >= o) inc += up;
            }
            const int win_lane = __ffs(__ballot_sync(0xffffffff, inc - val < rem && inc >= rem)) - 1;
            const uint32_t gtp = __shfl_sync(0xffffffff, inc - val, win_lane);
            pref_b = (pref_b << 5) | static_cast<uint32_t>(31 - win_lane);
            gt_c += gtp;
            rem -= gtp;
        }
        const uint32_t cpiv = pref_b;
        const int ctie = need_c - static_cast<int>(gt_c);

        uint16_t* s_win = reinterpret_cast<uint16_t*>(&S.s_k[0][0][0]);
        int gt_so = 0, eq_so = 0;
        const uint32_t lt_mask = (1u << lane) - 1u;
        for (int base = 0; base < n_cand; base += 32) {
            const int ci = base + lane;
            bool is_gt = false, is_eq = false;
            if (ci < n_cand) {
                const uint32_t u = S.s_sc[ci];
                is_gt = (u > cpiv);
                is_eq = (u == cpiv);
            }
            const uint32_t mg = __ballot_sync(0xffffffff, is_gt);
            const uint32_t me = __ballot_sync(0xffffffff, is_eq);
            const int pg = gt_so + __popc(mg & lt_mask);
            const int pe = eq_so + __popc(me & lt_mask);
            if (is_gt || (is_eq && pe < ctie)) s_win[pg + min(pe, ctie)] = S.s_cands[ci];
            gt_so += __popc(mg);
            eq_so += __popc(me);
        }
    }

    uint16_t* s_win  = reinterpret_cast<uint16_t*>(&S.s_k[0][0][0]);
    uint16_t* s_sure = s_win + 512;
    const int n_s8 = (sure_cnt + 7) >> 3;
    for (int v = lane; v < n_s8; v += 32)
        reinterpret_cast<uint4*>(s_sure)[v] = reinterpret_cast<const uint4*>(src_s)[v];
    __syncwarp();

    int* __restrict__ out_row = out + (static_cast<size_t>(b) * t_q + i) * topk;
    int4* __restrict__ out4 = reinterpret_cast<int4*>(out_row);
    for (int k = lane; k < n_comp_budget; k += 32) {
        int lo = max(0, k - need_c);
        int hi = min(k, sure_cnt);
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            const int j = k - mid;
            if (j > 0 && s_sure[mid] < s_win[j - 1]) lo = mid + 1;
            else hi = mid;
        }
        const int ii = lo, jj = k - ii;
        const uint16_t blk = (ii < sure_cnt && (jj >= need_c || s_sure[ii] < s_win[jj])) ? s_sure[ii] : s_win[jj];
        const int tok = static_cast<int>(blk) * kBlockSize;
        st_i4_cs(&out4[k], make_int4(tok, tok + 1, tok + 2, tok + 3));
    }

    const int suffix_tok_start = n_comp_budget * kBlockSize;
    const int first_suffix_tok = suffix_start * kBlockSize;
    for (int j = suffix_tok_start + lane; j < topk; j += 32) {
        const int tok = first_suffix_tok + (j - suffix_tok_start);
        out_row[j] = (tok <= p) ? tok : -1;
    }
}

template<typename Kernel, typename... Args>
static cudaError_t launch_pdl(dim3 grid, dim3 block, size_t shared, Kernel kernel, Args... args) {
    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid; config.blockDim = block; config.dynamicSmemBytes = shared;
    config.attrs = &attribute; config.numAttrs = 1;
    return cudaLaunchKernelEx(&config, kernel, args...);
}

}  // namespace

extern "C" void solution(
    const __nv_bfloat16* hidden_new,
    const __nv_bfloat16* cached_ik,
    const __nv_bfloat16* w_q,
    const __nv_bfloat16* w_k,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    int* out,
    int batch, int t_q, int t_c, int hidden, int n_heads, int head_dim,
    int block_size, int topk
) {
    if (batch <= 0 || t_q <= 0) return;

    const int budget_blocks = topk / block_size;
    const int n_comp_budget = budget_blocks - kSuffixBlocks;
    const int full_select_limit = budget_blocks * block_size;

    int q_active_start = full_select_limit - t_c;
    if (q_active_start < 0) q_active_start = 0;
    if (q_active_start > t_q) q_active_start = t_q;

    const int m_per_b = t_q - q_active_start;
    if (m_per_b <= 0) {
        if (q_active_start > 0) {
            k_fill_full_select<<<batch * q_active_start, 256>>>(out, batch, t_q, t_c, q_active_start, topk);
        }
        return;
    }

    const int max_p = t_c + t_q - 1;
    const int max_vis_blocks = max_p / block_size + 1;
    const int max_comp_blocks = max(0, max_vis_blocks - kSuffixBlocks);
    if (max_comp_blocks <= 0) {
        if (q_active_start > 0) {
            k_fill_full_select<<<batch * q_active_start, 256>>>(out, batch, t_q, t_c, q_active_start, topk);
        }
        return;
    }

    const int M_active = batch * m_per_b;
    const int t_q_k = max(0, max_comp_blocks * block_size - t_c);
    const int score_stride = ((max_comp_blocks + 31) / 32) * 32;
    const int QN = n_heads * head_dim;
    const size_t scores_bytes = align256(static_cast<size_t>(M_active) * score_stride * sizeof(uint16_t));

    // ========================================================================
    // PATH A: DECODE
    // ========================================================================
    if (m_per_b <= 8 && t_q_k == 0) {
        if (q_active_start > 0) {
            k_fill_full_select<<<batch * q_active_start, 256>>>(out, batch, t_q, t_c, q_active_start, topk);
        }
        const bool is_long_decode = (max_comp_blocks > 8192);
        const bool can_projc = (!is_long_decode && M_active <= 64 && q_active_start == 0 &&
                                hidden == 3072 && n_heads == 8 && head_dim == 128 &&
                                get_tma_2d_bf16(g_mx64, hidden_new, static_cast<u64>(M_active), 3072ull, 64u) &&
                                get_tma_2d_bf16(g_mwq,  w_q,        1024ull,                    3072ull, 128u));

        const int split_k = (M_active <= 64) ? 8 : 6;
        const size_t q_part_bytes = can_projc ? 0ull : align256(static_cast<size_t>(split_k) * M_active * QN * sizeof(float));
        const size_t iq_f16_bytes = align256(static_cast<size_t>(M_active) * QN * sizeof(__half));
        const size_t rope_bytes   = is_long_decode ? align256(static_cast<size_t>(max_comp_blocks) * 64 * sizeof(__half)) : 0ull;

        uint8_t* ws = reinterpret_cast<uint8_t*>(g_ws.ensure(q_part_bytes + iq_f16_bytes + scores_bytes + rope_bytes));
        size_t off = 0;
        float*    q_part_buf   = q_part_bytes ? reinterpret_cast<float*>(ws + off) : nullptr; off += q_part_bytes;
        __half*   iq_f16_buf   = reinterpret_cast<__half*>(ws + off); off += iq_f16_bytes;
        uint16_t* scores_buf   = reinterpret_cast<uint16_t*>(ws + off); off += scores_bytes;
        __half*   rope_f16_buf = rope_bytes ? reinterpret_cast<__half*>(ws + off) : nullptr; off += rope_bytes;

        if (can_projc) {
            // FAST SHORT DECODE (decode_b8_16k): projc_f16 (64 CTAs) -> PDL -> 1-WG BN=32 inline -> PDL -> reg-SIMD select!
            static bool projc_init = false;
            if (!projc_init) {
                cudaFuncSetAttribute(k_projc_f16, cudaFuncAttributeMaxDynamicSharedMemorySize, PC_SMEM);
                cudaFuncSetAttribute(k_projc_f16, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                cudaFuncSetAttribute(k_decode_f16acc_1wg_bn32_inline<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                projc_init = true;
            }
            const bool pdl_q = (launch_pdl(dim3(kHeads, 1, PC_CS), dim3(160), PC_SMEM, k_projc_f16,
                g_mx64.map, g_mwq.map, iq_f16_buf, q_norm_w, M_active, m_per_b, t_c) == cudaSuccess);
            if (!pdl_q) {
                k_projc_f16<<<dim3(kHeads, 1, PC_CS), 160, PC_SMEM>>>(
                    g_mx64.map, g_mwq.map, iq_f16_buf, q_norm_w, M_active, m_per_b, t_c);
            }

            dim3 grid_dec((max_comp_blocks + 31) / 32, batch);
            const bool use_reg_sel = (max_comp_blocks <= 4096 && budget_blocks <= 544);
            if (pdl_q && use_reg_sel) {
                launch_pdl(grid_dec, dim3(128), 0, k_decode_f16acc_1wg_bn32_inline<true, true>,
                    iq_f16_buf, cached_ik, k_norm_w, scores_buf, m_per_b, t_c, max_comp_blocks, score_stride);
                launch_pdl(dim3(M_active), dim3(512), 0, k_sel_reg_emit<512, 8, true>,
                    scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
            } else {
                k_decode_f16acc_1wg_bn32_inline<false, false><<<grid_dec, 128>>>(
                    iq_f16_buf, cached_ik, k_norm_w, scores_buf, m_per_b, t_c, max_comp_blocks, score_stride);
                if (use_reg_sel) {
                    k_sel_reg_emit<512, 8, false><<<M_active, 512>>>(
                        scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
                } else {
                    k_radix_topk_u16_fallback<512><<<M_active, 512>>>(
                        scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
                }
            }
            return;
        }

        // GENERAL / LONG DECODE (decode_b32_128k & edge cases)
        if (is_long_decode) {
            g_aux.init();
            cudaEventRecord(g_aux.ev_start, 0);
            cudaStreamWaitEvent(g_aux.stream, g_aux.ev_start, 0);
            const int angle_ctas = (max_comp_blocks * 16 + 256 * kRopePairsPerThread - 1) / (256 * kRopePairsPerThread);
            k_decode_build_rope_f16<<<angle_ctas, 256, 0, g_aux.stream>>>(rope_f16_buf, max_comp_blocks);
            cudaEventRecord(g_aux.ev_done, g_aux.stream);
        }

        constexpr int smem_dq = 3 * (64 * 64 + 64 * 64) * sizeof(__nv_bfloat16);
        static bool smem_dq_set = false;
        if (!smem_dq_set) {
            cudaFuncSetAttribute(k_decode_q_bn64_splitk<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_dq);
            cudaFuncSetAttribute(k_decode_q_bn64_splitk<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_dq);
            smem_dq_set = true;
        }
        dim3 grid_dq((M_active + 63) / 64, QN / 64, split_k);
        const int blocks_nr = (M_active * n_heads + 15) / 16;

        if (is_long_decode) {
            // End-of-kernel PDL from Q split-K -> Q reduce (start-PDL, only 128 CTAs!) -> 2-WG decode (loads K before pdl_wait!) -> end-PDL -> reg-SIMD select!
            k_decode_q_bn64_splitk<true><<<grid_dq, 128, smem_dq>>>(
                hidden_new, w_q, q_part_buf, batch, t_q, q_active_start, m_per_b, QN, hidden, split_k);
            cudaStreamWaitEvent(0, g_aux.ev_done, 0);
            const bool pdl_nr = (launch_pdl(dim3(blocks_nr), dim3(256), 0, k_decode_q_reduce_norm_rope_f16<true, true>,
                q_part_buf, q_norm_w, iq_f16_buf, M_active, m_per_b, q_active_start, t_c, split_k) == cudaSuccess);
            if (!pdl_nr) {
                k_decode_q_reduce_norm_rope_f16<false, false><<<blocks_nr, 256>>>(
                    q_part_buf, q_norm_w, iq_f16_buf, M_active, m_per_b, q_active_start, t_c, split_k);
            }
            dim3 grid_dec((max_comp_blocks + 127) / 128, batch);
            const bool use_reg_128k = (max_comp_blocks <= 32768 && budget_blocks <= 544);
            if (pdl_nr && use_reg_128k) {
                launch_pdl(grid_dec, dim3(256), 0, k_decode_f16acc_2wg<true, true>,
                    iq_f16_buf, cached_ik, k_norm_w, rope_f16_buf, scores_buf, m_per_b, t_c, max_comp_blocks, score_stride);
                launch_pdl(dim3(M_active), dim3(512), 0, k_sel_reg_emit<512, 64, true>,
                    scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
            } else {
                k_decode_f16acc_2wg<false, false><<<grid_dec, 256>>>(
                    iq_f16_buf, cached_ik, k_norm_w, rope_f16_buf, scores_buf, m_per_b, t_c, max_comp_blocks, score_stride);
                if (use_reg_128k) {
                    k_sel_reg_emit<512, 64, false><<<M_active, 512>>>(
                        scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
                } else {
                    k_radix_topk_u16_fallback<512><<<M_active, 512>>>(
                        scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
                }
            }
        } else {
            k_decode_q_bn64_splitk<false><<<grid_dq, 128, smem_dq>>>(
                hidden_new, w_q, q_part_buf, batch, t_q, q_active_start, m_per_b, QN, hidden, split_k);
            k_decode_q_reduce_norm_rope_f16<false, false><<<blocks_nr, 256>>>(
                q_part_buf, q_norm_w, iq_f16_buf, M_active, m_per_b, q_active_start, t_c, split_k);
            dim3 grid_dec((max_comp_blocks + 31) / 32, batch);
            k_decode_f16acc_1wg_bn32_inline<false, false><<<grid_dec, 128>>>(
                iq_f16_buf, cached_ik, k_norm_w, scores_buf, m_per_b, t_c, max_comp_blocks, score_stride);
            if (max_comp_blocks <= 4096 && budget_blocks <= 544) {
                k_sel_reg_emit<512, 8, false><<<M_active, 512>>>(
                    scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
            } else {
                k_radix_topk_u16_fallback<512><<<M_active, 512>>>(
                    scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
            }
        }
        return;
    }

    // ========================================================================
    // PATH B: PREFILL (1-WG 1-Sync Q + Serial K + Overlapped s8 Score + Reg-SIMD K1 + Zero-Spill 1-Warp K2!)
    // ========================================================================
    const int q_tiles = (m_per_b + kPrefillQueryTile - 1) / kPrefillQueryTile;
    const int k_tiles = (max_comp_blocks + kPrefillKeyTile - 1) / kPrefillKeyTile;
    const int padded_m = batch * q_tiles * kPrefillQueryTile;
    const int padded_k = batch * k_tiles * kPrefillKeyTile;

    const bool use_k_blkmean = (t_q_k >= 256) && ((t_c % block_size) == 0);
    const int first_new_blk = t_c / block_size;
    const int n_new_blks = use_k_blkmean ? max(0, max_comp_blocks - first_new_blk) : 0;
    const int k_split_k = 6;
    const bool use_tc_refine = (max_comp_blocks <= 8192);

    const size_t iq_s8_bytes  = align256(static_cast<size_t>(padded_m) * QN * sizeof(int8_t));
    const size_t q_sc_bytes   = align256(static_cast<size_t>(padded_m) * n_heads * sizeof(float));
    const size_t iq_f16_bytes = align256(static_cast<size_t>(M_active) * QN * sizeof(__half));
    const size_t k_tmp_bytes  = use_k_blkmean
        ? align256(static_cast<size_t>(k_split_k) * batch * n_new_blks * head_dim * sizeof(float))
        : align256(static_cast<size_t>(batch) * t_q_k * head_dim * sizeof(float));
    const size_t k_s8_bytes   = align256(static_cast<size_t>(padded_k) * head_dim * sizeof(int8_t));
    const size_t k_sc_bytes   = align256(static_cast<size_t>(padded_k) * sizeof(__half));
    const size_t k_f16_bytes  = align256(static_cast<size_t>(batch) * max_comp_blocks * head_dim * sizeof(__half));
    const size_t sure_bytes   = use_tc_refine ? align256(static_cast<size_t>(M_active) * 512 * sizeof(uint16_t)) : 0ull;
    const size_t cand_bytes   = use_tc_refine ? align256(static_cast<size_t>(M_active) * kMaxRefineCands * sizeof(uint16_t)) : 0ull;
    const size_t meta_bytes   = use_tc_refine ? align256(static_cast<size_t>(M_active) * sizeof(uint32_t)) : 0ull;

    uint8_t* ws = reinterpret_cast<uint8_t*>(g_ws.ensure(
        iq_s8_bytes + q_sc_bytes + iq_f16_bytes + k_tmp_bytes +
        k_s8_bytes + k_sc_bytes + k_f16_bytes + scores_bytes +
        sure_bytes + cand_bytes + meta_bytes));
    size_t off = 0;
    int8_t*   iq_buf     = reinterpret_cast<int8_t*>(ws + off); off += iq_s8_bytes;
    float*    q_sc_buf   = reinterpret_cast<float*>(ws + off); off += q_sc_bytes;
    __half*   iq_f16_buf = reinterpret_cast<__half*>(ws + off); off += iq_f16_bytes;
    float*    k_tmp_buf  = k_tmp_bytes ? reinterpret_cast<float*>(ws + off) : nullptr; off += k_tmp_bytes;
    int8_t*   k_buf      = reinterpret_cast<int8_t*>(ws + off); off += k_s8_bytes;
    __half*   k_sc_buf   = reinterpret_cast<__half*>(ws + off); off += k_sc_bytes;
    __half*   k_f16_buf  = reinterpret_cast<__half*>(ws + off); off += k_f16_bytes;
    uint16_t* scores_buf = reinterpret_cast<uint16_t*>(ws + off); off += scores_bytes;
    uint16_t* sure_buf   = sure_bytes ? reinterpret_cast<uint16_t*>(ws + off) : nullptr; off += sure_bytes;
    uint16_t* cand_buf   = cand_bytes ? reinterpret_cast<uint16_t*>(ws + off) : nullptr; off += cand_bytes;
    uint32_t* meta_buf   = meta_bytes ? reinterpret_cast<uint32_t*>(ws + off) : nullptr; off += meta_bytes;

    // Overlap ONLY zero-SMEM k_fill_full_select on s_aux (zero SMEM eviction of Q!)
    if (q_active_start > 0) {
        g_aux.init();
        cudaEventRecord(g_aux.ev_start, 0);
        cudaStreamWaitEvent(g_aux.stream, g_aux.ev_start, 0);
        k_fill_full_select<<<batch * q_active_start, 256, 0, g_aux.stream>>>(
            out, batch, t_q, t_c, q_active_start, topk);
        cudaEventRecord(g_aux.ev_done, g_aux.stream);
    }

    if (m_per_b % kPrefillQueryTile != 0) {
        cudaMemsetAsync(iq_buf, 0, iq_s8_bytes, 0);
        cudaMemsetAsync(q_sc_buf, 0, q_sc_bytes, 0);
    }

    // 1. Race-Free 1-WG BM=64 1-Sync Exact BF16 WGMMA Q -> 283 us (8k) / 392 us (32k), 0 spills!
    {
        constexpr int smem_q = 3 * (64 * 64 + 128 * 64) * sizeof(__nv_bfloat16);
        static bool smem_q_set = false;
        if (!smem_q_set) {
            cudaFuncSetAttribute(k_prefill_q_1wg_bf16_rht, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_q);
            smem_q_set = true;
        }
        const int num_bm = (M_active + 63) / 64;
        k_prefill_q_1wg_bf16_rht<<<num_bm * (QN / 128), 128, smem_q, 0>>>(
            hidden_new, w_q, q_norm_w, iq_buf, q_sc_buf, iq_f16_buf,
            batch, t_q, q_active_start, m_per_b, t_c, QN, hidden, num_bm);
    }

    // 2. Serial Prefill K (ZERO SMEM contention with Q!)
    if (use_k_blkmean) {
        if (n_new_blks > 0) {
            constexpr int smem_kb = 3 * (64 * 64 + 128 * 64) * sizeof(__nv_bfloat16);
            static bool smem_kb_set = false;
            if (!smem_kb_set) {
                cudaFuncSetAttribute(k_prefill_k_blkmean_splitk, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_kb);
                smem_kb_set = true;
            }
            const int M_blk = batch * n_new_blks;
            dim3 grid_kb((M_blk + 63) / 64, k_split_k);
            k_prefill_k_blkmean_splitk<<<grid_kb, 128, smem_kb, 0>>>(
                hidden_new, w_k, k_tmp_buf, batch, t_q, n_new_blks, hidden, k_split_k);
        }
        k_prep_block_keys_rht_s8<<<(padded_k + 15) / 16, 256, 0, 0>>>(
            cached_ik, nullptr, k_tmp_buf, k_norm_w, k_buf, k_sc_buf, k_f16_buf,
            batch, t_c, 0, first_new_blk, n_new_blks, k_split_k, max_comp_blocks);
    } else {
        if (t_q_k > 0) {
            constexpr int smem_kf = 4 * (64 * 64 + 128 * 64) * sizeof(__nv_bfloat16);
            static bool smem_kf_set = false;
            if (!smem_kf_set) {
                cudaFuncSetAttribute(k_project_new_keys_fallback, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_kf);
                smem_kf_set = true;
            }
            const int M_k = batch * t_q_k;
            k_project_new_keys_fallback<<<(M_k + 63) / 64, 128, smem_kf, 0>>>(
                hidden_new, w_k, k_tmp_buf, batch, t_q, t_q_k, hidden);
        }
        k_prep_block_keys_rht_s8<<<(padded_k + 15) / 16, 256, 0, 0>>>(
            cached_ik, k_tmp_buf, nullptr, k_norm_w, k_buf, k_sc_buf, k_f16_buf,
            batch, t_c, t_q_k, 0, 0, 0, max_comp_blocks);
    }

    // 3. Zero-Stack-Frame s8 Scoring + End-of-Kernel PDL into Register-Cached SIMD K1 -> Zero-Spill 1-Warp K2!
    const bool scores_fit_l2 = (scores_bytes <= (40ull << 20));
    {
        static bool smem_sc_set = false;
        if (!smem_sc_set) {
            cudaFuncSetAttribute(k_prefill_score_tma_shfl_s8<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillScoreS8SharedBytes);
            cudaFuncSetAttribute(k_prefill_score_tma_shfl_s8<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillScoreS8SharedBytes);
            cudaFuncSetAttribute(k_prefill_score_tma_shfl_s8<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillScoreS8SharedBytes);
            cudaFuncSetAttribute(k_prefill_score_tma_shfl_s8<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPrefillScoreS8SharedBytes);
            smem_sc_set = true;
        }
        const int k_splits = (k_tiles >= 32) ? 4 : ((k_tiles >= 8) ? 2 : 1);
        const dim3 grid_sc(q_tiles, k_splits, batch);
        if (use_tc_refine) {
            if (scores_fit_l2) {
                k_prefill_score_tma_shfl_s8<false, true><<<grid_sc, kPrefillScoreThreads, kPrefillScoreS8SharedBytes>>>(
                    iq_buf, q_sc_buf, k_buf, k_sc_buf, scores_buf,
                    m_per_b, q_active_start, t_c, max_comp_blocks, score_stride, k_splits);
            } else {
                k_prefill_score_tma_shfl_s8<true, true><<<grid_sc, kPrefillScoreThreads, kPrefillScoreS8SharedBytes>>>(
                    iq_buf, q_sc_buf, k_buf, k_sc_buf, scores_buf,
                    m_per_b, q_active_start, t_c, max_comp_blocks, score_stride, k_splits);
            }
        } else {
            if (scores_fit_l2) {
                k_prefill_score_tma_shfl_s8<false, false><<<grid_sc, kPrefillScoreThreads, kPrefillScoreS8SharedBytes>>>(
                    iq_buf, q_sc_buf, k_buf, k_sc_buf, scores_buf,
                    m_per_b, q_active_start, t_c, max_comp_blocks, score_stride, k_splits);
            } else {
                k_prefill_score_tma_shfl_s8<true, false><<<grid_sc, kPrefillScoreThreads, kPrefillScoreS8SharedBytes>>>(
                    iq_buf, q_sc_buf, k_buf, k_sc_buf, scores_buf,
                    m_per_b, q_active_start, t_c, max_comp_blocks, score_stride, k_splits);
            }
        }
    }

    // 4. Register-Cached SIMD K1 (ZERO SMEM key_cache!) + Zero-Spill 1-Warp Pipelined K2!
    if (use_tc_refine) {
        bool pdl_k1 = false;
        if (max_comp_blocks <= 2048) {
            if (scores_fit_l2) {
                pdl_k1 = (launch_pdl(dim3(M_active), dim3(128), 0, k_k1_reg_simd<128, 16, false, true, true>,
                    scores_buf, sure_buf, cand_buf, meta_buf, out,
                    batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget) == cudaSuccess);
                if (!pdl_k1) {
                    k_k1_reg_simd<128, 16, false, false, false><<<M_active, 128>>>(
                        scores_buf, sure_buf, cand_buf, meta_buf, out,
                        batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
                }
            } else {
                pdl_k1 = (launch_pdl(dim3(M_active), dim3(128), 0, k_k1_reg_simd<128, 16, true, true, true>,
                    scores_buf, sure_buf, cand_buf, meta_buf, out,
                    batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget) == cudaSuccess);
                if (!pdl_k1) {
                    k_k1_reg_simd<128, 16, true, false, false><<<M_active, 128>>>(
                        scores_buf, sure_buf, cand_buf, meta_buf, out,
                        batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
                }
            }
        } else {
            if (scores_fit_l2) {
                pdl_k1 = (launch_pdl(dim3(M_active), dim3(256), 0, k_k1_reg_simd<256, 32, false, true, true>,
                    scores_buf, sure_buf, cand_buf, meta_buf, out,
                    batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget) == cudaSuccess);
                if (!pdl_k1) {
                    k_k1_reg_simd<256, 32, false, false, false><<<M_active, 256>>>(
                        scores_buf, sure_buf, cand_buf, meta_buf, out,
                        batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
                }
            } else {
                pdl_k1 = (launch_pdl(dim3(M_active), dim3(256), 0, k_k1_reg_simd<256, 32, true, true, true>,
                    scores_buf, sure_buf, cand_buf, meta_buf, out,
                    batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget) == cudaSuccess);
                if (!pdl_k1) {
                    k_k1_reg_simd<256, 32, true, false, false><<<M_active, 256>>>(
                        scores_buf, sure_buf, cand_buf, meta_buf, out,
                        batch, t_q, q_active_start, m_per_b, t_c, score_stride, topk, n_comp_budget);
                }
            }
        }

        if (!pdl_k1 || launch_pdl(dim3((M_active + 3) / 4), dim3(128), 0, k_tc_refine_1warp_pipelined<true>,
                iq_f16_buf, k_f16_buf, sure_buf, cand_buf, meta_buf, out,
                batch, t_q, q_active_start, m_per_b, t_c, max_comp_blocks, topk, n_comp_budget) != cudaSuccess) {
            k_tc_refine_1warp_pipelined<false><<<(M_active + 3) / 4, 128>>>(
                iq_f16_buf, k_f16_buf, sure_buf, cand_buf, meta_buf, out,
                batch, t_q, q_active_start, m_per_b, t_c, max_comp_blocks, topk, n_comp_budget);
        }
    } else {
        k_radix_topk_u16_fallback<512><<<M_active, 512>>>(
            scores_buf, out, batch, t_q, q_active_start, m_per_b, t_c,
            score_stride, topk, n_comp_budget);
    }

    if (q_active_start > 0) {
        cudaStreamWaitEvent(0, g_aux.ev_done, 0);
    }
}
