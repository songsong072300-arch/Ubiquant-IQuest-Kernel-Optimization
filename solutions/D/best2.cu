#include <type_traits>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

namespace {

using BF16 = __nv_bfloat16;
using MatrixDescriptor = unsigned long long;
constexpr int kHeadDim = 128;
constexpr int kGroup = 6;
constexpr int kKeys = 16;
constexpr int kDecodeStage = 2 * kKeys * kHeadDim;
constexpr int kDecodeScratch = 2 * kDecodeStage;
constexpr int kMidContext = 16384;
constexpr int kPrefillThreads = 128;
constexpr int kShortContext = 1024;
constexpr int kMidSplit = 128;
constexpr int kLongSplit = 256;
constexpr int kMaxContext = 65536;
constexpr int kMaxSplits = kMaxContext / kLongSplit;
static_assert(kMaxSplits >= kMidContext / kMidSplit);
constexpr int kTileElements = kKeys * kHeadDim;
constexpr unsigned kFullWarp = 0xffffffff;
constexpr float kScaleLog2 = 0.1275174308f;  // log2(e) / sqrt(128)
constexpr float kLn2 = 0.6931471805599453f;

struct Params {
    const BF16 *q, *k, *v;
    const int *cu_q, *cu_k, *positions, *decode;
    BF16* out;
    float* lse;
    float* partial;
    float2* stats;
    int batch, hq, hkv, splits;
};

__device__ __forceinline__ float negative_infinity() {
    return __uint_as_float(0xff800000u);
}

__host__ __device__ __forceinline__ int div_up(int n, int d) {
    return (n + d - 1) / d;
}

__device__ __forceinline__ int decode_split_size(int visible) {
    return visible <= kMidContext ? kMidSplit : kLongSplit;
}

__device__ __forceinline__ int visible_keys(const Params& p, int row, int length) {
    int position = p.positions[row];
    return position < 0 ? 0 : min(position, length - 1) + 1;
}

__device__ __forceinline__ bool is_decode(const Params& p, int request, int count) {
    return count == 1 && p.decode[request] == 1;
}

__device__ __forceinline__ unsigned shared_address(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

// Eight-element vectors stay aligned, and the xor separates the banks used
// by an ldmatrix transaction even though consecutive rows are 256 bytes apart.
__device__ __forceinline__ int tile_offset(int row, int col) {
    return row * kHeadDim + (col ^ ((row & 7) * 8));
}

template <bool Full>
__device__ __forceinline__ void load_decode_stage(
    BF16* stage, const Params& p, int key, int end, int group, int lane) {
    const int stride = p.hkv * kHeadDim;
    const int col = (lane % 16) * 8;
    const int group_col = group * kHeadDim + col;
    #pragma unroll
    for (int r = 0; r < kKeys; r += 2) {
        const int row = r + lane / 16;
        const unsigned dst_k = shared_address(stage + tile_offset(row, col));
        const unsigned dst_v = dst_k + kTileElements * sizeof(BF16);
        if constexpr (Full) {
            const int offset = (key + row) * stride + group_col;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst_k), "l"(p.k + offset) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst_v), "l"(p.v + offset) : "memory");
        } else {
            const bool valid = key + row < end;
            const int offset = (valid ? key + row : 0) * stride + group_col;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst_k), "l"(p.k + offset), "r"(valid ? 16 : 0) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(dst_v), "l"(p.v + offset), "r"(valid ? 16 : 0) : "memory");
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void load_decode_kv(
    BF16* stage, const Params& p, int key, int end, int group, int lane) {
    if (key + kKeys <= end) {
        load_decode_stage<true>(stage, p, key, end, group, lane);
    } else {
        load_decode_stage<false>(stage, p, key, end, group, lane);
    }
}

__device__ __forceinline__ void wait_kv() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

__device__ __forceinline__ void load_matrix(unsigned (&x)[4], const BF16* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])
                 : "r"(shared_address(ptr)));
}

__device__ __forceinline__ void load_transposed(unsigned (&x)[4], const BF16* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])
                 : "r"(shared_address(ptr)));
}

__device__ __forceinline__ void mma(float* acc, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ unsigned pack_bf16(float lo, float hi) {
    unsigned bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(hi), "f"(lo));
    return bits;
}

__device__ __forceinline__ float exp2_approx(float x) {
    float value;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(value) : "f"(x));
    return value;
}

__device__ __forceinline__ float quad_max(float x) {
    x = fmaxf(x, __shfl_xor_sync(kFullWarp, x, 1));
    return fmaxf(x, __shfl_xor_sync(kFullWarp, x, 2));
}

// Form K Q^T and V^T P^T so all 16 rows and six of eight columns
// of each warp MMA do useful work.
struct DecodeAttention {
    unsigned query[kHeadDim / 16][2];
    float out[kHeadDim / 16][4] = {};
    float mx[2] = {negative_infinity(), negative_infinity()};
    float sum[2] = {};

    __device__ __forceinline__ void init(const Params& p, int row, int group, int lane) {
        const int head = lane / 4;
        const int col = (lane % 4) * 2;
        const unsigned* q = reinterpret_cast<const unsigned*>(p.q);
        const int offset = ((row * p.hq + group * kGroup + head) * kHeadDim + col) / 2;
        #pragma unroll
        for (int d = 0; d < kHeadDim / 16; ++d) {
            query[d][0] = head < kGroup ? q[offset + 8 * d] : 0;
            query[d][1] = head < kGroup ? q[offset + 8 * d + 4] : 0;
        }
    }

    __device__ __forceinline__ void step(const BF16* stage, int key, int end, int lane) {
        float score[kKeys / 16][4] = {};
        #pragma unroll
        for (int d = 0; d < kHeadDim / 16; ++d) {
            #pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                unsigned k[4];
                const int row = 16 * j + lane % 16;
                const int col = 16 * d + (lane / 16) * 8;
                load_matrix(k, stage + tile_offset(row, col));
                mma(score[j], k, query[d]);
            }
        }

        float weight[2];
        unsigned prob[kKeys / 16][2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float next = mx[h];
            #pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                const int first = key + 16 * j + lane / 4;
                score[j][h] = first < end ? score[j][h] * kScaleLog2 : negative_infinity();
                score[j][h + 2] = first + 8 < end ? score[j][h + 2] * kScaleLog2 : negative_infinity();
                next = fmaxf(next, fmaxf(score[j][h], score[j][h + 2]));
            }
            #pragma unroll
            for (int sw = 4; sw <= 16; sw *= 2) {
                next = fmaxf(next, __shfl_xor_sync(kFullWarp, next, sw));
            }
            weight[h] = mx[h] == next ? 1.0f : exp2_approx(mx[h] - next);
            float local = 0.0f;
            #pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                score[j][h] = exp2_approx(score[j][h] - next);
                score[j][h + 2] = exp2_approx(score[j][h + 2] - next);
                local += score[j][h] + score[j][h + 2];
            }
            #pragma unroll
            for (int sw = 4; sw <= 16; sw *= 2) {
                local += __shfl_xor_sync(kFullWarp, local, sw);
            }
            mx[h] = next;
            sum[h] = fmaf(sum[h], weight[h], local);
        }

        // The score fragment holds two heads per lane. Transpose its packed
        // pairs into the two-key fragments consumed by the PV MMA.
        const int source = (lane % 4) * 8 + lane / 8;
        const unsigned select = (lane & 4) ? 0x7632 : 0x5410;
        #pragma unroll
        for (int j = 0; j < kKeys / 16; ++j) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const unsigned pair = pack_bf16(score[j][half * 2], score[j][half * 2 + 1]);
                const unsigned lo = __shfl_sync(kFullWarp, pair, source);
                const unsigned hi = __shfl_sync(kFullWarp, pair, source + 4);
                prob[j][half] = __byte_perm(lo, hi, select);
            }
        }

        const BF16* values = stage + kTileElements;
        #pragma unroll
        for (int d = 0; d < kHeadDim / 16; ++d) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                out[d][r] *= weight[r % 2];
            }
            #pragma unroll
            for (int j = 0; j < kKeys / 16; ++j) {
                unsigned v[4];
                const int row = 16 * j + lane % 8 + (lane / 16) * 8;
                const int col = 16 * d + ((lane / 8) & 1) * 8;
                load_transposed(v, values + tile_offset(row, col));
                mma(out[d], v, prob[j]);
            }
        }
    }
};

constexpr int kPrefillKeys = 96;
constexpr int kWarpgroupRows = 64;
constexpr int kSwizzleCols = 64;
constexpr int kPrefillStage = kPrefillKeys * kHeadDim;
// Stage both next operands while Tensor Cores consume the current K/V pair.
constexpr int kPrefillShared = (kWarpgroupRows * kHeadDim + 4 * kPrefillStage) * sizeof(BF16);
constexpr int kShortWarps = kPrefillThreads / 32;
static_assert(kShortWarps * kDecodeScratch * sizeof(BF16) <= kPrefillShared);

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ MatrixDescriptor matrix_desc(const BF16* ptr, int leading_bytes) {
    // 128-byte swizzle. Successive groups of eight rows are 1024 bytes apart.
    return (static_cast<MatrixDescriptor>(shared_address(ptr) & 0x3ffff) >> 4) |
           (static_cast<MatrixDescriptor>(leading_bytes / 16) << 16) |
           (64ULL << 32) | (1ULL << 62);
}
#endif

__device__ __forceinline__ void copy_vector(BF16* dst, const BF16* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(shared_address(dst)), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ int wgmma_offset(int row, int col, int rows) {
    const int major = (col / kSwizzleCols) * rows + row;
    return major * kSwizzleCols + ((col % kSwizzleCols) ^ ((row & 7) * 8));
}

template <bool Full>
__device__ __forceinline__ void stage_prefill_pair(
    BF16* dst_k, BF16* dst_v, const Params& p, int first_key, int end, int group, int thread) {
    constexpr int values_per_copy = 8;
    constexpr int vectors_per_row = kHeadDim / values_per_copy;
    constexpr int rows_per_copy = kPrefillThreads / vectors_per_row;
    constexpr int shared_stride = rows_per_copy * kSwizzleCols * sizeof(BF16);
    const int row0 = thread / vectors_per_row;
    const int col = thread % vectors_per_row * values_per_copy;
    const int row_stride = p.hkv * kHeadDim;
    const int group_col = group * kHeadDim + col;
    const int shared_offset = wgmma_offset(row0, col, kPrefillKeys);
    unsigned addr_k = shared_address(dst_k + shared_offset);
    unsigned addr_v = shared_address(dst_v + shared_offset);
    // K and V have identical strides and share the tail predicate. Use byte
    // addresses so the final stride advance never forms an out-of-range pointer.
    const auto first_offset = static_cast<std::uintptr_t>((first_key + row0) * row_stride + group_col);
    std::uintptr_t src_k = reinterpret_cast<std::uintptr_t>(p.k) + first_offset * sizeof(BF16);
    std::uintptr_t src_v = reinterpret_cast<std::uintptr_t>(p.v) + first_offset * sizeof(BF16);
    #pragma unroll
    for (int r = 0; r < kPrefillKeys; r += rows_per_copy) {
        if constexpr (Full) {
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                         "cp.async.cg.shared.global [%2], [%3], 16;"
                         :: "r"(addr_k), "l"(src_k),
                            "r"(addr_v), "l"(src_v) : "memory");
            src_k += rows_per_copy * row_stride * sizeof(BF16);
            src_v += rows_per_copy * row_stride * sizeof(BF16);
        } else {
            const int row = first_key + row0 + r;
            const bool valid = row < end;
            const int global_offset = (valid ? row : 0) * row_stride + group_col;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %4;\n"
                         "cp.async.cg.shared.global [%2], [%3], 16, %4;"
                         :: "r"(addr_k), "l"(p.k + global_offset),
                            "r"(addr_v), "l"(p.v + global_offset), "r"(valid ? 16 : 0) : "memory");
        }
        addr_k += shared_stride;
        addr_v += shared_stride;
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void load_prefill_pair(
    BF16* dst_k, BF16* dst_v, const Params& p, int first_key, int end, int group, int thread) {
    if (first_key + kPrefillKeys <= end) {
        stage_prefill_pair<true>(dst_k, dst_v, p, first_key, end, group, thread);
    } else {
        stage_prefill_pair<false>(dst_k, dst_v, p, first_key, end, group, thread);
    }
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void qk_mma(
    float (&c)[12][4], MatrixDescriptor a, MatrixDescriptor b, int keep) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, %50, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,"
        "%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,"
        "%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,"
        "%40,%41,%42,%43,%44,%45,%46,%47}, "
        "%48, %49, p, 1, 1, 0, 0; }"
        : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
          "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
          "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
          "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
          "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
          "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
          "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
          "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3]),
          "+f"(c[8][0]), "+f"(c[8][1]), "+f"(c[8][2]), "+f"(c[8][3]),
          "+f"(c[9][0]), "+f"(c[9][1]), "+f"(c[9][2]), "+f"(c[9][3]),
          "+f"(c[10][0]), "+f"(c[10][1]), "+f"(c[10][2]), "+f"(c[10][3]),
          "+f"(c[11][0]), "+f"(c[11][1]), "+f"(c[11][2]), "+f"(c[11][3])
        : "l"(a), "l"(b), "r"(keep));
}

__device__ __forceinline__ void pv_mma(float (&c)[16][4], const unsigned (&a)[4], MatrixDescriptor b) {
    asm volatile(
        "{ .reg .pred p; setp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,"
        "%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,"
        "%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,"
        "%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,"
        "%56,%57,%58,%59,%60,%61,%62,%63}, "
        "{%64,%65,%66,%67}, %68, p, 1, 1, 1; }"
        : "+f"(c[0][0]), "+f"(c[0][1]), "+f"(c[0][2]), "+f"(c[0][3]),
          "+f"(c[1][0]), "+f"(c[1][1]), "+f"(c[1][2]), "+f"(c[1][3]),
          "+f"(c[2][0]), "+f"(c[2][1]), "+f"(c[2][2]), "+f"(c[2][3]),
          "+f"(c[3][0]), "+f"(c[3][1]), "+f"(c[3][2]), "+f"(c[3][3]),
          "+f"(c[4][0]), "+f"(c[4][1]), "+f"(c[4][2]), "+f"(c[4][3]),
          "+f"(c[5][0]), "+f"(c[5][1]), "+f"(c[5][2]), "+f"(c[5][3]),
          "+f"(c[6][0]), "+f"(c[6][1]), "+f"(c[6][2]), "+f"(c[6][3]),
          "+f"(c[7][0]), "+f"(c[7][1]), "+f"(c[7][2]), "+f"(c[7][3]),
          "+f"(c[8][0]), "+f"(c[8][1]), "+f"(c[8][2]), "+f"(c[8][3]),
          "+f"(c[9][0]), "+f"(c[9][1]), "+f"(c[9][2]), "+f"(c[9][3]),
          "+f"(c[10][0]), "+f"(c[10][1]), "+f"(c[10][2]), "+f"(c[10][3]),
          "+f"(c[11][0]), "+f"(c[11][1]), "+f"(c[11][2]), "+f"(c[11][3]),
          "+f"(c[12][0]), "+f"(c[12][1]), "+f"(c[12][2]), "+f"(c[12][3]),
          "+f"(c[13][0]), "+f"(c[13][1]), "+f"(c[13][2]), "+f"(c[13][3]),
          "+f"(c[14][0]), "+f"(c[14][1]), "+f"(c[14][2]), "+f"(c[14][3]),
          "+f"(c[15][0]), "+f"(c[15][1]), "+f"(c[15][2]), "+f"(c[15][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}

#endif

__device__ __forceinline__ void submit_qk(
    float (&scores)[kPrefillKeys / 8][4], const BF16* q, const BF16* k, int thread) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int segment = 0; segment < kHeadDim / kSwizzleCols; ++segment) {
        #pragma unroll
        for (int d = 0; d < kSwizzleCols; d += 16) {
            qk_mma(scores, matrix_desc(q + segment * kWarpgroupRows * kSwizzleCols + d, 16),
                   matrix_desc(k + segment * kPrefillKeys * kSwizzleCols + d, 16),
                   segment != 0 || d != 0);
        }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
#else
    // The same tile and lane layout also works with warp MMA when NVCC is
    // targeting generic sm_90 rather than the Hopper architecture extensions.
    const int warp = thread / 32;
    const int lane = thread % 32;
    #pragma unroll
    for (int d = 0; d < kHeadDim; d += 16) {
        unsigned a[4];
        const int q_row = warp * 16 + lane % 16;
        const int q_col = d + (lane / 16) * 8;
        load_matrix(a, q + wgmma_offset(q_row, q_col, kWarpgroupRows));
        #pragma unroll
        for (int j = 0; j < kPrefillKeys / 16; ++j) {
            unsigned b[4];
            const int k_row = 16 * j + lane % 8 + (lane / 16) * 8;
            const int k_col = d + ((lane / 8) & 1) * 8;
            load_matrix(b, k + wgmma_offset(k_row, k_col, kPrefillKeys));
            mma(scores[2 * j], a, b);
            mma(scores[2 * j + 1], a, b + 2);
        }
    }
#endif
}

__device__ __forceinline__ void wait_wgmma() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#endif
}

template <bool Defer>
__device__ __forceinline__ void accumulate_pv(
    float (&values)[kHeadDim / 8][4], const unsigned (&prob)[kPrefillKeys / 16][4],
    const BF16* v, int lane) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for (int k = 0; k < kPrefillKeys; k += 16) {
        pv_mma(values, prob[k / 16],
               matrix_desc(v + k * kSwizzleCols, kPrefillKeys * kSwizzleCols * sizeof(BF16)));
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    // Interior tiles can carry this PV across the next copy wait and QK issue.
    if constexpr (!Defer) wait_wgmma();
#else
    #pragma unroll
    for (int k = 0; k < kPrefillKeys; k += 16) {
        #pragma unroll
        for (int d = 0; d < kHeadDim / 16; ++d) {
            unsigned b[4];
            const int row = k + lane % 16;
            const int col = 16 * d + (lane / 16) * 8;
            load_transposed(b, v + wgmma_offset(row, col, kPrefillKeys));
            mma(values[2 * d], prob[k / 16], b);
            mma(values[2 * d + 1], prob[k / 16], b + 2);
        }
    }
#endif
}

template <bool Full>
__device__ __forceinline__ void normalize_tile(
    float (&scores)[kPrefillKeys / 8][4], unsigned (&prob)[kPrefillKeys / 16][4],
    float& mx, float& sum, float& rescale, int half, int visible, int key, int lane) {
    float next = mx;
    #pragma unroll
    for (int j = 0; j < kPrefillKeys / 8; ++j) {
        const int col = key + j * 8 + (lane % 4) * 2;
        float& lo = scores[j][2 * half];
        float& hi = scores[j][2 * half + 1];
        if constexpr (!Full) {
            if (col >= visible) lo = negative_infinity();
            if (col + 1 >= visible) hi = negative_infinity();
        }
        next = fmaxf(next, fmaxf(lo, hi));
    }
    next = quad_max(next);
    const bool active = Full || key < visible;
    const float scaled_next = next * kScaleLog2;
    rescale = active && mx != next ? exp2_approx((mx - next) * kScaleLog2) : 1.0f;
    float local = 0;
    #pragma unroll
    for (int j = 0; j < kPrefillKeys / 8; ++j) {
        const float lo = active ? exp2_approx(fmaf(scores[j][2 * half], kScaleLog2, -scaled_next)) : 0.0f;
        const float hi = active ? exp2_approx(fmaf(scores[j][2 * half + 1], kScaleLog2, -scaled_next)) : 0.0f;
        local += lo + hi;
        prob[j / 2][2 * (j % 2) + half] = pack_bf16(lo, hi);
    }
    mx = next;
    // Each lane carries its share until this row is written.
    sum = fmaf(sum, rescale, local);
}

__device__ __forceinline__ void finish_prefill_row(
    const Params& p, int index, int lane, int half, float mx, float sum,
    const float (&values)[kHeadDim / 8][4]) {
    const unsigned writers = 0xfu << (lane & ~3);
    sum += __shfl_xor_sync(writers, sum, 1);
    sum += __shfl_xor_sync(writers, sum, 2);
    const int pair = lane % 4;
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    unsigned* dst = reinterpret_cast<unsigned*>(p.out) + index * (kHeadDim / 2);
    #pragma unroll
    for (int d = 0; d < kHeadDim / 8; ++d) {
        const float lo = values[d][half * 2] * inv;
        const float hi = values[d][half * 2 + 1] * inv;
        dst[d * 4 + pair] = pack_bf16(lo + 0.0f, hi + 0.0f);
    }
    if (pair == 0) p.lse[index] = sum > 0.0f ? fmaf(mx, kScaleLog2 * kLn2, logf(sum)) : negative_infinity();
}

template <bool Buffered>
__device__ __forceinline__ void prefill(Params p, int tile, int selected_request = -1) {
    int request = selected_request < 0 ? 0 : selected_request;
    int begin = 0, end = 0;
    for (; request < p.batch; ++request) {
        begin = p.cu_q[request];
        end = p.cu_q[request + 1];
        const int count = end - begin;
        const int tiles = is_decode(p, request, count) ? 0 : div_up(count * kGroup, kWarpgroupRows);
        if (tile < tiles) {
            tile = tiles - 1 - tile;
            break;
        }
        if (selected_request >= 0) return;
        tile -= tiles;
    }
    if (request == p.batch) return;

    // Tile flattened (query, group-head) rows. The next tile picks up the
    // remaining heads even if its first query straddles two warpgroups.
    const int first_head = tile * kWarpgroupRows;
    const int first = begin + first_head / kGroup;
    const int last = min(end - 1, begin + (first_head + kWarpgroupRows - 1) / kGroup);
    const int first_key = p.cu_k[request];
    const int length = p.cu_k[request + 1] - first_key;
    const int group = blockIdx.y;
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    const int first_row = (thread / 32) * 16 + lane / 4;
    const int row_in_tile[2] = {first_row, first_row + 8};
    int visible[2];
    int output_index[2];
    float mx[2] = {negative_infinity(), negative_infinity()};
    float sum[2] = {};
    float values[kHeadDim / 8][4] = {};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int local = row_in_tile[i];
        const int logical = first_head + local;
        const int row = begin + logical / kGroup;
        const bool valid = row < end;
        visible[i] = valid ? visible_keys(p, row, length) : 0;
        output_index[i] = valid ? row * p.hq + group * kGroup + logical % kGroup : -1;
        if (valid && visible[i] == 0) {
            finish_prefill_row(p, output_index[i], lane, i, mx[i], sum[i], values);
        }
    }
    extern __shared__ __align__(1024) BF16 buffer[];
    BF16* q_stage = buffer;
    BF16* stages = q_stage + kWarpgroupRows * kHeadDim;
    BF16* values_stage = stages + (Buffered ? 2 : 1) * kPrefillStage;
    __shared__ int max_visible, min_visible;
    if (thread < 32) {
        const int row = first + lane;
        const int vis = row <= last ? visible_keys(p, row, length) : 0;
        const int max_vis = __reduce_max_sync(kFullWarp, vis);
        const int min_vis = __reduce_min_sync(kFullWarp, row <= last ? vis : 0x7fffffff);
        if (lane == 0) {
            max_visible = max_vis;
            min_visible = min_vis;
        }
    }
    __syncthreads();
    const int end_key = max_visible;
    if (end_key > 0) {
        #pragma unroll
        for (int vec = thread; vec < kWarpgroupRows * kHeadDim / 8; vec += kPrefillThreads) {
            const int local = vec / (kHeadDim / 8);
            const int col = (vec % (kHeadDim / 8)) * 8;
            const int logical = first_head + local;
            const int row = begin + logical / kGroup;
            const bool valid = row < end;
            const int head = group * kGroup + logical % kGroup;
            const int src = ((valid ? row : 0) * p.hq + head) * kHeadDim + col;
            copy_vector(q_stage + wgmma_offset(local, col, kWarpgroupRows), p.q + src, valid);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        load_prefill_pair(stages, values_stage, p, first_key, first_key + end_key, group, thread);
    }
    int stage = 0;
    // Interior and boundary tiles use the same arithmetic. The boundary path
    // owns each row's final tile, including a row ending on a tile boundary.
    auto step = [&](auto full, int key) {
        constexpr bool Full = decltype(full)::value;
        wait_kv();
        __syncthreads();
        const BF16* kv = stages + stage * kPrefillStage;
        float scores[kPrefillKeys / 8][4] = {};
        submit_qk(scores, q_stage, kv, thread);
        if (Buffered && key + kPrefillKeys < end_key) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
            // QK for this tile is in flight. Retire the previous PV before reusing its V slot.
            asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
#endif
            load_prefill_pair(stages + (stage ^ 1) * kPrefillStage,
                              values_stage + (stage ^ 1) * kPrefillStage, p,
                              first_key + key + kPrefillKeys, first_key + end_key, group, thread);
        }
        wait_wgmma();
        unsigned prob[kPrefillKeys / 16][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float rescale;
            normalize_tile<Full>(scores, prob, mx[i], sum[i], rescale, i, visible[i], key, lane);
            if (__any_sync(kFullWarp, rescale != 1.0f)) {
                #pragma unroll
                for (int d = 0; d < kHeadDim / 8; ++d) {
                    values[d][i * 2] *= rescale;
                    values[d][i * 2 + 1] *= rescale;
                }
            }
        }
        accumulate_pv<Full && Buffered>(values, prob, values_stage + stage * kPrefillStage, lane);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            // Finalize at this row's last tile, even if a neighbor needs more.
            if (!Full && key < visible[i] && visible[i] <= key + kPrefillKeys) {
                finish_prefill_row(p, output_index[i], lane, i, mx[i], sum[i], values);
            }
        }
        if constexpr (Buffered) {
            stage ^= 1;
        } else if (key + kPrefillKeys < end_key) {
            // Both Tensor Core operands have retired before any warp reuses the slot.
            __syncthreads();
            load_prefill_pair(stages, values_stage, p, first_key + key + kPrefillKeys,
                              first_key + end_key, group, thread);
        }
    };
    int key = 0;
    for (; key + kPrefillKeys < min_visible; key += kPrefillKeys) step(std::true_type{}, key);
    for (; key < end_key; key += kPrefillKeys) step(std::false_type{}, key);
}

__device__ __forceinline__ int partial_index(const Params& p, int request, int head, int split) {
    return (request * p.hq + head) * p.splits + split;
}

__device__ __forceinline__ void run_decode_interval(
    DecodeAttention& a, BF16* stage, const Params& p, int row, int first_key,
    int group, int lane, int start, int end) {
    a.init(p, row, group, lane);
    if (start >= end) return;

    load_decode_kv(stage, p, first_key + start, first_key + end, group, lane);
    int buffer = 0;
    for (int key = start; key < end; key += kKeys, buffer ^= 1) {
        if (key + kKeys < end) {
            load_decode_kv(stage + (buffer ^ 1) * kDecodeStage, p,
                           first_key + key + kKeys, first_key + end, group, lane);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            wait_kv();
        }
        __syncwarp();
        a.step(stage + buffer * kDecodeStage, key, end, lane);
        __syncwarp();
    }
}

__global__ __launch_bounds__(32, 8) void decode_splits(Params p) {
#if __CUDA_ARCH__ >= 900
    // Independent finish CTAs can start while this CTA produces its partial.
    if (threadIdx.x == 0) cudaTriggerProgrammaticLaunchCompletion();
#endif
    int split = blockIdx.x;
    int request = 0;
    int row = 0, first_key = 0, visible = 0, splits = 0;
    for (; request < p.batch; ++request) {
        row = p.cu_q[request];
        const int count = p.cu_q[request + 1] - row;
        if (!is_decode(p, request, count)) continue;
        first_key = p.cu_k[request];
        visible = visible_keys(p, row, p.cu_k[request + 1] - first_key);
        if (visible <= kShortContext) continue;
        splits = div_up(visible, decode_split_size(visible));
        if (split < splits) break;
        split -= splits;
    }
    if (request == p.batch) return;

    const int lane = threadIdx.x;
    const int group = blockIdx.y;
    const int split_size = decode_split_size(visible);
    const int start = split * split_size;
    const int end = min(visible, start + split_size);
    __shared__ __align__(128) BF16 stages[kDecodeScratch];
    DecodeAttention a;
    run_decode_interval(a, stages, p, row, first_key, group, lane, start, end);

    const int first_head = (lane % 4) * 2;
    if (first_head >= kGroup) return;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int head = group * kGroup + first_head + i;
        const int slot = partial_index(p, request, head, split);
        float* partial = p.partial + slot * kHeadDim;
        #pragma unroll
        for (int d = 0; d < kHeadDim / 16; ++d) {
            const int col = d * 16 + lane / 4;
            partial[col] = a.out[d][i];
            partial[col + 8] = a.out[d][i + 2];
        }
        if (lane < 4) p.stats[slot] = make_float2(a.mx[i], a.sum[i]);
    }
}

constexpr int kMergeParts = kPrefillThreads / (kHeadDim / 2);
constexpr int kMergeCols = kHeadDim / 2;

__device__ __forceinline__ void merge_decode(
    const Params& p, int request, int head, int row, int visible) {
    const int splits = div_up(visible, decode_split_size(visible));
    const int thread = threadIdx.x;
    const int part = thread / kMergeCols;
    const int col = thread % kMergeCols;
    // Merge and prefill are disjoint roles of this CTA. Reuse its dynamic allocation.
    extern __shared__ __align__(1024) BF16 buffer[];
    float* weights = reinterpret_cast<float*>(buffer);
    float2* values = reinterpret_cast<float2*>(weights + kMaxSplits);
    float& denominator = weights[kMaxSplits + 2 * (kMergeParts - 1) * kMergeCols];
    const int slot = partial_index(p, request, head, 0);
    const float2* stats = p.stats + slot;
    if (thread < 32) {
        const int lane = thread;
        float mx = negative_infinity();
        for (int i = lane; i < splits; i += 32) mx = fmaxf(mx, stats[i].x);
        for (int step = 16; step > 0; step /= 2) {
            mx = fmaxf(mx, __shfl_xor_sync(kFullWarp, mx, step));
        }
        float sum = 0.0f;
        for (int i = lane; i < splits; i += 32) {
            const float2 stat = stats[i];
            const float weight = exp2f(stat.x - mx);
            weights[i] = weight;
            sum = fmaf(stat.y, weight, sum);
        }
        for (int step = 16; step > 0; step /= 2) sum += __shfl_xor_sync(kFullWarp, sum, step);
        if (lane == 0) {
            denominator = sum;
            p.lse[row * p.hq + head] = fmaf(mx, kLn2, logf(sum));
        }
    }
    __syncthreads();

    const float2* data = reinterpret_cast<const float2*>(p.partial) + slot * kMergeCols;
    float lo = 0.0f, hi = 0.0f;
    for (int i = part; i < splits; i += kMergeParts) {
        const float weight = weights[i];
        const float2 x = data[i * kMergeCols + col];
        lo = fmaf(x.x, weight, lo);
        hi = fmaf(x.y, weight, hi);
    }
    if (part > 0) values[(part - 1) * kMergeCols + col] = make_float2(lo, hi);
    __syncthreads();
    if (part == 0) {
        #pragma unroll
        for (int i = 0; i < kMergeParts - 1; ++i) {
            lo += values[i * kMergeCols + col].x;
            hi += values[i * kMergeCols + col].y;
        }
        const float inv = 1.0f / denominator;
        unsigned* dst = reinterpret_cast<unsigned*>(p.out) + (row * p.hq + head) * kMergeCols;
        dst[col] = pack_bf16(lo * inv + 0.0f, hi * inv + 0.0f);
    }
}

__device__ __forceinline__ void short_decode(
    const Params& p, int row, int first_key, int group, int visible) {
    extern __shared__ __align__(1024) BF16 buffer[];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    // Choose fixed key intervals from this request's visible prefix.
    constexpr int short_keys = kShortContext / 2;
    const int warp_keys = (visible <= short_keys ? short_keys : kShortContext) / kShortWarps;
    const int start = warp * warp_keys;
    const int end = min(visible, start + warp_keys);
    BF16* stage = buffer + warp * kDecodeScratch;
    DecodeAttention a;
    run_decode_interval(a, stage, p, row, first_key, group, lane, start, end);

    // The K/V stages are free after the warp finishes its interval.
    constexpr int stat_offset = kGroup * kHeadDim;
    float* data = reinterpret_cast<float*>(stage);
    const int pair = (lane % 4) * 2;
    if (pair < kGroup) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int head = pair + i;
            #pragma unroll
            for (int d = 0; d < kHeadDim / 16; ++d) {
                const int col = d * 16 + lane / 4;
                data[head * kHeadDim + col] = a.out[d][i];
                data[head * kHeadDim + col + 8] = a.out[d][i + 2];
            }
            if (lane < 4) {
                data[stat_offset + 2 * head] = a.mx[i];
                data[stat_offset + 2 * head + 1] = a.sum[i];
            }
        }
    }
    __syncthreads();

    for (int head = warp; head < kGroup; head += kShortWarps) {
        float maximum = negative_infinity();
        float mx[kShortWarps], sum[kShortWarps], weight[kShortWarps];
        #pragma unroll
        for (int w = 0; w < kShortWarps; ++w) {
            const float* peer = reinterpret_cast<const float*>(buffer + w * kDecodeScratch);
            mx[w] = peer[stat_offset + 2 * head];
            sum[w] = peer[stat_offset + 2 * head + 1];
            maximum = fmaxf(maximum, mx[w]);
        }
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < kShortWarps; ++w) {
            weight[w] = sum[w] > 0.0f ? exp2f(mx[w] - maximum) : 0.0f;
            total = fmaf(sum[w], weight[w], total);
        }
        const int index = row * p.hq + group * kGroup + head;
        const float inv = total > 0.0f ? 1.0f / total : 0.0f;
        unsigned* out = reinterpret_cast<unsigned*>(p.out) + index * kMergeCols;
        #pragma unroll
        for (int j = 0; j < kMergeCols / 32; ++j) {
            const int col = 2 * (lane + j * 32);
            float lo = 0.0f, hi = 0.0f;
            #pragma unroll
            for (int w = 0; w < kShortWarps; ++w) {
                const float* peer = reinterpret_cast<const float*>(buffer + w * kDecodeScratch);
                lo = fmaf(peer[head * kHeadDim + col], weight[w], lo);
                hi = fmaf(peer[head * kHeadDim + col + 1], weight[w], hi);
            }
            out[col / 2] = pack_bf16(lo * inv + 0.0f, hi * inv + 0.0f);
        }
        if (lane == 0) {
            p.lse[index] = total > 0.0f ? fmaf(maximum, kLn2, logf(total)) : negative_infinity();
        }
    }
}

// The finishing grid handles both decode outputs and independent prefill tiles.
template <bool Decode, bool LongDecode>
__global__ __launch_bounds__(kPrefillThreads, 1) void finish(Params p) {
    int tile = blockIdx.x;
    if constexpr (Decode) {
        constexpr int roles = LongDecode ? kGroup : 1;
        const int decode_tiles = p.batch * roles;
        if (tile < decode_tiles) {
            const int request = tile / roles;
            const int head = tile % roles;
            const int row = p.cu_q[request];
            if (!is_decode(p, request, p.cu_q[request + 1] - row)) return;
            const int first_key = p.cu_k[request];
            const int visible = visible_keys(p, row, p.cu_k[request + 1] - first_key);
            if (visible <= kShortContext) {
                if (head == 0) short_decode(p, row, first_key, blockIdx.y, visible);
            } else if constexpr (LongDecode) {
#if __CUDA_ARCH__ >= 900
                // Only a merge reads the producer's workspace.
                cudaGridDependencySynchronize();
#endif
                merge_decode(p, request, blockIdx.y * kGroup + head, row, visible);
            }
            return;
        }
        tile -= decode_tiles;
    }
    prefill<true>(p, tile);
}

// Tiny batches launch one CTA per logical request and KV head. The phase
// and visible KV range still come from the device, including one-query prefill.
constexpr int kSmallShared = kShortWarps * kDecodeScratch * sizeof(BF16);
static_assert(kSmallShared >= (kWarpgroupRows * kHeadDim + 2 * kPrefillStage) * sizeof(BF16));

__global__ __launch_bounds__(kPrefillThreads, 2) void finish_small(Params p) {
    const int request = blockIdx.x;
    const int row = p.cu_q[request];
    const int count = p.cu_q[request + 1] - row;
    if (is_decode(p, request, count)) {
        const int first_key = p.cu_k[request];
        const int visible = visible_keys(p, row, p.cu_k[request + 1] - first_key);
        short_decode(p, row, first_key, blockIdx.y, visible);
    } else if (count) {
        prefill<false>(p, 0, request);
    }
}

// Track the function attribute for the current runtime device per host thread.
template <auto Kernel, int Shared>
void configure_shared_memory() {
    static thread_local int configured_device = -1;
    int device;
    if (cudaGetDevice(&device) != cudaSuccess || device == configured_device) return;
    if (cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Shared) == cudaSuccess)
        configured_device = device;
}

template <bool Decode, bool LongDecode>
void launch_finish(const Params& p, int prefill_tiles) {
    const int roles = Decode ? (LongDecode ? kGroup : 1) : 0;
    const dim3 grid(prefill_tiles + roles * p.batch, p.hkv);
    configure_shared_memory<finish<Decode, LongDecode>, kPrefillShared>();
    if constexpr (LongDecode) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = kPrefillThreads;
        cfg.dynamicSmemBytes = kPrefillShared;
        cudaLaunchAttribute dependency{};
        dependency.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        dependency.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &dependency;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, finish<Decode, LongDecode>, p);
    } else {
        finish<Decode, LongDecode><<<grid, kPrefillThreads, kPrefillShared>>>(p);
    }
}

// Only the allocation is retained. Per-call metadata, weights and partials
// are produced anew. Each cached pointer belongs to the thread's default stream.
class DecodeWorkspace {
public:
    DecodeWorkspace() = default;
    DecodeWorkspace(const DecodeWorkspace&) = delete;
    DecodeWorkspace& operator=(const DecodeWorkspace&) = delete;

    ~DecodeWorkspace() {
        if (!data_) return;
        int current;
        if (cudaGetDevice(&current) != cudaSuccess) return;
        if (current != owner_ && cudaSetDevice(owner_) != cudaSuccess) return;
        cudaFreeAsync(data_, 0);
        if (current != owner_) cudaSetDevice(current);
    }

    cudaError_t reserve(size_t bytes, float** data, bool* temporary) {
        int device;
        cudaError_t status = cudaGetDevice(&device);
        if (status != cudaSuccess) return status;
        cudaStreamCaptureStatus capture;
        status = cudaStreamIsCapturing(0, &capture);
        if (status != cudaSuccess) return status;
        *temporary = capture != cudaStreamCaptureStatusNone || (data_ && owner_ != device);
        if (*temporary) return cudaMallocAsync(reinterpret_cast<void**>(data), bytes, 0);
        if (bytes > capacity_) {
            float* next;
            status = cudaMallocAsync(reinterpret_cast<void**>(&next), bytes, 0);
            if (status != cudaSuccess) return status;
            if (data_) cudaFreeAsync(data_, 0);
            data_ = next;
            capacity_ = bytes;
            owner_ = device;
        }
        *data = data_;
        return cudaSuccess;
    }

private:
    float* data_ = nullptr;
    size_t capacity_ = 0;
    int owner_ = -1;
};

}  // namespace

extern "C" void solution(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const int* cu_q, const int* cu_k, const int* q_pos, const int* is_decode,
    __nv_bfloat16* o, float* lse,
    int batch, int total_q, int total_k, int hq, int hkv, int d) {
    if (!total_q) return;
    // A decode request has one query. All device metadata is read anew on
    // each launch, and only host-visible sizes are used to size the grids.
    const bool maybe_decode = batch != 1 || total_q == 1;
    const bool long_decode = maybe_decode && total_k > kShortContext;
    const int mid_bound = total_k < kMidContext ? total_k : kMidContext;
    const int long_bound = total_k < kMaxContext ? total_k : kMaxContext;
    const int mid_splits = div_up(mid_bound, kMidSplit);
    const int long_splits = div_up(long_bound, kLongSplit);
    const int splits = mid_splits > long_splits ? mid_splits : long_splits;
    float* partial = nullptr;
    bool temporary = false;
    if (long_decode) {
        const size_t bytes = static_cast<size_t>(batch) * splits * hq * (kHeadDim + 2) * sizeof(float);
        static thread_local DecodeWorkspace workspace;
        if (workspace.reserve(bytes, &partial, &temporary) != cudaSuccess) return;
    }

    float2* stats = partial ? reinterpret_cast<float2*>(partial + batch * splits * hq * kHeadDim) : nullptr;
    const Params p{q, k, v, cu_q, cu_k, q_pos, is_decode, o, lse, partial, stats, batch, hq, hkv, splits};
    // These public bounds guarantee one prefill tile per request and
    // guarantee that every decode can use its four fixed short intervals.
    if (total_k <= kShortContext && total_q * kGroup <= kWarpgroupRows) {
        configure_shared_memory<finish_small, kSmallShared>();
        finish_small<<<dim3(batch, hkv), kPrefillThreads, kSmallShared>>>(p);
        return;
    }
    if (long_decode) {
        constexpr int min_split = kMidSplit < kLongSplit ? kMidSplit : kLongSplit;
        // The sum of the per-request ceilings is bounded by this grid size.
        const int blocks = total_k / min_split + batch;
        decode_splits<<<dim3(blocks, hkv), 32>>>(p);
    }
    const int prefill_tiles = div_up(total_q * kGroup + (kWarpgroupRows - 1) * (batch - 1), kWarpgroupRows);
    if (long_decode) launch_finish<true, true>(p, prefill_tiles);
    else if (maybe_decode) launch_finish<true, false>(p, prefill_tiles);
    else launch_finish<false, false>(p, prefill_tiles);
    if (temporary) cudaFreeAsync(partial, 0);
}
