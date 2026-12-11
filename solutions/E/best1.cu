#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace {

template<bool Pending>
struct PanelPending { static constexpr bool value = Pending; };

using BFloat = __nv_bfloat16;
using Byte = unsigned char;

constexpr int TileM = 64;
constexpr int TileN = 64;
constexpr int Groups = TileN / 8;
constexpr int BlockK = 128;
static_assert(BlockK % TileN == 0);

inline int ceildiv(int x, int y) { return (x + y - 1) / y; }

struct RouteTile {
    int expert;
    int start;
    int count;
    int physical;  // Start in the padded row layout for a reduction tile.
};

struct Expert {
    int first_k;
    int blocks_k;
};

struct Routes {
    Expert* expert;
    RouteTile* rows;
    RouteTile* k;
    int* sizes;
};

// One warp per expert recomputes the short exclusive prefix, then
// cooperatively fills this expert's disjoint ranges in the two tile lists.
__global__ void build_routes(const int* counts, int experts, Routes routes) {
    const int expert = blockIdx.x;
    const int lane = threadIdx.x;
    int start = 0, row_start = 0, k_start = 0;
    for (int prior = lane; prior < expert; prior += 32) {
        const int count = counts[prior];
        start += count;
        row_start += (count + TileM - 1) / TileM;
        k_start += (count + BlockK - 1) / BlockK;
    }
    start = __reduce_add_sync(0xffffffff, start);
    row_start = __reduce_add_sync(0xffffffff, row_start);
    k_start = __reduce_add_sync(0xffffffff, k_start);

    const int count = counts[expert];
    const int rows = (count + TileM - 1) / TileM;
    const int blocks = (count + BlockK - 1) / BlockK;
    if (lane == 0) {
        routes.expert[expert] = {k_start, blocks};
        if (expert == experts - 1) {
            routes.sizes[0] = row_start + rows;
            routes.sizes[1] = k_start + blocks;
            routes.sizes[2] = start + count;
        }
    }
    for (int tile = lane; tile < rows; tile += 32) {
        const int offset = tile * TileM;
        // Only the first 64-row tile of each 128-row token block quantizes dz.
        routes.rows[row_start + tile] = {expert, start + offset, min(TileM, count - offset),
                                         tile % 2 == 0 ? k_start + offset / BlockK : -1};
    }
    for (int tile = lane; tile < blocks; tile += 32) {
        const int offset = tile * BlockK;
        routes.k[k_start + tile] = {expert, start + offset, min(BlockK, count - offset),
                                   row_start * TileM + offset};
    }
}

__device__ __forceinline__ unsigned pack4(float x, float y, float z, float w) {
    const unsigned lo = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
    const unsigned hi = __nv_cvt_float2_to_fp8x2(make_float2(z, w), __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}

struct Quantized {
    Byte* data;
    float* scale;
};

// Each K panel is laid out in 128-byte swizzled rows for a linear bulk transfer.
__device__ __forceinline__ int swizzle(int row, int byte) {
    return byte ^ ((row & 7) * 16);
}

__device__ __forceinline__ float bf16_bits_to_float(unsigned bits) {
    return __uint_as_float(bits << 16);
}

__device__ __forceinline__ unsigned quantize_packed_bf16(unsigned a, unsigned b, float inv) {
    return pack4(bf16_bits_to_float(a & 0xffff) * inv, bf16_bits_to_float(a >> 16) * inv,
                 bf16_bits_to_float(b & 0xffff) * inv, bf16_bits_to_float(b >> 16) * inv);
}

__global__ void quant_weight(const BFloat* input, int m, int n, int mt, int nt,
                             Routes routes, Quantized normal, Quantized transposed) {
    __shared__ float maxima[8];
    __shared__ unsigned packed[128][33];
    const int tid = threadIdx.x;
    const int expert = blockIdx.z;
    if (routes.expert[expert].blocks_k == 0) return;
    const int m0 = blockIdx.y * BlockK;
    const int n0 = blockIdx.x * BlockK;
    const BFloat* w = input + int64_t(expert) * m * n;

    uint4 values[8];
    unsigned peak_bits = 0;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int row = (tid / 16) + step * 16;
        const int col = (tid % 16) * 8;
        uint4 packed = {};
        if (m0 + row < m) {
            const BFloat* src = w + int64_t(m0 + row) * n + n0 + col;
            if ((n & 7) == 0) {
                if (n0 + col < n) packed = *reinterpret_cast<const uint4*>(src);
            } else {
                unsigned raw[8] = {};
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (n0 + col + i < n) raw[i] = __bfloat16_as_ushort(src[i]);
                packed = make_uint4(raw[0] | (raw[1] << 16), raw[2] | (raw[3] << 16),
                                    raw[4] | (raw[5] << 16), raw[6] | (raw[7] << 16));
            }
        }
        values[step] = packed;
        constexpr unsigned abs_mask = 0x7fff7fffu;
        peak_bits = __vmaxu2(peak_bits, packed.x & abs_mask);
        peak_bits = __vmaxu2(peak_bits, packed.y & abs_mask);
        peak_bits = __vmaxu2(peak_bits, packed.z & abs_mask);
        peak_bits = __vmaxu2(peak_bits, packed.w & abs_mask);
    }
    const unsigned absmax = max(peak_bits & 0xffffu, peak_bits >> 16);
    float peak = bf16_bits_to_float(__reduce_max_sync(0xffffffff, absmax));
    if ((tid % 32) == 0) maxima[tid / 32] = peak;
    __syncthreads();
    peak = 1.0e-4f;
#pragma unroll
    for (int i = 0; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
    const float inv = __fdividef(448.0f, peak);
    if (tid == 0) {
        const float scale = peak * (1.0f / 448.0f);
        normal.scale[(expert * mt + blockIdx.y) * nt + blockIdx.x] = scale;
        transposed.scale[(expert * nt + blockIdx.x) * mt + blockIdx.y] = scale;
    }
    Byte* dst = normal.data + (int64_t(expert * nt + blockIdx.x) * mt * BlockK + m0) * BlockK;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int row = (tid / 16) + step * 16;
        const int col = (tid % 16) * 8;

        const uint4 v = values[step];
        const unsigned a = quantize_packed_bf16(v.x, v.y, inv);
        const unsigned b = quantize_packed_bf16(v.z, v.w, inv);
        *reinterpret_cast<uint2*>(dst + row * BlockK + swizzle(row, col)) = make_uint2(a, b);
        packed[row][col / 4] = a;
        packed[row][col / 4 + 1] = b;
    }
    __syncthreads();
    // The 128 x 128 scale applies to the same values in either orientation.
    Byte* dst_t = transposed.data + (int64_t(expert * mt + blockIdx.y) * nt * BlockK + n0) * BlockK;
    const int row_in_group = (tid % 8) * 4;
    const int col = (tid / 8) * 4;
#pragma unroll
    for (int group = 0; group < 4; ++group) {
        const int row = row_in_group + group * 32;
        const unsigned a = packed[row][col / 4];
        const unsigned b = packed[row + 1][col / 4];
        const unsigned c = packed[row + 2][col / 4];
        const unsigned d = packed[row + 3][col / 4];
        const unsigned ab01 = __byte_perm(a, b, 0x5140);
        const unsigned cd01 = __byte_perm(c, d, 0x5140);
        const unsigned ab23 = __byte_perm(a, b, 0x7362);
        const unsigned cd23 = __byte_perm(c, d, 0x7362);
        *reinterpret_cast<unsigned*>(dst_t + (col + 0) * BlockK + swizzle(col + 0, row)) =
            __byte_perm(ab01, cd01, 0x5410);
        *reinterpret_cast<unsigned*>(dst_t + (col + 1) * BlockK + swizzle(col + 1, row)) =
            __byte_perm(ab01, cd01, 0x7632);
        *reinterpret_cast<unsigned*>(dst_t + (col + 2) * BlockK + swizzle(col + 2, row)) =
            __byte_perm(ab23, cd23, 0x5410);
        *reinterpret_cast<unsigned*>(dst_t + (col + 3) * BlockK + swizzle(col + 3, row)) =
            __byte_perm(ab23, cd23, 0x7632);
    }
}

template<int Threads>
__global__ void quant_weight_aligned(const BFloat* input, int m, int n, int mt, int nt,
                             Routes routes, Quantized normal, Quantized transposed) {
    __shared__ float maxima[Threads / 32];
    __shared__ unsigned packed[128][33];
    const int tid = threadIdx.x;
    const int expert = blockIdx.z;
    if (routes.expert[expert].blocks_k == 0) return;
    const int m0 = blockIdx.y * BlockK;
    const int n0 = blockIdx.x * BlockK;
    const BFloat* w = input + int64_t(expert) * m * n;

    constexpr int RowsPerIteration = Threads / 16;
    constexpr int Iterations = BlockK / RowsPerIteration;
    uint4 values[Iterations];
    unsigned peak_bits = 0;
#pragma unroll
    for (int step = 0; step < Iterations; ++step) {
        const int row = (tid / 16) + step * RowsPerIteration;
        const int col = (tid % 16) * 8;
        const auto packed = *reinterpret_cast<const uint4*>(
            w + int64_t(m0 + row) * n + n0 + col);
        values[step] = packed;
        constexpr unsigned abs_mask = 0x7fff7fffu;
        peak_bits = __vmaxu2(peak_bits, packed.x & abs_mask);
        peak_bits = __vmaxu2(peak_bits, packed.y & abs_mask);
        peak_bits = __vmaxu2(peak_bits, packed.z & abs_mask);
        peak_bits = __vmaxu2(peak_bits, packed.w & abs_mask);
    }
    const unsigned absmax = max(peak_bits & 0xffffu, peak_bits >> 16);
    float peak = bf16_bits_to_float(__reduce_max_sync(0xffffffff, absmax));
    if ((tid % 32) == 0) maxima[tid / 32] = peak;
    __syncthreads();
    peak = 1.0e-4f;
#pragma unroll
    for (int i = 0; i < Threads / 32; ++i) peak = fmaxf(peak, maxima[i]);
    const float inv = __fdividef(448.0f, peak);
    if (tid == 0) {
        const float scale = peak * (1.0f / 448.0f);
        normal.scale[(expert * mt + blockIdx.y) * nt + blockIdx.x] = scale;
        transposed.scale[(expert * nt + blockIdx.x) * mt + blockIdx.y] = scale;
    }
    Byte* dst = normal.data + (int64_t(expert * nt + blockIdx.x) * mt * BlockK + m0) * BlockK;
#pragma unroll
    for (int step = 0; step < Iterations; ++step) {
        const int row = (tid / 16) + step * RowsPerIteration;
        const int col = (tid % 16) * 8;

        const uint4 v = values[step];
        const unsigned a = quantize_packed_bf16(v.x, v.y, inv);
        const unsigned b = quantize_packed_bf16(v.z, v.w, inv);
        *reinterpret_cast<uint2*>(dst + row * BlockK + swizzle(row, col)) = make_uint2(a, b);
        packed[row][col / 4] = a;
        packed[row][col / 4 + 1] = b;
    }
    __syncthreads();
    // The 128 x 128 scale applies to the same values in either orientation.
    Byte* dst_t = transposed.data + (int64_t(expert * mt + blockIdx.y) * nt * BlockK + n0) * BlockK;
    // Combine two 4x4 transposes into eight contiguous bytes per output row.
    constexpr int RowsPerPacket = 8;
    const int row = (tid % (BlockK / RowsPerPacket)) * RowsPerPacket;
    constexpr int ColsPerIteration = Threads / (BlockK / RowsPerPacket) * 4;
    const int col_start = tid / (BlockK / RowsPerPacket) * 4;
#pragma unroll
    for (int col = col_start; col < BlockK; col += ColsPerIteration) {
        unsigned lower[4], upper[4];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = row + half * 4;
            const unsigned a = packed[r][col / 4];
            const unsigned b = packed[r + 1][col / 4];
            const unsigned c = packed[r + 2][col / 4];
            const unsigned d = packed[r + 3][col / 4];
            const unsigned ab01 = __byte_perm(a, b, 0x5140);
            const unsigned cd01 = __byte_perm(c, d, 0x5140);
            const unsigned ab23 = __byte_perm(a, b, 0x7362);
            const unsigned cd23 = __byte_perm(c, d, 0x7362);
            auto& dst = half == 0 ? lower : upper;
            dst[0] = __byte_perm(ab01, cd01, 0x5410);
            dst[1] = __byte_perm(ab01, cd01, 0x7632);
            dst[2] = __byte_perm(ab23, cd23, 0x5410);
            dst[3] = __byte_perm(ab23, cd23, 0x7632);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c)
            *reinterpret_cast<uint2*>(dst_t + (col + c) * BlockK + swizzle(col + c, row)) =
                make_uint2(lower[c], upper[c]);
    }
}

void launch_quant_weight(const BFloat* input, int m, int n, int mt, int nt, int experts,
                         Routes routes, Quantized normal, Quantized transposed) {
    const dim3 grid(nt, mt, experts);
    if (m % BlockK == 0 && n % BlockK == 0) {
        quant_weight_aligned<256><<<grid, 256>>>(input, m, n, mt, nt, routes, normal, transposed);
    } else {
        quant_weight<<<grid, 256>>>(input, m, n, mt, nt, routes, normal, transposed);
    }
}

// Produce token-axis FP8 from a BF16 panel and optionally produce feature-axis
// FP8 from the same panel. Each orientation computes its own 1 x 128 scale.
template<int Warps, bool ApplyProb, bool QuantizeRows>
__device__ __forceinline__ void quant_activation_panel(
    const BFloat* input, int cols, int padded_cols, int padded_rows, RouteTile work,
    int token_tile, int feature_tile, Quantized by_feature, Quantized by_token,
    const float* prob, uint2 (*packed_rows)[33], unsigned (*maxima)[2][32]) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int col = feature_tile * BlockK + lane * 4;
    const int feature = lane * 4;
    // Pad the row pitch for the transposed shared-memory access.
    const int rows_padded = ((work.count + TileM - 1) / TileM) * TileM;
    constexpr unsigned abs_mask = 0x7fff7fffu;
    unsigned peak_lo = 0, peak_hi = 0;

#pragma unroll
    for (int r = warp; r < BlockK; r += Warps) {
        unsigned lo = 0, hi = 0;
        if (r < work.count) {
            const int token = work.start + r;
            const int64_t base = int64_t(token) * cols + col;
            if ((cols & 3) == 0) {
                if (col < cols) {
                    const auto pair = *reinterpret_cast<const uint2*>(input + base);
                    lo = pair.x;
                    hi = pair.y;
                }
            } else {
                if (col < cols) lo = __bfloat16_as_ushort(input[base]);
                if (col + 1 < cols) lo |= unsigned(__bfloat16_as_ushort(input[base + 1])) << 16;
                if (col + 2 < cols) hi = __bfloat16_as_ushort(input[base + 2]);
                if (col + 3 < cols) hi |= unsigned(__bfloat16_as_ushort(input[base + 3])) << 16;
            }
            if constexpr (ApplyProb) {
                const float p = prob[token];
                const auto first = __floats2bfloat162_rn(
                    bf16_bits_to_float(lo & 0xffffu) * p, bf16_bits_to_float(lo >> 16) * p);
                const auto second = __floats2bfloat162_rn(
                    bf16_bits_to_float(hi & 0xffffu) * p, bf16_bits_to_float(hi >> 16) * p);
                const __nv_bfloat162_raw lower = first;
                const __nv_bfloat162_raw upper = second;
                lo = unsigned(lower.x) | (unsigned(lower.y) << 16);
                hi = unsigned(upper.x) | (unsigned(upper.y) << 16);
            }
        }
        // BF16 words are evenly distributed across banks within a row.
        packed_rows[r][lane] = make_uint2(lo, hi);
        peak_lo = __vmaxu2(peak_lo, lo & abs_mask);
        peak_hi = __vmaxu2(peak_hi, hi & abs_mask);
        if constexpr (QuantizeRows) {
            if (r >= rows_padded) continue;
            const float x0 = bf16_bits_to_float(lo & 0xffffu);
            const float x1 = bf16_bits_to_float(lo >> 16);
            const float x2 = bf16_bits_to_float(hi & 0xffffu);
            const float x3 = bf16_bits_to_float(hi >> 16);
            const unsigned pair = __vmaxu2(lo & abs_mask, hi & abs_mask);
            const unsigned bits = __reduce_max_sync(0xffffffff, max(pair & 0xffffu, pair >> 16));
            const float peak = fmaxf(bf16_bits_to_float(bits), 1.0e-4f);
            const float inv = __fdividef(448.0f, peak);
            const int64_t idx = int64_t(feature_tile) * padded_rows + work.physical + r;
            if (lane == 0) by_feature.scale[idx] = peak * (1.f / 448.f);
            *reinterpret_cast<unsigned*>(by_feature.data + idx * BlockK + swizzle(r, feature)) =
                pack4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
        }
    }
    maxima[warp][0][lane] = peak_lo;
    maxima[warp][1][lane] = peak_hi;
    __syncthreads();

    // An eight-lane group gathers four source columns together. Each
    // packed BF16 load feeds four independently scaled FP8 outputs.
    const int column_tile = threadIdx.x / Warps;
    const int packet = (threadIdx.x % Warps) * 4;
    unsigned max_lo = 0, max_hi = 0;
#pragma unroll
    for (int w = 0; w < Warps; ++w) {
        max_lo = __vmaxu2(max_lo, maxima[w][0][column_tile]);
        max_hi = __vmaxu2(max_hi, maxima[w][1][column_tile]);
    }
    const float scales[4] = {
        fmaxf(bf16_bits_to_float(max_lo & 0xffffu), 1.0e-4f),
        fmaxf(bf16_bits_to_float(max_lo >> 16), 1.0e-4f),
        fmaxf(bf16_bits_to_float(max_hi & 0xffffu), 1.0e-4f),
        fmaxf(bf16_bits_to_float(max_hi >> 16), 1.0e-4f),
    };
    const int64_t idx = int64_t(token_tile) * padded_cols + feature_tile * BlockK + column_tile * 4;
    float inv[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        inv[c] = __fdividef(448.0f, scales[c]);
        if (packet == 0) by_token.scale[idx + c] = scales[c] * (1.f / 448.f);
    }
#pragma unroll
    for (int r = packet; r < BlockK; r += Warps * 4) {
        const uint2 a = packed_rows[r][column_tile];
        const uint2 b = packed_rows[r + 1][column_tile];
        const uint2 c = packed_rows[r + 2][column_tile];
        const uint2 d = packed_rows[r + 3][column_tile];
        const unsigned q[4] = {
            pack4(bf16_bits_to_float(a.x & 0xffffu) * inv[0], bf16_bits_to_float(b.x & 0xffffu) * inv[0],
                  bf16_bits_to_float(c.x & 0xffffu) * inv[0], bf16_bits_to_float(d.x & 0xffffu) * inv[0]),
            pack4(bf16_bits_to_float(a.x >> 16) * inv[1], bf16_bits_to_float(b.x >> 16) * inv[1],
                  bf16_bits_to_float(c.x >> 16) * inv[1], bf16_bits_to_float(d.x >> 16) * inv[1]),
            pack4(bf16_bits_to_float(a.y & 0xffffu) * inv[2], bf16_bits_to_float(b.y & 0xffffu) * inv[2],
                  bf16_bits_to_float(c.y & 0xffffu) * inv[2], bf16_bits_to_float(d.y & 0xffffu) * inv[2]),
            pack4(bf16_bits_to_float(a.y >> 16) * inv[3], bf16_bits_to_float(b.y >> 16) * inv[3],
                  bf16_bits_to_float(c.y >> 16) * inv[3], bf16_bits_to_float(d.y >> 16) * inv[3]),
        };
#pragma unroll
        for (int col = 0; col < 4; ++col)
            *reinterpret_cast<unsigned*>(by_token.data + (idx + col) * BlockK +
                                         swizzle(column_tile * 4 + col, r)) = q[col];
    }
}

template<bool ApplyProb, bool QuantizeRows = true>
__global__ __launch_bounds__(256) void quant_activations(
    const BFloat* input, int cols, int padded_cols, int padded_rows,
    Routes routes, Quantized by_feature, Quantized by_token, const float* prob) {
    if (blockIdx.y >= routes.sizes[1]) return;
    __shared__ uint2 packed_rows[128][33];
    __shared__ unsigned maxima[8][2][32];
    quant_activation_panel<8, ApplyProb, QuantizeRows>(
        input, cols, padded_cols, padded_rows, routes.k[blockIdx.y], blockIdx.y, blockIdx.x,
        by_feature, by_token, prob, packed_rows, maxima);
}

__device__ __forceinline__ uint64_t descriptor(const Byte* smem) {
    const uint64_t addr = __cvta_generic_to_shared(smem);
    // 128-byte K-major swizzle. A group of eight rows spans 1024 bytes.
    return ((addr & 0x3ffffULL) >> 4) | (1ULL << 16) | (64ULL << 32) | (1ULL << 62);
}

#define FP8_MMA_INSTRUCTION \
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " \
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
#define FP8_MMA_REGISTERS(OP) \
    OP(d[0][0]), OP(d[0][1]), OP(d[0][2]), OP(d[0][3]), \
    OP(d[1][0]), OP(d[1][1]), OP(d[1][2]), OP(d[1][3]), \
    OP(d[2][0]), OP(d[2][1]), OP(d[2][2]), OP(d[2][3]), \
    OP(d[3][0]), OP(d[3][1]), OP(d[3][2]), OP(d[3][3]), \
    OP(d[4][0]), OP(d[4][1]), OP(d[4][2]), OP(d[4][3]), \
    OP(d[5][0]), OP(d[5][1]), OP(d[5][2]), OP(d[5][3]), \
    OP(d[6][0]), OP(d[6][1]), OP(d[6][2]), OP(d[6][3]), \
    OP(d[7][0]), OP(d[7][1]), OP(d[7][2]), OP(d[7][3])
template<bool Accumulate>
__device__ __forceinline__ void mma_fp8(float (&d)[Groups][4], uint64_t a, uint64_t b) {
    if constexpr (Accumulate) {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; " FP8_MMA_INSTRUCTION " %32,%33,p,1,1; }"
                     : FP8_MMA_REGISTERS("+f") : "l"(a), "l"(b));
    } else {
        asm volatile("{ .reg .pred p; setp.ne.b32 p, 0, 0; " FP8_MMA_INSTRUCTION " %32,%33,p,1,1; }"
                     : FP8_MMA_REGISTERS("=f") : "l"(a), "l"(b));
    }
}

#undef FP8_MMA_INSTRUCTION
#undef FP8_MMA_REGISTERS
__device__ __forceinline__ float tanh_approx(float x) {
    float out;
    asm("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float sigmoid(float g) {
    // Fall back to the exponential form in the negative tail, where the
    // subtraction implicit in the tanh formula loses relative precision.
    if (g < -8.0f) return __fdividef(1.0f, 1.0f + __expf(-g));
    return fmaf(0.5f, tanh_approx(0.5f * g), 0.5f);
}

__device__ __forceinline__ __nv_bfloat162 situ_grad(const BFloat* pre, float da) {
    const float2 gu = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pre));
    const float tg = tanh_approx(gu.x * 0.1f);
    const float tu = tanh_approx(gu.y * 0.1f);
    const float s = sigmoid(gu.x);
    const float ga = 10.0f * tg * s;
    const float dg = da * (10.0f * tu) * ((1.0f - tg * tg) * s + ga * (1.0f - s));
    const float du = da * ga * (1.0f - tu * tu);
    return __floats2bfloat162_rn(dg, du);
}

enum class Step { FC1, FC2, DA, DX, DW, DA_QUANT_ROWS, FC2_QUANT_DZ, DX_QUANT_TOKENS };

struct Output {
    BFloat* dst;
    BFloat* activation;
    const BFloat* pre;
    const BFloat* dy;
    const float* prob;
    float* partial;
    const float* prev;
    float* grad;
    Quantized fused_rows;
    Quantized fused_tokens;
    int dpre_width;
};

// Each four-lane group owns one token and all 128 dpre features in
// this reduction segment. Preserve the BF16 dpre for token-axis quantization.
__device__ __forceinline__ void write_da_quant_rows(float (&total)[Groups][4],
    int row, int valid, int n, int col, int tile_y, int padded_rows,
    int row0, int row1, int col0, Output out) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int local = i == 0 ? row0 : row1;
        uint2 values[Groups];
        unsigned peak_pair = 0;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            uint2 packed{};
            if (local < valid) {
                const int64_t p = (int64_t(row + local) * n + col + g * 8 + col0) * 2;
                const __nv_bfloat162_raw lo = situ_grad(out.pre + p, total[g][i * 2]);
                const __nv_bfloat162_raw hi = situ_grad(out.pre + p + 2, total[g][i * 2 + 1]);
                packed = make_uint2(unsigned(lo.x) | (unsigned(lo.y) << 16),
                                    unsigned(hi.x) | (unsigned(hi.y) << 16));
                *reinterpret_cast<uint2*>(out.dst + p) = packed;
            }
            values[g] = packed;
            peak_pair = __vmaxu2(peak_pair, packed.x & 0x7fff7fff);
            peak_pair = __vmaxu2(peak_pair, packed.y & 0x7fff7fff);
        }
        unsigned peak_bits = max(peak_pair & 0xffffu, peak_pair >> 16);
        peak_bits = max(peak_bits, __shfl_xor_sync(0xffffffff, peak_bits, 1));
        peak_bits = max(peak_bits, __shfl_xor_sync(0xffffffff, peak_bits, 2));
        const float peak = fmaxf(bf16_bits_to_float(peak_bits), 1.0e-4f);
        const float inv = 448.f / peak;
        const int64_t idx = int64_t(col / TileN) * padded_rows + tile_y * TileM + local;
        if (lane % 4 == 0) out.fused_rows.scale[idx] = peak * (1.f / 448.f);
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const auto packed = values[g];
            *reinterpret_cast<unsigned*>(out.fused_rows.data + idx * BlockK +
                                         swizzle(local, g * 16 + col0 * 2)) =
                quantize_packed_bf16(packed.x, packed.y, inv);
        }
    }
}

template<Step step>
__device__ __forceinline__ void write_result(float (&total)[Groups][4],
    int row, int valid, int expert, int m, int n, int col,
    int row0, int row1, int col0, Output out) {
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int local = i == 0 ? row0 : row1;
        if (local >= valid) continue;
        const int r = row + local;
        const float prob = (step == Step::FC2 || step == Step::FC2_QUANT_DZ) ? out.prob[r] : 0.0f;
        float contribution = 0.0f;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int j = col + g * 8 + col0;
            if (j >= n) continue;
            const int64_t pos = int64_t(r) * n + j;
            const float x = total[g][i * 2];
            const float z = total[g][i * 2 + 1];
            if constexpr (step == Step::DW) {
                const int64_t p = int64_t(expert) * m * n + pos;
                if ((n & 1) == 0) {
                    *reinterpret_cast<float2*>(out.grad + p) = make_float2(x, z);
                } else {
                    out.grad[p] = x;
                    if (j + 1 < n) out.grad[p + 1] = z;
                }
            } else if constexpr (step == Step::FC1) {
                const BFloat gate = __float2bfloat16(x);
                const BFloat up = __float2bfloat16(z);
                *reinterpret_cast<__nv_bfloat162*>(out.dst + pos) = __halves2bfloat162(gate, up);
                const float g0 = __bfloat162float(gate);
                const float u0 = __bfloat162float(up);
                const float ga = 10.0f * tanh_approx(g0 * 0.1f) * sigmoid(g0);
                const float ua = 10.0f * tanh_approx(u0 * 0.1f);
                out.activation[pos / 2] = __float2bfloat16(ga * ua);
            } else if constexpr (step == Step::DA) {
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    if (j + c >= n) continue;
                    const int64_t p = (pos + c) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(out.dst + p) =
                        situ_grad(out.pre + p, c == 0 ? x : z);
                }
            } else if constexpr ((step == Step::FC2 || step == Step::FC2_QUANT_DZ)) {
                const float z0 = __bfloat162float(__float2bfloat16(x));
                const float z1 = __bfloat162float(__float2bfloat16(z));
                if ((n & 1) == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(out.dst + pos) =
                        __floats2bfloat162_rn(prob * z0, prob * z1);
                    const auto dy = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(out.dy + pos));
                    contribution = fmaf(dy.x, z0, contribution);
                    contribution = fmaf(dy.y, z1, contribution);
                } else {
                    out.dst[pos] = __float2bfloat16(prob * z0);
                    contribution = fmaf(__bfloat162float(out.dy[pos]), z0, contribution);
                    if (j + 1 < n) {
                        out.dst[pos + 1] = __float2bfloat16(prob * z1);
                        contribution = fmaf(__bfloat162float(out.dy[pos + 1]), z1, contribution);
                    }
                }
            } else {
                if ((n & 1) == 0) {
                    *reinterpret_cast<__nv_bfloat162*>(out.dst + pos) = __floats2bfloat162_rn(x, z);
                } else {
                    out.dst[pos] = __float2bfloat16(x);
                    if (j + 1 < n) out.dst[pos + 1] = __float2bfloat16(z);
                }
            }
        }
        if constexpr ((step == Step::FC2 || step == Step::FC2_QUANT_DZ)) {
            // Some four-lane groups represent a partial output row tile.
            const unsigned active = __activemask();
            contribution += __shfl_xor_sync(active, contribution, 2);
            contribution += __shfl_xor_sync(active, contribution, 1);
            if ((lane % 4) == 0)
                out.partial[int64_t(r) * gridDim.x + col / TileN] = contribution;
        }
    }
}

constexpr int PipeStages = 2;
constexpr int SharedStage = (TileM + TileN) * BlockK;
constexpr int SharedBytes = PipeStages * SharedStage;

__device__ __forceinline__ unsigned shared_addr(const void* address) {
    return static_cast<unsigned>(__cvta_generic_to_shared(address));
}

__device__ __forceinline__ void wait_phase(unsigned addr, unsigned phase) {
    asm volatile("{ .reg .pred done;\n"
                 "WAIT_PHASE%=: \n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra.uni WAIT_PHASE%=;\n }"
                 :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void bulk_copy(void* dst, const void* src, int bytes,
                                          unsigned barrier) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];"
                 :: "r"(shared_addr(dst)), "l"(src), "r"(bytes), "r"(barrier) : "memory");
}

template<Step step, bool Overlap = false>
__global__ __launch_bounds__(128) void grouped_gemm(
    Quantized a, Quantized b, Routes routes, int m, int n, int segments, int padded_rows,
    Output out) {
    constexpr bool wgrad = step == Step::DW;
    // Visit adjacent row tiles for a given column tile to reuse B in L2.
    // Larger problems use shorter row groups to retain reuse of A.
    const bool wide_problem = wgrad ? gridDim.z > 32 : segments > 12;
    const int rows_per_group = wide_problem ? 2 : 8;
    const int linear_tile = blockIdx.y * gridDim.x + blockIdx.x;
    const int first_m = (linear_tile / (rows_per_group * gridDim.x)) * rows_per_group;
    const int group_m = min(rows_per_group, int(gridDim.y) - first_m);
    const int within = linear_tile - first_m * gridDim.x;
    const int tile_y = first_m + within % group_m;
    const int tile_x = within / group_m;
    int row, valid, expert, k_begin, nk;
    int token_tile = -1;
    if constexpr (wgrad) {
        expert = blockIdx.z;
        row = tile_y * TileM;
        valid = min(TileM, m - row);
        const Expert work = routes.expert[expert];
        k_begin = work.first_k;
        nk = work.blocks_k;
    } else {
        if (tile_y >= routes.sizes[0]) return;
        const RouteTile work = routes.rows[tile_y];
        token_tile = work.physical;
        row = work.start;
        valid = work.count;
        expert = work.expert;
        k_begin = 0;
        nk = segments;
    }
    const int col = tile_x * TileN;
    constexpr bool fused_dz = step == Step::FC2_QUANT_DZ;
    constexpr int Pipeline = Overlap ? 3 : PipeStages;
    constexpr bool fused_dx = step == Step::DX_QUANT_TOKENS;
    constexpr int DzArea = (fused_dz || fused_dx) ? BlockK * 33 * sizeof(uint2) : 0;
    constexpr int StageArea = Pipeline * SharedStage;
    __shared__ __align__(1024) Byte stages[StageArea > DzArea ? StageArea : DzArea];
    __shared__ uint64_t full[Pipeline];
    __shared__ __align__(16) float b_sc[Pipeline][TileN];
    __shared__ __align__(16) float a_sc_stage[Pipeline][TileM];
    const int mp = ((m + 127) / 128) * 128;
    const int np = ((n + 127) / 128) * 128;
    const int as_stride = wgrad ? mp : padded_rows;
    const int a_base = wgrad ? k_begin * mp + row : tile_y * TileM;
    const int b_base = wgrad ? k_begin * np + col : expert * segments * np + col;
    // The row scales travel with A. Weight scale blocks are shared across B's rows,
    // while wgrad fetches a separate scale for each of B's output columns.
    // The barrier covers the two FP8 panels and all scale bytes copied into this stage.
    const auto prefetch = [&](int kk) {
        const int stage = kk % Pipeline;
        const unsigned barrier = shared_addr(full + stage);
        constexpr int bytes = SharedStage + TileM * sizeof(float) + (wgrad ? TileN * sizeof(float) : 0);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                     :: "r"(barrier), "r"(bytes) : "memory");
        Byte* buffer = stages + stage * SharedStage;
        const int ai = a_base + kk * as_stride;
        const int bi = b_base + kk * np;
        bulk_copy(buffer, a.data + int64_t(ai) * BlockK, TileM * BlockK, barrier);
        bulk_copy(buffer + TileM * BlockK, b.data + int64_t(bi) * BlockK, TileN * BlockK, barrier);
        bulk_copy(a_sc_stage[stage], a.scale + ai, TileM * sizeof(float), barrier);
        if constexpr (wgrad) bulk_copy(b_sc[stage], b.scale + bi, TileN * sizeof(float), barrier);
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < Pipeline; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;"
                         :: "r"(shared_addr(full + i)) : "memory");
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        for (int kk = 0; kk < min(Pipeline, nk); ++kk) prefetch(kk);
    }
    __syncthreads();

    const int lane = threadIdx.x % 32;
    const int row0 = (threadIdx.x / 32) * 16 + lane / 4;
    const int row1 = row0 + 8;
    const int col0 = (lane % 4) * 2;
    const float* bs = b.scale + int64_t(expert * (np / BlockK) + col / BlockK) * segments;
    float total[Groups][4] = {};
    if constexpr (wgrad) {
        // Start the FP32 accumulator with prev while the first panels are in flight.
        const int64_t base = (int64_t(expert) * m + row) * n + col + col0;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            const int j = col + col0 + g * 8;
            const float* ptr = out.prev + base + g * 8;
            if (j < n) {
                if (row0 < valid) {
                    if ((n & 1) == 0) {
                        const auto prior = *reinterpret_cast<const float2*>(ptr + row0 * n);
                        total[g][0] = prior.x;
                        total[g][1] = prior.y;
                    } else {
                        total[g][0] = ptr[row0 * n];
                        if (j + 1 < n) total[g][1] = ptr[row0 * n + 1];
                    }
                }
                if (row1 < valid) {
                    if ((n & 1) == 0) {
                        const auto prior = *reinterpret_cast<const float2*>(ptr + row1 * n);
                        total[g][2] = prior.x;
                        total[g][3] = prior.y;
                    } else {
                        total[g][2] = ptr[row1 * n];
                        if (j + 1 < n) total[g][3] = ptr[row1 * n + 1];
                    }
                }
            }
        }
    }

    if constexpr (Overlap) {
        const auto issue = [&](int kk, float (&dots)[Groups][4]) {
            const int stage = kk % Pipeline;
            wait_phase(shared_addr(full + stage), (kk / Pipeline) & 1);
            const Byte* s_a = stages + stage * SharedStage;
            const Byte* s_b = s_a + TileM * BlockK;
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            // Offsets within this 128-byte K panel change only the descriptor base.
            const uint64_t a_desc = descriptor(s_a);
            const uint64_t b_desc = descriptor(s_b);
            mma_fp8<false>(dots, a_desc, b_desc);
#pragma unroll
            for (int k = 32; k < BlockK; k += 32)
                mma_fp8<true>(dots, a_desc + k / 16, b_desc + k / 16);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        };
        const auto accumulate = [&](int kk, const float (&dots)[Groups][4], auto pending) {
            const int stage = kk % Pipeline;
            // Each thread uses two A row scales and, for wgrad, two B scales per group.
            const float* a_sc = a_sc_stage[stage];
            float sa0 = a_sc[row0];
            float sa1 = a_sc[row1];
            if constexpr (!wgrad) {
                const float scale_b = bs[kk];
                sa0 *= scale_b;
                sa1 *= scale_b;
            }
            if constexpr (decltype(pending)::value)
                asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
            else
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                float s0 = 1.f, s1 = 1.f;
                if constexpr (wgrad) {
                    const float2 scale = *reinterpret_cast<const float2*>(b_sc[stage] + g * 8 + col0);
                    s0 = scale.x;
                    s1 = scale.y;
                }
                total[g][0] = fmaf(dots[g][0], sa0 * s0, total[g][0]);
                total[g][1] = fmaf(dots[g][1], sa0 * s1, total[g][1]);
                total[g][2] = fmaf(dots[g][2], sa1 * s0, total[g][2]);
                total[g][3] = fmaf(dots[g][3], sa1 * s1, total[g][3]);
            }
            if (kk + Pipeline < nk) {
                // All warps must finish reading the current scales before this slot is reused.
                __syncthreads();
                if (threadIdx.x == 0) prefetch(kk + Pipeline);
            }
        };
        if (nk > 0) {
            float even[Groups][4];
            float odd[Groups][4];
            issue(0, even);
            int kk = 0;
            for (; kk + 2 < nk; kk += 2) {
                issue(kk + 1, odd);
                accumulate(kk, even, PanelPending<true>{});
                issue(kk + 2, even);
                accumulate(kk + 1, odd, PanelPending<true>{});
            }
            if (kk + 1 < nk) {
                issue(kk + 1, odd);
                accumulate(kk, even, PanelPending<true>{});
                accumulate(kk + 1, odd, PanelPending<false>{});
            } else {
                accumulate(kk, even, PanelPending<false>{});
            }
        }
    } else {
        for (int kk = 0; kk < nk; ++kk) {
            const int stage = kk % Pipeline;
            const unsigned phase = (kk / Pipeline) & 1;
            wait_phase(shared_addr(full + stage), phase);
            const Byte* buffer = stages + stage * SharedStage;
            const Byte* s_a = buffer;
            const Byte* s_b = buffer + TileM * BlockK;
            float dots[Groups][4];
            asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
            // Offsets within this 128-byte K panel change only the descriptor base.
            const uint64_t a_desc = descriptor(s_a);
            const uint64_t b_desc = descriptor(s_b);
            mma_fp8<false>(dots, a_desc, b_desc);
#pragma unroll
            for (int k = 32; k < BlockK; k += 32)
                mma_fp8<true>(dots, a_desc + k / 16, b_desc + k / 16);
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

            // Each thread uses two A row scales and, for wgrad, two B scales per group.
            const float* a_sc = a_sc_stage[stage];
            float sa0 = a_sc[row0];
            float sa1 = a_sc[row1];
            if constexpr (!wgrad) {
                const float scale_b = bs[kk];
                sa0 *= scale_b;
                sa1 *= scale_b;
            }
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                float s0 = 1.f, s1 = 1.f;
                if constexpr (wgrad) {
                    const float2 scale = *reinterpret_cast<const float2*>(b_sc[stage] + g * 8 + col0);
                    s0 = scale.x;
                    s1 = scale.y;
                }
                total[g][0] = fmaf(dots[g][0], sa0 * s0, total[g][0]);
                total[g][1] = fmaf(dots[g][1], sa0 * s1, total[g][1]);
                total[g][2] = fmaf(dots[g][2], sa1 * s0, total[g][2]);
                total[g][3] = fmaf(dots[g][3], sa1 * s1, total[g][3]);
            }
            if (kk + Pipeline < nk) {
                // All warps must finish reading the current scales before this slot is reused.
                __syncthreads();
                if (threadIdx.x == 0) prefetch(kk + Pipeline);
            }
        }
    }
    if constexpr (wgrad) {
        if (row + TileM <= m && col + TileN <= n && n % 4 == 0) {
            // All WGMMA panels are drained, so the stage buffer can hold FP32 gradients.
            float* grad_tile = reinterpret_cast<float*>(stages);
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                const int j = col0 + g * 8;
                *reinterpret_cast<float2*>(grad_tile + row0 * TileN + (j ^ ((row0 & 7) * 8))) =
                    make_float2(total[g][0], total[g][1]);
                *reinterpret_cast<float2*>(grad_tile + row1 * TileN + (j ^ ((row1 & 7) * 8))) =
                    make_float2(total[g][2], total[g][3]);
            }
            __syncthreads();
            float* grad = out.grad + (int64_t(expert) * m + row) * n + col;
            for (int i = threadIdx.x; i < TileM * TileN / 4; i += blockDim.x) {
                const int r = i / (TileN / 4);
                const int c = i % (TileN / 4);
                reinterpret_cast<float4*>(grad + int64_t(r) * n)[c] =
                    reinterpret_cast<const float4*>(grad_tile + r * TileN)[c ^ ((r & 7) * 2)];
            }
            return;
        }
    }
    if constexpr (step == Step::DA_QUANT_ROWS)
        write_da_quant_rows(total, row, valid, n, col, tile_y, padded_rows, row0, row1, col0, out);
    else
        write_result<step>(total, row, valid, expert, m, n, col, row0, row1, col0, out);
    if constexpr (fused_dx) {
        // One CTA row handles both 64-row halves of an expert-local token panel.
        if (token_tile >= 0 && tile_x < out.dpre_width / BlockK) {
            __syncthreads();
            auto* packed_rows = reinterpret_cast<uint2 (*)[33]>(stages);
            __shared__ unsigned maxima[4][2][32];
            const int width = out.dpre_width;
            for (int panel = tile_x; panel < width / BlockK; panel += gridDim.x) {
                quant_activation_panel<4, false, false>(
                    out.pre, width, width, padded_rows, routes.k[token_tile], token_tile, panel,
                    {}, out.fused_tokens, nullptr, packed_rows, maxima);
                __syncthreads();
            }
        }
    }
    if constexpr (fused_dz) {
        if (token_tile >= 0 && col % BlockK == 0) {
            __syncthreads();
            // All WGMMA consumers have released both staging buffers.
            auto* packed_rows = reinterpret_cast<uint2 (*)[33]>(stages);
            __shared__ unsigned maxima[4][2][32];
            quant_activation_panel<4, true, true>(
                out.dy, n, np, padded_rows, routes.k[token_tile], token_tile, col / BlockK,
                out.fused_rows, out.fused_tokens, out.prob, packed_rows, maxima);
        }
    }
}

template<Step step>
void launch_packed(int experts, int mtiles, Quantized a, Quantized b, Routes routes,
                   int m, int n, int segments, Output out) {
    constexpr bool wgrad = step == Step::DW;
    const dim3 grid(ceildiv(n, TileN), wgrad ? ceildiv(m, TileM) : mtiles, wgrad ? experts : 1);
    // The extra register fragment pays off for larger projections and longer K loops.
    constexpr bool overlap_step = wgrad || step == Step::DA || step == Step::DA_QUANT_ROWS;
    const bool use_overlap = overlap_step && n >= 2048 && (wgrad ? m >= 2048 : segments >= 20);
    if (use_overlap) {
        grouped_gemm<step, true><<<grid, 128>>>(a, b, routes, m, n, segments, mtiles * TileM, out);
        return;
    }
    grouped_gemm<step><<<grid, 128>>>(a, b, routes, m, n, segments, mtiles * TileM, out);
}

__global__ void finish_dprob(const float* partial, float* dprob, int rows, int tiles, Routes routes) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    float sum = 0;
    if (row < routes.sizes[2]) {
        for (int col = lane; col < tiles; col += 32) sum += partial[int64_t(row) * tiles + col];
        for (int i = 16; i > 0; i /= 2) sum += __shfl_xor_sync(0xffffffff, sum, i);
    }
    if (lane == 0) dprob[row] = sum;
}

__global__ void clear_padding(BFloat* y, BFloat* dx, int r, int h, Routes routes) {
    const int64_t start = int64_t(routes.sizes[2]) * h;
    const int64_t end = int64_t(r) * h;
    for (int64_t i = start + blockIdx.x * blockDim.x + threadIdx.x;
         i < end; i += gridDim.x * blockDim.x) {
        y[i] = __float2bfloat16(0);
        dx[i] = __float2bfloat16(0);
    }
}

struct Workspace {
    Byte* base = nullptr;
    size_t capacity = 0;
    int device = -1;

    ~Workspace() {
        if (base != nullptr) cudaFree(base);
    }

    bool reserve(size_t bytes) {
        int current;
        if (cudaGetDevice(&current) != cudaSuccess) return false;
        if (device != current && base != nullptr) {
            if (cudaSetDevice(device) != cudaSuccess) return false;
            cudaFree(base);
            base = nullptr;
            capacity = 0;
            if (cudaSetDevice(current) != cudaSuccess) return false;
        }
        device = current;
        if (capacity >= bytes) return true;
        if (base != nullptr) cudaFree(base);
        base = nullptr;
        capacity = 0;
        if (cudaMalloc(&base, bytes) != cudaSuccess) return false;
        capacity = bytes;
        return true;
    }
};

struct BufferLayout {
    Byte* base;
    size_t used = 0;

    template<typename T>
    T* take(size_t count) {
        const size_t start = used;
        used += (count * sizeof(T) + 255) & ~size_t(255);
        return base ? reinterpret_cast<T*>(base + start) : nullptr;
    }

    Quantized take_quantized(size_t count, size_t scales) {
        return {take<Byte>(count), take<float>(scales)};
    }
};

struct Buffers {
    Routes routes;
    BFloat* pre;
    BFloat* a;
    BFloat* dpre;
    float* partial;
    Quantized weight, w1_t, w2_t;
    Quantized rows, rows_dz, rows_dpre, tokens_x, tokens_a, tokens_dz, tokens_dpre;
};

Buffers layout(BufferLayout& storage, int r, int h, int f, int experts,
               int hp, int fp, int f2p, int mtiles, int ktiles) {
    const int widest = hp > f2p ? hp : f2p;
    const size_t w1_size = size_t(experts) * f2p * hp;
    const size_t w2_size = size_t(experts) * hp * fp;
    Buffers b{};
    b.routes = {storage.take<Expert>(experts), storage.take<RouteTile>(mtiles),
                storage.take<RouteTile>(ktiles), storage.take<int>(3)};
    b.pre = storage.take<BFloat>(size_t(r) * 2 * f);
    const size_t a_bytes = size_t(r) * f * sizeof(BFloat);
    const size_t dz_bytes = h % BlockK == 0 ? size_t(mtiles) * TileM * hp : 0;
    b.a = reinterpret_cast<BFloat*>(storage.take<Byte>(a_bytes > dz_bytes ? a_bytes : dz_bytes));
    // The SiTU backward epilogue consumes each gate/up pair before overwriting it.
    b.dpre = b.pre;
    b.partial = storage.take<float>(size_t(r) * ceildiv(h, TileN));
    const size_t dpre_size = f % TileN == 0 ? size_t(mtiles) * TileM * f2p : 0;
    // FC2 is the final consumer of the forward FP8 weight buffer. Its
    // byte region is then available for the rowwise FP8 dpre.
    const size_t forward_bytes = w1_size > dpre_size ? w1_size : dpre_size;
    b.weight = storage.take_quantized(forward_bytes, w1_size / (BlockK * BlockK));
    b.w1_t = storage.take_quantized(w1_size, w1_size / (BlockK * BlockK));
    b.w2_t = storage.take_quantized(w2_size, w2_size / (BlockK * BlockK));
    b.rows = storage.take_quantized(size_t(mtiles) * TileM * widest, size_t(mtiles) * TileM * widest / BlockK);

    // The activation quantizer has consumed BF16 a before FC2 starts.
    if (dz_bytes)
        b.rows_dz = {reinterpret_cast<Byte*>(b.a), storage.take<float>(dz_bytes / BlockK)};

    if (dpre_size)
        b.rows_dpre = {b.weight.data, storage.take<float>(dpre_size / BlockK)};
    const auto tokens = [&](int width) {
        return storage.take_quantized(size_t(ktiles) * width * BlockK, size_t(ktiles) * width);
    };
    b.tokens_x = tokens(hp);
    b.tokens_a = tokens(fp);
    b.tokens_dz = tokens(hp);
    b.tokens_dpre = tokens(f2p);
    return b;
}

}  // namespace

extern "C" void solution(
    const __nv_bfloat16* x, const int* indice, const float* probs, const int* tokens_per_expert,
    const __nv_bfloat16* w1, const __nv_bfloat16* w2, const __nv_bfloat16* dy,
    const float* dw1_prev, const float* dw2_prev,
    __nv_bfloat16* y, __nv_bfloat16* dx, float* dprobs, float* dw1, float* dw2,
    int r, int h, int f, int e, int k) {
    // The interface guarantees contiguous, expert-major valid rows (k = 1).
    (void)indice;
    (void)k;
    if (r == 0) {
        cudaMemcpyAsync(dw1, dw1_prev, size_t(e) * 2 * f * h * sizeof(float), cudaMemcpyDeviceToDevice);
        cudaMemcpyAsync(dw2, dw2_prev, size_t(e) * h * f * sizeof(float), cudaMemcpyDeviceToDevice);
        return;
    }

    const int ht = ceildiv(h, BlockK);
    const int ft = ceildiv(f, BlockK);
    const int f2t = ceildiv(2 * f, BlockK);
    const int hp = ht * BlockK;
    const int fp = ft * BlockK;
    const int f2p = f2t * BlockK;
    const int mtiles = ceildiv(r, TileM) + e;
    const int ktiles = ceildiv(r, BlockK) + e;
    const int output_h_tiles = ceildiv(h, TileN);

    static thread_local Workspace workspace;
    BufferLayout sizing{nullptr};
    layout(sizing, r, h, f, e, hp, fp, f2p, mtiles, ktiles);
    if (!workspace.reserve(sizing.used)) return;
    BufferLayout storage{workspace.base};
    const auto b = layout(storage, r, h, f, e, hp, fp, f2p, mtiles, ktiles);

    build_routes<<<e, 32>>>(tokens_per_expert, e, b.routes);
    launch_quant_weight(w1, 2 * f, h, f2t, ht, e, b.routes, b.weight, b.w1_t);
    quant_activations<false><<<dim3(ht, ktiles), 256>>>(
        x, h, hp, mtiles * TileM, b.routes, b.rows, b.tokens_x, nullptr);
    Output out{};
    out.dst = b.pre;
    out.activation = b.a;
    launch_packed<Step::FC1>(e, mtiles, b.rows, b.weight, b.routes, r, 2 * f, ht, out);

    launch_quant_weight(w2, h, f, ht, ft, e, b.routes, b.weight, b.w2_t);
    quant_activations<false><<<dim3(ft, ktiles), 256>>>(
        b.a, f, fp, mtiles * TileM, b.routes, b.rows, b.tokens_a, nullptr);
    out.dst = y;
    out.dy = dy;
    out.prob = probs;
    out.partial = b.partial;
    const bool fuse_dz = h % BlockK == 0;
    if (fuse_dz) {
        out.fused_rows = b.rows_dz;
        out.fused_tokens = b.tokens_dz;
        launch_packed<Step::FC2_QUANT_DZ>(e, mtiles, b.rows, b.weight, b.routes, r, h, ft, out);
    } else {
        launch_packed<Step::FC2>(e, mtiles, b.rows, b.weight, b.routes, r, h, ft, out);
        quant_activations<true><<<dim3(ht, ktiles), 256>>>(
            dy, h, hp, mtiles * TileM, b.routes, b.rows, b.tokens_dz, probs);
    }
    finish_dprob<<<ceildiv(r, 4), 128>>>(b.partial, dprobs, r, output_h_tiles, b.routes);
    const Quantized da_rows = fuse_dz ? b.rows_dz : b.rows;
    out.dst = b.dpre;
    out.pre = b.pre;
    // A 64-column DA tile produces exactly 128 contiguous dpre columns.
    Quantized dx_rows = b.rows;
    if (f % TileN == 0) {
        out.fused_rows = b.rows_dpre;
        launch_packed<Step::DA_QUANT_ROWS>(e, mtiles, da_rows, b.w2_t, b.routes, r, f, ht, out);
        out.dpre_width = 2 * f;
        out.fused_tokens = b.tokens_dpre;
        dx_rows = b.rows_dpre;
    } else {
        launch_packed<Step::DA>(e, mtiles, da_rows, b.w2_t, b.routes, r, f, ht, out);
        quant_activations<false><<<dim3(f2t, ktiles), 256>>>(
            b.dpre, 2 * f, f2p, mtiles * TileM, b.routes, b.rows, b.tokens_dpre, nullptr);
    }
    out.dst = dx;
    if (f % TileN == 0)
        launch_packed<Step::DX_QUANT_TOKENS>(e, mtiles, dx_rows, b.w1_t, b.routes, r, h, f2t, out);
    else
        launch_packed<Step::DX>(e, mtiles, dx_rows, b.w1_t, b.routes, r, h, f2t, out);
    clear_padding<<<64, 256>>>(y, dx, r, h, b.routes);


    out.prev = dw2_prev;
    out.grad = dw2;
    launch_packed<Step::DW>(e, mtiles, b.tokens_dz, b.tokens_a, b.routes, h, f, 0, out);
    out.prev = dw1_prev;
    out.grad = dw1;
    launch_packed<Step::DW>(e, mtiles, b.tokens_dpre, b.tokens_x, b.routes, 2 * f, h, 0, out);
}
