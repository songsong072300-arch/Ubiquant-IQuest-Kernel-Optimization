// Problem A: grouped GEMM + SwiGLU backward, one fused kernel per call (sm_90a / H20).
//
// D^T tile = wd[e][i0:i0+128, :] @ dy[t0:t0+128, :]^T  (swap-AB: I is the wgmma M side,
// tokens are the wgmma N side, so an expert's ragged tail costs only round8(rows) of work).
// Both operands are K-contiguous in global memory and are fed by TMA (128B swizzle) into a
// 3-stage mbarrier pipeline: 1 producer warp + 2 consumer warpgroups (64 i-rows each).
// The FP32 accumulator is transposed through shared memory and the SwiGLU backward epilogue
// reads p/u and writes dp/du with 16-byte accesses.  No global workspace.
//
// Scheduling: the grid is the host-side upper bound (ceil(M/128)+E)*(I/128); every CTA
// rebuilds the per-expert tile prefix from cu_seqlens in-kernel and maps blockIdx to
// (expert, token tile, i tile); surplus CTAs exit.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstddef>

namespace qa {

typedef unsigned long long u64;
typedef unsigned int u32;

__device__ __forceinline__ void wgmma_n8(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n16(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %10, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n24(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %14, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n32(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %18, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n40(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %22, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, %20, %21, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n48(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %26, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n56(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %30, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, %28, %29, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n64(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n72(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35}, %36, %37, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n80(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %42, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39}, %40, %41, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n88(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %46, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43}, %44, %45, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n96(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %50, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47}, %48, %49, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n104(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %54, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n104k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51}, %52, %53, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n112(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %58, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55}, %56, %57, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n120(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %62, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n120k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59}, %60, %61, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59])
        : "l"(da), "l"(db), "r"(sd));
}
__device__ __forceinline__ void wgmma_n128(float* d, u64 da, u64 db, int sd) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(sd));
}
template <int N> __device__ __forceinline__ void wgmma_bf16(float* d, u64 da, u64 db, int sd) {
    if constexpr (N == 8) wgmma_n8(d, da, db, sd);
    else if constexpr (N == 16) wgmma_n16(d, da, db, sd);
    else if constexpr (N == 24) wgmma_n24(d, da, db, sd);
    else if constexpr (N == 32) wgmma_n32(d, da, db, sd);
    else if constexpr (N == 40) wgmma_n40(d, da, db, sd);
    else if constexpr (N == 48) wgmma_n48(d, da, db, sd);
    else if constexpr (N == 56) wgmma_n56(d, da, db, sd);
    else if constexpr (N == 64) wgmma_n64(d, da, db, sd);
    else if constexpr (N == 72) wgmma_n72(d, da, db, sd);
    else if constexpr (N == 80) wgmma_n80(d, da, db, sd);
    else if constexpr (N == 88) wgmma_n88(d, da, db, sd);
    else if constexpr (N == 96) wgmma_n96(d, da, db, sd);
    else if constexpr (N == 104) wgmma_n104(d, da, db, sd);
    else if constexpr (N == 112) wgmma_n112(d, da, db, sd);
    else if constexpr (N == 120) wgmma_n120(d, da, db, sd);
    else if constexpr (N == 128) wgmma_n128(d, da, db, sd);
}

constexpr int BI = 128;                        // i rows per CTA (2 warpgroups x 64)
constexpr int BT = 128;                        // tokens per CTA tile
constexpr int BK = 64;                         // one 128-byte swizzle atom of bf16
#ifndef QA_STAGES
#define QA_STAGES 3
#endif
#ifndef QA_GM
#define QA_GM 64
#endif
#ifndef QA_SMALL_N
#define QA_SMALL_N 128
#endif
constexpr int STAGES = QA_STAGES;
constexpr int NCW = 2;                         // consumer warpgroups
constexpr int THREADS = NCW * 128 + 32;        // + 1 producer warp
constexpr int A_BYTES = BI * BK * 2;
constexpr int B_BYTES = BT * BK * 2;
constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
constexpr int LDS = 68;                        // epilogue smem row stride (floats)
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES + 1024;
constexpr int GM = QA_GM;                      // token tiles per L2 group
constexpr int SMALL_N = QA_SMALL_N;            // tiles up to this width release stages eagerly

static_assert(NCW * BT * LDS * 4 <= STAGES * STAGE_BYTES, "epilogue staging must fit");


__device__ __forceinline__ u32 smem_u32(const void* p) {
    return static_cast<u32>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(u64* bar, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) {
    asm volatile(
        "{\n.reg .pred P1;\nLAB_WAIT:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}\n" ::"r"(smem_u32(bar)),
        "r"(parity)
        : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)),
                 "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int x, int y, u64* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];" ::"r"(smem_u32(dst)),
        "l"(reinterpret_cast<u64>(map)), "r"(x), "r"(y), "r"(smem_u32(bar))
        : "memory");
}
__device__ __forceinline__ void named_bar_sync(int id, int n) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory");
}
// K-major operand, 128B swizzle, 8-row core groups 1024 B apart.
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
    u64 d = (u64)((saddr & 0x3FFFF) >> 4);
    d |= (u64)1 << 16;
    d |= (u64)(1024 >> 4) << 32;
    d |= (u64)1 << 62;
    return d;
}
__device__ __forceinline__ void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int K>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(K) : "memory");
}
template <int R>
__device__ __forceinline__ void fence_regs(float* d) {
#pragma unroll
    for (int k = 0; k < R; ++k) asm volatile("" : "+f"(d[k])::"memory");
}

__device__ __forceinline__ uint4 ldg_nc(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ void stg(void* p, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
__device__ __forceinline__ float bf_lo(u32 x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf_hi(u32 x) { return __uint_as_float(x & 0xFFFF0000u); }
__device__ __forceinline__ u32 pack_bf2(float a, float b) {
    __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<u32*>(&h);
}
__device__ __forceinline__ void swiglu_bwd(float d, float g, float up, float& odp, float& odu) {
#ifdef QA_IEEE_DIV
    const float s = 1.0f / (1.0f + __expf(-g));
#else
    const float s = __fdividef(1.0f, 1.0f + __expf(-g));
#endif
    const float v = g * s;
    odp = d * up * (s + v * (1.0f - s));
    odu = d * v;
}

// Token tiling of one expert: ceil(len/BT) tiles split evenly (rounded up to 8), so an
// expert's tail is not a lone 16-row tile that streams a whole weight slice for little work.
__device__ __forceinline__ void expert_tiling(int len, int& S, int& mt) {
    S = 0;
    mt = 0;
    if (len > 0) {
        const int m0 = (len + BT - 1) / BT;
        S = (((len + m0 - 1) / m0) + 7) & ~7;
        mt = (len + S - 1) / S;
    }
}

// (expert, local tile) -> token tile start / count and i tile, grouped for L2 reuse.
__device__ __forceinline__ void local_tile(int local, int NT, int lo, int len, int S, int mt,
                                           int& t0, int& nv, int& i0) {
    const int per_group = GM * NT;
    const int g = local / per_group;
    const int first = g * GM;
    const int gsz = min(mt - first, GM);
    const int r = local - g * per_group;
    const int mtile = first + r % gsz;
    t0 = lo + mtile * S;
    nv = min(S, len - mtile * S);
    i0 = (r / gsz) * BI;
}

__device__ __forceinline__ int warp_incl_scan(int v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += x;
    }
    return v;
}

// blockIdx -> (expert, token tile start, valid tokens, i tile start); false if surplus CTA.
// Called by one full warp.  For E <= 32 experts are visited in descending tile size so the
// smallest tiles are dispatched last and fill the tail of the grid.
__device__ __forceinline__ bool decode_tile(const int* __restrict__ cu, int E, int NT, int bid, int* s_perm,
                                            int& e_out, int& t0, int& nv, int& i0) {
    const int lane = threadIdx.x & 31;
    if (E <= 32) {
        int lo = 0, len = 0;
        if (lane < E) {
            lo = cu[lane];
            len = cu[lane + 1] - lo;
        }
        int S, mt;
        expert_tiling(len, S, mt);
        int rank = 0;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int Sk = __shfl_sync(0xffffffffu, S, k);
            rank += (Sk > S) || (Sk == S && k < lane);
        }
        s_perm[rank] = lane;
        __syncwarp();
        const int src = s_perm[lane];
        const int t = __shfl_sync(0xffffffffu, mt, src) * NT;
        const int incl = warp_incl_scan(t);
        if (bid >= __shfl_sync(0xffffffffu, incl, 31)) return false;
        const unsigned bal = __ballot_sync(0xffffffffu, t > 0 && bid >= incl - t && bid < incl);
        const int pos = __ffs(bal) - 1;
        const int ex = __shfl_sync(0xffffffffu, src, pos);
        const int excl = __shfl_sync(0xffffffffu, incl - t, pos);
        e_out = ex;
        local_tile(bid - excl, NT, __shfl_sync(0xffffffffu, lo, ex), __shfl_sync(0xffffffffu, len, ex),
                   __shfl_sync(0xffffffffu, S, ex), __shfl_sync(0xffffffffu, mt, ex), t0, nv, i0);
        return true;
    }
    int base = 0;
    for (int c0 = 0; c0 < E; c0 += 32) {
        const int ee = c0 + lane;
        int lo = 0, len = 0;
        if (ee < E) {
            lo = cu[ee];
            len = cu[ee + 1] - lo;
        }
        int S, mt;
        expert_tiling(len, S, mt);
        const int t = mt * NT;
        const int incl = warp_incl_scan(t);
        const int tot = __shfl_sync(0xffffffffu, incl, 31);
        if (bid < base + tot) {
            const unsigned bal = __ballot_sync(0xffffffffu, t > 0 && bid >= base + incl - t && bid < base + incl);
            const int src = __ffs(bal) - 1;
            const int excl = __shfl_sync(0xffffffffu, incl - t, src);
            e_out = c0 + src;
            local_tile(bid - base - excl, NT, __shfl_sync(0xffffffffu, lo, src), __shfl_sync(0xffffffffu, len, src),
                       __shfl_sync(0xffffffffu, S, src), __shfl_sync(0xffffffffu, mt, src), t0, nv, i0);
            return true;
        }
        base += tot;
    }
    return false;
}

template <int N>
__device__ __forceinline__ void consume(unsigned char* smem, u64* full_bar, u64* empty_bar, int KT,
                                        const __nv_bfloat16* __restrict__ p,
                                        const __nv_bfloat16* __restrict__ u,
                                        __nv_bfloat16* __restrict__ dp, __nv_bfloat16* __restrict__ du,
                                        int I, int t0, int nv, int i0) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = warp >> 2;
    float d[N / 2];
#pragma unroll
    for (int k = 0; k < N / 2; ++k) d[k] = 0.0f;
    const u32 sbase = smem_u32(smem);
    for (int kb = 0; kb < KT; ++kb) {
        const int s = kb % STAGES;
        mbar_wait(&full_bar[s], (kb / STAGES) & 1);
        const u64 da = desc_sw128(sbase + s * STAGE_BYTES + wg * (64 * 128));
        const u64 db = desc_sw128(sbase + s * STAGE_BYTES + A_BYTES);
        wgmma_fence();
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) wgmma_bf16<N>(d, da + 2 * kk, db + 2 * kk, 1);
        wgmma_commit();
        if constexpr (N <= SMALL_N) {
            // little MMA work per stage: free the stage at once so all STAGES loads stay in flight
            wgmma_wait<0>();
            fence_regs<N / 2>(d);
            if (lane == 0) mbar_arrive(&empty_bar[s]);
        } else {
            wgmma_wait<1>();
            fence_regs<N / 2>(d);
            if (kb > 0 && lane == 0) mbar_arrive(&empty_bar[(kb - 1) % STAGES]);
        }
    }
    wgmma_wait<0>();
    fence_regs<N / 2>(d);

    // both warpgroups must be done reading the stage buffers before they are reused
    named_bar_sync(1, NCW * 128);
    float* sD = reinterpret_cast<float*>(smem) + wg * (BT * LDS);
    {
        const int r0 = 16 * (warp & 3) + (lane >> 2);
        const int c0 = 2 * (lane & 3);
#pragma unroll
        for (int j = 0; j < N / 2; ++j) {
            const int b = j >> 2, q = j & 3;
            sD[(8 * b + c0 + (q & 1)) * LDS + r0 + 8 * (q >> 1)] = d[j];
        }
    }
    named_bar_sync(2 + wg, 128);

    const int t = tid & 127;
    constexpr int CH = (N + 15) / 16;
    const size_t colbase = (size_t)i0 + wg * 64;
    uint4 pv[CH], uv[CH];
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const int idx = c * 128 + t;
        const int tok = idx >> 3;
        if (tok < nv) {
            const size_t off = (size_t)(t0 + tok) * I + colbase + (idx & 7) * 8;
            pv[c] = ldg_nc(p + off);
            uv[c] = ldg_nc(u + off);
        }
    }
#pragma unroll
    for (int c = 0; c < CH; ++c) {
        const int idx = c * 128 + t;
        const int tok = idx >> 3;
        if (tok < nv) {
            const int ic = (idx & 7) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&sD[tok * LDS + ic]);
            const float4 a1 = *reinterpret_cast<const float4*>(&sD[tok * LDS + ic + 4]);
            const float dv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const u32 pw[4] = {pv[c].x, pv[c].y, pv[c].z, pv[c].w};
            const u32 uw[4] = {uv[c].x, uv[c].y, uv[c].z, uv[c].w};
            u32 ow_p[4], ow_u[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float p0, p1, q0, q1;
                swiglu_bwd(dv[2 * k], bf_lo(pw[k]), bf_lo(uw[k]), p0, q0);
                swiglu_bwd(dv[2 * k + 1], bf_hi(pw[k]), bf_hi(uw[k]), p1, q1);
                ow_p[k] = pack_bf2(p0, p1);
                ow_u[k] = pack_bf2(q0, q1);
            }
            const size_t off = (size_t)(t0 + tok) * I + colbase + ic;
            stg(dp + off, make_uint4(ow_p[0], ow_p[1], ow_p[2], ow_p[3]));
            stg(du + off, make_uint4(ow_u[0], ow_u[1], ow_u[2], ow_u[3]));
        }
    }
}

__global__ void __launch_bounds__(THREADS, 2)
swiglu_bwd_k(const __grid_constant__ CUtensorMap tmW, const __grid_constant__ CUtensorMap tmX,
             const __grid_constant__ CUtensorMap tmX16,
             const __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ u,
             const int* __restrict__ cu, __nv_bfloat16* __restrict__ dp,
             __nv_bfloat16* __restrict__ du, int H, int I, int E, int NT) {
    extern __shared__ unsigned char smem_raw[];
    unsigned char* smem =
        reinterpret_cast<unsigned char*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    __shared__ __align__(8) u64 full_bar[STAGES];
    __shared__ __align__(8) u64 empty_bar[STAGES];
    __shared__ int s_info[4];
    __shared__ int s_perm[32];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp == NCW * 4) {
        int e = 0, t0 = 0, nv = 0, i0 = 0;
        const bool ok = decode_tile(cu, E, NT, blockIdx.x, s_perm, e, t0, nv, i0);
        if (lane == 0) {
            s_info[0] = ok ? e : -1;
            s_info[1] = t0;
            s_info[2] = nv;
            s_info[3] = i0;
        }
    }
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(&full_bar[s], 1);
            mbar_init(&empty_bar[s], NCW * 4);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    const int e = s_info[0];
    if (e < 0) return;
    const int t0 = s_info[1], nv = s_info[2], i0 = s_info[3];
    const int KT = H / BK;

    if (warp == NCW * 4) {
        if (lane == 0) {
            const int wrow = e * I + i0;
            const int nb16 = (nv + 15) >> 4;
            const u32 bytes = A_BYTES + nb16 * 16 * BK * 2;
            for (int kb = 0; kb < KT; ++kb) {
                const int s = kb % STAGES;
                mbar_wait(&empty_bar[s], ((kb / STAGES) & 1) ^ 1);
                mbar_expect_tx(&full_bar[s], bytes);
                unsigned char* sa = smem + s * STAGE_BYTES;
                tma_load_2d(sa, &tmW, kb * BK, wrow, &full_bar[s]);
                if (nb16 == BT / 16) {
                    tma_load_2d(sa + A_BYTES, &tmX, kb * BK, t0, &full_bar[s]);
                } else {
                    for (int j = 0; j < nb16; ++j)
                        tma_load_2d(sa + A_BYTES + j * 16 * BK * 2, &tmX16, kb * BK, t0 + 16 * j, &full_bar[s]);
                }
            }
        }
        __syncwarp();
#ifndef QA_NO_PREFETCH
        // all loads are issued; warm L2 with this tile's p/u rows for the epilogue
        for (int k = lane; k < nv * 4; k += 32) {
            const __nv_bfloat16* src = (k & 2) ? u : p;
            const char* a = reinterpret_cast<const char*>(src + (size_t)(t0 + (k >> 2)) * I + i0) + (k & 1) * 128;
            asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
        }
#endif
        return;
    }

#define QA_CASE(n) \
    case n / 8: consume<n>(smem, full_bar, empty_bar, KT, p, u, dp, du, I, t0, nv, i0); break;
    switch ((nv + 7) >> 3) {
        QA_CASE(8) QA_CASE(16) QA_CASE(24) QA_CASE(32) QA_CASE(40) QA_CASE(48) QA_CASE(56) QA_CASE(64)
        QA_CASE(72) QA_CASE(80) QA_CASE(88) QA_CASE(96) QA_CASE(104) QA_CASE(112) QA_CASE(120)
        default: consume<128>(smem, full_bar, empty_bar, KT, p, u, dp, du, I, t0, nv, i0); break;
    }
#undef QA_CASE
}

// Generic fallback for shapes the TMA path does not cover (I % 128 or H % 64 != 0).
__global__ void swiglu_bwd_naive_k(const __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ wd,
                                   const __nv_bfloat16* __restrict__ p, const __nv_bfloat16* __restrict__ u,
                                   const int* __restrict__ cu, __nv_bfloat16* __restrict__ dp,
                                   __nv_bfloat16* __restrict__ du, int M, int H, int I, int E) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)M * I) return;
    const int r = (int)(idx / I);
    const int c = (int)(idx % I);
    int lo = 0, hi = E - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (cu[mid] <= r) lo = mid;
        else hi = mid - 1;
    }
    const __nv_bfloat16* x = dy + (size_t)r * H;
    const __nv_bfloat16* w = wd + ((size_t)lo * I + c) * H;
    float acc = 0.0f;
    for (int k = 0; k < H; ++k) acc = fmaf(__bfloat162float(x[k]), __bfloat162float(w[k]), acc);
    float odp, odu;
    swiglu_bwd(acc, __bfloat162float(p[idx]), __bfloat162float(u[idx]), odp, odu);
    dp[idx] = __float2bfloat16_rn(odp);
    du[idx] = __float2bfloat16_rn(odu);
}

typedef CUresult (*EncodeFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                             const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                             CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeFn g_encode = nullptr;
static int g_init = 0;   // 0 = not tried, 1 = ok, -1 = TMA path unavailable

struct MapEntry {
    const void* ptr;
    u64 rows, cols;
    CUtensorMap map;
};
static MapEntry g_mw = {nullptr, 0, 0, {}};
static MapEntry g_mx = {nullptr, 0, 0, {}};
static MapEntry g_mx16 = {nullptr, 0, 0, {}};

static bool init_once() {
    if (g_init) return g_init > 0;
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q;
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) !=
            cudaSuccess ||
        q != cudaDriverEntryPointSuccess || fn == nullptr) {
        g_init = -1;
        return false;
    }
    g_encode = reinterpret_cast<EncodeFn>(fn);
    if (cudaFuncSetAttribute(swiglu_bwd_k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) {
        g_init = -1;
        return false;
    }
    cudaFuncSetAttribute(swiglu_bwd_k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    g_init = 1;
    return true;
}

static bool get_map(MapEntry& m, const void* ptr, u64 rows, u64 cols, u32 box_rows) {
    if (m.ptr == ptr && m.rows == rows && m.cols == cols) return true;
    cuuint64_t dims[2] = {cols, rows};
    cuuint64_t strides[1] = {cols * 2};
    cuuint32_t box[2] = {BK, box_rows};
    cuuint32_t estr[2] = {1, 1};
    if (g_encode(&m.map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, estr,
                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        m.ptr = nullptr;
        return false;
    }
    m.ptr = ptr;
    m.rows = rows;
    m.cols = cols;
    return true;
}

}  // namespace qa


extern "C" void solution(const __nv_bfloat16* dy, const __nv_bfloat16* wd, const __nv_bfloat16* p,
                         const __nv_bfloat16* u, const int* cu_seqlens, __nv_bfloat16* dp, __nv_bfloat16* du,
                         int m, int h, int i, int e) {
    using namespace qa;
    if (m <= 0 || e <= 0 || i <= 0) return;
    const bool aligned = ((reinterpret_cast<uintptr_t>(dy) | reinterpret_cast<uintptr_t>(wd) |
                           reinterpret_cast<uintptr_t>(p) | reinterpret_cast<uintptr_t>(u) |
                           reinterpret_cast<uintptr_t>(dp) | reinterpret_cast<uintptr_t>(du)) & 15) == 0;
    const bool fast = h > 0 && h % BK == 0 && i % BI == 0 && aligned && init_once() &&
                      get_map(g_mw, wd, (u64)e * i, (u64)h, BI) && get_map(g_mx, dy, (u64)m, (u64)h, BT) &&
                      get_map(g_mx16, dy, (u64)m, (u64)h, 16);
    if (!fast) {
        const long long n = (long long)m * i;
        swiglu_bwd_naive_k<<<(unsigned)((n + 255) / 256), 256>>>(dy, wd, p, u, cu_seqlens, dp, du, m, h, i, e);
        return;
    }
    const int NT = i / BI;
    const int grid = ((m + BT - 1) / BT + e) * NT;
    swiglu_bwd_k<<<grid, THREADS, SMEM_BYTES>>>(g_mw.map, g_mx.map, g_mx16.map, p, u, cu_seqlens, dp, du, h, i,
                                                e, NT);
}

