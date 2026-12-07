// Continuum fork: a tiled matrix multiply for a device without simdgroup matrices.
//
// kernel_mul_mm needs simdgroup matrices (Apple7 and newer). Without them every MUL_MAT past the few-row kernels took
// the matrix-vector path, whose grid has one threadgroup row per src1 column, so each column re-read and
// re-dequantized the whole weight: on IntelMac's Radeon Pro 560X (Metal 2) a [2560 x 8192] Q4_K weight times 16
// columns ran one 30 ms kernel (per-op timing 2026-12-06), about 6 GB/s of its ~80 and 2% of its compute, and the time
// grew linearly with the columns.
//
// Here a threadgroup owns a 64-row x 32-column output tile. Per 32-wide K step it dequantizes its 64 x 32 slice of
// the weight once into threadgroup memory beside the 32 x 32 slice of src1, and each of its 128 threads accumulates a
// 4 x 4 block of outputs in registers from those: a weight is read and dequantized once per 32 columns, not once per
// column. Same tile, arguments, dequantizers and dispatch as kernel_mul_mm (its encoder serves both), so the loads
// below follow kernel_mul_mm's; only the threadgroup layout and the multiply differ. Accumulates in float.
#include "common.h"
#include "dequantize.h"

constant bool  FC_mul_mm_tiled_bc_inp [[function_constant(FC_MUL_MM + 0)]];
constant bool  FC_mul_mm_tiled_bc_out [[function_constant(FC_MUL_MM + 1)]];
constant short FC_mul_mm_tiled_ne12   [[function_constant(FC_MUL_MM + 2)]];
constant short FC_mul_mm_tiled_ne13   [[function_constant(FC_MUL_MM + 3)]];
constant short FC_mul_mm_tiled_r2     [[function_constant(FC_MUL_MM + 4)]];
constant short FC_mul_mm_tiled_r3     [[function_constant(FC_MUL_MM + 5)]];

// each block_q contains 16*nl weights
// NR1 is the tile's width in src1 columns, 32 or 64: a tile costs about the same whatever its fill (Q4_K 4096 x 14336 on
// the Radeon, 9 to 32 columns: 7.2 to 7.6 ms), so the encoder picks the width from the columns it has.
template<
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &),
    typename T0, typename T1, short NR0, short NR1>
kernel void kernel_mul_mm_tiled(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    using T0_4x4 = typename value_type_4x4<T0>::type;

    constexpr int NK  = 32;  // K per step
    constexpr int NT  = NR0; // threads: one loads each weight row's K step (both 16-value halves)
    constexpr int NV1 = NR1*NK/NT; // src1 values each thread loads per step
    constexpr int NL1 = NK/NV1;    // threads loading one src1 column's step
    constexpr int NC  = NR1/(NT/(NR0/8)); // output columns per thread

    // K-major: sa[k][row], sb[k][column], so a thread's 4 rows (or 4 columns) at one k are one half4. Stored in half
    // (as kernel_mul_mm stores them), accumulated in float.
    threadgroup half * sa = (threadgroup half *)(shmem);
    threadgroup half * sb = sa + NK*NR0;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread never loads outside the matrix: an edge tile repeats its last row or column, never written out
    const short lr0 = ((short)tiitg) < nr0 ? ((short)tiitg) : nr0 - 1;
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1;

    const int i12 = im % FC_mul_mm_tiled_ne12;
    const int i13 = im / FC_mul_mm_tiled_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_tiled_r2)*args.nb02 + (i13/FC_mul_mm_tiled_r3)*args.nb03;

    // the two 16-value halves of a K step, each walked as kernel_mul_mm walks one thread's (il0 0 and 1)
    device const block_q * xrow = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0);
    device const block_q * xh[2] = { xrow, xrow + 1/nl };
    short ilh[2] = { 0, 1 };

    const short iy = NV1*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    // this thread's 8 x NC outputs: rows 8*tr .. 8*tr + 7, columns NC*tc .. NC*tc + NC - 1 of the tile
    const short tr = tiitg % (NR0/8);
    const short tc = tiitg / (NR0/8);

    float4 acc[2][NC];
    FOR_UNROLL (short j = 0; j < NC; j++) {
        acc[0][j] = 0.f;
        acc[1][j] = 0.f;
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short h = 0; h < 2; h++) {
            if (is_same<T0_4x4, block_q>::value && FC_mul_mm_tiled_bc_inp) {
                // no dequantization: a row past ne00 reads as zero
                for (short i = 0; i < 16; i++) {
                    sa[(16*h + i)*NR0 + lr0] = loop_k + 16*ilh[h] + i < args.ne00 ? (half) *((device T0 *) xh[h] + i) : 0.h;
                }
            } else {
                float4x4 temp_a;
                dequantize_func(xh[h], ilh[h], temp_a);

                FOR_UNROLL (short i = 0; i < 16; i++) {
                    sa[(16*h + i)*NR0 + lr0] = (half) temp_a[i/4][i%4];
                }
            }

            ilh[h] = (ilh[h] + 2 < nl) ? ilh[h] + 2 : ilh[h] % 2;
            xh[h]  = (ilh[h] < 2) ? xh[h] + (2 + nl - 1)/nl : xh[h];
        }

        if (FC_mul_mm_tiled_bc_inp) {
            for (short i = 0; i < NV1; ++i) {
                sb[(iy + i)*NR1 + lr1] = loop_k + iy + i < args.ne00 ? (half) *(y + i) : 0.h;
            }
        } else {
            FOR_UNROLL (short i = 0; i < NV1; ++i) {
                sb[(iy + i)*NR1 + lr1] = (half) *(y + i);
            }
        }

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half4 * a4 = (threadgroup const half4 *)(sa) + 2*tr;
        threadgroup const half4 * b4 = (threadgroup const half4 *)(sb) + tc*(NC/4);

        FOR_UNROLL (short k = 0; k < NK; k++) {
            const float4 a0 = (float4) a4[k*(NR0/4) + 0];
            const float4 a1 = (float4) a4[k*(NR0/4) + 1];
            FOR_UNROLL (short q = 0; q < NC/4; q++) {
                const float4 b = (float4) b4[k*(NR1/4) + q];

                FOR_UNROLL (short c = 0; c < 4; c++) {
                    acc[0][4*q + c] += a0*b[c];
                    acc[1][4*q + c] += a1*b[c];
                }
            }
        }
    }

    device float * D = (device float *) dst + (uint64_t) im*args.ne1*args.ne0;

    for (short h = 0; h < 2; h++) {
        const int row = r0 + 8*tr + 4*h;

        for (short j = 0; j < NC; j++) {
            const int col = r1 + NC*tc + j;

            if (!FC_mul_mm_tiled_bc_out) {
                *(device float4 *)(D + (uint64_t) col*args.ne0 + row) = acc[h][j];
            } else if (col < args.ne1) {
                for (short i = 0; i < 4; i++) {
                    if (row + i < args.ne0) {
                        D[(uint64_t) col*args.ne0 + row + i] = acc[h][j][i];
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mm_tiled<float4x4, 1, dequantize_f32, float, float, 64, 32>) mul_mm_tiled_t;

#define MUL_MM_TILED(name, block_q, nl, deq, T0) \
template [[host_name("kernel_mul_mm_tiled_" #name "_f32_r64_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q, nl, deq, T0, float, 64, 32>; \
template [[host_name("kernel_mul_mm_tiled_" #name "_f32_r64_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q, nl, deq, T0, float, 64, 64>; \
template [[host_name("kernel_mul_mm_tiled_" #name "_f32_r32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q, nl, deq, T0, float, 32, 32>;

MUL_MM_TILED(f32,    float4x4,     1,     dequantize_f32,    float)
MUL_MM_TILED(f16,    half4x4,      1,     dequantize_f16,    half)
MUL_MM_TILED(q4_0,   block_q4_0,   2,     dequantize_q4_0,   float)
MUL_MM_TILED(q4_1,   block_q4_1,   2,     dequantize_q4_1,   float)
MUL_MM_TILED(q5_0,   block_q5_0,   2,     dequantize_q5_0,   float)
MUL_MM_TILED(q5_1,   block_q5_1,   2,     dequantize_q5_1,   float)
MUL_MM_TILED(q8_0,   block_q8_0,   2,     dequantize_q8_0,   float)
MUL_MM_TILED(q2_K,   block_q2_K,   QK_NL, dequantize_q2_K,   float)
MUL_MM_TILED(q3_K,   block_q3_K,   QK_NL, dequantize_q3_K,   float)
MUL_MM_TILED(q4_K,   block_q4_K,   QK_NL, dequantize_q4_K,   float)
MUL_MM_TILED(q5_K,   block_q5_K,   QK_NL, dequantize_q5_K,   float)
MUL_MM_TILED(q6_K,   block_q6_K,   QK_NL, dequantize_q6_K,   float)
MUL_MM_TILED(iq4_nl, block_iq4_nl, 2,     dequantize_iq4_nl, float)
MUL_MM_TILED(iq4_xs, block_iq4_xs, QK_NL, dequantize_iq4_xs, float)
