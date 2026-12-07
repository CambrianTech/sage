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

// dequantize_q4_K reads its 16 quant bytes one at a time; here they are four 32-bit loads and the two super-block
// scales one, the same values. qs sits 16 bytes into a 144-byte block, so every load here is 4-byte aligned.
void dequantize_q4_K_words(device const block_q4_K * xb, short il, thread float4x4 & reg) {
    device const uint * q = (device const uint *)(xb->qs + (il/4)*32 + 16*(il&1));

    const short  is = (il/4) * 2;
    const short  i4 = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, i4/2, xb->scales);
    const float2 dm = (float2) *((device const half2 *) xb);
    const float  dl = dm[0] * sc[0];
    const float  ml = dm[1] * sc[1];

    FOR_UNROLL (short j = 0; j < 4; ++j) {
        const uchar4 b = as_type<uchar4>(q[j]);
        const float4 v = i4 < 2 ? float4(b & uchar4(0x0F)) : float4(b >> uchar4(4));
        reg[j] = dl * v - ml;
    }
}

// each block_q contains 16*nl weights
// NR1 is the tile's width in src1 columns, 32 or 64: a tile costs about the same whatever its fill (Q4_K 4096 x 14336 on
// the Radeon, 9 to 32 columns: 7.2 to 7.6 ms), so the encoder picks the width from the columns it has.
template<
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &),
    typename T0, typename T1, short NR1, short NSK>
kernel void kernel_mul_mm_tiled(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    using T0_4x4 = typename value_type_4x4<T0>::type;

    constexpr int NR0 = 64; // weight rows (dst ne0) per threadgroup
    constexpr int NK  = 32; // K per step
    constexpr int NT  = 128; // threads of one K group
    constexpr int NL0 = NK/16; // threads loading one weight row's step: 16 values each
    constexpr int NV1 = NR1*NK/NT; // src1 values each thread loads per step: 8 (NR1 32) or 16 (NR1 64)
    constexpr int NL1 = NK/NV1;    // threads loading one src1 column's step
    constexpr int NC  = NR1/(NT/(NR0/4)); // output columns per thread: 4 or 8

    // NSK K groups of NT threads each take every NSK-th K step of the same output tile, then add through threadgroup
    // memory: a tile with few threadgroups in the grid keeps NSK times the work in flight
    const short g = tiitg / NT;
    const short t = tiitg % NT;

    // K-major: sa[k][row], sb[k][column], so a thread's 4 rows (or 4 columns) at one k are one half4. Stored in half
    // (as kernel_mul_mm stores them), accumulated in float: half the threadgroup memory, so more threadgroups fit a unit.
    threadgroup half * sa = (threadgroup half *)(shmem) + g*(NK*NR0 + NK*NR1);
    threadgroup half * sb = sa + NK*NR0;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread never loads outside the matrix: an edge tile repeats its last row or column, never written out
    const short lr0 = ((short)t/NL0) < nr0 ? ((short)t/NL0) : nr0 - 1;
    const short lr1 = ((short)t/NL1) < nr1 ? ((short)t/NL1) : nr1 - 1;

    const short il0 = (t % NL0);

    short il = il0;

    const int i12 = im % FC_mul_mm_tiled_ne12;
    const int i13 = im / FC_mul_mm_tiled_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_tiled_r2)*args.nb02 + (i13/FC_mul_mm_tiled_r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = NV1*(t % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    // one K step forward in the weight, as kernel_mul_mm steps
    auto advance = [&]() {
        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;
    };

    // group g starts g steps in
    for (short s = 0; s < g; s++) {
        advance();
    }
    y += g*NK;

    // this thread's 4 x NC outputs: rows 4*tr .. 4*tr + 3, columns NC*tc .. NC*tc + NC - 1 of the tile
    const short tr = t % (NR0/4);
    const short tc = t / (NR0/4);

    float4 acc[NC];
    FOR_UNROLL (short j = 0; j < NC; j++) {
        acc[j] = 0.f;
    }

    // every group runs the same number of steps, so the barriers match; a step past ne00 multiplies zeros
    for (int loop_k0 = 0; loop_k0 < args.ne00; loop_k0 += NSK*NK) {
        const int  loop_k = loop_k0 + g*NK;
        const bool live   = loop_k < args.ne00;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!live) {
            FOR_UNROLL (short i = 0; i < 16; i++) {
                sa[(16*il0 + i)*NR0 + lr0] = 0.h;
            }
            FOR_UNROLL (short i = 0; i < NV1; ++i) {
                sb[(iy + i)*NR1 + lr1] = 0.h;
            }
        } else {
            if (is_same<T0_4x4, block_q>::value && FC_mul_mm_tiled_bc_inp) {
                // no dequantization: a row past ne00 reads as zero
                for (short i = 0; i < 16; i++) {
                    sa[(16*il0 + i)*NR0 + lr0] = loop_k + 16*il + i < args.ne00 ? (half) *((device T0 *) x + i) : 0.h;
                }
            } else {
                float4x4 temp_a;
                dequantize_func(x, il, temp_a);

                FOR_UNROLL (short i = 0; i < 16; i++) {
                    sa[(16*il0 + i)*NR0 + lr0] = (half) temp_a[i/4][i%4];
                }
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

            for (short s = 0; s < NSK; s++) {
                advance();
            }
            y += NSK*NK;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half4 * a4 = (threadgroup const half4 *)(sa) + tr;
        threadgroup const half4 * b4 = (threadgroup const half4 *)(sb) + tc*(NC/4);

        FOR_UNROLL (short k = 0; k < NK; k++) {
            const float4 a = (float4) a4[k*(NR0/4)];
            FOR_UNROLL (short q = 0; q < NC/4; q++) {
                const float4 b = (float4) b4[k*(NR1/4) + q];

                acc[4*q + 0] += a*b[0];
                acc[4*q + 1] += a*b[1];
                acc[4*q + 2] += a*b[2];
                acc[4*q + 3] += a*b[3];
            }
        }
    }

    if (NSK > 1) {
        // groups 1.. leave their sums in threadgroup memory (the tiles are spent); group 0 adds them and writes out
        threadgroup float4 * red = (threadgroup float4 *)(shmem);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g > 0) {
            FOR_UNROLL (short j = 0; j < NC; j++) {
                red[((g - 1)*NC + j)*NT + t] = acc[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (g > 0) {
            return;
        }
        for (short h = 1; h < NSK; h++) {
            FOR_UNROLL (short j = 0; j < NC; j++) {
                acc[j] += red[((h - 1)*NC + j)*NT + t];
            }
        }
    }

    device float * D = (device float *) dst + (uint64_t) im*args.ne1*args.ne0;

    const int row = r0 + 4*tr;

    for (short j = 0; j < NC; j++) {
        const int col = r1 + NC*tc + j;

        if (!FC_mul_mm_tiled_bc_out) {
            *(device float4 *)(D + (uint64_t) col*args.ne0 + row) = acc[j];
        } else if (col < args.ne1) {
            for (short i = 0; i < 4; i++) {
                if (row + i < args.ne0) {
                    D[(uint64_t) col*args.ne0 + row + i] = acc[j][i];
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mm_tiled<float4x4, 1, dequantize_f32, float, float, 32, 1>) mul_mm_tiled_t;

template [[host_name("kernel_mul_mm_tiled_f32_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<float4x4,      1,     dequantize_f32,    float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_f32_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<float4x4,      1,     dequantize_f32,    float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_f32_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<float4x4,      1,     dequantize_f32,    float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_f16_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<half4x4,       1,     dequantize_f16,    half,  float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_f16_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<half4x4,       1,     dequantize_f16,    half,  float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_f16_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<half4x4,       1,     dequantize_f16,    half,  float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q4_0_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_0,    2,     dequantize_q4_0,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q4_0_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_0,    2,     dequantize_q4_0,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q4_0_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_0,    2,     dequantize_q4_0,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q4_1_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_1,    2,     dequantize_q4_1,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q4_1_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_1,    2,     dequantize_q4_1,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q4_1_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_1,    2,     dequantize_q4_1,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q5_0_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_0,    2,     dequantize_q5_0,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q5_0_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_0,    2,     dequantize_q5_0,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q5_0_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_0,    2,     dequantize_q5_0,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q5_1_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_1,    2,     dequantize_q5_1,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q5_1_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_1,    2,     dequantize_q5_1,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q5_1_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_1,    2,     dequantize_q5_1,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q8_0_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q8_0,    2,     dequantize_q8_0,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q8_0_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q8_0,    2,     dequantize_q8_0,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q8_0_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q8_0,    2,     dequantize_q8_0,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q2_K_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q2_K,    QK_NL, dequantize_q2_K,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q2_K_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q2_K,    QK_NL, dequantize_q2_K,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q2_K_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q2_K,    QK_NL, dequantize_q2_K,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q3_K_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q3_K,    QK_NL, dequantize_q3_K,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q3_K_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q3_K,    QK_NL, dequantize_q3_K,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q3_K_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q3_K,    QK_NL, dequantize_q3_K,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q4_K_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_K,    QK_NL, dequantize_q4_K_words, float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q4_K_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_K,    QK_NL, dequantize_q4_K_words, float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q4_K_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q4_K,    QK_NL, dequantize_q4_K_words, float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q5_K_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_K,    QK_NL, dequantize_q5_K,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q5_K_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_K,    QK_NL, dequantize_q5_K,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q5_K_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q5_K,    QK_NL, dequantize_q5_K,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_q6_K_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q6_K,    QK_NL, dequantize_q6_K,   float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_q6_K_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q6_K,    QK_NL, dequantize_q6_K,   float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_q6_K_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_q6_K,    QK_NL, dequantize_q6_K,   float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_iq4_nl_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_iq4_nl,  2,     dequantize_iq4_nl, float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_iq4_nl_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_iq4_nl,  2,     dequantize_iq4_nl, float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_iq4_nl_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_iq4_nl,  2,     dequantize_iq4_nl, float, float, 64, 1>;
template [[host_name("kernel_mul_mm_tiled_iq4_xs_f32_c32")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_iq4_xs,  QK_NL, dequantize_iq4_xs, float, float, 32, 1>;
template [[host_name("kernel_mul_mm_tiled_iq4_xs_f32_c32_k2")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_iq4_xs,  QK_NL, dequantize_iq4_xs, float, float, 32, 2>;
template [[host_name("kernel_mul_mm_tiled_iq4_xs_f32_c64")]] kernel mul_mm_tiled_t kernel_mul_mm_tiled<block_iq4_xs,  QK_NL, dequantize_iq4_xs, float, float, 64, 1>;
