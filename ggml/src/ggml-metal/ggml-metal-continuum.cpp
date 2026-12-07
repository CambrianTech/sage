// Continuum fork: see ggml-metal-continuum.h.
#include "ggml-metal-continuum.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-impl.h"

#include <cstdio>

// kernel_mul_mm needs simdgroup matrices (Apple7 and newer). Without them every MUL_MAT past the few-row kernels took
// the matrix-vector path, one threadgroup row per src1 column re-reading the whole weight: a [2560 x 8192] Q4_K weight
// x 16 columns was one 30 ms kernel on IntelMac's Radeon Pro 560X (2026-12-06). kernels/mul_mm_tiled.metal reads a
// weight once per 32 columns: Q4_K 4096 x 14336 x 32 columns 7.56 ms there (2026-12-07), 3.8x.
static bool use_mm_tiled(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    switch (op->src[0]->type) {
        case GGML_TYPE_F32:  case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_NL: case GGML_TYPE_IQ4_XS:
            break;
        default:
            return false;
    }
    // the same shapes kernel_mul_mm takes, on the devices it cannot run on
    return !has_simdgroup_mm &&
           !ggml_is_transposed(op->src[0]) &&
           !ggml_is_transposed(op->src[1]) &&
           op->src[1]->type == GGML_TYPE_F32 &&
           op->src[1]->ne[1] > 8 && op->src[0]->ne[0] >= 32;
}

static const int TILE_COLUMNS = 32;

int ggml_metal_continuum_tile_columns(void) {
    return TILE_COLUMNS;
}

static ggml_metal_pipeline_with_params pipeline_mul_mm_tiled(ggml_metal_library_t lib, const ggml_tensor * op) {
    char base[256];
    char name[256];

    const bool bc_inp = op->src[0]->ne[0] % 32 != 0;
    // the tile's width: one 32-column tile costs about what a 64-column one does at its fill, so 64 only past 32 columns
    const int  nr1    = op->src[1]->ne[1] > TILE_COLUMNS ? 2*TILE_COLUMNS : TILE_COLUMNS;
    const bool bc_out = op->ne[0] % 64 != 0 || op->ne[1] % nr1 != 0;
    // a 32-column tile, the micro-batch of a paced device, takes two K groups: qwen3.5-4b Q4_K_M pp512 58.0 -> 65.8 tok/s
    // on the Radeon (2026-12-07). Per shape it gains where the grid has few threadgroups (the 2560 x 9216 down projection
    // 3.30 -> 2.58 ms at 32 columns) and costs a little on wide ones (14336 x 4096: 4.53 -> 5.30 ms).
    const int  nsk    = nr1 == TILE_COLUMNS ? 2 : 1;

    GGML_ASSERT(op->src[1]->ne[2] <= INT16_MAX && op->src[1]->ne[3] <= INT16_MAX);
    const int16_t ne12 = (int16_t) op->src[1]->ne[2];
    const int16_t ne13 = (int16_t) op->src[1]->ne[3];
    const int16_t r2   = (int16_t) (ne12 / op->src[0]->ne[2]);
    const int16_t r3   = (int16_t) (ne13 / op->src[0]->ne[3]);

    snprintf(base, 256, "kernel_mul_mm_tiled_%s_%s_c%d%s", ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type), nr1, nsk == 2 ? "_k2" : "");
    snprintf(name, 256, "%s_bci=%d_bco=%d_ne12=%d_ne13=%d_r2=%d_r3=%d", base, bc_inp, bc_out, ne12, ne13, r2, r3);

    ggml_metal_pipeline_with_params res = ggml_metal_library_get_pipeline(lib, name);
    if (!res.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();

        ggml_metal_cv_set_bool (cv, bc_inp, FC_MUL_MM + 0);
        ggml_metal_cv_set_bool (cv, bc_out, FC_MUL_MM + 1);
        ggml_metal_cv_set_int16(cv, ne12,   FC_MUL_MM + 2);
        ggml_metal_cv_set_int16(cv, ne13,   FC_MUL_MM + 3);
        ggml_metal_cv_set_int16(cv, r2,     FC_MUL_MM + 4);
        ggml_metal_cv_set_int16(cv, r3,     FC_MUL_MM + 5);

        res = ggml_metal_library_compile_pipeline(lib, base, name, cv);

        ggml_metal_cv_free(cv);
    }

    res.nr0  = 64;
    res.nr1  = nr1;
    res.nsg  = 4*nsk;                          // nsk groups of 128 threads, each a 4 x (nr1/8) block of the 64 x nr1 tile
    res.smem = nsk*(32*64 + 32*nr1)*sizeof(ggml_fp16_t); // each group's K step of the weight and of src1, in half

    return res;
}

bool ggml_metal_continuum_use_mm(const ggml_tensor * op, bool has_simdgroup_mm) {
    return ggml_metal_op_mul_mat_use_mm(op, has_simdgroup_mm) || use_mm_tiled(op, has_simdgroup_mm);
}

ggml_metal_pipeline_with_params ggml_metal_continuum_pipeline_mul_mm(ggml_metal_library_t lib, ggml_metal_device_t dev, const ggml_tensor * op) {
    return ggml_metal_device_get_props(dev)->has_simdgroup_mm
        ? ggml_metal_library_get_pipeline_mul_mm(lib, op)
        : pipeline_mul_mm_tiled(lib, op);
}
