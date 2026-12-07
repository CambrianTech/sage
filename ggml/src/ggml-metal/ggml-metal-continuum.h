// Continuum fork: our Metal additions, each reached from upstream code by one named call, so an upstream sync conflicts
// on those call lines, never on our bodies.
#pragma once

#include "ggml-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

// Whether a MUL_MAT takes the tiled matrix-matrix encoder: kernel_mul_mm on a device with simdgroup matrices, or
// kernel_mul_mm_tiled (kernels/mul_mm_tiled.metal) on one without, for the same shapes.
bool ggml_metal_continuum_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm);

// The src1 columns (tokens) of the matrix-matrix kernel's narrow tile, 32 in kernel_mul_mm and kernel_mul_mm_tiled: a
// micro-batch of this many tokens is one tile column, the shortest kernel that still reads each weight once per tile.
int ggml_metal_continuum_tile_columns(void);

// The pipeline that encoder runs on this device: kernel_mul_mm, or kernel_mul_mm_tiled with the same tile and dispatch.
struct ggml_metal_pipeline_with_params ggml_metal_continuum_pipeline_mul_mm(
        ggml_metal_library_t lib, ggml_metal_device_t dev, const struct ggml_tensor * op);

#ifdef __cplusplus
}
#endif
