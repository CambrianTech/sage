// Continuum fork: see ggml-metal-pace.h.
#import "ggml-metal-pace.h"

#import "ggml-impl.h"
#import "ggml-metal-fusion.h"

#include <stdlib.h>

// Chunks committed and unfinished at once. One left the GPU idle while the next chunk was committed (13.46 vs
// 14.17 tok/s on the Radeon); two kept the prompt rate (14.15) and the other client's wait at one frame (ggml-metal-pace.h).
enum { PACE_IN_FLIGHT = 2 };

// One frame of a 60 Hz display, shared by the chunks in flight: a client that arrives behind them waits about a frame.
static const double PACE_CHUNK_SECONDS = (1.0 / 60.0) / PACE_IN_FLIGHT;

struct ggml_metal_pace {
    id<MTLCommandBuffer> ring[PACE_IN_FLIGHT]; // committed and not yet measured, oldest at head
    double               ring_units[PACE_IN_FLIGHT];
    int                  head;
    int                  count;
    double               seconds_per_unit;     // from the latest finished chunk; 0 until one has finished
};

ggml_metal_pace_t ggml_metal_pace_init(bool has_unified_memory, bool drives_display) {
    if (has_unified_memory || !drives_display) {
        return NULL;
    }
    return calloc(1, sizeof(struct ggml_metal_pace));
}

static void pace_retire_oldest(ggml_metal_pace_t pace) {
    id<MTLCommandBuffer> cmd_buf = pace->ring[pace->head];
    [cmd_buf waitUntilCompleted];
    const double seconds = cmd_buf.GPUEndTime - cmd_buf.GPUStartTime;
    const double units   = pace->ring_units[pace->head];
    // a failed buffer is reported by ggml_metal_synchronize; it measures nothing here
    if (cmd_buf.status == MTLCommandBufferStatusCompleted && seconds > 0.0 && units > 0.0) {
        pace->seconds_per_unit = seconds / units;
    }
    [cmd_buf release];
    pace->ring[pace->head] = nil;
    pace->head = (pace->head + 1) % PACE_IN_FLIGHT;
    pace->count--;
}

void ggml_metal_pace_free(ggml_metal_pace_t pace) {
    if (pace == NULL) {
        return;
    }
    while (pace->count > 0) {
        pace_retire_oldest(pace);
    }
    free(pace);
}

// A node's work, in units its GPU time scales with on a device without simdgroup matrices: a matrix multiply reads its
// weights once per output column, an attention reads K and V once per query row, anything else moves its bytes.
static double pace_units(const struct ggml_tensor * node) {
    if (ggml_op_is_empty(node->op) || ggml_is_empty(node)) {
        return 0.0;
    }
    const struct ggml_tensor * a = node->src[0];
    const struct ggml_tensor * b = node->src[1];
    switch (node->op) {
        case GGML_OP_MUL_MAT:
            return (double) ggml_nbytes(a) * (double) (b->ne[1] * b->ne[2] * b->ne[3]) / (double) (a->ne[2] * a->ne[3]);
        case GGML_OP_MUL_MAT_ID: {
            // one expert's weights per (token, expert used) pair
            const struct ggml_tensor * ids = node->src[2];
            return (double) ggml_nbytes(a) / (double) a->ne[2] * (double) (ids->ne[0] * ids->ne[1]);
        }
        case GGML_OP_FLASH_ATTN_EXT:
            return (double) (ggml_nbytes(node->src[1]) + ggml_nbytes(node->src[2])) * (double) a->ne[1];
        default: {
            double bytes = (double) ggml_nbytes(node);
            for (int s = 0; s < GGML_MAX_SRC && node->src[s] != NULL; ++s) {
                bytes += (double) ggml_nbytes(node->src[s]);
            }
            return bytes;
        }
    }
}

int ggml_metal_pace_chunk_end(ggml_metal_pace_t pace, struct ggml_cgraph * gf, int i0, double * units) {
    const int n_nodes = ggml_graph_n_nodes(gf);
    double chunk_units = 0.0;
    int i1 = i0;
    do {
        const int group = ggml_metal_fusion_max(gf, i1);
        const int end   = i1 + group < n_nodes ? i1 + group : n_nodes;
        for (int j = i1; j < end; ++j) {
            chunk_units += pace_units(ggml_graph_node(gf, j));
        }
        i1 += group;
        // unmeasured, a chunk is one group: the first chunks to finish measure the rate for the rest
    } while (i1 < n_nodes && pace->seconds_per_unit > 0.0 && chunk_units * pace->seconds_per_unit < PACE_CHUNK_SECONDS);
    *units = chunk_units;
    return i1 < n_nodes ? i1 : n_nodes;
}

void ggml_metal_pace_commit(ggml_metal_pace_t pace, id<MTLCommandBuffer> cmd_buf, double units) {
    if (pace->count == PACE_IN_FLIGHT) {
        pace_retire_oldest(pace);
    }
    [cmd_buf commit];
    const int tail = (pace->head + pace->count) % PACE_IN_FLIGHT;
    pace->ring[tail]       = [cmd_buf retain];
    pace->ring_units[tail] = units;
    pace->count++;
}
