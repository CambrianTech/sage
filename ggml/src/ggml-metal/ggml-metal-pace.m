// Continuum fork: see ggml-metal-pace.h.
#import "ggml-metal-pace.h"

#import "ggml-impl.h"
#import "ggml-metal-fusion.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

// Chunks committed and unfinished at once. One left the GPU idle while the next chunk was committed (13.46 vs
// 14.17 tok/s on the Radeon); two kept the prompt rate (14.15) and the other client's wait at one frame (ggml-metal-pace.h).
enum { PACE_IN_FLIGHT = 2 };

// One frame of a 60 Hz display, shared by the chunks in flight: a client that arrives behind them waits about a frame.
// 60 Hz is the refresh of the displays this applies to (a discrete GPU without unified memory: Intel Macs with a Radeon,
// whose panels run 60 Hz); the receipt is the desktop probe, p90 19 ms at this share on IntelMac (2026-12-06), against
// 63 ms with kernels past it.
static const double PACE_CHUNK_SECONDS = (1.0 / 60.0) / PACE_IN_FLIGHT;

struct ggml_metal_pace {
    id<MTLCommandBuffer>         ring[PACE_IN_FLIGHT]; // committed and not yet measured, oldest at head
    struct ggml_metal_pace_chunk ring_chunk[PACE_IN_FLIGHT];
    int                  head;
    int                  count;
    // seconds per unit: shared, and by op once a chunk holding that op has finished. A finished chunk's measured over
    // estimated time corrects each op it held in proportion to that op's share of the estimate (a step in log space):
    // the op that held the time takes the correction. Giving every op the whole correction inflated the cheap ones
    // (a 3-node chunk led by GLU estimated at 76 ms; per-op timing measured GLU at 0.03 ms a kernel and the longest
    // kernel of any op at 30 ms, IntelMac 12-06) and left chunks at 53 ms median against their 8 ms share.
    double               shared_rate;                     // 0 until the first chunk has finished
    double               op_rate[GGML_OP_COUNT];          // 0 until a chunk holding the op has finished
    double               building_seconds[GGML_OP_COUNT]; // the chunk being sized: estimated seconds by op
    double               ring_seconds[PACE_IN_FLIGHT][GGML_OP_COUNT];
    long                 over[GGML_OP_COUNT];             // chunks that ran past two frames, by heaviest op
    double               longest;                         // the longest chunk since the last ggml_metal_pace_columns
};

static double pace_rate(const struct ggml_metal_pace * pace, int op) {
    return pace->op_rate[op] > 0.0 ? pace->op_rate[op] : pace->shared_rate;
}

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
    const struct ggml_metal_pace_chunk chunk = pace->ring_chunk[pace->head];
    // a failed buffer is reported by ggml_metal_synchronize; it measures nothing here
    if (cmd_buf.status == MTLCommandBufferStatusCompleted && seconds > 0.0 && chunk.units > 0.0) {
        if (chunk.estimated_seconds > 0.0) {
            const double correction = seconds / chunk.estimated_seconds;
            for (int op = 0; op < GGML_OP_COUNT; ++op) {
                const double share = pace->ring_seconds[pace->head][op] / chunk.estimated_seconds;
                if (share > 0.0) {
                    pace->op_rate[op] = pace_rate(pace, op) * pow(correction, share);
                }
            }
            pace->shared_rate *= correction;
        } else {
            pace->shared_rate = seconds / chunk.units; // the first chunks, sized unmeasured
        }
        pace->longest = seconds > pace->longest ? seconds : pace->longest;
        if (seconds > 2.0 * PACE_IN_FLIGHT * PACE_CHUNK_SECONDS) {
            const long n = ++pace->over[chunk.heaviest_op];
            if ((n & (n - 1)) == 0) {
                GGML_LOG_WARN("%s: a chunk of %d nodes led by %s [%lld, %lld, %lld, %lld] held the display GPU %.0f ms (estimated %.0f ms); %ld such chunks\n",
                        __func__, chunk.end - chunk.begin, ggml_op_name((enum ggml_op) chunk.heaviest_op),
                        chunk.heaviest_ne[0], chunk.heaviest_ne[1], chunk.heaviest_ne[2], chunk.heaviest_ne[3], seconds * 1e3,
                        chunk.estimated_seconds * 1e3, n);
            }
        }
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
// weights once per output column, an attention reads K and V once per query row, a row gather or scatter moves only
// its rows (its table or cache tensor is a whole KV cache or vocabulary: counted whole, one such node made the measured
// rate ~1000x too small and the next chunks 1,000+ nodes long, IntelMac 04:07Z 12-06), anything else moves its bytes.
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
        case GGML_OP_GET_ROWS:
            return 2.0 * (double) ggml_nbytes(node);
        case GGML_OP_SET_ROWS:
            return 2.0 * (double) ggml_nbytes(a);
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

struct ggml_metal_pace_chunk ggml_metal_pace_chunk_at(ggml_metal_pace_t pace, struct ggml_cgraph * gf, int i0) {
    const int n_nodes = ggml_graph_n_nodes(gf);
    struct ggml_metal_pace_chunk chunk = { .begin = i0, .end = i0, .units = 0.0, .estimated_seconds = 0.0, .heaviest_op = GGML_OP_NONE };
    memset(pace->building_seconds, 0, sizeof(pace->building_seconds));
    double heaviest = -1.0;
    do {
        const int group = ggml_metal_fusion_max(gf, chunk.end);
        const int end   = chunk.end + group < n_nodes ? chunk.end + group : n_nodes;
        for (int j = chunk.end; j < end; ++j) {
            const struct ggml_tensor * node = ggml_graph_node(gf, j);
            const double u = pace_units(node);
            const double e = u * pace_rate(pace, node->op);
            chunk.units             += u;
            chunk.estimated_seconds += e;
            pace->building_seconds[node->op] += e;
            if (e > heaviest) {
                heaviest = e;
                chunk.heaviest_op = node->op;
                for (int d = 0; d < 4; ++d) {
                    chunk.heaviest_ne[d] = node->ne[d];
                }
            }
        }
        chunk.end = end;
        // unmeasured, a chunk is one group: the first chunks to finish measure the rate for the rest
    } while (chunk.end < n_nodes && pace->shared_rate > 0.0 && chunk.estimated_seconds < PACE_CHUNK_SECONDS);
    return chunk;
}

int64_t ggml_metal_pace_columns(ggml_metal_pace_t pace, int64_t columns) {
    const double longest = pace->longest;
    pace->longest = 0.0;
    if (longest <= 0.0) {
        return columns; // nothing finished since the last ask
    }
    // kernel time is linear in columns (per-op timing, IntelMac 12-06): scale to the share, at most doubling per ask
    const double  scaled = (double) columns * PACE_CHUNK_SECONDS / longest;
    const int64_t next   = scaled > 2.0 * (double) columns ? 2 * columns : (int64_t) scaled;
    return next < 1 ? 1 : next;
}

void ggml_metal_pace_commit(ggml_metal_pace_t pace, id<MTLCommandBuffer> cmd_buf, struct ggml_metal_pace_chunk chunk) {
    if (pace->count == PACE_IN_FLIGHT) {
        pace_retire_oldest(pace);
    }
    [cmd_buf commit];
    const int tail = (pace->head + pace->count) % PACE_IN_FLIGHT;
    pace->ring[tail]       = [cmd_buf retain];
    pace->ring_chunk[tail] = chunk;
    memcpy(pace->ring_seconds[tail], pace->building_seconds, sizeof(pace->building_seconds));
    pace->count++;
}
