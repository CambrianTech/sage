// Continuum fork: how much GPU work a graph keeps queued on a discrete GPU that drives a display.
//
// Such a GPU does not run another client's work (the window server's, any app's) until the work already queued on it
// from this process drains. Measured on IntelMac's Radeon Pro 560X (2026-12-06, 4B Q4_K_M, 16-token batches, a second
// process submitting one tiny compute dispatch every 50 ms): with the graph committed in 256-node chunks, all queued,
// that dispatch waited 1,067 ms at the median (one whole 1.13 s batch graph), so the desktop drew about one frame a
// second, and a 512-token batch (about 36 s of GPU work at this card's rate) froze the machine. Two chunks in flight,
// each about 10 to 19 ms of GPU time, brought the wait to 15 ms median / 22 ms p90 at the same prompt rate (14.15 vs
// 14.17 tok/s); one chunk in flight left the GPU idle between chunks (13.46 tok/s).
//
// So on such a device the graph is committed in chunks of PACE_CHUNK_SECONDS of estimated GPU time, at most
// PACE_IN_FLIGHT committed and unfinished. The estimate is each node's work units (pace_units) times seconds per
// unit, measured from this context's completed chunks; it starts unmeasured, at one fusable group per chunk, and
// adapts to every graph shape (prompt batches, decode) without a node count. A device with unified memory, or one
// with no display attached, is not paced: its graph is committed as before.
#pragma once

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_cgraph;

typedef struct ggml_metal_pace * ggml_metal_pace_t;

// NULL when the device needs no pace (unified memory, or no display attached).
ggml_metal_pace_t ggml_metal_pace_init(bool has_unified_memory, bool drives_display);
void              ggml_metal_pace_free(ggml_metal_pace_t pace);

// A chunk of the graph: nodes [begin, end), its estimated work units, and its heaviest node's op (the one named when
// the chunk runs past its share).
struct ggml_metal_pace_chunk {
    int    begin;
    int    end;
    double units;
    double estimated_seconds; // units times the rate this chunk was sized with
    int    heaviest_op; // enum ggml_op as int: this header stays free of ggml.h
    long long heaviest_ne[4]; // that node's shape, named in the report with its op
};

// The chunk starting at node i0: whole fusable groups (a fusion cannot span two command buffers) until the estimated GPU
// time reaches the chunk's share.
struct ggml_metal_pace_chunk ggml_metal_pace_chunk_at(ggml_metal_pace_t pace, struct ggml_cgraph * gf, int i0);

// The columns (tokens) the next micro-batch may take, from the longest chunk measured since the last ask, when the
// graphs since then ran at `columns`. No chunk splits one kernel, and a matrix multiply's kernel grows with its columns:
// on the Radeon a 16-column matmul was one 30 ms kernel and the desktop waited 63 ms at p90; at 4 columns 19 ms
// (IntelMac, 2026-12-06). Controlled both ways on what was measured, never on an estimate (a per-op rate learned from
// mixed chunks still read a 16-column chunk at 8 ms that ran 40, desktop p90 35 ms): scaled to the share in proportion,
// since kernel time is linear in columns, at most doubling per ask. Every ask starts a new measurement.
int64_t ggml_metal_pace_columns(ggml_metal_pace_t pace, int64_t columns);

// Commit an encoded chunk: first waits until fewer than PACE_IN_FLIGHT chunks are unfinished, measuring each finished
// chunk's GPU seconds per unit. A chunk that ran past two frames is reported with its heaviest op (at 1, 2, 4, ...
// such chunks per op): on a display GPU that is the desktop held for as long.
void ggml_metal_pace_commit(ggml_metal_pace_t pace, id<MTLCommandBuffer> cmd_buf, struct ggml_metal_pace_chunk chunk);

#ifdef __cplusplus
}
#endif
