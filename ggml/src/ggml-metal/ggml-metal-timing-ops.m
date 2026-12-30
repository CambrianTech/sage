// Continuum fork: see ggml-metal-timing.h. GGML_METAL_TIMING=2: which kernels hold a step's GPU time.
//
// The step's graph is run one kernel (or one fused group) per command buffer, each waited for, and the
// GPU's own start-to-end time of each is summed by the op that leads it. A measuring mode only: it
// serializes the step, so its total is slower than the step it explains. Every buffer also carries a small
// GPU time of its own (the M5, 2026-12-04: about 2 us for an elementwise kernel on a quiet GPU, 20 to 36 us when other
// work shares it), so compare classes within one run, and read a class against the cheapest class of that run.
#import "ggml-metal-timing.h"

#import "ggml-impl.h"
#import "ggml-metal-device.h"
#import "ggml-metal-fusion.h"
#import "ggml-metal-ops.h"

#include <stdio.h>
#include <stdlib.h>

static bool every_graph(void) {
    static dispatch_once_t once;
    static bool on;
    dispatch_once(&once, ^{
        const char * v = getenv("GGML_METAL_TIMING");
        on = v && atoi(v) == 2;
    });
    return on;
}

// The next graph alone runs per op (ggml_backend_profile_next_graph). The request, the graph's compute and the readout
// (ggml_metal_timing_last_ops) are one caller's on one thread, so each is that thread's: two contexts profiling at once
// neither take each other's request nor mix their results.
static _Thread_local bool profile_next;

bool ggml_metal_timing_per_op(void) {
    return every_graph() || profile_next;
}

void ggml_metal_timing_profile_next(void) {
    profile_next = true;
}

// The last graph run per op, by leading op (ggml_metal_timing_last_ops).
static _Thread_local double last_op_seconds[GGML_OP_COUNT];
static _Thread_local int    last_op_kernels[GGML_OP_COUNT];
static _Thread_local long long last_op_groups[GGML_OP_COUNT];
static _Thread_local long long last_op_threads[GGML_OP_COUNT];
static _Thread_local double    last_op_again[GGML_OP_COUNT]; // the same kernels run once more straight after (ggml-metal-timing.h)
static _Thread_local long long last_op_read[GGML_OP_COUNT][4]; // what its last kernel read (ggml_metal_timing_note_read)
// The node being run per op is encoded on the thread that runs its graph, between `noting` going up and down, so what
// its encode notes is that thread's alone: another context's dispatch on another thread (an image encoder beside a
// decode) neither counts here nor is counted.
static _Thread_local long long noted_read[4];
static _Thread_local bool      noting = false; // a graph is running per op on this thread: its dispatches are counted
static _Thread_local long long noted_groups = 0;
static _Thread_local long long noted_threads = 0;

void ggml_metal_timing_note_dispatch(long long groups, long long threads_per_group) {
    if (noting) {
        noted_groups  += groups;
        noted_threads += groups * threads_per_group;
    }
}

void ggml_metal_timing_note_read(long long rows, long long row_bytes, long long listed, long long variant) {
    if (noting) {
        noted_read[0] = rows;
        noted_read[1] = row_bytes;
        noted_read[2] = listed;
        noted_read[3] = variant;
    }
}

int ggml_metal_timing_last_ops(int * ops, double * seconds, int * kernels, long long * groups, long long * threads, double * again, long long * read, int cap) {
    int n = 0;
    for (int o = 0; o < GGML_OP_COUNT && n < cap; ++o) {
        if (last_op_kernels[o] == 0) {
            continue;
        }
        ops[n]     = o;
        seconds[n] = last_op_seconds[o];
        kernels[n] = last_op_kernels[o];
        groups[n]  = last_op_groups[o];
        threads[n] = last_op_threads[o];
        again[n]   = last_op_again[o];
        for (int r = 0; r < 4; ++r) {
            read[4*n + r] = last_op_read[o][r];
        }
        ++n;
    }
    return n;
}

// Rolling sums by leading op, printed every report_every() graphs: 256, or GGML_METAL_TIMING_EVERY (1 = each graph
// by itself, which is how a training graph is read apart from the served ones around it).
static int report_every(void) {
    static int every = 0;
    if (every == 0) {
        const char * v = getenv("GGML_METAL_TIMING_EVERY");
        every = v != NULL && atoi(v) > 0 ? atoi(v) : 256;
    }
    return every;
}
static double op_seconds[GGML_OP_COUNT];
static long   op_kernels[GGML_OP_COUNT]; // command buffers that ran GPU work
static long   op_nodes[GGML_OP_COUNT];   // kept graph nodes those covered (more than kernels where fused)
static int    n_graphs;

static void report(void) {
    double total = 0.0;
    long   kernels = 0;
    for (int o = 0; o < GGML_OP_COUNT; ++o) {
        total   += op_seconds[o];
        kernels += op_kernels[o];
    }
    fprintf(stderr, "ggml_metal_timing: per op over %d graphs: %.3f ms and %.1f kernels a graph\n",
            n_graphs, total * 1000.0 / n_graphs, (double) kernels / n_graphs);
    for (int o = 0; o < GGML_OP_COUNT; ++o) {
        if (op_kernels[o] == 0) {
            continue;
        }
        fprintf(stderr, "ggml_metal_timing:   %-18s %7.3f ms a graph (%5.1f%%), %6.1f kernels over %6.1f nodes, %7.2f us a kernel\n",
                ggml_op_name((enum ggml_op) o), op_seconds[o] * 1000.0 / n_graphs, 100.0 * op_seconds[o] / total,
                (double) op_kernels[o] / n_graphs, (double) op_nodes[o] / n_graphs, op_seconds[o] * 1e6 / op_kernels[o]);
        op_seconds[o] = 0.0;
        op_kernels[o] = 0;
        op_nodes[o]   = 0;
    }
    n_graphs = 0;
}

int ggml_metal_timing_run_per_op(struct ggml_metal_device * dev, struct ggml_cgraph * gf, struct ggml_metal_fusion_info * finfo) {
    id<MTLCommandQueue> queue = (id<MTLCommandQueue>) ggml_metal_device_get_queue(dev);
    const int n_nodes = ggml_graph_n_nodes(gf);
    profile_next = false;
    ggml_metal_timing_forget_last(); // run one kernel at a time, it is no production step: its whole-graph times are not kept
    for (int o = 0; o < GGML_OP_COUNT; ++o) {
        last_op_seconds[o] = 0.0;
        last_op_kernels[o] = 0;
        last_op_groups[o]  = 0;
        last_op_threads[o] = 0;
        last_op_again[o]   = 0.0;
        for (int r = 0; r < 4; ++r) {
            last_op_read[o][r] = 0;
        }
    }

    // the nodes the encoder keeps (it drops views and empty tensors, and counts a fused group in kept nodes)
    int * kept = malloc(sizeof(int) * (size_t) (n_nodes > 0 ? n_nodes : 1));
    if (kept == NULL) {
        return GGML_STATUS_ALLOC_FAILED;
    }
    int n_kept = 0;
    for (int i = 0; i < n_nodes; ++i) {
        const struct ggml_tensor * node = ggml_graph_node(gf, i);
        if (!ggml_op_is_empty(node->op) && !ggml_is_empty(node)) {
            kept[n_kept++] = i;
        }
    }

    int status = GGML_STATUS_SUCCESS;
    for (int k = 0; k < n_kept && status == GGML_STATUS_SUCCESS;) {
        @autoreleasepool {
            id<MTLCommandBuffer> cmd_buf = [queue commandBuffer];
            // the encoder sees the rest of the graph, so it fuses from this node exactly what production fuses;
            // only that one kernel goes into this buffer
            ggml_metal_op_t op = ggml_metal_op_init(dev, cmd_buf, gf, finfo, kept[k], n_nodes, false, false, 0);
            noted_groups  = 0;
            noted_threads = 0;
            for (int r = 0; r < 4; ++r) {
                noted_read[r] = 0;
            }
            noting = true;
            const int covered = ggml_metal_op_encode(op, 0);
            noting = false;
            ggml_metal_op_free(op);
            [cmd_buf commit];
            [cmd_buf waitUntilCompleted];
            if (covered <= 0 || cmd_buf.status != MTLCommandBufferStatusCompleted) {
                status = GGML_STATUS_FAILED;
            } else {
                const enum ggml_op lead = ggml_graph_node(gf, kept[k])->op;
                last_op_seconds[lead] += cmd_buf.GPUEndTime - cmd_buf.GPUStartTime;
                last_op_kernels[lead] += 1;
                last_op_groups[lead]  += noted_groups;
                last_op_threads[lead] += noted_threads;
                if (noted_read[0] != 0) {
                    for (int r = 0; r < 4; ++r) {
                        last_op_read[lead][r] = noted_read[r];
                    }
                }
                op_seconds[lead] += cmd_buf.GPUEndTime - cmd_buf.GPUStartTime;
                op_kernels[lead] += 1;
                op_nodes[lead]   += covered;
                // An attention reads K/V it does not write, so it can run again unchanged: the second run's time is the
                // kernel's with everything it reads just read. First and second alike: the cost is the kernel's own;
                // second much faster: the first paid to reach its memory.
                if (lead == GGML_OP_FLASH_ATTN_EXT) {
                    id<MTLCommandBuffer> again = [queue commandBuffer];
                    ggml_metal_op_t op_again = ggml_metal_op_init(dev, again, gf, finfo, kept[k], n_nodes, false, false, 0);
                    const int covered_again = ggml_metal_op_encode(op_again, 0);
                    ggml_metal_op_free(op_again);
                    [again commit];
                    [again waitUntilCompleted];
                    if (covered_again != covered || again.status != MTLCommandBufferStatusCompleted) {
                        status = GGML_STATUS_FAILED;
                    } else {
                        last_op_again[lead] += again.GPUEndTime - again.GPUStartTime;
                    }
                }
                k += covered;
            }
        }
    }
    free(kept);

    if (status == GGML_STATUS_SUCCESS && every_graph() && ++n_graphs >= report_every()) {
        report();
    }
    return status;
}
