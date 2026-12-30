// Continuum fork: where a decode step's time goes on Metal, measured, behind GGML_METAL_TIMING=1.
//
// A step is host encode, GPU work, and the gap between one graph's GPU end and the next graph's GPU
// start (the CPU round trip: logits back, sample, build and submit the next step). Batching amortizes
// GPU work; it cannot amortize that gap. This names each part so the per-step overhead is measured,
// not guessed (CONTINUUM-ENGINE 4.1b': about 10.8 ms of a 19 ms token is fixed per step).
#pragma once

#import <Metal/Metal.h>

#ifdef __cplusplus
extern "C" {
#endif

// The graph's host encode begins (call at graph compute entry).
void ggml_metal_timing_encode_begin(int n_nodes);
// The graph's host encode is done and committed (call after the last command buffer is committed).
void ggml_metal_timing_encode_end(void);
// The graph's command buffers have completed (call in synchronize, after their status is checked).
void ggml_metal_timing_completed(const id<MTLCommandBuffer> * bufs, int n);
// The last completed graph's GPU time: busy (summed over its command buffers), span (first start to last end) and the
// GPU's idle gap before it, in seconds; false before any graph completed. Kept whether or not GGML_METAL_TIMING is set.
bool ggml_metal_timing_last(double * busy_s, double * span_s, double * gap_s);
// A graph that is no production step (run per op) leaves no last graph to read.
void ggml_metal_timing_forget_last(void);

// GGML_METAL_TIMING=2: which kernels hold a step's GPU time (ggml-metal-timing-ops.m). When on, the graph is
// run by ggml_metal_timing_run_per_op in place of the production encode.
struct ggml_cgraph;
struct ggml_metal_device;
struct ggml_metal_fusion_info;
bool ggml_metal_timing_per_op(void);
// The next graph alone runs per op (ggml_backend_profile_next_graph), and its times by leading op are kept: up to `cap`
// ops that ran, their ggml_op, GPU seconds and kernels; returns how many.
void ggml_metal_timing_profile_next(void);
// `again`: seconds of the same kernels run once more straight after, for the ops that can (an attention); 0 otherwise.
int  ggml_metal_timing_last_ops(int * ops, double * seconds, int * kernels, long long * groups, long long * threads, double * again, long long * read, int cap);
// What a kernel reads, said by the op that encodes it (an attention): the K/V rows it attends over, the bytes of one,
// the cells each query row lists (0 when it attends them all) and its variant, a bit set: 1 sparse, 2 row lists,
// 4 paged K/V, 8 padded tail, 16 the vec kernel; bits 8-15 the K/V type it reads, 16-19 simdgroups, 20-27 workgroups,
// 28-31 queries per threadgroup, 32-35 query heads of a row per threadgroup (1: each head its own group). `read` of ggml_metal_timing_last_ops is four of these per op, its last kernel's.
void ggml_metal_timing_note_read(long long rows, long long row_bytes, long long listed, long long variant);
// The work a kernel hands the device: its threadgroups and the threads in each. Kept by leading op for a graph run per
// op (two computes of one shape that differ in time and not in work differ in what they read, not in what they run).
void ggml_metal_timing_note_dispatch(long long groups, long long threads_per_group);
// ggml_status as int: this header stays free of ggml.h.
int  ggml_metal_timing_run_per_op(struct ggml_metal_device * dev, struct ggml_cgraph * gf, struct ggml_metal_fusion_info * finfo);

#ifdef __cplusplus
}
#endif
