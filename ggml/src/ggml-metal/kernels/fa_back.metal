#include "common.h"
#include "dequantize.h"

// FLASH_ATTN_BACK: the gradients of FLASH_ATTN_EXT, recomputing the scores instead of keeping
// them, so the memory is the gradients alone (the CPU reference: ggml-cpu ops.cpp
// ggml_compute_forward_flash_attn_back_f32). One simdgroup per row; each lane holds every 32nd
// element of a row. Pass Q, per query row and head: the row's log-sum-exp over the window, then
// in one more sweep D = sum_j p_j dp_j, A = sum_j p_j dp_j k_j and B = sum_j p_j k_j, so
// dq = scale (A - D B). Pass KV, per KV position and KV head: dk and dv summed over the query
// rows of every head in its group, from the lse and D the Q pass wrote.

#define FA_BACK_MAX_D 512

template <typename T>
static inline float fa_back_elem(device const char * row, int c);

template <> inline float fa_back_elem<float>(device const char * row, int c) { return ((device const float *) row)[c]; }
template <> inline float fa_back_elem<half> (device const char * row, int c) { return (float) ((device const half *) row)[c]; }
template <> inline float fa_back_elem<block_q8_0>(device const char * row, int c) {
    device const block_q8_0 * b = (device const block_q8_0 *) row + c/QK8_0;
    return (float) b->d * (float) b->qs[c%QK8_0];
}
// a block's first 16 elements are its bytes' low nibbles, its last 16 their high nibbles, each less 8 (ggml-quants.c)
template <> inline float fa_back_elem<block_q4_0>(device const char * row, int c) {
    device const block_q4_0 * b = (device const block_q4_0 *) row + c/QK4_0;
    const int j = c%QK4_0;
    const int q = j < QK4_0/2 ? (b->qs[j] & 0x0F) : (b->qs[j - QK4_0/2] >> 4);
    return (float) b->d * (float) (q - 8);
}

// key j's row of k and v: her list's (ggml_flash_attn_back's kv_rows), or j itself; a list's -1 pad, masked to every
// query, reads row 0 (its p is 0)
static inline int fa_back_key(constant ggml_metal_kargs_flash_attn_back & args, device const int * rows, int j) {
    return args.has_rows ? max(rows[j], 0) : j;
}

// Continuum fork (paged tensors): byte `o` of k (or v), through its root's page table where it has one; a row never
// crosses a page
static inline device const char * fab_k(constant ggml_metal_kargs_flash_attn_back & args, device const char * k, device const int64_t * pages_k, uint64_t o) {
    return paged_at(k, args.k_view_offs, o, pages_k, args.k_page_bytes);
}
static inline device const char * fab_v(constant ggml_metal_kargs_flash_attn_back & args, device const char * v, device const int64_t * pages_v, uint64_t o) {
    return paged_at(v, args.v_view_offs, o, pages_v, args.v_page_bytes);
}

static inline float fa_back_mask(constant ggml_metal_kargs_flash_attn_back & args, device const char * mask, int j, int i, int h) {
    if (!args.has_mask) {
        return 0.0f;
    }
    return (float) ((device const half *) (mask + i*args.nbm1 + (h % args.nem2)*args.nbm2))[j];
}

template <typename T>
kernel void kernel_flash_attn_back_q(
        constant ggml_metal_kargs_flash_attn_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * d,
        device       char * dst,
        device const int  * rows,
        device const int64_t * pages_k,
        device const int64_t * pages_v,
        uint  tgpig[[threadgroup_position_in_grid]],
        GGML_VSIMD_ARGS_T(ushort)) {
    const ggml_vlane tiisg = GGML_VLANE;
    const ushort sgitg = tiisg.group;

    const int i  = tgpig % args.N;
    const int h  = tgpig / args.N;
    const int hk = h / (args.H / args.Hkv);

    const int nq = args.D  / 32;
    const int nv = args.Dv / 32;
    float qr[FA_BACK_MAX_D/32], dr[FA_BACK_MAX_D/32], a[FA_BACK_MAX_D/32], b[FA_BACK_MAX_D/32];
    for (int c = 0; c < nq; ++c) {
        qr[c] = *(device const float *) (q + (tiisg + 32*c)*sizeof(float) + i*args.nbq1 + h*args.nbq2);
        a[c] = 0.0f;
        b[c] = 0.0f;
    }
    for (int c = 0; c < nv; ++c) {
        dr[c] = *(device const float *) (d + (tiisg + 32*c)*sizeof(float) + h*args.nbd1 + i*args.nbd2);
    }

    // the log-sum-exp, online
    float m = -INFINITY;
    float l = 0.0f;
    for (int j = 0; j < args.M; ++j) {
        const float mj = fa_back_mask(args, mask, j, i, h);
        if (mj == -INFINITY) {
            continue;
        }
        device const char * kr = fab_k(args, k, pages_k, (uint64_t) fa_back_key(args, rows, j)*args.nbk1 + hk*args.nbk2);
        float s = 0.0f;
        for (int c = 0; c < nq; ++c) {
            s += qr[c]*fa_back_elem<T>(kr, tiisg + 32*c);
        }
        s = vsimd_sum(tiisg, s)*args.scale + mj;
        const float mn = max(m, s);
        l = l*exp(m - mn) + exp(s - mn);
        m = mn;
    }
    const float lse = m == -INFINITY ? -INFINITY : m + log(l);

    // D, A and B in one sweep
    float dd = 0.0f;
    if (lse != -INFINITY) {
        for (int j = 0; j < args.M; ++j) {
            const float mj = fa_back_mask(args, mask, j, i, h);
            if (mj == -INFINITY) {
                continue;
            }
            const int jr = fa_back_key(args, rows, j);
            device const char * kr = fab_k(args, k, pages_k, (uint64_t) jr*args.nbk1 + hk*args.nbk2);
            device const char * vr = fab_v(args, v, pages_v, (uint64_t) jr*args.nbv1 + hk*args.nbv2);
            float s = 0.0f;
            for (int c = 0; c < nq; ++c) {
                s += qr[c]*fa_back_elem<T>(kr, tiisg + 32*c);
            }
            float dp = 0.0f;
            for (int c = 0; c < nv; ++c) {
                dp += dr[c]*fa_back_elem<T>(vr, tiisg + 32*c);
            }
            const float p = exp(vsimd_sum(tiisg, s)*args.scale + mj - lse);
            dp = vsimd_sum(tiisg, dp);
            dd += p*dp;
            for (int c = 0; c < nq; ++c) {
                const float kc = fa_back_elem<T>(kr, tiisg + 32*c);
                a[c] += p*dp*kc;
                b[c] += p*kc;
            }
        }
    }

    device float * dq = (device float *) dst + (h*args.N + i)*args.D;
    for (int c = 0; c < nq; ++c) {
        dq[tiisg + 32*c] = args.scale*(a[c] - dd*b[c]);
    }
    if (tiisg == 0) {
        device float * lsev = (device float *) (dst + args.offs_lse);
        lsev[h*args.N + i] = lse;
        lsev[args.N*args.H + h*args.N + i] = dd;
    }
}

template <typename T>
kernel void kernel_flash_attn_back_kv(
        constant ggml_metal_kargs_flash_attn_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * d,
        device       char * dst,
        device const int  * rows,
        device const int64_t * pages_k,
        device const int64_t * pages_v,
        uint  tgpig[[threadgroup_position_in_grid]],
        GGML_VSIMD_ARGS_T(ushort)) {
    const ggml_vlane tiisg = GGML_VLANE;
    const ushort sgitg = tiisg.group;

    const int L  = args.M - args.kv0;
    const int j  = args.kv0 + tgpig % L;
    const int hk = tgpig / L;
    const int G  = args.H / args.Hkv;

    const int nq = args.D  / 32;
    const int nv = args.Dv / 32;
    float kr[FA_BACK_MAX_D/32], vr[FA_BACK_MAX_D/32], gk[FA_BACK_MAX_D/32], gv[FA_BACK_MAX_D/32];
    const int jr = fa_back_key(args, rows, j);
    device const char * kp = fab_k(args, k, pages_k, (uint64_t) jr*args.nbk1 + hk*args.nbk2);
    device const char * vp = fab_v(args, v, pages_v, (uint64_t) jr*args.nbv1 + hk*args.nbv2);
    for (int c = 0; c < nq; ++c) {
        kr[c] = fa_back_elem<T>(kp, tiisg + 32*c);
        gk[c] = 0.0f;
    }
    for (int c = 0; c < nv; ++c) {
        vr[c] = fa_back_elem<T>(vp, tiisg + 32*c);
        gv[c] = 0.0f;
    }
    device const float * lsev = (device const float *) (dst + args.offs_lse);
    for (int h = hk*G; h < (hk + 1)*G; ++h) {
        for (int i = 0; i < args.N; ++i) {
            const float lse = lsev[h*args.N + i];
            const float mj  = fa_back_mask(args, mask, j, i, h);
            if (lse == -INFINITY || mj == -INFINITY) {
                continue;
            }
            device const char * qp = q + i*args.nbq1 + h*args.nbq2;
            device const char * dp = d + h*args.nbd1 + i*args.nbd2;
            float s = 0.0f;
            float t = 0.0f;
            for (int c = 0; c < nq; ++c) {
                s += ((device const float *) qp)[tiisg + 32*c]*kr[c];
            }
            for (int c = 0; c < nv; ++c) {
                t += ((device const float *) dp)[tiisg + 32*c]*vr[c];
            }
            const float p  = exp(vsimd_sum(tiisg, s)*args.scale + mj - lse);
            const float ds = p*(vsimd_sum(tiisg, t) - lsev[args.N*args.H + h*args.N + i])*args.scale;
            for (int c = 0; c < nq; ++c) {
                gk[c] += ds*((device const float *) qp)[tiisg + 32*c];
            }
            for (int c = 0; c < nv; ++c) {
                gv[c] += p*((device const float *) dp)[tiisg + 32*c];
            }
        }
    }
    device float * dk = (device float *) (dst + args.offs_dk) + (hk*L + j - args.kv0)*args.D;
    device float * dv = (device float *) (dst + args.offs_dv) + (hk*L + j - args.kv0)*args.Dv;
    for (int c = 0; c < nq; ++c) {
        dk[tiisg + 32*c] = gk[c];
    }
    for (int c = 0; c < nv; ++c) {
        dv[tiisg + 32*c] = gv[c];
    }
}


// THE TILED BACKWARD (FlashAttention-2 style, simdgroup matrices; D == Dv, D % 32 == 0). Query
// blocks of FAB_BR rows and KV blocks of FAB_BC positions; the four simdgroups of a threadgroup
// each compute one 8x8 tile of S = Q K^T or dP = dO V^T per block (inputs staged as half,
// accumulated in F32), and the gradients accumulate in simdgroup matrices split by column.
//   the walk (query blocks): ONE sweep of the keys gives each row's log-sum-exp, D = sum_j p_j dp_j and dQ. With
//       e_j = exp(s_j - m) against the running max m, it sums l = sum e, a = sum e dp, A = sum e (dp - c) k and
//       B = sum e k (c: the row's D over its first keys, so A stays small where dp barely varies), rescaling the four
//       when m rises; then D = a/l and dQ = scale (A - (D - c) B)/l. Each range of keys leaves its sums as a partial.
//   the merges: the ranges' partials into each row's lse and D, and into dQ
//   pass KV (KV blocks): dK += dS^T Q, dV += P^T dO over every query row of the KV head's group
#define FAB_BR  8
#define FAB_BC  16
#define FAB_NSG 4
// dO (and so dP, D, dS and the gradients) is carried through the half tiles scaled by the power of
// two that brings its largest magnitude to [4, 8) (ggml_flash_attn_back_scale; pass "scale" below):
// training gradients sit far below half's normal range (6.1e-5) and lost their precision there
// (test-walk-exact, M5 2026-10-14: 0.9943 against the F32 gradient unscaled, 1.0000 scaled)

#define FAB_SCALE_NT 1024 // the scale pass's threads (ggml_metal_op_flash_attn_back dispatches this many)

kernel void kernel_flash_attn_back_scale(
        constant ggml_metal_kargs_flash_attn_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * d,
        device       char * dst,
        device const int  * rows,
        device const int64_t * pages_k,
        device const int64_t * pages_v,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        GGML_VSIMD_ARGS_TID(ushort)) {
    const ggml_vlane tiisg = GGML_VLANE_OF(tiitg);
    const ushort sgitg = tiisg.group;

    const ushort ntg = FAB_SCALE_NT;
    threadgroup float * smax = (threadgroup float *) shmem;
    float mx = 0.0f;
    for (int r = 0; r < args.N*args.H; ++r) {
        device const float * row = (device const float *) (d + (r % args.H)*args.nbd1 + (r / args.H)*args.nbd2);
        for (int c = tiitg; c < args.Dv; c += ntg) {
            mx = max(mx, fabs(row[c]));
        }
    }
    mx = vsimd_max(tiisg, mx);
    if (tiisg == 0) {
        smax[sgitg] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiitg == 0) {
        for (int s = 1; s < ntg/32; ++s) {
            mx = max(mx, smax[s]);
        }
        float scale = 1.0f;
        if (mx > 0.0f) {
            int e;
            frexp(mx, e);
            scale = ldexp(1.0f, clamp(3 - e, -24, 40));
        }
        ((device float *) (dst + args.offs_lse))[2*args.N*args.H] = scale;
    }
}

// rows [r0, r0 + FAB_BR|FAB_BC) of a head into threadgroup half, zeros past `n` rows
// (rows outer, threads across a row's columns: no division per element)
template <typename T>
static inline void fab_stage_kv(constant ggml_metal_kargs_flash_attn_back & args, device const int * list,
        threadgroup half * dst, device const char * base, uint64_t head, uint64_t nb_row, device const int64_t * pages,
        uint64_t page_bytes, uint64_t view_offs, int r0, int rows, int n, int Dx, ushort tid) {
    for (int r = 0; r < rows; ++r) {
        const bool in = r0 + r < n;
        device const char * row = paged_at(base, view_offs, head + (uint64_t) (in ? fa_back_key(args, list, r0 + r) : 0)*nb_row, pages, page_bytes);
        for (int c = tid; c < Dx; c += FAB_NSG*32) {
            dst[r*Dx + c] = in ? (half) fa_back_elem<T>(row, c) : (half) 0.0f;
        }
    }
}

// A tiled pass's query rows are the (row i, head) pairs of one KV head's group, packed head-fastest at t = i*G + g:
// a block of FAB_BR rows shares each staged key block across the group's heads, and one row's lesson fills the
// block with its heads, as the forward's vec kernel does. Row r of the block starting at t0: false past the last.
static inline bool fab_row(constant ggml_metal_kargs_flash_attn_back & args, int t0, int hk, int r, thread int & i, thread int & h) {
    const int G = args.H / args.Hkv;
    const int t = t0 + r;
    i = t / G;
    h = hk*G + t % G;
    return t < args.N*G;
}

// the block's rows of q (nb_head = nbq2, nb_row = nbq1) or dO (nbd1, nbd2) into threadgroup half, zeros past the last
static inline void fab_stage_rows(constant ggml_metal_kargs_flash_attn_back & args, threadgroup half * dst, device const char * base,
        uint64_t nb_head, uint64_t nb_row, int t0, int hk, int Dx, ushort tid, float scale = 1.0f) {
    for (int r = 0; r < FAB_BR; ++r) {
        int i, h;
        const bool in = fab_row(args, t0, hk, r, i, h);
        device const float * row = (device const float *) (base + (in ? h*nb_head + i*nb_row : 0));
        for (int c = tid; c < Dx; c += FAB_NSG*32) {
            dst[r*Dx + c] = in ? (half) (row[c]*scale) : (half) 0.0f;
        }
    }
}

// each block row's lse and D (scaled by dO's scale) into slse [lse x FAB_BR][D x FAB_BR]
static inline void fab_stage_lse(constant ggml_metal_kargs_flash_attn_back & args, threadgroup float * slse, device const char * dst,
        int t0, int hk, float ds, ushort tid) {
    if (tid < FAB_BR) {
        device const float * lsev = (device const float *) (dst + args.offs_lse);
        int i, h;
        const bool in = fab_row(args, t0, hk, tid, i, h);
        slse[tid]          = in ? lsev[h*args.N + i] : -INFINITY;
        slse[FAB_BR + tid] = in ? lsev[args.N*args.H + h*args.N + i]*ds : 0.0f;
    }
}

// S (sg 0, 1: keys 0-7, 8-15) and dP (sg 2, 3) for one block into ss / sdp [FAB_BR][FAB_BC]
static inline void fab_scores(threadgroup const half * sq, threadgroup const half * sdo, threadgroup const half * sk,
        threadgroup const half * sv, threadgroup float * ss, threadgroup float * sdp, int D, ushort sgitg) {
    const bool dp = sgitg >= 2;
    const int  t  = sgitg & 1;
    threadgroup const half * a = dp ? sdo : sq;
    threadgroup const half * b = (dp ? sv : sk) + 8*t*D;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_half8x8 ma, mb;
    for (int d0 = 0; d0 < D; d0 += 8) {
        simdgroup_load(ma, a + d0, D);
        simdgroup_load(mb, b + d0, D, 0, true); // K^T: [d][key]
        simdgroup_multiply_accumulate(acc, ma, mb, acc);
    }
    simdgroup_store(acc, (dp ? sdp : ss) + 8*t, FAB_BC);
}

// A range's partial per (head, row), after the result at offs_part: four sums [m, l, a, c] for every range, then
// every range's A and B (D floats each). Row t = h*N + i.
#define FAB_PART_SUMS 4

// the ranges' sums merged into each row's lse and D, one thread per (head, row)
kernel void kernel_flash_attn_back_stats_merge(
        constant ggml_metal_kargs_flash_attn_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * d,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tiitg[[thread_index_in_threadgroup]]) {
    const int t = tgpig*256 + tiitg; // h*N + i
    const int rows = args.N*args.H;
    if (t >= rows) {
        return;
    }
    device       float * lsev = (device float *) (dst + args.offs_lse);
    device const float * part = (device const float *) (dst + args.offs_part);
    const float ds = lsev[2*rows]; // the dO scale
    float m = -INFINITY;
    for (int s = 0; s < args.nsplit; ++s) {
        m = max(m, part[FAB_PART_SUMS*(s*rows + t)]);
    }
    float l = 0.0f, a = 0.0f;
    if (m != -INFINITY) {
        for (int s = 0; s < args.nsplit; ++s) {
            device const float * p = part + FAB_PART_SUMS*(s*rows + t);
            if (p[0] != -INFINITY) {
                const float r = exp(p[0] - m);
                l += p[1]*r;
                a += p[2]*r;
            }
        }
    }
    lsev[t]        = m == -INFINITY ? -INFINITY : m + log(l);
    lsev[rows + t] = m == -INFINITY ? 0.0f : a/l/ds;
}

// P and dS of one block from ss / sdp into half sp / sds [FAB_BR][FAB_BC]
static inline void fab_probs(constant ggml_metal_kargs_flash_attn_back & args, device const char * mask,
        threadgroup const float * ss, threadgroup const float * sdp, threadgroup const float * slse,
        threadgroup half * sp, threadgroup half * sds, int t0, int hk, int j0, ushort tiitg, int je) {
    const int r = tiitg / FAB_BC;
    const int c = tiitg % FAB_BC;
    const int j = j0 + c;
    int i, h;
    const bool in = fab_row(args, t0, hk, r, i, h);
    float p = 0.0f;
    float ds = 0.0f;
    if (in && j < je && slse[r] != -INFINITY) {
        const float mj = fa_back_mask(args, mask, j, i, h);
        if (mj != -INFINITY) {
            p  = exp(ss[r*FAB_BC + c]*args.scale + mj - slse[r]);
            ds = p*(sdp[r*FAB_BC + c] - slse[FAB_BR + r])*args.scale;
        }
    }
    sp [r*FAB_BC + c] = (half) p;
    sds[r*FAB_BC + c] = (half) ds;
}

// Before the products with K: a staged key no row of the block weighs is zeroed, since a masked key's row may hold NaN
// and 0 x NaN is NaN. Thread t owns key t % FAB_BC and an eighth of its columns.
static inline void fab_drop_unread_keys(threadgroup half * sk, threadgroup const half * sp, threadgroup const half * sds, int D, ushort tid) {
    const int key  = tid % FAB_BC;
    const int cols = D / (FAB_NSG*32/FAB_BC);
    bool read = false;
    for (int r = 0; r < FAB_BR; ++r) {
        read = read || sp[r*FAB_BC + key] != 0.0h || sds[r*FAB_BC + key] != 0.0h;
    }
    if (!read) {
        threadgroup half * row = sk + key*D + (tid / FAB_BC)*cols;
        for (int c = 0; c < cols; ++c) {
            row[c] = 0.0h;
        }
    }
}

template <typename T>
kernel void kernel_flash_attn_back_dkv(
        constant ggml_metal_kargs_flash_attn_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * d,
        device       char * dst,
        device const int  * rows,
        device const int64_t * pages_k,
        device const int64_t * pages_v,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        GGML_VSIMD_ARGS_TID(ushort)) {
    const ggml_vlane tiisg = GGML_VLANE_OF(tiitg);
    const ushort sgitg = tiisg.group;

    const float ds = ((device const float *) (dst + args.offs_lse))[2*args.N*args.H]; // the dO scale
    const int D  = args.D;
    const int hk = tgpig.y;
    const int j0 = args.kv0 + tgpig.x*FAB_BC;
    const int G  = args.H / args.Hkv;
    const int CW = D / FAB_NSG; // the columns this simdgroup owns
    const int c0 = sgitg*CW;

    threadgroup half  * sq   = (threadgroup half  *) shmem;
    threadgroup half  * sdo  = sq  + FAB_BR*D;
    threadgroup half  * sk   = sdo + FAB_BR*D;
    threadgroup half  * sv   = sk  + FAB_BC*D;
    threadgroup float * ss   = (threadgroup float *) (sv + FAB_BC*D);
    threadgroup float * sdp  = ss  + FAB_BR*FAB_BC;
    threadgroup float * slse = sdp + FAB_BR*FAB_BC;          // [lse x FAB_BR][D x FAB_BR]
    threadgroup half  * sp   = (threadgroup half *) (slse + 2*FAB_BR);
    threadgroup half  * sds  = sp + FAB_BR*FAB_BC;

    fab_stage_kv<T>(args, rows, sk, k, hk*args.nbk2, args.nbk1, pages_k, args.k_page_bytes, args.k_view_offs, j0, FAB_BC, args.M, D, tiitg);
    fab_stage_kv<T>(args, rows, sv, v, hk*args.nbv2, args.nbv1, pages_v, args.v_page_bytes, args.v_view_offs, j0, FAB_BC, args.M, D, tiitg);

    simdgroup_float8x8 gk[2][FA_BACK_MAX_D/8/FAB_NSG];
    simdgroup_float8x8 gv[2][FA_BACK_MAX_D/8/FAB_NSG];
    for (int r = 0; r < 2; ++r) {
        for (int t = 0; t < CW/8; ++t) {
            gk[r][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            gv[r][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }
    {
        for (int t0 = 0; t0 < args.N*G; t0 += FAB_BR) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            fab_stage_rows(args, sq,  q, args.nbq2, args.nbq1, t0, hk, D, tiitg);
            fab_stage_rows(args, sdo, d, args.nbd1, args.nbd2, t0, hk, D, tiitg, ds);
            fab_stage_lse(args, slse, dst, t0, hk, ds, tiitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            fab_scores(sq, sdo, sk, sv, ss, sdp, D, sgitg);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            fab_probs(args, mask, ss, sdp, slse, sp, sds, t0, hk, j0, tiitg, args.M);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            // dV[16 x CW] += P^T[16 x 8] dO[8 x CW];  dK[16 x CW] += dS^T[16 x 8] Q[8 x CW]
            simdgroup_half8x8 pt, dst8, mo, mq;
            for (int r = 0; r < 2; ++r) {
                simdgroup_load(pt,   sp  + 8*r, FAB_BC, 0, true);
                simdgroup_load(dst8, sds + 8*r, FAB_BC, 0, true);
                for (int t = 0; t < CW/8; ++t) {
                    simdgroup_load(mo, sdo + c0 + 8*t, D);
                    simdgroup_load(mq, sq  + c0 + 8*t, D);
                    simdgroup_multiply_accumulate(gv[r][t], pt,   mo, gv[r][t]);
                    simdgroup_multiply_accumulate(gk[r][t], dst8, mq, gk[r][t]);
                }
            }
        }
    }
    // through threadgroup memory (the staged K/V are done with), so a partial block writes only its rows
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float * so = (threadgroup float *) sk; // [FAB_BC][D]
    for (int part = 0; part < 2; ++part) {
        for (int r = 0; r < 2; ++r) {
            for (int t = 0; t < CW/8; ++t) {
                simdgroup_store(part == 0 ? gk[r][t] : gv[r][t], so + 8*r*D + c0 + 8*t, D);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * out = (device float *) (dst + (part == 0 ? args.offs_dk : args.offs_dv)) + (hk*(args.M - args.kv0) + j0 - args.kv0)*D;
        for (int e = tiitg; e < FAB_BC*D; e += FAB_NSG*32) {
            if (j0 + e / D < args.M) {
                out[e] = so[e]/ds;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <typename T>
kernel void kernel_flash_attn_back_dq(
        constant ggml_metal_kargs_flash_attn_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * d,
        device       char * dst,
        device const int  * rows,
        device const int64_t * pages_k,
        device const int64_t * pages_v,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        GGML_VSIMD_ARGS_TID(ushort)) {
    const ggml_vlane tiisg = GGML_VLANE_OF(tiitg);
    const ushort sgitg = tiisg.group;

    const float ds = ((device const float *) (dst + args.offs_lse))[2*args.N*args.H]; // the dO scale
    const int D  = args.D;
    const int hk = tgpig.y;
    const int t0 = tgpig.x*FAB_BR;
    const int CW = D / FAB_NSG;
    const int c0 = sgitg*CW;

    threadgroup half  * sq   = (threadgroup half  *) shmem;
    threadgroup half  * sdo  = sq  + FAB_BR*D;
    threadgroup half  * sk   = sdo + FAB_BR*D;
    threadgroup half  * sv   = sk  + FAB_BC*D;
    threadgroup float * ss   = (threadgroup float *) (sv + FAB_BC*D);
    threadgroup float * sdp  = ss  + FAB_BR*FAB_BC;
    threadgroup float * slse = sdp + FAB_BR*FAB_BC;
    threadgroup half  * sp   = (threadgroup half *) (slse + 2*FAB_BR);
    threadgroup half  * sds  = sp + FAB_BR*FAB_BC;

    threadgroup float * srs  = (threadgroup float *) (sds + FAB_BR*FAB_BC); // [FAB_BR x FAB_BR]: diag(the rows' rescale)

    fab_stage_rows(args, sq,  q, args.nbq2, args.nbq1, t0, hk, D, tiitg);
    fab_stage_rows(args, sdo, d, args.nbd1, args.nbd2, t0, hk, D, tiitg, ds);
    int i = 0, h = 0; // thread r < FAB_BR owns block row r: its sums, and its row of sp, sds and srs
    const bool owner = tiitg < FAB_BR;
    const bool own   = owner && fab_row(args, t0, hk, tiitg, i, h);

    simdgroup_float8x8 ga[FA_BACK_MAX_D/8/FAB_NSG];
    simdgroup_float8x8 gb[FA_BACK_MAX_D/8/FAB_NSG];
    for (int t = 0; t < CW/8; ++t) {
        ga[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        gb[t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
    float m = -INFINITY, l = 0.0f, a = 0.0f, cen = 0.0f;
    bool  centred = false;
    const int jb = tgpig.z*args.split_keys; // this threadgroup's key range (ggml_metal_op_flash_attn_back_splits)
    const int je = min(args.M, jb + args.split_keys);
    for (int j0 = jb; j0 < je; j0 += FAB_BC) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fab_stage_kv<T>(args, rows, sk, k, hk*args.nbk2, args.nbk1, pages_k, args.k_page_bytes, args.k_view_offs, j0, FAB_BC, je, D, tiitg);
        fab_stage_kv<T>(args, rows, sv, v, hk*args.nbv2, args.nbv1, pages_v, args.v_page_bytes, args.v_view_offs, j0, FAB_BC, je, D, tiitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fab_scores(sq, sdo, sk, sv, ss, sdp, D, sgitg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (owner) {
            // the mask alone says a key is out: its score is computed with the tile, and a cache row nothing was
            // written to holds anything, NaN included (the M5's 35B, 2026-12-17: a first step all NaN)
            float sc[FAB_BC];
            float mn = m;
            for (int c = 0; c < FAB_BC; ++c) {
                const float mj = own && j0 + c < je ? fa_back_mask(args, mask, j0 + c, i, h) : -INFINITY;
                sc[c] = mj == -INFINITY ? -INFINITY : ss[tiitg*FAB_BC + c]*args.scale + mj;
                mn = max(mn, sc[c]);
            }
            const float r = mn == m ? 1.0f : exp(m - mn); // m = -inf: 0, and the sums it scales are 0
            l *= r;
            a *= r;
            m  = mn;
            // a masked key contributes nothing and is never multiplied: its dP may be NaN (0 x NaN is NaN)
            float e[FAB_BC];
            for (int c = 0; c < FAB_BC; ++c) {
                e[c] = 0.0f;
                if (sc[c] != -INFINITY) {
                    e[c] = exp(sc[c] - m);
                    l += e[c];
                    a += e[c]*sdp[tiitg*FAB_BC + c];
                }
            }
            if (!centred && l > 0.0f) {
                cen     = a/l;
                centred = true;
            }
            for (int c = 0; c < FAB_BC; ++c) {
                const bool in = sc[c] != -INFINITY;
                sp [tiitg*FAB_BC + c] = in ? (half) e[c] : 0.0h;
                sds[tiitg*FAB_BC + c] = in ? (half) (e[c]*(sdp[tiitg*FAB_BC + c] - cen)*args.scale) : 0.0h;
            }
            for (int c = 0; c < FAB_BR; ++c) {
                srs[tiitg*FAB_BR + c] = c == tiitg ? r : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fab_drop_unread_keys(sk, sp, sds, D, tiitg);
        bool rescale = false; // the same in every thread: read from threadgroup memory
        for (int r = 0; r < FAB_BR; ++r) {
            rescale = rescale || srs[r*FAB_BR + r] != 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            simdgroup_float8x8 mr, tmp;
            simdgroup_load(mr, srs, FAB_BR);
            for (int t = 0; t < CW/8; ++t) {
                simdgroup_multiply(tmp, mr, ga[t]);
                ga[t] = tmp;
                simdgroup_multiply(tmp, mr, gb[t]);
                gb[t] = tmp;
            }
        }
        // A[8 x CW] += (e (dp - c))[8 x 16] K[16 x CW];  B[8 x CW] += e[8 x 16] K[16 x CW]
        simdgroup_half8x8 ms, mp, mk;
        for (int kk = 0; kk < 2; ++kk) {
            simdgroup_load(ms, sds + 8*kk, FAB_BC);
            simdgroup_load(mp, sp  + 8*kk, FAB_BC);
            for (int t = 0; t < CW/8; ++t) {
                simdgroup_load(mk, sk + 8*kk*D + c0 + 8*t, D);
                simdgroup_multiply_accumulate(ga[t], ms, mk, ga[t]);
                simdgroup_multiply_accumulate(gb[t], mp, mk, gb[t]);
            }
        }
    }
    // this range's partial: the sums, then A and B through threadgroup memory (the staged K is done with)
    const int nrows = args.N*args.H;
    device float * part = (device float *) (dst + args.offs_part);
    if (own) {
        device float * sums = part + FAB_PART_SUMS*(tgpig.z*nrows + h*args.N + i);
        sums[0] = m;
        sums[1] = l;
        sums[2] = a;
        sums[3] = cen;
    }
    threadgroup float * so = (threadgroup float *) sk; // [FAB_BR][D]
    device float * mats = part + FAB_PART_SUMS*args.nsplit*nrows + (uint64_t) tgpig.z*nrows*2*D;
    for (int which = 0; which < 2; ++which) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int t = 0; t < CW/8; ++t) {
            simdgroup_store(which == 0 ? ga[t] : gb[t], so + c0 + 8*t, D);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int r = 0; r < FAB_BR; ++r) {
            int ri, rh;
            if (fab_row(args, t0, hk, r, ri, rh)) {
                for (int c = tiitg; c < D; c += FAB_NSG*32) {
                    mats[(uint64_t) (rh*args.N + ri)*2*D + which*D + c] = so[r*D + c];
                }
            }
        }
    }
}

// the ranges' partials into dQ, one thread per element: dQ = scale sum_s r_s (A_s - (D - c_s) B_s) / l
kernel void kernel_flash_attn_back_dq_reduce(
        constant ggml_metal_kargs_flash_attn_back & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * d,
        device       char * dst,
        uint tgpig[[threadgroup_position_in_grid]],
        uint tiitg[[thread_index_in_threadgroup]]) {
    const int rows = args.N*args.H;
    const int e = tgpig*256 + tiitg;
    if (e >= rows*args.D) {
        return;
    }
    const int t = e / args.D;
    const int c = e % args.D;
    const float ds = ((device const float *) (dst + args.offs_lse))[2*rows]; // the dO scale
    device const float * part = (device const float *) (dst + args.offs_part);
    device const float * mats = part + FAB_PART_SUMS*args.nsplit*rows;
    float m = -INFINITY;
    for (int s = 0; s < args.nsplit; ++s) {
        m = max(m, part[FAB_PART_SUMS*(s*rows + t)]);
    }
    float sum = 0.0f;
    if (m != -INFINITY) {
        float l = 0.0f, a = 0.0f;
        for (int s = 0; s < args.nsplit; ++s) {
            device const float * p = part + FAB_PART_SUMS*(s*rows + t);
            if (p[0] != -INFINITY) {
                const float r = exp(p[0] - m);
                l += p[1]*r;
                a += p[2]*r;
            }
        }
        const float D = a/l; // in dO's scale, as the partials are
        for (int s = 0; s < args.nsplit; ++s) {
            device const float * p = part + FAB_PART_SUMS*(s*rows + t);
            if (p[0] != -INFINITY) {
                device const float * ab = mats + ((uint64_t) s*rows + t)*2*args.D;
                sum += exp(p[0] - m)*(ab[c] - args.scale*(D - p[3])*ab[args.D + c]);
            }
        }
        sum /= l;
    }
    ((device float *) dst)[e] = sum/ds;
}

typedef decltype(kernel_flash_attn_back_dkv<float>) kernel_flash_attn_back_tiled_t;

template [[host_name("kernel_flash_attn_back_dkv_f32")]]    kernel kernel_flash_attn_back_tiled_t kernel_flash_attn_back_dkv<float>;
template [[host_name("kernel_flash_attn_back_dkv_f16")]]    kernel kernel_flash_attn_back_tiled_t kernel_flash_attn_back_dkv<half>;
template [[host_name("kernel_flash_attn_back_dkv_q8_0")]]   kernel kernel_flash_attn_back_tiled_t kernel_flash_attn_back_dkv<block_q8_0>;
template [[host_name("kernel_flash_attn_back_dkv_q4_0")]]   kernel kernel_flash_attn_back_tiled_t kernel_flash_attn_back_dkv<block_q4_0>;
template [[host_name("kernel_flash_attn_back_dq_f32")]]     kernel kernel_flash_attn_back_tiled_t kernel_flash_attn_back_dq<float>;
template [[host_name("kernel_flash_attn_back_dq_f16")]]     kernel kernel_flash_attn_back_tiled_t kernel_flash_attn_back_dq<half>;
template [[host_name("kernel_flash_attn_back_dq_q8_0")]]    kernel kernel_flash_attn_back_tiled_t kernel_flash_attn_back_dq<block_q8_0>;
template [[host_name("kernel_flash_attn_back_dq_q4_0")]]    kernel kernel_flash_attn_back_tiled_t kernel_flash_attn_back_dq<block_q4_0>;

typedef decltype(kernel_flash_attn_back_q<float>)  kernel_flash_attn_back_q_t;
typedef decltype(kernel_flash_attn_back_kv<float>) kernel_flash_attn_back_kv_t;

template [[host_name("kernel_flash_attn_back_q_f32")]]   kernel kernel_flash_attn_back_q_t  kernel_flash_attn_back_q<float>;
template [[host_name("kernel_flash_attn_back_q_f16")]]   kernel kernel_flash_attn_back_q_t  kernel_flash_attn_back_q<half>;
template [[host_name("kernel_flash_attn_back_q_q8_0")]]  kernel kernel_flash_attn_back_q_t  kernel_flash_attn_back_q<block_q8_0>;
template [[host_name("kernel_flash_attn_back_q_q4_0")]]  kernel kernel_flash_attn_back_q_t  kernel_flash_attn_back_q<block_q4_0>;
template [[host_name("kernel_flash_attn_back_kv_f32")]]  kernel kernel_flash_attn_back_kv_t kernel_flash_attn_back_kv<float>;
template [[host_name("kernel_flash_attn_back_kv_f16")]]  kernel kernel_flash_attn_back_kv_t kernel_flash_attn_back_kv<half>;
template [[host_name("kernel_flash_attn_back_kv_q8_0")]] kernel kernel_flash_attn_back_kv_t kernel_flash_attn_back_kv<block_q8_0>;
template [[host_name("kernel_flash_attn_back_kv_q4_0")]] kernel kernel_flash_attn_back_kv_t kernel_flash_attn_back_kv<block_q4_0>;
