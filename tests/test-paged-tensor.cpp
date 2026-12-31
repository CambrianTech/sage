// Continuum fork (paged tensors, docs/continuum/ENHANCEMENTS.md): a tensor whose pages live in other buffers is read
// through its page table exactly as if the pages were in place, and a swap is one table entry. Model-free, seconds.
//
// A root tensor of two pages lives in one device buffer; a second buffer (a mind's storage) holds other rows. Rows are
// gathered across both pages of a view of the root: with an identity table they come from the root's own pages, and
// with page 1's entry pointed at the second buffer they come from there, byte for byte; pointing it back restores the
// first answer. A backend that cannot address another buffer's pages reports `unsupported`.
//
// Then the two ops a K/V cache lives on: rows written (set_rows) through the table land in the other buffer, and flash
// attention over a paged K/V of two streams (one page each, stream 1 another buffer) equals attention over a contiguous
// K/V holding the same bytes, for F16 and Q8_0 (whose dequant pass reads through the table too), and attention's
// gradients (FLASH_ATTN_BACK, learning in place) over a paged K/V equal them over the same bytes in place.
//
// what this catches: an op that reads a paged source at its contiguous address (a swap that does not reach the
// kernel), a page offset in the wrong address space (host deltas on Metal), or a row read across a page boundary.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cmath>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace {
constexpr int64_t n_cols = 64;
constexpr int64_t n_rows = 16; // rows per page
constexpr int64_t n_page = 2;

float value(int page_source, int64_t row, int64_t col) {
    return (float) (page_source * 100000 + row * 100 + col);
}

struct gathered {
    std::vector<float> out;
    bool ok = false;
};

// one graph on the backend: build it over tensors already placed, compute, read `out`
bool run(ggml_backend_t backend, const std::function<ggml_tensor *(ggml_context *)> & build,
         const std::function<void()> & fill, std::vector<float> * out) {
    ggml_init_params gp = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * t = build(ctx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, t);
    ggml_backend_buffer_t own = ggml_backend_alloc_ctx_tensors(ctx, backend);
    bool ok = own != nullptr && ggml_backend_supports_op(backend, t);
    if (ok) {
        fill();
        ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    }
    if (ok && out != nullptr) {
        out->resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, out->data(), 0, ggml_nbytes(t));
    }
    if (own != nullptr) {
        ggml_backend_buffer_free(own);
    }
    ggml_free(ctx);
    return ok;
}

// a root of pages of `page_rows` rows (a stream's rows divide into whole pages), scattered so that only the table
// finds them: even pages in the root's own memory in reversed slots, odd pages in another buffer in reversed slots, and
// the root's own slots no page uses are poison; and the same bytes contiguous. One page per stream with two streams is
// the swap's shape (stream 0 in place, stream 1 another buffer's); smaller pages are a mind's storage wrapped page by page.
struct paged_kv {
    ggml_context * ctx = nullptr;
    ggml_tensor * root = nullptr;     // paged as above
    ggml_tensor * flat = nullptr;     // the same bytes in place, unpaged
    ggml_tensor * table = nullptr;
    ggml_tensor * theirs = nullptr;   // the odd pages
    ggml_backend_buffer_t buf = nullptr, buf_theirs = nullptr;
    int64_t n_pages = 0;
    uint64_t page = 0;                // bytes of one page
    bool ok = false;

    std::vector<uint8_t> host_mem;

    // where page p lies: (in the other buffer, slot)
    std::pair<bool, int64_t> slot(int64_t p) const {
        return p % 2 == 1 ? std::pair<bool, int64_t> { true, n_pages / 2 - 1 - p / 2 } : std::pair<bool, int64_t> { false, n_pages - 2 - p };
    }

    paged_kv(ggml_backend_t backend, ggml_type type, int64_t d, int64_t h, int64_t n, int64_t n_stream, int64_t page_rows,
             ggml_backend_dev_t host_dev = nullptr) {
        GGML_ASSERT(n % page_rows == 0 && (n_stream * n / page_rows) % 2 == 0);
        n_pages = n_stream * n / page_rows;
        ggml_init_params params = { 8 * ggml_tensor_overhead(), nullptr, true };
        ctx   = ggml_init(params);
        root  = ggml_new_tensor_4d(ctx, type, d, h, n, n_stream);
        flat  = ggml_new_tensor_4d(ctx, type, d, h, n, n_stream);
        table = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_pages);
        buf   = ggml_backend_alloc_ctx_tensors(ctx, backend);
        page  = (uint64_t) page_rows * root->nb[2];
        ggml_context * ctx_theirs = ggml_init(params);
        theirs     = ggml_new_tensor_3d(ctx_theirs, type, d, h, page_rows * n_pages / 2);
        if (host_dev != nullptr) {
            const size_t page_sz = 16384, bytes = GGML_PAD(ggml_nbytes(theirs), page_sz);
            host_mem.resize(bytes + page_sz);
            void * at = (void *) GGML_PAD((uintptr_t) host_mem.data(), page_sz);
            buf_theirs = ggml_backend_dev_buffer_from_host_ptr(host_dev, at, bytes, bytes);
            if (buf_theirs == nullptr || ggml_backend_tensor_alloc(buf_theirs, theirs, at) != GGML_STATUS_SUCCESS) {
                return;
            }
        } else {
            buf_theirs = ggml_backend_alloc_ctx_tensors(ctx_theirs, backend);
        }
        std::vector<int64_t> entries(n_pages);
        const size_t root_off   = (const char *) root->data   - (const char *) ggml_backend_buffer_get_base(buf);
        const size_t theirs_off = (const char *) theirs->data - (const char *) ggml_backend_buffer_get_base(buf_theirs);
        ok = true;
        for (int64_t p = 0; p < n_pages; ++p) {
            const std::pair<bool, int64_t> where = slot(p);
            const bool other = where.first;
            const int64_t at = where.second;
            ok = ok && ggml_backend_page_offset(table, other ? buf_theirs : buf, (other ? theirs_off : root_off) + at * page, &entries[p]);
        }
        if (ok) {
            ggml_set_pages(root, table, page);
            ggml_backend_tensor_set(table, entries.data(), 0, sizeof(int64_t) * n_pages);
        }
    }
    // the same bytes in both: flat in place, each page of the root where its entry says
    void fill(const std::vector<uint8_t> & bytes) {
        ggml_backend_tensor_set(flat, bytes.data(), 0, ggml_nbytes(flat));
        // the root's own memory is poison (NaN in F16 and in a Q8_0 scale) wherever no page lies: a read that ignores
        // the table, or a tile read across a page's end, fails
        const std::vector<uint8_t> poison(ggml_nbytes(root), 0xff);
        ggml_backend_tensor_set(root, poison.data(), 0, poison.size());
        for (int64_t p = 0; p < n_pages; ++p) {
            const std::pair<bool, int64_t> where = slot(p);
            const bool other = where.first;
            const int64_t at = where.second;
            ggml_backend_tensor_set(other ? theirs : root, bytes.data() + p * page, at * page, page);
        }
    }
    // the root's bytes in order, each page read from where it lies
    std::vector<uint8_t> logical() const {
        std::vector<uint8_t> out(ggml_nbytes(root));
        for (int64_t p = 0; p < n_pages; ++p) {
            const std::pair<bool, int64_t> where = slot(p);
            const bool other = where.first;
            const int64_t at = where.second;
            ggml_backend_tensor_get(other ? theirs : root, out.data() + p * page, at * page, page);
        }
        return out;
    }
};

std::vector<uint8_t> random_bytes(ggml_type type, int64_t n_floats, uint32_t seed) {
    std::vector<float> f(n_floats);
    for (int64_t i = 0; i < n_floats; ++i) {
        seed = seed * 1664525u + 1013904223u;
        f[i] = ((seed >> 8) & 0xffff) / 32768.0f - 1.0f;
    }
    std::vector<uint8_t> out(ggml_row_size(type, n_floats));
    ggml_quantize_chunk(type, f.data(), out.data(), 0, 1, n_floats, nullptr);
    return out;
}

// rows written through the table into a page that lives in another buffer land there
// `host`: the other page is host memory wrapped for the device (a mind's attached storage, her mapped file)
bool set_rows_through_pages(ggml_backend_t backend, ggml_backend_dev_t dev, bool host, int64_t page_rows) {
    const int64_t d = 64, h = 2, n = 16, n_stream = 2;
    paged_kv kv(backend, GGML_TYPE_F16, d, h, n, n_stream, page_rows, host ? dev : nullptr);
    if (!kv.ok) {
        std::printf("set_rows: unsupported on %s\n", ggml_backend_dev_name(dev));
        return true;
    }
    std::vector<uint8_t> zeros(ggml_nbytes(kv.flat), 0);
    kv.fill(zeros);
    std::vector<float> src(d * h * 3);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (float) (i % 97) - 48.0f;
    }
    const int64_t rows[] = { 3, n + 5, n + 15 }; // stream 0 row 3, stream 1 rows 5 and 15
    ggml_tensor * x = nullptr, * ids = nullptr;
    const bool ran = run(backend, [&](ggml_context * ctx) {
        ggml_tensor * dst = ggml_view_2d(ctx, kv.root, d * h, n * n_stream, kv.root->nb[2], 0);
        x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d * h, 3);
        ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 3);
        return ggml_set_rows(ctx, dst, x, ids);
    }, [&] {
        ggml_backend_tensor_set(x, src.data(), 0, ggml_nbytes(x));
        ggml_backend_tensor_set(ids, rows, 0, sizeof(rows));
    }, nullptr);
    if (!ran) {
        std::printf("set_rows: FAILED, %s did not compute it\n", ggml_backend_dev_name(dev));
        return false;
    }
    const std::vector<uint8_t> bytes = kv.logical();
    const ggml_fp16_t * at = (const ggml_fp16_t *) bytes.data();
    bool ok = true;
    for (int64_t i = 0; i < 3; ++i) {
        for (int64_t c = 0; c < d * h; ++c) {
            ok = ok && ggml_fp16_to_fp32(at[rows[i] * d * h + c]) == src[i * d * h + c];
        }
    }
    std::printf("set_rows%s, pages of %lld rows: %s, rows written through the table land in their page's buffer\n", host ? " (host pages)" : "",
                (long long) page_rows, ok ? "paged" : "FAILED");
    return ok;
}

// flash attention over a paged K/V of two streams equals attention over the same bytes in place
// n_q queries per stream: a few take the decode (vec) kernel, a prefill's many the matrix kernels and the pad pass
bool attention_through_pages(ggml_backend_t backend, ggml_backend_dev_t dev, ggml_type type, int64_t n_q_per_stream, int64_t page_rows) {
    const int64_t d = 128, h_kv = 2, h_q = 4, n_kv = 256, n_stream = 2;
    paged_kv k(backend, type, d, h_kv, n_kv, n_stream, page_rows);
    paged_kv v(backend, type, d, h_kv, n_kv, n_stream, page_rows);
    if (!k.ok || !v.ok) {
        std::printf("attention %s: unsupported on %s\n", ggml_type_name(type), ggml_backend_dev_name(dev));
        return true;
    }
    k.fill(random_bytes(type, d * h_kv * n_kv * n_stream, 7));
    v.fill(random_bytes(type, d * h_kv * n_kv * n_stream, 11));
    std::vector<float> qv(d * h_q * n_q_per_stream * n_stream);
    for (size_t i = 0; i < qv.size(); ++i) {
        qv[i] = std::sin(0.37f * (float) i);
    }
    // a causal-ish mask with a ragged edge: every stream sees a different prefix of its cells
    const int64_t n_kv_used = 200; // not a multiple of the kernels' chunk, so the pad pass runs too
    std::vector<ggml_fp16_t> mv(n_kv_used * n_q_per_stream * n_stream);
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t i = 0; i < n_q_per_stream; ++i) {
            for (int64_t j = 0; j < n_kv_used; ++j) {
                const bool seen = j <= 150 + 20 * s + i;
                mv[(s * n_q_per_stream + i) * n_kv_used + j] = ggml_fp32_to_fp16(seen ? 0.0f : -INFINITY);
            }
        }
    }
    auto attend = [&](bool paged, std::vector<float> * out) {
        ggml_tensor * q = nullptr, * mask = nullptr;
        return run(backend, [&](ggml_context * ctx) {
            ggml_tensor * kr = paged ? k.root : k.flat;
            ggml_tensor * vr = paged ? v.root : v.flat;
            ggml_tensor * kk = ggml_view_4d(ctx, kr, d, h_kv, n_kv_used, n_stream, kr->nb[1], kr->nb[2], kr->nb[3], 0);
            ggml_tensor * vv = ggml_view_4d(ctx, vr, d, h_kv, n_kv_used, n_stream, vr->nb[1], vr->nb[2], vr->nb[3], 0);
            q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h_q, n_q_per_stream, n_stream);
            mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_used, n_q_per_stream, 1, n_stream);
            ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_permute(ctx, kk, 0, 2, 1, 3);
            ggml_tensor * vp = ggml_permute(ctx, vv, 0, 2, 1, 3);
            ggml_tensor * o  = ggml_flash_attn_ext(ctx, qp, kp, vp, mask, 1.0f / std::sqrt((float) d), 0.0f, 0.0f);
            return o;
        }, [&] {
            ggml_backend_tensor_set(q, qv.data(), 0, ggml_nbytes(q));
            ggml_backend_tensor_set(mask, mv.data(), 0, ggml_nbytes(mask));
        }, out);
    };
    std::vector<float> a, b;
    if (!attend(false, &a)) {
        std::printf("attention %s: could not run the unpaged reference on %s\n", ggml_type_name(type), ggml_backend_dev_name(dev));
        return false;
    }
    if (!attend(true, &b)) {
        std::printf("attention %s: FAILED, %s did not compute it over a paged K/V\n", ggml_type_name(type), ggml_backend_dev_name(dev));
        return false;
    }
    const bool same = a == b;
    float worst = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    std::printf("attention %s, %lld queries per stream, pages of %lld rows: %s, paged vs in place max |diff| %g over %zu outputs\n",
                ggml_type_name(type), (long long) n_q_per_stream, (long long) page_rows, same ? "paged" : "FAILED", worst, a.size());
    return same;
}

// the gradients of attention (a lesson learned in place reads her K/V) over a paged K/V of one stream equal the
// gradients over the same bytes in place: every row of k and v is read through its page
bool attention_back_through_pages(ggml_backend_t backend, ggml_backend_dev_t dev, ggml_type type, int64_t page_rows) {
    const int64_t d = 128, h_kv = 2, h_q = 4, n_kv = 256, n_q = 24;
    paged_kv k(backend, type, d, h_kv, n_kv, 1, page_rows);
    paged_kv v(backend, type, d, h_kv, n_kv, 1, page_rows);
    if (!k.ok || !v.ok) {
        std::printf("attention back %s: unsupported on %s\n", ggml_type_name(type), ggml_backend_dev_name(dev));
        return true;
    }
    k.fill(random_bytes(type, d * h_kv * n_kv, 13));
    v.fill(random_bytes(type, d * h_kv * n_kv, 17));
    std::vector<float> qv(d * n_q * h_q), dv(d * h_q * n_q);
    for (size_t i = 0; i < qv.size(); ++i) {
        qv[i] = std::sin(0.29f * (float) i);
        dv[i] = std::cos(0.41f * (float) i);
    }
    auto grads = [&](bool paged, std::vector<float> * out) {
        ggml_tensor * q = nullptr, * dout = nullptr;
        return run(backend, [&](ggml_context * ctx) {
            ggml_tensor * kr = paged ? k.root : k.flat;
            ggml_tensor * vr = paged ? v.root : v.flat;
            // k [D, M, Hkv], v [Dv, M, Hkv]: a cell's rows lie nb[2] apart, its heads nb[1]
            ggml_tensor * kk = ggml_view_3d(ctx, kr, d, n_kv, h_kv, kr->nb[2], kr->nb[1], 0);
            ggml_tensor * vv = ggml_view_3d(ctx, vr, d, n_kv, h_kv, vr->nb[2], vr->nb[1], 0);
            q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, n_q, h_q);
            dout = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, h_q, n_q);
            return ggml_flash_attn_back(ctx, q, kk, vv, nullptr, nullptr, dout, 1.0f / std::sqrt((float) d), 0);
        }, [&] {
            ggml_backend_tensor_set(q, qv.data(), 0, ggml_nbytes(q));
            ggml_backend_tensor_set(dout, dv.data(), 0, ggml_nbytes(dout));
        }, out);
    };
    std::vector<float> a, b;
    if (!grads(false, &a)) {
        std::printf("attention back %s: unsupported unpaged on %s\n", ggml_type_name(type), ggml_backend_dev_name(dev));
        return true;
    }
    if (!grads(true, &b)) {
        std::printf("attention back %s: FAILED, %s did not compute it over a paged K/V\n", ggml_type_name(type), ggml_backend_dev_name(dev));
        return false;
    }
    const bool same = a == b;
    float worst = 0.0f;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
        worst = std::max(worst, std::fabs(a[i] - b[i]));
    }
    std::printf("attention back %s, pages of %lld rows: %s, paged vs in place max |diff| %g over %zu outputs\n",
                ggml_type_name(type), (long long) page_rows, same ? "paged" : "FAILED", worst, a.size());
    return same;
}
// what this catches: a graph no backend can place reaching the scheduler's split, which asserts (ggml-backend.cpp
// GGML_ASSERT(*cur_backend_id != -1)) instead of refusing. Flash attention through a row list over a paged K/V has no
// backend (the CPU reads no page table; Metal reads paged K/V only without a row list), so a context's kv_rows probe
// must learn that before it reserves. ggml_backend_sched_unsupported_node names that node, and passes the same
// attention over the K/V in place and the paged K/V without a row list.
bool placement_known_before_split(ggml_backend_t backend, ggml_backend_dev_t dev) {
    const int64_t d = 128, h_kv = 2, h_q = 2, n_kv = 256, n_q = 1, n_list = 128;
    paged_kv k(backend, GGML_TYPE_F16, d, h_kv, n_kv, 1, 64);
    paged_kv v(backend, GGML_TYPE_F16, d, h_kv, n_kv, 1, 64);
    if (!k.ok || !v.ok) {
        std::printf("placement: unsupported on %s\n", ggml_backend_dev_name(dev));
        return true;
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t backends[] = { backend, cpu };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    auto unplaced = [&](bool paged, bool listed) {
        ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * kr = paged ? k.root : k.flat;
        ggml_tensor * vr = paged ? v.root : v.flat;
        const int64_t n_attend = listed ? n_list : n_kv;
        ggml_tensor * kk = ggml_view_4d(ctx, kr, d, h_kv, n_kv, 1, kr->nb[1], kr->nb[2], kr->nb[3], 0);
        ggml_tensor * vv = ggml_view_4d(ctx, vr, d, h_kv, n_kv, 1, vr->nb[1], vr->nb[2], vr->nb[3], 0);
        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, h_q, n_q, 1);
        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_attend, n_q, 1, 1);
        ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
        ggml_tensor * kp = ggml_permute(ctx, kk, 0, 2, 1, 3);
        ggml_tensor * vp = ggml_permute(ctx, vv, 0, 2, 1, 3);
        ggml_tensor * o  = listed
            ? ggml_flash_attn_ext_rows(ctx, qp, kp, vp, mask, ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_list, 1), 0.1f, 0.0f, 0.0f)
            : ggml_flash_attn_ext(ctx, qp, kp, vp, mask, 0.1f, 0.0f, 0.0f);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, o);
        const ggml_tensor * found = ggml_backend_sched_unsupported_node(sched, gf);
        const int placed = found == nullptr ? 0 : found == o ? 1 : 2;
        const bool device_reads = ggml_backend_supports_op(backend, o) || ggml_backend_supports_op(cpu, o);
        ggml_free(ctx);
        return std::pair<int, bool> { placed, device_reads };
    };
    // a backend that reads a row list through a page table (CUDA, fattn.cu) places it; Metal does not, and says so
    const std::pair<int, bool> paged = unplaced(true, true);
    const int  paged_listed      = paged.first;
    const bool paged_listed_read = paged.second;
    const int flat_listed = unplaced(false, true).first;
    const int paged_plain = unplaced(true, false).first;
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    const bool metal = std::strncmp(ggml_backend_dev_name(dev), "MTL", 3) == 0;
    const bool ok = paged_listed == (paged_listed_read ? 0 : 1) && !(metal && paged_listed_read) && flat_listed == 0 && paged_plain == 0;
    std::printf("placement on %s: %s, row list over paged K/V %s, over K/V in place %s, paged without a list %s\n",
                ggml_backend_dev_name(dev), ok ? "known before split" : "FAILED",
                paged_listed == 1 ? "named" : paged_listed_read ? "placed (read through the table)" : "MISSED", flat_listed == 0 ? "placed" : "WRONGLY NAMED",
                paged_plain == 0 ? "placed" : "WRONGLY NAMED");
    return ok;
}

} // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (dev == nullptr) {
        std::printf("unsupported: no GPU device\n");
        return 0;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    // the root (two pages), the table, and a separate buffer holding one page of other rows
    ggml_init_params params = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx_data = ggml_init(params);
    ggml_tensor * root  = ggml_new_tensor_3d(ctx_data, GGML_TYPE_F32, n_cols, n_rows, n_page);
    ggml_tensor * table = ggml_new_tensor_1d(ctx_data, GGML_TYPE_I64, n_page);
    ggml_backend_buffer_t buf_root = ggml_backend_alloc_ctx_tensors(ctx_data, backend);

    ggml_context * ctx_mind = ggml_init(params);
    ggml_tensor * mind = ggml_new_tensor_2d(ctx_mind, GGML_TYPE_F32, n_cols, n_rows);
    ggml_backend_buffer_t buf_mind = ggml_backend_alloc_ctx_tensors(ctx_mind, backend);

    std::vector<float> host(n_cols * n_rows * n_page);
    for (int64_t p = 0; p < n_page; ++p) {
        for (int64_t r = 0; r < n_rows; ++r) {
            for (int64_t c = 0; c < n_cols; ++c) {
                host[(p * n_rows + r) * n_cols + c] = value((int) p, r, c); // own pages: sources 0 and 1
            }
        }
    }
    ggml_backend_tensor_set(root, host.data(), 0, ggml_nbytes(root));
    std::vector<float> theirs(n_cols * n_rows);
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t c = 0; c < n_cols; ++c) {
            theirs[r * n_cols + c] = value(7, r, c); // the mind's rows: source 7
        }
    }
    ggml_backend_tensor_set(mind, theirs.data(), 0, ggml_nbytes(mind));

    const uint64_t page_bytes = root->nb[2];
    int64_t own[n_page];
    int64_t hers = 0;
    const size_t root_off = (const char *) root->data - (const char *) ggml_backend_buffer_get_base(buf_root);
    const size_t mind_off = (const char *) mind->data - (const char *) ggml_backend_buffer_get_base(buf_mind);
    for (int64_t p = 0; p < n_page; ++p) {
        if (!ggml_backend_page_offset(table, buf_root, root_off + p * page_bytes, &own[p])) {
            std::printf("unsupported: %s cannot address a page table\n", ggml_backend_dev_name(dev));
            return 0;
        }
    }
    if (!ggml_backend_page_offset(table, buf_mind, mind_off, &hers)) {
        std::printf("unsupported: %s cannot address another buffer's pages\n", ggml_backend_dev_name(dev));
        return 0;
    }
    ggml_set_pages(root, table, page_bytes);

    // rows across both pages of a 2D view of the root: page 0 rows 0 and 5, page 1 rows 1 and 15
    const int32_t idx[] = { 0, (int32_t) n_rows + 1, 5, (int32_t) (2 * n_rows - 1) };
    const int64_t n_idx = 4;

    auto gather = [&](const int64_t * entries) {
        gathered g;
        ggml_backend_tensor_set(table, entries, 0, sizeof(int64_t) * n_page); // the swap: one entry
        ggml_init_params gp = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * rows = ggml_view_2d(ctx, root, n_cols, n_rows * n_page, root->nb[1], 0);
        ggml_tensor * ids  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_idx);
        ggml_tensor * out  = ggml_get_rows(ctx, rows, ids);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t own_buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (own_buf != nullptr && ggml_backend_supports_op(backend, out)) {
            ggml_backend_tensor_set(ids, idx, 0, sizeof(idx));
            if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
                g.out.resize(n_cols * n_idx);
                ggml_backend_tensor_get(out, g.out.data(), 0, ggml_nbytes(out));
                g.ok = true;
            }
        }
        if (own_buf != nullptr) {
            ggml_backend_buffer_free(own_buf);
        }
        ggml_free(ctx);
        return g;
    };

    auto expect = [&](int page1_source) {
        std::vector<float> e(n_cols * n_idx);
        for (int64_t i = 0; i < n_idx; ++i) {
            const int64_t page = idx[i] / n_rows;
            const int64_t row  = idx[i] % n_rows;
            const int source   = page == 0 ? 0 : page1_source;
            for (int64_t c = 0; c < n_cols; ++c) {
                e[i * n_cols + c] = value(source, row, c);
            }
        }
        return e;
    };

    const int64_t identity[n_page] = { own[0], own[1] };
    const int64_t swapped [n_page] = { own[0], hers };
    const gathered a = gather(identity);
    const gathered b = gather(swapped);
    const gathered c = gather(identity);
    if (!a.ok || !b.ok || !c.ok) {
        std::printf("could not run: %s did not compute the paged gather\n", ggml_backend_dev_name(dev));
        return 2;
    }
    const bool in_place = a.out == expect(1);
    const bool follows  = b.out == expect(7);
    const bool restored = c.out == expect(1);
    std::printf("%s: %s, identity table %s, page 1 -> another buffer %s, back %s\n",
                in_place && follows && restored ? "paged" : "FAILED", ggml_backend_dev_name(dev),
                in_place ? "reads in place" : "WRONG", follows ? "reads it" : "WRONG", restored ? "reads in place" : "WRONG");

    ggml_backend_buffer_free(buf_mind);
    ggml_backend_buffer_free(buf_root);
    ggml_free(ctx_mind);
    ggml_free(ctx_data);

    bool ok = in_place && follows && restored;
    // a page per stream (the swap), and pages of a few rows (a mind's storage page by page)
    for (int64_t page_rows : { 16, 4 }) {
        ok = set_rows_through_pages(backend, dev, false, page_rows) && ok;
        ok = set_rows_through_pages(backend, dev, true, page_rows) && ok;
    }
    // a page per stream, and pages of the widest tile the attention kernels read (64 rows)
    for (int64_t page_rows : { 256, 64 }) {
        for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 }) {
            for (int64_t n_q : { 3, 64 }) {
                ok = attention_through_pages(backend, dev, t, n_q, page_rows) && ok;
            }
        }
    }
    // the gradients read her K/V through its pages too (a lesson learned on a mind whose K/V is paged)
    for (int64_t page_rows : { 128, 64 }) {
        for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_Q4_0 }) {
            ok = attention_back_through_pages(backend, dev, t, page_rows) && ok;
        }
    }
    ok = placement_known_before_split(backend, dev) && ok;
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
