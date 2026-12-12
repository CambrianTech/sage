// Continuum fork (paged tensors, docs/continuum/ENHANCEMENTS.md): a tensor whose pages live in other buffers is read
// through its page table exactly as if the pages were in place, and a swap is one table entry. Model-free, seconds.
//
// A root tensor of two pages lives in one device buffer; a second buffer (a mind's storage) holds other rows. Rows are
// gathered across both pages of a view of the root: with an identity table they come from the root's own pages, and
// with page 1's entry pointed at the second buffer they come from there, byte for byte; pointing it back restores the
// first answer. A backend that cannot address another buffer's pages reports `unsupported`.
//
// what this catches: an op that reads a paged source at its contiguous address (a swap that does not reach the
// kernel), a page offset in the wrong address space (host deltas on Metal), or a row read across a page boundary.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstring>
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
        if (!ggml_backend_page_offset(root, buf_root, root_off + p * page_bytes, &own[p])) {
            std::printf("unsupported: %s cannot address a page table\n", ggml_backend_dev_name(dev));
            return 0;
        }
    }
    if (!ggml_backend_page_offset(root, buf_mind, mind_off, &hers)) {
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
    ggml_backend_free(backend);
    return in_place && follows && restored ? 0 : 1;
}
