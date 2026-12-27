// Continuum fork (IN-PROCESS-LEARNING.md, "A lesson borrows her head", slice 1): where each sequence has its own stream,
// a stream takes another's rows below a head by copy. The donor's cells below the head, in position order, land in
// the taker's cells from 0, each physical run of them one device copy (llama_persona_copier::copy_run), and the taker's
// cells are published only after every copy was accepted. So the taker stands at the head having decoded nothing, the
// donor is read and never written, and nothing of the donor is held afterwards: her later cut cannot reach a copy.
// A page is 65,536 rows at our window, so most heads lie inside one page and a copy is all that can serve them; whole
// pages below a head read where they lie is the next slice, an optimization of this one.
//
// Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"

#include <new>
#include <numeric>

// Everything the commit needs, decided and allocated here: the donor's rows and the cells they land in.
llama_persona_move llama_kv_cache::persona_check_share_streams(llama_seq_id donor, llama_seq_id her, llama_pos head, llama_kv_share_rows & rows, bool by_reference) const {
    if (persona_copier == nullptr) {
        return llama_persona_move::unsupported; // no owner of row copies on this context
    }
    if (v_trans) {
        return llama_persona_move::transposed_v; // a row of V is not one run of bytes
    }
    const uint32_t from = seq_to_stream[donor];
    const uint32_t to   = seq_to_stream[her];
    if (from == to) {
        return llama_persona_move::no_such_stream;
    }
    if (v_cells[to].get_used() != 0) {
        return llama_persona_move::stream_not_empty; // her rows land from cell 0 of a stream that holds nothing
    }
    if (persona_paged() && (persona_viewed[from]->borrow.pages != 0 || persona_viewed[to]->borrow.pages != 0)) {
        return llama_persona_move::lent; // a borrower's rows are not all in its own storage: it is no donor, nor taken into again
    }
    const auto & cells = v_cells[from];
    try {
        for (const auto & [pos, cell] : cells.seq_pos_get(donor)) {
            if (pos > head) {
                break;
            }
            rows.src.push_back(cell);
        }
        if (rows.src.empty()) {
            return llama_persona_move::checkpoint_ahead; // the donor holds no row at or below the head
        }
        rows.dst.resize(rows.src.size());
        std::iota(rows.dst.begin(), rows.dst.end(), 0u);
        // whole pages the donor holds in the cells they land in are read where they lie; the rest is copied
        rows.borrow = by_reference ? persona_borrowable(from, to, rows.src) : 0;
        rows.lent.wraps.reserve(size_t(rows.borrow) * 2 * layers.size());
        rows.lent.base.reserve(2 * layers.size());
        for (uint32_t first = rows.borrow * persona_page_rows(), n = (uint32_t) rows.src.size(); first < n;) {
            uint32_t count = 1;
            while (first + count < n && rows.src[first + count] == rows.src[first] + count) {
                ++count;
            }
            rows.runs.push_back({ rows.src[first], rows.dst[first], count });
            first += count;
        }
        rows.cells = cells.gather(rows.src, donor);
    } catch (const std::bad_alloc &) {
        return llama_persona_move::out_of_memory;
    }
    return llama_persona_move::done;
}

namespace {
int refuse_copy_in = 0; // a test's fault (persona_share_refuse_copy): counts down to the copy that is refused
}

void llama_kv_cache::persona_share_refuse_copy(int nth) {
    refuse_copy_in = nth;
}

// The copies alone. False: the device refused one; no cell of hers was touched, so her stream holds no row of the head
// (bytes already copied lie under empty cells, which every step masks) and the share can be asked again.
bool llama_kv_cache::persona_copy_share_streams(llama_seq_id donor, llama_seq_id her, llama_kv_share_rows & rows, llama_persona_pending & pending) {
    const uint32_t from = seq_to_stream[donor];
    const uint32_t to   = seq_to_stream[her];
    if (rows.borrow > 0 && ((refuse_copy_in > 0 && --refuse_copy_in == 0) || !persona_wrap_borrow(from, to, rows))) {
        rows.lent = {}; // the device would not wrap a page of the donor's: nothing of hers was touched
        return false;
    }
    if (persona_paged()) {
        const size_t n = rows.src.size();
        persona_reach(*persona_viewed[to], rows.borrow, uint32_t((n + persona_pages.rows - 1) / persona_pages.rows)); // the pages her copied rows land in
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [src, dst] : { std::pair { persona_stream_k(i, from), persona_stream_k(i, to) },
                                 std::pair { persona_stream_v(i, from), persona_stream_v(i, to) } }) {
            if (src == nullptr) {
                continue;
            }
            for (const auto & run : rows.runs) {
                if ((refuse_copy_in > 0 && --refuse_copy_in == 0) || !persona_copier->copy_run(src, dst, run.src, run.dst, run.count, pending)) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Her cells, once every copy of the move was accepted (in every cache of her memory).
void llama_kv_cache::persona_publish_share_streams(llama_seq_id her, llama_kv_share_rows & rows) {
    const uint32_t to = seq_to_stream[her];
    if (rows.borrow > 0) {
        persona_publish_borrow(to, rows);
    }
    v_cells[to].scatter(rows.dst, rows.cells, her);
    persona_rewritten(to); // her stream's rows are no longer what it was last loaded from
}
