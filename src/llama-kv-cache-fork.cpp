// Continuum fork (IN-PROCESS-LEARNING.md, "One fork verb, three callers"; UNIFIED-PAGING.md, "Paged K/V below every
// model"): a stream that takes another's head reads the donor's whole pages below it where they lie. A stream is a
// page table over a storage, so a borrowed page is one table entry placed at the lender's memory through a wrapper the
// borrower owns: no byte moves and nothing of the lender's is rebound. Only pages the donor holds in the very cells
// they land in are borrowed (cell j of both is one position); the page the head lies in, and any page the donor
// holds out of order, is copied as before (llama-kv-cache-share-streams.cpp).
//
// What keeps it true. The borrower never writes a borrowed page: it holds those cells, and a cut of its own that
// reaches them is refused, as a recurrent memory refuses a partial cut; emptying it lets the borrow go. The lender
// keeps every row below the longest borrow as it is: a cut of hers that reaches them is refused by name (`lent`),
// so the owner above ends the borrower first (the chapter's rule 3). A borrower is no donor and is not written to a
// record: its rows are not all in its own storage. The lender's memory outlives its borrowers; that is its owner's
// to keep, and a lender destroyed with borrowers stops the process here instead of leaving them reading freed pages.
//
// The sparse-attention indexer's keys are never borrowed: a regroup writes a pool's key into its last member's row,
// which on a borrowed page would be a write into the lender's.
//
// Kept beside llama-kv-cache.cpp so upstream's cache merges without touching it.
#include "llama-kv-cache.h"

#include "llama-io.h"

#include <algorithm>

uint32_t llama_kv_storage::lent_end() const {
    uint32_t end = 0;
    for (const llama_kv_storage * borrower : borrowers) {
        end = std::max(end, borrower->borrow.pages);
    }
    return end;
}

void llama_kv_storage::release_borrow() {
    if (borrow.from == nullptr) {
        return;
    }
    auto & theirs = borrow.from->borrowers;
    theirs.erase(std::find(theirs.begin(), theirs.end(), this));
    borrow = {};
}

// How many whole pages of the donor's rows below a head stream `to` may read in place: the leading pages every row of
// which the donor holds in the cell it lands in, where both storages are read by the device a page at a time.
uint32_t llama_kv_cache::persona_borrowable(uint32_t from, uint32_t to, const std::vector<uint32_t> & src) const {
    if (!persona_paged()) {
        return 0;
    }
    const llama_kv_storage & theirs = *persona_viewed[from];
    const llama_kv_storage & hers   = *persona_viewed[to];
    if (theirs.dev == nullptr || theirs.dev != hers.dev) {
        return 0;
    }
    const uint32_t rows = persona_pages.rows;
    uint32_t pages = 0;
    for (size_t j = 0; j < src.size(); ++j) {
        if (src[j] != j) {
            break;
        }
        if ((j + 1) % rows == 0) {
            ++pages;
        }
    }
    // every borrowed page is one the donor's device already reads: a page it never reached holds no row of hers
    for (uint32_t p = 0; p < pages; ++p) {
        if (theirs.pages.empty() || theirs.page_bytes(p) == 0) {
            return p;
        }
    }
    return pages;
}

// Her wrappers over the donor's pages, all of them or none; nothing of her storage or her table changes here.
bool llama_kv_cache::persona_wrap_borrow(uint32_t from, uint32_t to, llama_kv_share_rows & rows) {
    llama_kv_storage & theirs = *persona_viewed[from];
    const llama_kv_storage & hers = *persona_viewed[to];
    rows.lent.from  = &theirs;
    rows.lent.pages = rows.borrow;
    for (size_t i = 0; i < layers.size(); ++i) {
        for (auto [root, lender] : { std::pair { layers[i].k, theirs.k[i] }, std::pair { layers[i].v, theirs.v[i] } }) {
            rows.lent.base.push_back(root == nullptr ? nullptr : static_cast<const char *>(lender->data));
            const size_t bytes = root == nullptr ? 0 : size_t(persona_pages.rows) * lender->nb[1];
            for (uint32_t p = 0; p < rows.borrow; ++p) {
                if (root == nullptr) {
                    rows.lent.wraps.emplace_back(nullptr);
                    continue;
                }
                char * memory = static_cast<char *>(lender->data) + size_t(p) * bytes;
                rows.lent.wraps.emplace_back(ggml_backend_dev_buffer_from_host_ptr(hers.dev, memory, bytes, bytes));
                if (rows.lent.wraps.back() == nullptr) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Her borrow, once every copy of the share was accepted: her entries for those pages are placed at the donor's memory.
void llama_kv_cache::persona_publish_borrow(uint32_t to, llama_kv_share_rows & rows) {
    llama_kv_storage & hers = *persona_viewed[to];
    hers.borrow = std::move(rows.lent);
    hers.borrow.from->borrowers.push_back(&hers);
    persona_point_pages(to, hers);
}

namespace {
// the last position in pages `[0, pages)` of a stream's cells, or -1 where it holds none there
llama_pos last_pos_below(const llama_kv_cells & cells, uint32_t pages, uint32_t rows) {
    for (uint32_t j = std::min(pages * rows, cells.size()); j > 0; --j) {
        if (!cells.is_empty(j - 1)) {
            return cells.pos_get(j - 1);
        }
    }
    return -1;
}
} // namespace

bool llama_kv_cache::persona_cut_reaches_lent(llama_seq_id seq_id, llama_pos p0) const {
    if (!persona_paged()) {
        return false;
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (seq_id >= 0 && seq_to_stream[seq_id] != s) {
            continue;
        }
        const llama_kv_storage * storage = persona_viewed[s];
        const uint32_t pages = storage == nullptr ? 0 : std::max(storage->lent_end(), storage->borrow.pages);
        if (pages != 0 && p0 <= last_pos_below(v_cells[s], pages, persona_pages.rows)) {
            return true;
        }
    }
    return false;
}

bool llama_kv_cache::persona_cut_refused(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!persona_paged()) {
        return false;
    }
    const bool whole = p0 <= 0 && p1 < 0;
    // decided for every stream before any borrow is let go: a refused cut changes nothing
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (seq_id >= 0 && seq_to_stream[seq_id] != s) {
            continue;
        }
        const llama_kv_storage * storage = persona_viewed[s];
        if (storage == nullptr) {
            continue;
        }
        const bool emptied = whole && storage->borrowers.empty(); // a borrower emptied lets go; a lender is never emptied
        if (!emptied && persona_cut_reaches_lent(seq_id >= 0 ? seq_id : -1, std::max(p0, 0)) ) {
            return true;
        }
    }
    for (uint32_t s = 0; s < n_stream; ++s) {
        if (seq_id >= 0 && seq_to_stream[seq_id] != s) {
            continue;
        }
        llama_kv_storage * storage = persona_viewed[s];
        if (whole && storage != nullptr && storage->borrow.from != nullptr) {
            storage->release_borrow();
            persona_point_pages(s, *storage); // her entries read her own storage again
        }
    }
    return false;
}

void llama_kv_cache::persona_release_borrows() {
    for (llama_kv_storage * storage : persona_viewed) {
        if (storage != nullptr) {
            storage->release_borrow();
        }
    }
}

void llama_kv_cache::persona_write_rows(llama_io_write_i & io, ggml_tensor * own, size_t layer, bool is_v, uint32_t strm, uint32_t first, uint32_t last, size_t row_bytes) const {
    const llama_kv_storage * storage = persona_paged() ? persona_viewed[strm] : nullptr;
    const uint32_t below = storage == nullptr ? 0 : std::min(last, storage->borrow.pages * persona_pages.rows);
    if (first < below) {
        const llama_kv_storage & lender = *storage->borrow.from;
        io.write_tensor(is_v ? lender.v[layer] : lender.k[layer], size_t(first) * row_bytes, size_t(below - first) * row_bytes);
        first = below;
    }
    if (first < last) {
        io.write_tensor(own, size_t(first) * row_bytes, size_t(last - first) * row_bytes);
    }
}

uint32_t llama_kv_cache::persona_borrowed_pages(llama_seq_id seq_id) const {
    const llama_kv_storage * storage = persona_paged() ? persona_viewed[seq_to_stream[seq_id]] : nullptr;
    return storage == nullptr ? 0 : storage->borrow.pages;
}
