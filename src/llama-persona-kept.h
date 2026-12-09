// Continuum fork (UNIFIED-PAGING.md, "Extents inside the incumbent allocation"): which rows a stream still holds of
// each mind's stored rows, so a move copies only the rows outside them. Minds bound in turn to one stream overwrite
// only the rows the other used: Kimi's 2.2 GB over Sahar's 8.6 GB leaves Sahar's rows past Kimi's in place.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

struct llama_persona_kept {
    // the stream's rows [lo, hi) equal rows [lo, hi) of the stored rows named `rows_id` (llama_kv_stream_blocks): a
    // generation, so rows rewritten anywhere end the claim
    struct range {
        uint64_t rows_id = 0;
        uint32_t lo      = 0;
        uint32_t hi      = 0;
    };

    std::vector<range> ranges; // at most one per rows_id

    // the rows of `rows_id` the stream holds (empty: none)
    range of(uint64_t rows_id) const {
        for (const auto & r : ranges) {
            if (rows_id != 0 && r.rows_id == rows_id) {
                return r;
            }
        }
        return {};
    }

    // rows [first, last] of the stream were written: each range keeps the larger side it still holds untouched
    void written(uint32_t first, uint32_t last) {
        for (auto & r : ranges) {
            if (last < r.lo || first >= r.hi) {
                continue;
            }
            const uint32_t left  = first > r.lo ? first - r.lo : 0;
            const uint32_t right = last + 1 < r.hi ? r.hi - (last + 1) : 0;
            if (left >= right) {
                r.hi = r.lo + left;
            } else {
                r.lo = last + 1;
            }
        }
        drop_empty();
    }

    // the cells one write took, in any order: each contiguous run cuts only itself, so a batch that fills one hole
    // below her end and appends past it never cuts the rows between them (a [min, max] cut copied them all again)
    void written(std::vector<uint32_t> cells) {
        std::sort(cells.begin(), cells.end());
        size_t run = 0;
        for (size_t i = 1; i <= cells.size(); ++i) {
            if (i == cells.size() || cells[i] > cells[i - 1] + 1) {
                written(cells[run], cells[i - 1]);
                run = i;
            }
        }
    }

    // the stream now holds her stored rows [0, n) exactly (her load, or her save): it overwrote whatever else was there
    void hold(uint64_t rows_id, uint32_t n) {
        forget(rows_id);
        if (n == 0) {
            return;
        }
        written(0, n - 1);
        ranges.push_back({ rows_id, 0, n });
    }

    void forget(uint64_t rows_id) {
        ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [&](const range & r) { return r.rows_id == rows_id; }), ranges.end());
    }

    void clear() {
        ranges.clear();
    }

private:
    void drop_empty() {
        ranges.erase(std::remove_if(ranges.begin(), ranges.end(), [](const range & r) { return r.lo >= r.hi; }), ranges.end());
    }
};
