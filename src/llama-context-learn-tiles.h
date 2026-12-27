#pragma once

// Continuum: a live reply's tiled walk (llama-context-learn-tiles.cpp), shared with what keeps it over a stop
// (llama-context-learn-keep.cpp). Private to the fork's sources.

#include "llama-opt-walk.h"

#include "llama-batch.h"
#include "llama-impl.h"

#include <algorithm>
#include <cstdint>
#include <vector>

struct llama_context::opt_tiles {
    // the whole sequence by position: [0, prefix) is the served prefix, already in the cache and never read
    std::vector<llama_token> tokens, labels;
    llama_batch batch;
    opt_walk walk;
    uint32_t tile;
    size_t run = 0;        // the run being walked
    size_t chunk = 0;      // the next chunk of its phase
    bool before = true;    // the context before the run is not yet decoded
    bool reverse = false;  // the run's forward is done
    uint32_t served = 0;   // the cache holds [0, served) as served
    size_t stride = 1;
    std::vector<std::vector<uint8_t>> snaps;
    // EVERY UNIT IS ONE TILE OF WORK (Codex on c6d40d7917; Joel: "everyone comply"). A span the walk must decode
    // (the context before a run, a reverse replay from its stride checkpoint, a run restored under her stable set)
    // is pending here and decoded one tile per unit, so no unit holds the Core longer than the tile it was sized by.
    uint32_t span_at = 0, span_to = 0;
    bool span_shadow = false;
    bool rewound = false;  // the reverse unit's checkpoint is set back; its replay (if any) is the pending span
    // THE REVERSE UNIT'S WIDTH (llama_opt_learn_widest): the reverse trains last row first, so a tile's tail can be one
    // unit and what is left of it the next, and the gradient is exact whatever the cuts. The plan, the forward and its
    // checkpoints stay the tile's.
    uint32_t widest = 0;   // the most rows the next one trains; 0: a whole tile
    uint32_t rows = 0;     // the rows of the one rewound for
    uint32_t cut = 0;      // the rows of tile `chunk - 1` already trained, from its end
    // A KEPT WALK RESUMED (llama-context-learn-keep.cpp): the reverse frontier a stop kept, and the K/V and state
    // gradient at it. Until the replayed forward reaches that frontier the kept walk is the authority; then the
    // accumulator adopts it and the reverse goes on from there.
    struct kept_frontier {
        bool pending = false;     // the replayed forward has not reached the frontier
        bool stands = false;      // no tile trained since the resume: the kept walk is still the whole of it
        size_t chunk = 0;         // tiles [chunk, j1) of the run were trained before the stop
        uint32_t cut = 0;         // and this many of the rows of the tile before them, from its end
        uint32_t base = 0;
        bool state_ready = false;
        std::vector<uint8_t> acc; // empty: the run's reverse had not begun
    } kept;
    // where the run's forward ends: the kept frontier while one is pending (no tile past it is read again)
    size_t forward_end(const llama_walk_run & run) const { return kept.pending ? kept.chunk : run.j1; }

    opt_tiles(llama_context & lctx, const opt_live_reply & s, uint32_t tile)
        : tokens(make(s, /*labels =*/ false)), labels(make(s, /*labels =*/ true)),
          batch(llama_batch_init_impl((int32_t) tile, 0, 1)),
          walk(lctx, /*dataset =*/ nullptr, s.result, tokens, labels, batch, /*callback =*/ nullptr, /*train =*/ true,
               0, 0, ggml_time_us(), (uint32_t) tokens.size(), tile, s.seq),
          tile(tile), served((uint32_t) s.prefix) {}

    ~opt_tiles() { llama_batch_free_impl(batch); }

    static std::vector<llama_token> make(const opt_live_reply & s, bool labels) {
        std::vector<llama_token> by_pos((size_t) s.prefix + (size_t) s.n_train, labels ? -1 : 0);
        const auto & from = labels ? s.labels : s.tokens;
        std::copy(from.begin(), from.begin() + s.n_train, by_pos.begin() + s.prefix);
        return by_pos;
    }
};
