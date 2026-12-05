#pragma once

// Continuum fork: one mind's routing as she lived it (llama-lived-routing.h), as a value she owns. The engine's table
// holds it per sequence only while she is bound there; saving her out moves it into her persona, binding her moves it
// back (a vector move, no copy), and her record carries it across a restart (llama-persona-file.cpp). Before this the
// table belonged to the sequence, so the Core's one stream held whichever mind had decoded last: a switch let the next
// mind overwrite her rows, a restart lost them, and every lesson after one was refused for positions "its serving
// never routed" (the M5, 2026-12-05: no learning step since the restart).

#include <cstdint>
#include <vector>

struct llama_routing_rows {
    std::vector<uint8_t> ids;   // [position][layer][n_used] expert ids
    std::vector<uint8_t> lived; // [position][layer]: 1 where serving routed that layer there

    size_t bytes() const { return ids.capacity() + lived.capacity(); }
};
