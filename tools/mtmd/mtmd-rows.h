// Continuum: a projector's graph ends in device rows (src/llama-device-rows.h) and nothing of it is read back.
#pragma once

#include "ggml-cpp.h"
#include "llama.h"

#include <cstdint>

// Where an encode's output goes: `n` rows of `rows`, from row `at` on.
struct mtmd_rows_sink {
    llama_device_rows * rows = nullptr;
    int64_t             at   = 0;
    int64_t             n    = 0;
};

// The two nodes that write a built graph's output into its sink. They live here, not in the graph's own metadata, so
// this must outlive the graph's compute.
class mtmd_rows_tail {
public:
    // Append them to `gf`, whose last node is its output [n_embd, tokens, ...]. False, appending nothing: that is not the
    // sink's `n` rows of its width, or they do not fit it.
    bool append(ggml_cgraph * gf, const mtmd_rows_sink & sink);

private:
    ggml_context_ptr ctx;
};
