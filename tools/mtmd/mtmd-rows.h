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

// What takes a built graph's output into its sink, wherever the sink's memory is. The nodes live here, not in the
// graph's own metadata, so this must outlive the graph's compute.
class mtmd_rows_tail {
public:
    // `gf`'s last node is its output [n_embd, tokens, ...], computed on `backend`. Where that backend writes the sink's
    // memory the graph itself writes it; otherwise the output is kept for `deliver`. False, changing nothing: that is
    // not the sink's `n` rows of its width, or they do not fit it.
    bool append(ggml_cgraph * gf, const mtmd_rows_sink & sink, ggml_backend_t backend);

    // After the graph's compute: a sink on another device is written now, device to device or through host memory.
    void deliver();

private:
    ggml_context_ptr ctx;
    ggml_tensor * from = nullptr; // kept only for a sink the graph's backend does not write
    ggml_tensor * into = nullptr;
};
