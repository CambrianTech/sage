#pragma once

// Continuum fork (UNIFIED-PAGING.md, "the stream's K/V is address space, committed on touch"): a memory's tensors laid
// out in a reserved range of their device (ggml-backend-reserve.h), and the rows of a tensor committed before work
// touches them. A mind's window is her address space; only the rows she has written hold device memory. A backend
// without the reserve interface allocates whole as always, and every call here answers as a whole buffer would.
// Kept in its own files so upstream's memories merge without touching it.

#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>

struct ggml_context;
struct ggml_tensor;

namespace llama_reserve {

// The tensors of `ctx` laid out in one reserved range of `buft` with nothing committed (nullptr: the backend has no
// reserve interface, or refused the range; the caller allocates whole). Nothing is cleared: committed memory is zero.
ggml_backend_buffer_t alloc(ggml_context * ctx, ggml_backend_buffer_type_t buft);

// Whether `buffer` is a reserved range (only part of it may be committed).
bool reserved(ggml_backend_buffer_t buffer);

// Commit the first `rows` rows (dimension 1) of `t` in the buffer it points into now, and every row of a dimension 2
// slice when it has several. False: the device has no room for them (nothing of what was missing is committed). True
// at once for a tensor whose buffer is not reserved.
bool commit_rows(const ggml_tensor * t, int64_t rows);

// Release the device memory under the rows of `t` from `keep` on (whole granules only); returns the bytes released.
// Its contents past `keep` are gone. No queued work may still read them.
size_t release_rows(const ggml_tensor * t, int64_t keep);

// The bytes of its device's memory `buffer` holds: what is committed of a reserved range, otherwise its size.
size_t held(ggml_backend_buffer_t buffer);

} // namespace llama_reserve
