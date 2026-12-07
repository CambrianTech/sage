#pragma once

// Continuum fork (UNIFIED-PAGING.md, "the stream's K/V is address space, committed on touch"): a buffer whose address
// range is reserved whole while its physical memory is committed only where it is used, like an OS's virtual memory.
// A mind's window is her address space; memory decides which of her rows are resident. A backend offers this through
// its registry's proc address "ggml_backend_reserve"; a backend without it returns NULL, and its buffers are committed
// whole at allocation as always.
//
// Reading or writing an uncommitted range is a device fault: whoever views a reserved buffer commits a range before any
// work touches it. Newly committed memory reads as zero, as a cleared buffer does.

#include "ggml-backend.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_backend_reserve_i {
    // A buffer of `size` bytes of address space on `buft`'s device with nothing committed (NULL: refused, as when the
    // address space cannot be reserved or `buft` is not a plain device buffer type of this backend).
    ggml_backend_buffer_t (*reserve)(ggml_backend_buffer_type_t buft, size_t size);
    // Commit every byte of [offset, offset + size) not yet committed, zeroed. False when the device has no room: what
    // was committed before the call stays committed, and nothing of the range is. A buffer allocated whole answers true.
    bool (*commit)(ggml_backend_buffer_t buffer, size_t offset, size_t size);
    // Release the physical memory under [offset, offset + size), whole granules only (a granule partly outside stays);
    // returns the bytes released. The range's contents are gone: a later commit reads zero.
    size_t (*decommit)(ggml_backend_buffer_t buffer, size_t offset, size_t size);
    // The bytes committed now: what the buffer holds of its device's memory (a buffer allocated whole: its size).
    size_t (*committed)(ggml_backend_buffer_t buffer);
};

#define GGML_BACKEND_RESERVE_PROC "ggml_backend_reserve"

#ifdef __cplusplus
}
#endif
