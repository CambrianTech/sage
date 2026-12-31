// Continuum: embedding rows that live on the device, written there by an encoder and read there by decodes.
//
// An image's rows used to leave the projector's device for a host vector, be copied again as each batch was split, and
// be uploaded into the mind's graph: three copies of a few megabytes and two waits, on a path whose two ends sit on the
// same device. Here the projector's graph ends by writing them into this buffer and a mind's graph gathers its step's
// rows from it, so no float crosses to the host at any image size.
//
// Vision is the first writer; nothing here knows of images. The caller owns the rows for life and decides which memory
// they are charged to. A context only reads: it counts as one reader from its first step on them until its owner
// releases them, and rows with a reader left are not freed.
#pragma once

#include "llama.h"

#include "ggml-cpp.h"

#include <atomic>
#include <cstdint>
#include <unordered_map>

struct llama_device_rows {
    const uint64_t          id;               // never given twice in a process, as an address is: what a kept graph reads
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor *           tensor = nullptr; // F32 [n_embd, n_rows]
    std::atomic<uint32_t>   readers { 0 };    // contexts that may still have a step reading them
};

// The rows one context reads: those of the decode running now, and the last generation of work (llama-device-fences.h)
// that read each. Used on the context's own thread only.
class llama_device_rows_reads {
public:
    llama_device_rows_reads() = default;
    ~llama_device_rows_reads(); // its context synchronized first: nothing of it reads any more
    llama_device_rows_reads(const llama_device_rows_reads &) = delete;
    llama_device_rows_reads & operator=(const llama_device_rows_reads &) = delete;

    void begin(llama_device_rows * rows);
    void end(uint64_t newest); // the decode returned, its newest submitted generation is `newest`

    // Let go of `rows` if the last work here that read them is at or below `landed`. False: it is still in flight.
    bool release(llama_device_rows * rows, uint64_t landed);

    ggml_tensor * now() const { return current == nullptr ? nullptr : current->tensor; }
    uint64_t      id()  const { return current == nullptr ? 0 : current->id; } // 0: no device rows

private:
    llama_device_rows *                               current = nullptr;
    std::unordered_map<llama_device_rows *, uint64_t> last;
};
