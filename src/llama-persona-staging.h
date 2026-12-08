#pragma once

// Continuum fork (UNIFIED-PAGING.md, the Dedicated adapter's `Staged` tier): the one pinned staging ring a discrete
// device's mind moves go through. Her rows stay ordinary host memory (per-mind pinned rows starved the 5090's host, see
// llama_persona_copier::build); the ring is the only pinned memory, one buffer the core claimed on the memory authority
// before handing its size here, cut into slots.
// - OUT (a save): a slot is filled on the device's own queue behind her last step, and a host worker copies it into her
//   rows once it landed; the slot is free again only after that host copy. The lane only queues: it waits only when every
//   slot is still draining.
// - IN (a load): the lane copies her rows into a slot and queues the slot's copy to the device at once, so the copy is
//   on the device's queue before any decode the lane submits after it (a worker posting it later could be passed by
//   that decode, Codex). The slot is free again when the device read it.
// What waits on what is kept per mind in her llama_persona_pending: a settle, and a load that reads rows a save of hers
// is still draining into, wait for the host copies as well as the device's.

#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

class llama_persona_pending;
struct llama_persona_drains;

class llama_persona_staging {
public:
    // One buffer of `bytes` of `type` (the device's pinned host memory) cut into slots of `slot` bytes, for copies on
    // `device`. Refused (false, nothing held) when it cannot hold one slot, the allocation fails or comes back as another
    // buffer type (CUDA's silent CPU buffer when pinned memory is refused), or a non-CPU device gives no event per slot.
    bool build(ggml_backend_dev_t device, ggml_backend_buffer_type_t type, size_t bytes, size_t slot);
    // every queued copy lands and every host copy runs before the ring is freed
    ~llama_persona_staging();

    ggml_backend_dev_t device() const { return dev; }
    size_t bytes() const;
    size_t slot_bytes() const { return slot_size; }

    // `size` bytes at `offset` of `t` into `dst` (her rows), through slots: queued on `backend`, drained by the worker
    void get(ggml_backend_t backend, const ggml_tensor * t, uint8_t * dst, size_t offset, size_t size, llama_persona_pending & pending);
    // `size` bytes of `src` (her rows) to `offset` of `t`, through slots: copied by the caller, queued on `backend` at once
    void set(ggml_backend_t backend, ggml_tensor * t, const uint8_t * src, size_t offset, size_t size, llama_persona_pending & pending);

private:
    struct slot_t {
        uint8_t *            data  = nullptr;
        ggml_backend_event_t event = nullptr; // recorded after the slot's device copy; nullptr only on a CPU device (synchronous)
    };
    struct job {
        size_t                                 slot  = 0;
        uint8_t *                              dst   = nullptr; // her rows (OUT), nullptr for IN (only freed once read)
        size_t                                 size  = 0;
        std::shared_ptr<llama_persona_drains>  drains;          // OUT: hers, told when the host copy landed
        uint64_t                               move  = 0;
    };
    size_t acquire(llama_persona_pending & pending); // a free slot, the wait for one charged to her move
    void   post(job j);
    void   work();
    void   stop();

    ggml_backend_dev_t      dev       = nullptr;
    ggml_backend_buffer_ptr buf;
    size_t                  slot_size = 0;
    std::vector<slot_t>     slots;

    std::mutex              mtx;
    std::condition_variable freed;   // a slot came back
    std::condition_variable queued;  // a job for the worker
    std::vector<size_t>     free_slots;
    std::deque<job>         jobs;
    bool                    stopping = false;
    std::thread             worker;
};

// One mind's host copies still running in the ring, by move: what her settle and her loads wait for, and what each move's
// host time is. Shared by her pending and the ring's worker, so a pending moved or freed while copies run stays valid.
struct llama_persona_drains {
    void     begin(uint64_t move);                // one more host copy of `move` posted
    void     done(uint64_t move, uint64_t us);    // one landed, after `us` of copying
    bool     running(uint64_t move);              // any of `move`'s still running
    void     wait(uint64_t move);                 // until none of `move`'s runs
    void     wait_all();                          // until none of hers runs
    uint64_t take_us(uint64_t move);              // `move`'s host copy time, forgotten

private:
    struct of_move {
        uint64_t move    = 0;
        uint32_t running = 0;
        uint64_t us      = 0;
    };
    of_move & at(uint64_t move); // under mtx
    std::mutex              mtx;
    std::condition_variable landed;
    std::vector<of_move>    moves;
};
