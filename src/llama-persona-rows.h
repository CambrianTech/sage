#pragma once

// Continuum fork (UNIFIED-PAGING.md, "A mind's memory": the Dedicated adapter). On a device that cannot view host memory
// (a discrete GPU), a parked mind's rows live in host memory and move by copy. Three objects own that:
// - llama_persona_rows: her rows of one tensor, in one host buffer (ordinary memory: per-mind pinned rows were measured
//   to starve the host, see llama_persona_copier::build), growing in place so rows already saved stay where they are;
// - llama_persona_pending: what a move of hers left queued on a device, owned by her blocks, settled only before the
//   CPU reads, grows or frees her rows;
// - llama_persona_copier: how a row copy runs: on the tensor's own device queue, behind the compute already queued
//   there, where the device has pinned host memory to copy from; synchronous where it has none (CPU, Metal, whose
//   minds move by pointer and never take this path on the Core).

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-backend-timing.h"

#include "llama-persona-staging.h"

#include <cstddef>
#include <cstdint>
#include <vector>

class llama_persona_rows {
public:
    llama_persona_rows() = default;
    llama_persona_rows(llama_persona_rows && other) noexcept;
    llama_persona_rows & operator=(llama_persona_rows && other) noexcept;
    llama_persona_rows(const llama_persona_rows &) = delete;
    llama_persona_rows & operator=(const llama_persona_rows &) = delete;

    uint8_t *       data()       { return base(); }
    const uint8_t * data() const { return base(); }
    size_t size()  const { return n; }
    size_t capacity() const { return buf ? ggml_backend_buffer_get_size(buf.get()) : 0; } // the host bytes she holds
    bool   empty() const { return n == 0; }

    // Hold `bytes`, the first min(size(), bytes) kept, in ordinary host memory; a buffer too small is replaced by one
    // twice as large or `bytes`, the kept bytes copied once. The CPU writes here: the owner settles her pending copies
    // (the staging ring's host copies included) first.
    void resize(size_t bytes);
    void swap(llama_persona_rows & other) noexcept;

private:
    uint8_t * base() const;

    ggml_backend_buffer_ptr buf;
    size_t                  n = 0;
};

// One move's device time, read once its copies landed: which move (her blocks' count of moves), which way, and the
// device time of its copies on the backend they took longest on (copies on different backends overlap, so they are
// never summed). `legs`: backends its copies went to; `timed`: false when a backend could not time its copies.
struct llama_persona_move_time {
    uint64_t move;
    bool     out;
    uint64_t device_us;
    uint32_t legs;
    bool     timed;
    uint64_t host_us; // the staging ring's host copies of a save (0 where none ran): the worker's time, never the lane's
};

class llama_persona_pending {
public:
    llama_persona_pending() = default;
    llama_persona_pending(llama_persona_pending && other) noexcept;
    // settles what this one had queued before taking the other's: rows replaced beside it are never still being read
    llama_persona_pending & operator=(llama_persona_pending && other) noexcept;
    llama_persona_pending(const llama_persona_pending &) = delete;
    llama_persona_pending & operator=(const llama_persona_pending &) = delete;
    ~llama_persona_pending();

    // A move of hers begins: her copies until the next seal are this move's.
    void begin(uint64_t move, bool out);
    // A copy of hers is about to be queued on `backend` (`timing`: its timed events, or nullptr).
    void before_copy(ggml_backend_t backend, const struct ggml_backend_timed_events_i * timing);
    // The move's copies are all queued: one event after them on each backend they went to.
    void seal();
    // The CPU is about to read, grow or free her rows: waits for every move of hers still in flight, and for nothing
    // once they landed; their device times are kept for `take`.
    void settle() const;
    // Moves whose copies landed, read without waiting (backends that can say so); the rest stay in flight.
    void harvest() const;
    // Up to `cap` landed moves' device times, oldest first, removed from here; returns how many.
    size_t take(llama_persona_move_time * out, size_t cap) const;

    // Receipts: copies queued, settles that had to wait, and the time the lane waited on the staging ring (a free slot,
    // or her own host copies before a load reads her rows): what a move cost serving, apart from its device time.
    uint64_t copies()     const { return n_copies; }
    uint64_t waits()      const { return n_waits; }
    uint64_t blocked_us() const { return n_blocked_us; }

    // The staging ring's side (llama-persona-staging.h): the move her copies are now part of, her host copies still
    // running, and the lane's wait charged to her.
    uint64_t current_move() const { return in_flight.empty() || in_flight.back().sealed ? 0 : in_flight.back().id; }
    const std::shared_ptr<llama_persona_drains> & drains_of() const { return drains; }
    void blocked(uint64_t us) { n_blocked_us += us; }

private:
    struct leg {
        ggml_backend_t                            backend = nullptr;
        const struct ggml_backend_timed_events_i * timing  = nullptr;
        ggml_backend_event_t                      start   = nullptr; // timed, recorded before her first copy here
        ggml_backend_event_t                      end     = nullptr; // recorded at the seal (nullptr: no events)
    };
    struct move {
        uint64_t         id     = 0;
        bool             out    = false;
        bool             sealed = false;
        std::vector<leg> legs;
    };
    void land(move & m) const;     // its events have completed: its time recorded, its events released
    bool landed(const move & m) const; // every leg's end reports done, without waiting
    void release();

    mutable std::vector<move>                    in_flight; // the last one may be unsealed (the current move)
    mutable std::vector<llama_persona_move_time> times;
    uint64_t                                     n_copies = 0;
    mutable uint64_t                             n_waits  = 0;
    uint64_t                                     n_blocked_us = 0;
    // her host copies in the staging ring, shared with its worker (a moved-from pending gets a fresh one)
    std::shared_ptr<llama_persona_drains>        drains = std::make_shared<llama_persona_drains>();
};

class llama_persona_copier {
public:
    // From the context's backends: each one whose device offers pinned host memory copies on its own queue.
    void build(const std::vector<ggml_backend_ptr> & backends);
    bool built() const { return ready; }

    // The staging ring: `bytes` of the device's pinned host memory, already claimed by the caller on the memory authority,
    // cut into slots of `slot` bytes. Every move of a previous ring lands before it is freed; 0 bytes frees it (copies
    // synchronous again). Refused (false, the previous ring kept) without a device with pinned memory or an allocation.
    bool stage(size_t bytes, size_t slot);
    size_t staged_bytes() const { return ring ? ring->bytes() : 0; }
    // Whether a copy of `t` runs on its device's queue through the ring (true) or makes the CPU wait for it (false).
    bool queues(const ggml_tensor * t) const;

    // `size` bytes at `offset` of `t` to or from her rows; queued where `queues(t)`, recorded in `pending`.
    void get(const ggml_tensor * t, void * dst, size_t offset, size_t size, llama_persona_pending & pending) const;
    void set(ggml_tensor * t, const void * src, size_t offset, size_t size, llama_persona_pending & pending) const;

private:

    struct on_device {
        ggml_backend_dev_t                         device;
        ggml_backend_t                             backend;
        const struct ggml_backend_timed_events_i * timing; // its timed events, or nullptr
    };
    const on_device * device_for(const ggml_tensor * t) const;
    const on_device * staged_for(const ggml_tensor * t) const; // its device's queue where the ring is that device's
    std::vector<on_device>                 queues_by_device;
    std::unique_ptr<llama_persona_staging> ring;
    bool                                   ready  = false;
};
