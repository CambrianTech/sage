// Continuum fork: the pinned staging ring of a discrete device's mind moves (llama-persona-staging.h).

#include "llama-persona-staging.h"

#include "llama-persona-rows.h"

#include <algorithm>
#include <chrono>
#include <cstring>

static uint64_t staging_now_us() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool llama_persona_staging::build(ggml_backend_dev_t device, ggml_backend_buffer_type_t type, size_t bytes, size_t slot) {
    if (device == nullptr || type == nullptr || slot == 0 || bytes < slot) {
        return false;
    }
    const size_t n = bytes / slot;
    ggml_backend_buffer_ptr held(ggml_backend_buft_alloc_buffer(type, n * slot));
    // CUDA hands back an ordinary CPU buffer when its pinned allocation fails (ggml-cuda.cu, host buffer alloc): that is
    // not the ring that was claimed, and an async copy from it is not what it claims, so it is refused
    if (!held || ggml_backend_buffer_get_type(held.get()) != type) {
        return false;
    }
    // every slot needs an event that says when the device's copy of it landed, or the worker could read or recycle it
    // first; only a CPU device, whose copies are synchronous (no get/set_tensor_async), has none and needs none
    const bool synchronous = ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_CPU;
    std::vector<slot_t> made(n);
    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(held.get()));
    bool events_ok = true;
    for (size_t i = 0; i < n; ++i) {
        made[i].data  = base + i * slot;
        made[i].event = synchronous ? nullptr : ggml_backend_event_new(device);
        events_ok = events_ok && (synchronous || made[i].event != nullptr);
    }
    if (!events_ok) {
        for (auto & m : made) {
            if (m.event) {
                ggml_backend_event_free(m.event);
            }
        }
        return false; // refused before anything is held: the caller keeps its previous ring
    }
    dev       = device;
    buf       = std::move(held);
    slot_size = slot;
    slots     = std::move(made);
    free_slots.clear();
    for (size_t i = 0; i < n; ++i) {
        free_slots.push_back(n - 1 - i);
    }
    worker = std::thread([this] { work(); });
    return true;
}

llama_persona_staging::~llama_persona_staging() {
    stop();
    for (auto & s : slots) {
        if (s.event) {
            ggml_backend_event_free(s.event);
        }
    }
}

void llama_persona_staging::stop() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        stopping = true;
    }
    queued.notify_all();
    if (worker.joinable()) {
        worker.join(); // the worker runs every job posted before it stops
    }
}

size_t llama_persona_staging::bytes() const {
    return buf ? ggml_backend_buffer_get_size(buf.get()) : 0;
}

size_t llama_persona_staging::acquire(llama_persona_pending & pending) {
    std::unique_lock<std::mutex> lock(mtx);
    if (free_slots.empty()) {
        // every slot is still being copied: the lane waits, and the wait is charged to her move (the segfault number)
        const uint64_t t0 = staging_now_us();
        freed.wait(lock, [&] { return !free_slots.empty(); });
        pending.blocked(staging_now_us() - t0);
    }
    const size_t i = free_slots.back();
    free_slots.pop_back();
    return i;
}

void llama_persona_staging::post(job j) {
    {
        std::lock_guard<std::mutex> lock(mtx);
        jobs.push_back(std::move(j));
    }
    queued.notify_one();
}

void llama_persona_staging::get(ggml_backend_t backend, const ggml_tensor * t, uint8_t * dst, size_t offset, size_t size,
                                llama_persona_pending & pending) {
    const uint64_t move = pending.current_move();
    for (size_t at = 0; at < size; at += slot_size) {
        const size_t n = std::min(slot_size, size - at);
        const size_t i = acquire(pending);
        ggml_backend_tensor_get_async(backend, t, slots[i].data, offset + at, n);
        if (slots[i].event) {
            ggml_backend_event_record(slots[i].event, backend);
        }
        job j;
        j.slot   = i;
        j.dst    = dst + at;
        j.size   = n;
        j.drains = pending.drains_of();
        j.move   = move;
        j.drains->begin(move);
        post(std::move(j));
    }
}

void llama_persona_staging::set(ggml_backend_t backend, ggml_tensor * t, const uint8_t * src, size_t offset, size_t size,
                                llama_persona_pending & pending) {
    // her rows may still be filling from a save of hers (a restore of rows she just saved): those host copies land first
    pending.drains_of()->wait_all();
    for (size_t at = 0; at < size; at += slot_size) {
        const size_t n = std::min(slot_size, size - at);
        const size_t i = acquire(pending);
        std::memcpy(slots[i].data, src + at, n);
        ggml_backend_tensor_set_async(backend, t, slots[i].data, offset + at, n); // on the queue before any later decode
        if (slots[i].event) {
            ggml_backend_event_record(slots[i].event, backend);
        }
        job j;
        j.slot = i;
        post(std::move(j)); // the worker frees the slot once the device has read it
    }
}

void llama_persona_staging::work() {
    for (;;) {
        job j;
        {
            std::unique_lock<std::mutex> lock(mtx);
            queued.wait(lock, [&] { return stopping || !jobs.empty(); });
            if (jobs.empty()) {
                return; // stopping, and nothing left to run
            }
            j = std::move(jobs.front());
            jobs.pop_front();
        }
        slot_t & s = slots[j.slot];
        if (s.event) {
            ggml_backend_event_synchronize(s.event); // the slot's device copy landed
        }
        if (j.dst != nullptr) {
            const uint64_t t0 = staging_now_us();
            std::memcpy(j.dst, s.data, j.size);
            j.drains->done(j.move, staging_now_us() - t0);
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            free_slots.push_back(j.slot); // only now: an OUT slot is free once its host copy landed, not at its device copy
        }
        freed.notify_one();
    }
}

llama_persona_drains::of_move & llama_persona_drains::at(uint64_t move) {
    for (auto & m : moves) {
        if (m.move == move) {
            return m;
        }
    }
    moves.push_back({ move, 0, 0 });
    return moves.back();
}

void llama_persona_drains::begin(uint64_t move) {
    std::lock_guard<std::mutex> lock(mtx);
    at(move).running += 1;
}

void llama_persona_drains::done(uint64_t move, uint64_t us) {
    {
        std::lock_guard<std::mutex> lock(mtx);
        of_move & m = at(move);
        m.running -= 1;
        m.us += us;
    }
    landed.notify_all();
}

bool llama_persona_drains::running(uint64_t move) {
    std::lock_guard<std::mutex> lock(mtx);
    for (const auto & m : moves) {
        if (m.move == move) {
            return m.running > 0;
        }
    }
    return false;
}

void llama_persona_drains::wait(uint64_t move) {
    std::unique_lock<std::mutex> lock(mtx);
    landed.wait(lock, [&] { return at(move).running == 0; });
}

void llama_persona_drains::wait_all() {
    std::unique_lock<std::mutex> lock(mtx);
    landed.wait(lock, [&] {
        return std::all_of(moves.begin(), moves.end(), [](const of_move & m) { return m.running == 0; });
    });
}

uint64_t llama_persona_drains::take_us(uint64_t move) {
    std::lock_guard<std::mutex> lock(mtx);
    for (size_t i = 0; i < moves.size(); ++i) {
        if (moves[i].move == move) {
            const uint64_t us = moves[i].us;
            moves.erase(moves.begin() + i);
            return us;
        }
    }
    return 0;
}
