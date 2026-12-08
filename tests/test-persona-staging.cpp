// Continuum fork: the pinned staging ring (src/llama-persona-staging.h), on the CPU (no model, no GPU). The CPU has no
// pinned memory or events, so its copies are synchronous; the ring's chunking, slot recycling and her host-copy waits are
// the same code a discrete device runs, which the 5090 validates for timing.

#include "../src/llama-persona-rows.h"
#include "../src/llama-persona-staging.h"

#include "ggml-cpu.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

int main() {
    ggml_backend_ptr backend(ggml_backend_cpu_init());
    ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());

    // a tensor of 100,000 bytes on the device
    ggml_init_params params { ggml_tensor_overhead() * 2, nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    const size_t n = 100000;
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, n);
    ggml_backend_buffer_ptr held(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    std::vector<uint8_t> want(n);
    uint32_t x = 2463534242u; // xorshift: no period a slot or chunk size could share, so a slot overwritten by another
    for (size_t i = 0; i < n; ++i) {  // chunk never holds the same bytes by chance
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        want[i] = (uint8_t) x;
    }
    ggml_backend_tensor_set(t, want.data(), 0, n);

    // what this catches: a ring that cannot hold one slot is refused, never a ring of zero slots that blocks forever
    {
        llama_persona_staging none;
        CHECK(!none.build(dev, ggml_backend_cpu_buffer_type(), 100, 4096));
    }

    // what this catches: a move larger than the ring (3 slots of 4,096 for 100,000 bytes, slots recycled ~8 times each)
    // lands every byte in her rows at the settle, and a save's slot is reused only after its host copy (a slot freed at
    // its device copy would be overwritten before the worker copied it out, and her rows would differ)
    llama_persona_staging ring;
    CHECK(ring.build(dev, ggml_backend_cpu_buffer_type(), 3 * 4096 + 100, 4096));
    CHECK(ring.bytes() == 3 * 4096);
    llama_persona_pending pending;
    llama_persona_rows rows;
    rows.resize(n);
    std::memset(rows.data(), 0, n);
    pending.begin(1, true);
    ring.get(backend.get(), t, rows.data(), 0, n, pending);
    pending.seal();
    pending.settle(); // the host copies land before the CPU reads her rows
    CHECK(std::memcmp(rows.data(), want.data(), n) == 0);
    CHECK(!pending.drains_of()->running(1));

    // what this catches: a restore of rows she is still saving (overlapping ranges) reads her rows only after the save's
    // host copies landed: queued back to back with no settle between, the device ends with exactly what was saved
    std::vector<uint8_t> other(n, 0xAB);
    llama_persona_rows mine;
    mine.resize(n);
    pending.begin(2, true);
    ring.get(backend.get(), t, mine.data(), 0, n, pending);      // her save of `want`
    ggml_backend_tensor_set(t, other.data(), 0, n);              // another mind takes the stream
    ring.set(backend.get(), t, mine.data(), 0, n, pending);      // her load of what she just saved, at once
    pending.seal();
    pending.settle();
    std::vector<uint8_t> got(n);
    ggml_backend_tensor_get(t, got.data(), 0, n);
    CHECK(std::memcmp(got.data(), want.data(), n) == 0);

    // what this catches: an offset copy through the ring lands at that offset only
    ggml_backend_tensor_set(t, other.data(), 0, n);
    pending.begin(3, false);
    ring.set(backend.get(), t, want.data() + 5000, 5000, 9000, pending);
    pending.seal();
    pending.settle();
    ggml_backend_tensor_get(t, got.data(), 0, n);
    CHECK(got[4999] == 0xAB && got[14000] == 0xAB);
    CHECK(std::memcmp(got.data() + 5000, want.data() + 5000, 9000) == 0);

    std::printf("OK: staging ring %zu bytes in %zu-byte slots, moves of %zu bytes\n", ring.bytes(), ring.slot_bytes(), n);
    return 0;
}
