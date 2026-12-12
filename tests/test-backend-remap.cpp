// Continuum fork (UNIFIED-PAGING, "MindStorage", slice 1): does a device read pages remapped under a live buffer made
// over host memory, or the pages it saw when the buffer was made? A mind's rows become an extent of the pool's address
// space with her file mapped there; switching minds is then a remap, and that is only zero bytes if the device follows
// the remap. Model-free, seconds, on whatever GPU the node has.
//
// The probe: reserve a range, map file A (every float 1.0) over it, wrap the range as a device buffer, sum it on the
// device; map file B (every float 2.0) over the same addresses with MAP_FIXED, sum again with the same graph. The device
// follows when the second sum is twice the first. It reports `follows`, `stale` or `unsupported` (a device that
// cannot wrap host memory: CUDA's extent is reserved device memory instead, Codex's half of the same question), then
// rebinds (a new buffer over the remapped range, no bytes copied) and reports whether that follows and what it cost.
//
// The M5 Pro, 2026-12-12 04:40Z: stale. Metal pins the pages a host buffer sees at its creation, so on unified memory
// too a remap is a switch only with a rebind, as on CUDA: one design for both. The rebind (a new no-copy buffer over
// the remapped range) follows, in 0.05 ms at 1 MiB, 2.7 ms at 256 MiB, 16.6 ms at 1 GiB, 17.7 ms at 2 GB, against
// 100-240 ms for today's copy swap of a 2.1 GB mind.
//
// what this catches: an extent adapter built on the assumption that a remap is visible, on a device that pinned the
// original pages. Exit 0 for follows or unsupported, 1 for stale, 2 for a probe that could not run.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(_WIN32)
int main() {
    std::printf("unsupported: the host-mapping half of the probe needs POSIX mmap; Windows nodes take the CUDA extent path\n");
    return 0;
}
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
// a file of `n` floats, every one `value`, unlinked once mapped so the probe leaves nothing behind
int sentinel_file(size_t bytes, float value) {
    char path[] = "/tmp/continuum-remap-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        return -1;
    }
    unlink(path);
    // written a MiB at a time: one write is capped below 2 GiB, and a mind's extent is larger
    std::vector<float> data((1 << 20) / sizeof(float), value);
    for (size_t done = 0; done < bytes; ) {
        const size_t n = std::min(bytes - done, data.size() * sizeof(float));
        if (write(fd, data.data(), n) != (ssize_t) n) {
            close(fd);
            return -1;
        }
        done += n;
    }
    return fd;
}

bool map_over(void * at, size_t bytes, int fd) {
    return mmap(at, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) == at;
}

float device_sum(ggml_backend_t backend, ggml_backend_buffer_t host, void * base, int64_t n) {
    ggml_init_params params = { ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * s = ggml_sum(ctx, x);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, s);
    float out = -1.0f;
    if (ggml_backend_tensor_alloc(host, x, base) == GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_t own = ggml_backend_alloc_ctx_tensors(ctx, backend); // the sum's output, on the device
        if (own != nullptr && ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            ggml_backend_tensor_get(s, &out, 0, sizeof(out));
        }
        if (own != nullptr) {
            ggml_backend_buffer_free(own);
        }
    }
    ggml_free(ctx);
    return out;
}
} // namespace

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (dev == nullptr) {
        std::printf("unsupported: no GPU device on this node\n");
        return 0;
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.buffer_from_host_ptr) {
        std::printf("unsupported: %s cannot wrap host memory; its extent is reserved device memory (the CUDA half)\n", props.name);
        return 0;
    }
    const size_t page  = (size_t) sysconf(_SC_PAGESIZE);
    // the range in MiB (a mind's extent is GBs on a large model); default one MiB
    const size_t mib   = argc > 1 ? (size_t) std::strtoull(argv[1], nullptr, 10) : 1;
    const size_t bytes = (mib << 20) / page * page;
    const int64_t n    = (int64_t) (bytes / sizeof(float));
    void * base = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0); // the reserved range
    const int a = sentinel_file(bytes, 1.0f);
    const int b = sentinel_file(bytes, 2.0f);
    if (base == MAP_FAILED || a < 0 || b < 0 || !map_over(base, bytes, a)) {
        std::printf("could not run: reserve or map failed\n");
        return 2;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_buffer_t host = ggml_backend_dev_buffer_from_host_ptr(dev, base, bytes, bytes);
    if (backend == nullptr || host == nullptr) {
        std::printf("could not run: %s refused the host range\n", props.name);
        return 2;
    }
    const float first = device_sum(backend, host, base, n);
    ggml_backend_synchronize(backend); // every reader of A has finished before A is unmapped
    if (!map_over(base, bytes, b)) {
        std::printf("could not run: remap failed\n");
        return 2;
    }
    const float second = device_sum(backend, host, base, n);
    const bool follows = first == (float) n && second == 2.0f * (float) n;
    std::printf("%s: %s, %zu-byte pages, sum over A %.0f, over B after the remap %.0f (A expects %lld)\n",
                follows ? "follows" : "stale", props.name, page, first, second, (long long) n);
    // the rebind: a new buffer over the same remapped range, and what making it costs (no bytes are copied)
    ggml_backend_buffer_free(host);
    const auto t0 = std::chrono::steady_clock::now();
    host = ggml_backend_dev_buffer_from_host_ptr(dev, base, bytes, bytes);
    const double rebind_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    const float third = host != nullptr ? device_sum(backend, host, base, n) : -1.0f;
    std::printf("rebind: %s, a new buffer over the remapped range in %.1f us, sum %.0f (B expects %.0f)\n",
                third == 2.0f * (float) n ? "follows" : "stale", rebind_us, third, 2.0f * (float) n);
    ggml_backend_buffer_free(host);
    ggml_backend_free(backend);
    munmap(base, bytes);
    close(a);
    close(b);
    return follows ? 0 : 1;
}
#endif
