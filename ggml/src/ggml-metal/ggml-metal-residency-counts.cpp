// Continuum fork: see ggml-metal-residency-counts.h.
#include "ggml-metal-residency-counts.h"

#include <mutex>

namespace {

// Held only around a count or a link, never across a request: a caller stuck inside the kernel holds nothing here.
std::mutex g_lock;
ggml_metal_residency_counts g_counts = {};
// the requests inside the kernel now, in the order they were linked
ggml_metal_residency_request * g_first = nullptr;
ggml_metal_residency_request * g_last  = nullptr;

uint64_t since(uint64_t began, uint64_t now) {
    return now > began ? now - began : 0;
}

} // namespace

void ggml_metal_residency_counts_began(ggml_metal_residency_request * request, uint64_t now) {
    std::lock_guard<std::mutex> held(g_lock);
    request->began = now;
    request->older = g_last;
    request->newer = nullptr;
    (g_last != nullptr ? g_last->newer : g_first) = request;
    g_last = request;
}

void ggml_metal_residency_counts_returned(ggml_metal_residency_request * request, uint64_t now, size_t bytes) {
    std::lock_guard<std::mutex> held(g_lock);
    (request->older != nullptr ? request->older->newer : g_first) = request->newer;
    (request->newer != nullptr ? request->newer->older : g_last)  = request->older;
    const uint64_t ns = since(request->began, now);
    g_counts.requests      += 1;
    g_counts.request_bytes += bytes;
    g_counts.request_ns    += ns;
    if (ns > g_counts.request_ns_max) {
        g_counts.request_ns_max = ns;
    }
}

void ggml_metal_residency_counts_ended(void) {
    std::lock_guard<std::mutex> held(g_lock);
    g_counts.ends += 1;
}

void ggml_metal_residency_counts_registered(size_t before, size_t after) {
    std::lock_guard<std::mutex> held(g_lock);
    g_counts.registered += after;
    g_counts.registered -= before;
}

void ggml_metal_residency_counts_renewed(size_t sets) {
    std::lock_guard<std::mutex> held(g_lock);
    g_counts.renew_passes += 1;
    g_counts.renewals     += sets;
}

ggml_metal_residency_counts ggml_metal_residency_counts_read(uint64_t now) {
    std::lock_guard<std::mutex> held(g_lock);
    ggml_metal_residency_counts res = g_counts;
    res.in_flight    = 0;
    res.in_flight_ns = 0;
    // the oldest by its own start: two callers read the clock before they link, so the list's order is not time's
    for (const ggml_metal_residency_request * request = g_first; request != nullptr; request = request->newer) {
        res.in_flight += 1;
        const uint64_t age = since(request->began, now);
        if (age > res.in_flight_ns) {
            res.in_flight_ns = age;
        }
    }
    return res;
}
