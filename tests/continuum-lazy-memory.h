// Continuum tests: a mind's storage as the block layer gives it (test-persona-blocks.cpp, test-step-view.cpp).
#pragma once

#include <cstddef>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

// A mind's storage as the block layer gives it: memory mapped for her whole window and committed only where touched (her
// mapped file is sparse the same way), so what the Core makes resident of her is measurable.
struct lazy_memory {
    void * at = nullptr;
    size_t n  = 0;
    explicit lazy_memory(size_t bytes) : n(bytes) {
#if defined(_WIN32)
        at = VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
        at = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        at = at == MAP_FAILED ? nullptr : at;
#endif
    }
    ~lazy_memory() {
#if defined(_WIN32)
        VirtualFree(at, 0, MEM_RELEASE);
#else
        munmap(at, n);
#endif
    }
    lazy_memory(const lazy_memory &) = delete;
    lazy_memory & operator=(const lazy_memory &) = delete;
    // bytes of it in physical memory now; 0 where the platform does not say (Windows)
    size_t resident() const {
#if defined(_WIN32)
        return 0;
#else
        const size_t pg = (size_t) sysconf(_SC_PAGESIZE);
        std::vector<char> in((n + pg - 1) / pg);
        if (mincore(at, n, in.data()) != 0) {
            return 0;
        }
        size_t pages = 0;
        for (char c : in) {
            pages += (c & 1) != 0;
        }
        return pages * pg;
#endif
    }
};
