#pragma once

#include <cstdint>
#include <vector>

struct llama_device;

// Whether the model's weights may stay a mapping of its file. A device that views host
// memory (unified memory: Metal, an integrated GPU) reads the mapping in place, so the mapping
// IS its copy. A discrete device uploads its own copy; a mapping kept beside it only holds the
// file's pages in the host's working set (18 GB of a 27B on the 5090, 2026-12-07, where
// unmap_fragment is a no-op on Windows). The same fact decides her KV storage (llama-persona-view).
bool llama_weights_viewed(const std::vector<llama_device> & devices, uint32_t n_gpu_layers);
