#include "llama-weights-view.h"

#include "llama-model.h"

#include "ggml-backend.h"

bool llama_weights_viewed(const std::vector<llama_device> & devices, uint32_t n_gpu_layers) {
    if (n_gpu_layers == 0) {
        return true; // every weight is read by the CPU, from the mapping
    }
    for (const auto & device : devices) {
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(device.dev, &props);
        if (!props.caps.buffer_from_host_ptr) {
            return false;
        }
    }
    return true;
}
