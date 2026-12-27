#pragma once
#include "mtmd.h"

namespace mtmd_inputs {
// The scheduler owns the tensor. Its input stays exclusive until the
// adapter orders a write. This guard never outlives the scheduler graph.
class frame_submission {
    const mtmd_frame * frame = nullptr;
    mtmd_frame_permit * permit = nullptr;
    ggml_backend * pending = nullptr;
    void retire(bool success) noexcept;
public:
    frame_submission() = default;
    frame_submission(const frame_submission &) = delete;
    frame_submission & operator=(const frame_submission &) = delete;
    bool begin(const mtmd_frame & source, const mtmd_frame_target & target);
    void joined(bool success) noexcept;
    ~frame_submission();
};
}
