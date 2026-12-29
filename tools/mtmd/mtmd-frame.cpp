#include "mtmd-frame.h"
#include "ggml-backend.h"
#include <atomic>
#include <new>
#include <thread>

// Two references, one for the graph and one transferred to the writer.
// Only the graph thread touches the borrowed range. A late holder owns
// an inert ticket even if the allocator reuses the very same address.
struct mtmd_frame_permit {
    std::atomic<unsigned> refs{2};
    const std::thread::id owner = std::this_thread::get_id();
    const mtmd_frame_target * target = nullptr;
    bool ordered = false;
};

void mtmd_frame_release(mtmd_frame_permit * permit) {
    if (permit && permit->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        delete permit;
    }
}

bool mtmd_frame_submit(mtmd_frame_permit * permit, mtmd_frame_enqueue enqueue, void * user) {
    if (!permit || !enqueue || permit->owner != std::this_thread::get_id() || !permit->target) {
        return false;
    }
    const auto * target = permit->target;
    permit->target = nullptr; // consumed even on failure or reentrancy
    permit->ordered = enqueue(user, target);
    return permit->ordered;
}

namespace mtmd_inputs {
bool frame_submission::begin(const mtmd_frame & source, const mtmd_frame_target & target) {
    if (frame || !source.write || !source.landed || !target.backend || !target.input || !target.mean || !target.stddev) {
        return false;
    }
    permit = new (std::nothrow) mtmd_frame_permit;
    if (!permit) {
        return false;
    }
    frame = &source;
    pending = target.backend;
    permit->target = &target;
    const bool accepted = frame->write(frame->user, permit);
    permit->target = nullptr;
    return accepted && permit->ordered;
}

void frame_submission::retire(bool success) noexcept {
    if (permit) {
        permit->target = nullptr;
        mtmd_frame_release(permit);
        permit = nullptr;
        frame->landed(frame->user, success);
    }
}

bool frame_submission::joined(bool success) noexcept {
    // The scheduler already joined the graph. An asynchronous device may
    // have accepted the enqueue but failed while executing it.
    const bool landed = success && (!pending || !ggml_backend_failed(pending));
    pending = nullptr;
    retire(landed);
    return landed;
}

frame_submission::~frame_submission() {
    if (pending) {
        ggml_backend_synchronize(pending);
    }
    retire(false);
}
}
