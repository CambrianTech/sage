#ifdef NDEBUG
#undef NDEBUG
#endif
#include "mtmd-frame.h"
#include "ggml-backend.h"
#include <cassert>
#include <thread>
static unsigned drains = 0, checks = 0;
static ggml_backend_t failed = nullptr;
extern "C" bool ggml_backend_failed(ggml_backend_t backend) {
    assert(backend);
    ++checks;
    return backend == failed;
}
extern "C" void ggml_backend_synchronize(ggml_backend_t) { ++drains; }

struct turn {
    int mode;
    unsigned start = drains, writes = 0, finished = 0;
    bool ok = false;
    mtmd_frame_permit * late = nullptr;
};
static bool enqueue(void * p, const mtmd_frame_target * target) {
    auto & t = *static_cast<turn *>(p);
    assert(target->filter == MTMD_FRAME_PILLOW_BICUBIC);
    assert(++t.writes == 1 && target->mean[1] == 17);
    assert(!mtmd_frame_submit(t.late, enqueue, p));
    return t.mode != 2;
}
static bool write_input(void * p, mtmd_frame_permit * into) {
    auto & t = *static_cast<turn *>(p);
    t.late = into;
    std::thread other([&]{ assert(!mtmd_frame_submit(into, enqueue, p)); });
    other.join();
    if (t.mode == 1) return true; // invalid success without writing
    const bool queued = mtmd_frame_submit(into, enqueue, p);
    assert(!mtmd_frame_submit(into, enqueue, p));
    if (t.mode == 6) {
        mtmd_frame_release(into);
        t.late = nullptr;
    }
    return t.mode != 3 && queued;
}
static void landed(void * p, bool success) {
    auto & t = *static_cast<turn *>(p);
    assert(++t.finished == 1);
    t.ok = success;
    assert(drains == t.start + (t.mode >= 1 && t.mode <= 4));
    assert(!mtmd_frame_submit(t.late, enqueue, p));
}
int main() {
    float mean[3] = {0,17,0};
    mtmd_frame_target target{reinterpret_cast<ggml_backend *>(mean), reinterpret_cast<ggml_tensor *>(mean), mean, mean, MTMD_FRAME_PILLOW_BICUBIC};
    for (int mode=0;mode<=7;++mode) {
        turn t{mode};
        failed = mode == 7 ? target.backend : nullptr;
        const unsigned before = checks;
        mtmd_frame f{write_input, landed, &t};
        {
            mtmd_inputs::frame_submission s;
            assert(s.begin(f, target) == (mode==0 || mode>=4));
            assert(!s.begin(f, target));
            assert(!mtmd_frame_submit(t.late, enqueue, &t));
            assert(t.finished==0);
            if (mode==0 || mode>=5) {
                assert(s.joined(mode != 5) == (mode == 0 || mode == 6));
                s.joined(false);
            }
        }
        // Mode 7 accepted the graph but failed on device. No second drain.
        assert(checks == before + (mode == 0 || mode == 6 || mode == 7));
        assert(t.finished == 1 && t.ok == (mode==0 || mode==6));
        assert(!mtmd_frame_submit(t.late, enqueue, &t));
        mtmd_frame_release(t.late);
    }
}
