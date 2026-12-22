// fork (CambrianTech): the one ggml_backend_cpu_reg of a static binary that carries several
// ggml-cpu variants (ggml-cpu/cmake/static-variants.cmake builds them).
//
// Each variant was compiled with its register and score renamed to ggml_backend_cpu_reg_<tag> and
// ggml_backend_cpu_score_<tag>, and every other symbol kept private to it. The score is upstream's
// own (arch/x86/cpu-feats.cpp): 0 when this CPU lacks an instruction the variant was built for,
// otherwise higher for more features. The best variant is chosen once, on the first call; the
// others are never entered.

#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "ggml-impl.h"

#include <cstddef>

#define GGML_CPU_STATIC_VARIANT(tag)                                 \
    extern "C" ggml_backend_reg_t ggml_backend_cpu_reg_##tag(void); \
    extern "C" int                ggml_backend_cpu_score_##tag(void);
#include "ggml-cpu-static-variants.inc"
#undef GGML_CPU_STATIC_VARIANT

namespace {

struct cpu_variant {
    const char * tag;
    ggml_backend_reg_t (*reg)(void);
    int (*score)(void);
};

const cpu_variant variants[] = {
#define GGML_CPU_STATIC_VARIANT(tag) { #tag, ggml_backend_cpu_reg_##tag, ggml_backend_cpu_score_##tag },
#include "ggml-cpu-static-variants.inc"
#undef GGML_CPU_STATIC_VARIANT
};

const cpu_variant & choose() {
    const cpu_variant * best       = nullptr;
    int                 best_score = 0;
    for (const cpu_variant & variant : variants) {
        const int score = variant.score();
        if (score > best_score) {
            best       = &variant;
            best_score = score;
        }
    }
    if (best == nullptr) {
        GGML_ABORT("no ggml-cpu variant in this binary runs on this CPU");
    }
    GGML_LOG_INFO("ggml_backend_cpu_reg: CPU kernels %s (score %d, %zu variants)\n", best->tag, best_score,
                  sizeof(variants) / sizeof(variants[0]));
    return *best;
}

}  // namespace

ggml_backend_reg_t ggml_backend_cpu_reg(void) {
    static const cpu_variant & chosen = choose();
    return chosen.reg();
}
