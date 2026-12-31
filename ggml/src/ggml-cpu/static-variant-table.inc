// fork (CambrianTech): one variant's entry in static-variants.cpp, included once per tag with
// GGML_CPU_TAG defined (static-variants.cmake writes the includes). Declares the variant's aliased
// copy of every ggml-cpu.h function, typed by the header's declaration, and its scorer.

#define GGML_CPU_JOIN2(a, b) a##_##b
#define GGML_CPU_JOIN(a, b) GGML_CPU_JOIN2(a, b)
#define GGML_CPU_STR2(a) #a
#define GGML_CPU_STR(a) GGML_CPU_STR2(a)

#define GGML_CPU_FORWARD(ret, name, params, args) extern "C" decltype(::name) GGML_CPU_JOIN(name, GGML_CPU_TAG);
#include "static-variants-api.inc"
#undef GGML_CPU_FORWARD

extern "C" int GGML_CPU_JOIN(ggml_backend_cpu_score, GGML_CPU_TAG)(void);

namespace {
const cpu_variant GGML_CPU_JOIN(cpu_variant, GGML_CPU_TAG) = {
    GGML_CPU_STR(GGML_CPU_TAG),
    GGML_CPU_JOIN(ggml_backend_cpu_score, GGML_CPU_TAG),
    {
#define GGML_CPU_FORWARD(ret, name, params, args) GGML_CPU_JOIN(name, GGML_CPU_TAG),
#include "static-variants-api.inc"
#undef GGML_CPU_FORWARD
    },
};
}  // namespace

#undef GGML_CPU_JOIN2
#undef GGML_CPU_JOIN
#undef GGML_CPU_STR2
#undef GGML_CPU_STR
