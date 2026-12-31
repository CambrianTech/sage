// A listener's sound, taken from S16 where it lies and part by part, gives the rows the whole clip gives.
//
// test-audio-stream-rows <model.gguf> <mmproj.gguf>: a model that streams audio input (LFM3-Omni-2B is enough).
// Fails on any row that differs. Prints rows a second, encoder time a second of audio, and how far apart the rows of
// larger pushes are.

#include "llama.h"
#include "mtmd.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

struct free_model  { void operator()(llama_model * m)       const { llama_model_free(m); } };
struct free_mtmd   { void operator()(mtmd_context * c)      const { mtmd_free(c); } };
struct free_stream { void operator()(mtmd_audio_stream * s) const { mtmd_audio_stream_free(s); } };

struct taken {
    std::vector<float> rows;
    bool ok = false;
    double ms = 0;
};

// the rows of `pcm`, pushed `span` samples at a time and stepped after each push
static taken listen(mtmd_context * ctx, const std::vector<int16_t> & pcm, size_t span, int n_embd, bool s16, bool no_markers) {
    taken t;
    auto params = mtmd_audio_stream_params_default();
    params.no_markers = no_markers;
    std::unique_ptr<mtmd_audio_stream, free_stream> stream(mtmd_audio_stream_init(ctx, params));
    if (!stream) {
        return t;
    }
    const auto began = std::chrono::steady_clock::now();
    auto step = [&]() {
        const int32_t n = mtmd_audio_stream_step(stream.get(), LLAMA_TOKEN_NULL);
        if (n > 0) {
            const float * out = mtmd_audio_stream_get_output_embd(stream.get());
            t.rows.insert(t.rows.end(), out, out + (size_t) n * n_embd);
        }
        return n;
    };
    std::vector<float> converted;
    for (size_t at = 0; at < pcm.size(); at += span) {
        const size_t n = std::min(span, pcm.size() - at);
        if (s16) {
            mtmd_audio_stream_push_s16(stream.get(), pcm.data() + at, n);
        } else {
            converted.resize(n);
            for (size_t i = 0; i < n; i++) {
                converted[i] = pcm[at + i] / 32768.0f;
            }
            mtmd_audio_stream_push(stream.get(), converted.data(), n);
        }
        if (step() < 0) {
            return t;
        }
    }
    mtmd_audio_stream_flush(stream.get(), /* end */ true);
    int32_t last;
    while ((last = step()) > 0) {}
    t.ok = last == -1 && mtmd_audio_stream_push_s16(stream.get(), pcm.data(), 1) == 1;
    t.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count();

    if (no_markers) {
        // the caller's part: one closed clip
        const float * beg;
        const float * end;
        const int32_t n_beg = mtmd_audio_stream_get_marker_embd(stream.get(), false, &beg);
        const int32_t n_end = mtmd_audio_stream_get_marker_embd(stream.get(), true, &end);
        printf("markers: %d row(s) before, %d after\n", n_beg, n_end);
        t.rows.insert(t.rows.begin(), beg, beg + (size_t) n_beg * n_embd);
        t.rows.insert(t.rows.end(), end, end + (size_t) n_end * n_embd);
    }
    return t;
}

static bool same(const char * what, const taken & a, const taken & b) {
    const bool equal = a.ok && b.ok && !a.rows.empty() && a.rows.size() == b.rows.size() &&
                       memcmp(a.rows.data(), b.rows.data(), a.rows.size() * sizeof(float)) == 0;
    printf("%s: %s (%zu and %zu values)\n", what, equal ? "same rows" : "DIFFERENT", a.rows.size(), b.rows.size());
    return equal;
}

// how far two takings are apart, against how large the rows are
static double apart(const taken & a, const taken & b) {
    if (a.rows.size() != b.rows.size() || a.rows.empty()) {
        return INFINITY;
    }
    double diff = 0, size = 0;
    for (size_t i = 0; i < a.rows.size(); i++) {
        diff += std::pow((double) a.rows[i] - b.rows[i], 2);
        size += std::pow((double) a.rows[i], 2);
    }
    return std::sqrt(diff / size);
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <model.gguf> <mmproj.gguf>\n", argv[0]);
        return 2;
    }
    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    std::unique_ptr<llama_model, free_model> model(llama_model_load_from_file(argv[1], mparams));
    if (!model) {
        return 2;
    }
    auto cparams = mtmd_context_params_default();
    cparams.use_gpu = false;
    std::unique_ptr<mtmd_context, free_mtmd> ctx(mtmd_init_from_file(argv[2], model.get(), cparams));
    if (!ctx || !mtmd_support_audio_stream(ctx.get())) {
        fprintf(stderr, "this model does not stream audio input\n");
        return 2;
    }
    const int rate   = mtmd_get_audio_sample_rate(ctx.get());
    const int n_embd = llama_model_n_embd_inp(model.get());

    // voiced-like: a gliding tone with harmonics that starts and stops, both rails reached
    const int seconds = 10;
    std::vector<int16_t> pcm((size_t) rate * seconds);
    double phase = 0;
    for (size_t i = 0; i < pcm.size(); i++) {
        const double at = (double) i / rate;
        phase += 2 * 3.14159265358979 * (140 + 60 * std::sin(at * 3)) / rate;
        const double x = std::sin(phase) + 0.5 * std::sin(2 * phase) + 0.3 * std::sin(5 * phase);
        const double loud = std::fmod(at, 1.3) < 0.9 ? 24000 : 0;
        pcm[i] = (int16_t) std::max(-32768.0, std::min(32767.0, x * loud));
    }

    const size_t span = (size_t) rate / 50; // 20 ms
    const taken f32    = listen(ctx.get(), pcm, span, n_embd, false, false);
    const taken s16    = listen(ctx.get(), pcm, span, n_embd, true,  false);
    const taken parts  = listen(ctx.get(), pcm, span, n_embd, true,  true);
    const taken bigger = listen(ctx.get(), pcm, (size_t) rate, n_embd, true, false);
    printf("%d Hz, %.2f rows a second (markers counted), %.1f ms of encoding a second of audio\n", rate,
           (double) s16.rows.size() / n_embd / seconds, s16.ms / seconds);

    bool ok = same("S16 and F32", f32, s16);
    ok = same("markers by the caller", s16, parts) && ok;
    // more mel frames an encoder call gives other rows; why is not established, so it is reported and not asserted. Who
    // shares rows between listeners steps after pushes of one size
    printf("20 ms and 1 s pushes: %.2e apart, relative\n", apart(s16, bigger));
    ctx.reset();
    model.reset();
    llama_backend_free();
    return ok ? 0 : 1;
}
