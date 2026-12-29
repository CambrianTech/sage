#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include "ggml-cuda-frame.h"
#include "ggml-cuda.h"

// The three kernels consume continuum_pass::fit steps. Offsets start at the
// leased range, even when the camera ring slot starts far into the mapping.
namespace sage_fit {
struct TapsAt { unsigned reach, spans, weights; };
struct Lies { unsigned step, plane; };
struct Fit {
    unsigned origin, along, next, red, green, blue, wide, rows, tall;
    TapsAt across, down;
    unsigned shades, into;
    Lies fitted;
};
struct Planes {
    unsigned wide, tall;
    TapsAt luma, chroma;
    unsigned u_rows, v_rows, v_channel, matrix, shades;
    Lies fitted;
};
static_assert(sizeof(Fit) == 76 && sizeof(Planes) == 60);

struct Filter {
    const int *weights;
    unsigned start, count;
    __device__ Filter(const int *tables, TapsAt axis, unsigned out)
        : weights(tables + axis.weights + out * axis.reach),
          start(tables[axis.spans + 2 * out]), count(tables[axis.spans + 2 * out + 1]) {}
};

__device__ inline int byte(int value) { return min(255, max(0, value)); }
__device__ inline uchar4 rounded(int3 sum) {
    return make_uchar4(byte(sum.x >> 22), byte(sum.y >> 22), byte(sum.z >> 22), 255);
}
__device__ inline void add(int3 &s, int r, int g, int b, int w) {
    s.x += r * w;
    s.y += g * w;
    s.z += b * w;
}
__device__ inline void write(float *out, Lies layout, const int *shades, unsigned pixel, uchar4 rgb) {
    out += size_t(pixel) * layout.step;
    out[0] = __int_as_float(shades[rgb.x]);
    out[layout.plane] = __int_as_float(shades[256 + rgb.y]);
    out[2 * layout.plane] = __int_as_float(shades[512 + rgb.z]);
}

__global__ void fit_across(const unsigned char *frame, const int *tables, uchar4 *rows, Fit p) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.wide || y >= p.rows) return;
    const Filter f(tables, p.across, x);
    const auto *line = frame + p.origin + size_t(y) * p.next;
    int3 s = make_int3(1<<21, 1<<21, 1<<21);
    for (unsigned i = 0; i < f.count; ++i) {
        const auto *v = line + size_t(f.start + i) * p.along;
        add(s, v[p.red], v[p.green], v[p.blue], f.weights[i]);
    }
    rows[p.into + y * p.wide + x] = rounded(s);
}

__global__ void fit_down(const uchar4 *rows, const int *tables, float *out, Fit p) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.wide || y >= p.tall) return;
    const Filter f(tables, p.down, y);
    int3 s = make_int3(1<<21, 1<<21, 1<<21);
    for (unsigned i = 0; i < f.count; ++i) {
        const uchar4 v = rows[(f.start + i) * p.wide + x];
        add(s, v.x, v.y, v.z, f.weights[i]);
    }
    write(out, p.fitted, tables + p.shades, y * p.wide + x, rounded(s));
}

__device__ inline int fine(const uchar4 *rows, unsigned wide, Filter f, unsigned channel) {
    int s = 1 << 15;
    for (unsigned i = 0; i < f.count; ++i) {
        const uchar4 v = rows[(f.start + i) * wide];
        s += (channel ? v.y : v.x) * f.weights[i];
    }
    return min(255 << 6, max(0, s >> 16));
}

__global__ void fit_down_planes(const uchar4 *rows, const int *tables, float *out, Planes p) {
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.wide || y >= p.tall) return;
    const Filter chroma(tables, p.chroma, y);
    const int l = fine(rows + x, p.wide, Filter(tables, p.luma, y), 0);
    const int u = fine(rows + p.u_rows + x, p.wide, chroma, 0);
    const int v = fine(rows + p.v_rows + x, p.wide, chroma, p.v_channel);
    const int *m = tables + p.matrix;
    float *pixel = out + (size_t(y) * p.wide + x) * p.fitted.step;
    #pragma unroll
    for (unsigned c = 0; c < 3; ++c, m += 4) {
        const int shade = byte((m[0]*l + m[1]*u + m[2]*v + m[3]) >> 19);
        pixel[c * p.fitted.plane] = __int_as_float(tables[p.shades + c * 256 + shade]);
    }
}
}
namespace sage_fit {
// Borrowed by ggml_backend_cuda_write_frame. All device ranges have already
// been leased by the placement owner. Never allocate or release inside a graph.
struct Submission {
    int device;
    const unsigned char *frame;
    const int *tables;
    uchar4 *scratch;
    size_t scratch_bytes;
    cudaEvent_t ready;
    Fit across[3];
    unsigned count;
    Planes planar;
};

inline bool conforms(const Submission &s, const ggml_cuda_frame_target &dst) {
    if (!s.frame || !s.tables || !s.scratch || !dst.data || !dst.width || !dst.height ||
        reinterpret_cast<std::uintptr_t>(s.scratch) % alignof(uchar4) != 0 ||
        s.device != dst.device || !s.count || s.count > 3) return false;
    const bool packed = s.count == 1;
    const auto &a = s.across[0];
    const auto &p = s.planar;
    const Lies layout = packed ? a.fitted : p.fitted;
    if ((packed ? a.tall : p.tall) != dst.height || (!packed && p.wide != dst.width) ||
        layout.step != 1 || layout.plane != size_t(dst.width) * dst.height) return false;
    size_t used = 0;
    for (unsigned i = 0; i < s.count; ++i) {
        const auto &pass = s.across[i];
        if (pass.wide != dst.width || !pass.rows || pass.into != used) return false;
        const size_t pixels = size_t(pass.rows) * pass.wide;
        if (pixels > s.scratch_bytes / sizeof(uchar4) - used) return false;
        used += pixels;
    }
    return packed || (p.u_rows == s.across[1].into && p.v_rows == s.across[s.count-1].into &&
                      p.v_channel == unsigned(s.count == 2));
}

// The fit owner proves all spans and tap bounds. Failure after any launch
// drains only this stream before returning the source to its owner.
inline bool queue(const ggml_cuda_frame_target *dst, void *opaque) {
    if (!dst || !opaque) return false;
    const auto &s = *static_cast<const Submission *>(opaque);
    if (!conforms(s, *dst)) return false;
    const auto stream = static_cast<cudaStream_t>(dst->stream);
    const dim3 group(32,8);
    const auto grid = [dst](unsigned rows){ return dim3((dst->width - 1)/32+1, (rows - 1)/8+1); };
    if (s.ready && cudaStreamWaitEvent(stream, s.ready, 0) != cudaSuccess) return false;
    for (unsigned i = 0; i < s.count; ++i) {
        const auto &a = s.across[i];
        fit_across<<<grid(a.rows),group,0,stream>>>(s.frame,s.tables,s.scratch,a);
        if (cudaGetLastError() != cudaSuccess) {
            cudaStreamSynchronize(stream);
            return false;
        }
    }
    if (s.count == 1) {
        fit_down<<<grid(dst->height),group,0,stream>>>(s.scratch,s.tables,dst->data,s.across[0]);
    } else {
        fit_down_planes<<<grid(dst->height),group,0,stream>>>(s.scratch,s.tables,dst->data,s.planar);
    }
    if (cudaGetLastError() == cudaSuccess) return true;
    cudaStreamSynchronize(stream);
    return false;
}
}

namespace sage_fit {
inline bool prepare(const ggml_cuda_frame_job *job, Submission &s) {
    constexpr size_t bytes = sizeof(s.across) + sizeof(s.count) + sizeof(s.planar);
    static_assert(bytes == 292 && offsetof(Submission, planar) + sizeof(Planes) - offsetof(Submission, across) == bytes);
    if (!job || !job->passes || job->passes_bytes != bytes) return false;
    s.device = job->device;
    s.frame = job->frame;
    s.tables = job->tables;
    s.scratch = static_cast<uchar4 *>(job->scratch);
    s.scratch_bytes = job->scratch_bytes;
    s.ready = static_cast<cudaEvent_t>(job->ready);
    std::memcpy(reinterpret_cast<unsigned char *>(&s) + offsetof(Submission, across), job->passes, bytes);
    return true;
}
}
