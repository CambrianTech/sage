#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace frame_fit {
__device__ inline float channel(const float * row, float y, float u, float v) {
    return __saturatef(row[0]*y + row[1]*u + row[2]*v + row[3]);
}

template<ggml_cuda_frame_layout layout>
__device__ inline uchar4 sample(const ggml_cuda_frame_view & view, float x, float y) {
    // Inverse of the display rotation in pixel-center coordinates.
    const float sx = view.quarter_turns == 1 ? y : view.quarter_turns == 2 ? view.width-x : view.quarter_turns == 3 ? view.width-y : x;
    const float sy = view.quarter_turns == 1 ? view.height-x : view.quarter_turns == 2 ? view.height-y : view.quarter_turns == 3 ? x : y;
    float s = sx/view.width, t = sy/view.height;
    float3 rgb;
    if constexpr (layout == GGML_CUDA_FRAME_RGBA || layout == GGML_CUDA_FRAME_BGRA) {
        const float4 c = tex2D<float4>(view.planes[0], s, t);
        rgb = layout == GGML_CUDA_FRAME_BGRA ? make_float3(c.z,c.y,c.x) : make_float3(c.x,c.y,c.z);
    } else {
        const float luma = tex2D<float>(view.planes[0], s, t);
        // Half-size planes round up independently for odd capture extents.
        s = (sx + (view.chroma_siting >= 1 ? 0.5f : 0.f))/(view.width+(view.width&1u));
        t = (sy + (view.chroma_siting == 2 ? 0.5f : 0.f))/(view.height+(view.height&1u));
        float2 uv;
        if constexpr (layout == GGML_CUDA_FRAME_NV12) {
            uv = tex2D<float2>(view.planes[1], s, t);
        } else {
            uv = make_float2(tex2D<float>(view.planes[1], s, t), tex2D<float>(view.planes[2], s, t));
        }
        rgb = make_float3(channel(view.yuv[0],luma,uv.x,uv.y),
                          channel(view.yuv[1],luma,uv.x,uv.y),
                          channel(view.yuv[2],luma,uv.x,uv.y));
    }
    return make_uchar4(__float2uint_rn(rgb.x*255), __float2uint_rn(rgb.y*255),
                       __float2uint_rn(rgb.z*255), 255);
}

// Pillow rounds and clamps between axes, even for filters with negative lobes.
struct sum_rgb {
    int3 sum = make_int3(1<<21, 1<<21, 1<<21);

    __device__ void add(uchar4 c, int weight) {
        sum.x += weight*c.x;
        sum.y += weight*c.y;
        sum.z += weight*c.z;
    }
    __device__ static unsigned char finish(int v) { return min(255, max(0, v>>22)); }
    __device__ uchar4 result() const {
        return make_uchar4(finish(sum.x), finish(sum.y), finish(sum.z), 255);
    }
};

template<ggml_cuda_frame_layout layout>
__global__ void across(ggml_cuda_frame_view view, ggml_cuda_frame_fit fit) {
    const unsigned x = blockIdx.x*blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y*blockDim.y + threadIdx.y;
    const auto & a = fit.across;
    if (x >= a.outputs || y >= fit.down.samples) return;
    const int first = a.spans[2*x], count = a.spans[2*x+1];
    const float t = (fit.down.origin+y+0.5f);
    sum_rgb sum;
    for (int i = 0; i < count; ++i) {
        const float s = (a.origin+first+i+0.5f);
        sum.add(sample<layout>(view,s,t), a.weights[size_t(x)*a.reach+i]);
    }
    static_cast<uchar4 *>(fit.working)[size_t(y)*a.outputs+x] = sum.result();
}

struct norm {
    float mean[3], dev[3];
};

__global__ void down(ggml_cuda_frame_fit fit, float * dst, norm transform) {
    const unsigned x = blockIdx.x*blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y*blockDim.y + threadIdx.y;
    const unsigned width = fit.across.outputs;
    const auto & a = fit.down;
    if (x >= width || y >= a.outputs) return;
    const int first = a.spans[2*y], count = a.spans[2*y+1];
    const auto * working = static_cast<const uchar4 *>(fit.working);
    sum_rgb sum;
    for (int i = 0; i < count; ++i) {
        sum.add(working[size_t(first+i)*width+x], a.weights[size_t(y)*a.reach+i]);
    }
    const uchar4 c = sum.result();
    const size_t area = size_t(width)*a.outputs;
    const size_t index = size_t(y)*width+x;
    // Preserve reference operations even when the containing TU uses fast math.
    dst[index]        = __fdiv_rn(__fdiv_rn(c.x,255.f)-transform.mean[0],transform.dev[0]);
    dst[index+area]   = __fdiv_rn(__fdiv_rn(c.y,255.f)-transform.mean[1],transform.dev[1]);
    dst[index+2*area] = __fdiv_rn(__fdiv_rn(c.z,255.f)-transform.mean[2],transform.dev[2]);
}

inline bool valid(const ggml_cuda_frame_view & v, int device) {
    if (v.quarter_turns>3 || v.chroma_siting>2 || v.width>INT_MAX || v.height>INT_MAX || v.device != device || !v.planes[0] || !v.width || !v.height) return false;
    switch (v.layout) {
        case GGML_CUDA_FRAME_RGBA:
        case GGML_CUDA_FRAME_BGRA: return true;
        case GGML_CUDA_FRAME_NV12:
        case GGML_CUDA_FRAME_I420:
            if (!v.planes[1] || (v.layout == GGML_CUDA_FRAME_I420 && !v.planes[2])) return false;
            for (const auto & row : v.yuv) {
                for (float c : row) if (!std::isfinite(c)) return false;
                if (!(row[0] > 0)) return false;
            }
            return true;
        default: return false;
    }
}

inline bool covers(const ggml_cuda_frame_axis & a, unsigned extent, unsigned outputs) {
    return a.outputs == outputs && a.samples && a.samples <= extent && a.origin <= extent-a.samples &&
           a.reach && a.spans && a.weights && a.reach <= INT_MAX && a.samples <= INT_MAX;
}

inline bool launch(cudaStream_t stream, int device, const ggml_cuda_frame_view & view,
                   const ggml_cuda_frame_fit & fit, float * dst, unsigned w, unsigned h,
                   const float * mean, const float * dev) {
    if (!dst || !w || !h || h > 65535*8 || w > INT_MAX || !mean || !dev || !valid(view,device) ||
        !covers(fit.across,(view.quarter_turns&1) ? view.height : view.width,w) || !covers(fit.down,(view.quarter_turns&1) ? view.width : view.height,h) ||
        !fit.working || fit.working == dst || uintptr_t(fit.working)%alignof(uchar4) ||
        fit.down.samples > 65535*8 || size_t(w)*fit.down.samples > fit.working_bytes/sizeof(uchar4)) return false;
    for (int i=0;i<3;i++) {
        if (!std::isfinite(mean[i]) || !std::isfinite(dev[i]) || !(dev[i] > 0)) return false;
    }
    if (view.ready_event && cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(view.ready_event), 0) != cudaSuccess) return false;
    dim3 block(32,8), grid((w+31)/32,(fit.down.samples+7)/8);
    switch (view.layout) {
        case GGML_CUDA_FRAME_RGBA: across<GGML_CUDA_FRAME_RGBA><<<grid,block,0,stream>>>(view,fit); break;
        case GGML_CUDA_FRAME_BGRA: across<GGML_CUDA_FRAME_BGRA><<<grid,block,0,stream>>>(view,fit); break;
        case GGML_CUDA_FRAME_NV12: across<GGML_CUDA_FRAME_NV12><<<grid,block,0,stream>>>(view,fit); break;
        case GGML_CUDA_FRAME_I420: across<GGML_CUDA_FRAME_I420><<<grid,block,0,stream>>>(view,fit); break;
        default: return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    const norm transform{{mean[0],mean[1],mean[2]}, {dev[0],dev[1],dev[2]}};
    down<<<dim3(grid.x,(h+7)/8),block,0,stream>>>(fit,dst,transform);
    return cudaGetLastError() == cudaSuccess;
}
}
