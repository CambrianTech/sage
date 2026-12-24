#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace frame_fit {
struct transform {
    float3 gain;
    float3 bias;
};

__device__ inline float channel(const float * row, float y, float u, float v) {
    return __saturatef(row[0]*y + row[1]*u + row[2]*v + row[3]);
}

template<ggml_cuda_frame_layout layout>
__global__ void fit(ggml_cuda_frame_view view, float * dst, unsigned width, unsigned height, transform norm) {
    const unsigned x = blockIdx.x*blockDim.x + threadIdx.x;
    const unsigned y = blockIdx.y*blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    const float s = view.left + (x+0.5f)*((view.right-view.left)/width);
    const float t = view.top + (y+0.5f)*((view.bottom-view.top)/height);
    float3 rgb;
    if constexpr (layout == GGML_CUDA_FRAME_RGBA || layout == GGML_CUDA_FRAME_BGRA) {
        const float4 c = tex2D<float4>(view.planes[0], s, t);
        rgb = layout == GGML_CUDA_FRAME_BGRA ? make_float3(c.z,c.y,c.x) : make_float3(c.x,c.y,c.z);
    } else {
        const float luma = tex2D<float>(view.planes[0], s, t);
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
    const size_t area = size_t(width)*height;
    const size_t i = size_t(y)*width+x;
    dst[i]        = rgb.x*norm.gain.x + norm.bias.x;
    dst[i+area]   = rgb.y*norm.gain.y + norm.bias.y;
    dst[i+2*area] = rgb.z*norm.gain.z + norm.bias.z;
}

inline bool valid(const ggml_cuda_frame_view & v, int device) {
    if (v.device != device || !v.planes[0] ||
        !(0 <= v.left && v.left < v.right && v.right <= 1 &&
          0 <= v.top && v.top < v.bottom && v.bottom <= 1)) return false;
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

inline bool launch(cudaStream_t stream, int device, const ggml_cuda_frame_view & view,
                   float * dst, unsigned w, unsigned h, const float * mean, const float * dev) {
    if (!dst || !w || !h || h > 65535*8 || w > INT_MAX || !mean || !dev || !valid(view,device)) return false;
    for (int i=0;i<3;i++) {
        if (!std::isfinite(mean[i]) || !std::isfinite(dev[i]) || !(dev[i] > 0)) return false;
    }
    const float3 k = make_float3(1/dev[0],1/dev[1],1/dev[2]);
    const transform norm{k,make_float3(-mean[0]*k.x,-mean[1]*k.y,-mean[2]*k.z)};
    if (view.ready_event && cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(view.ready_event), 0) != cudaSuccess) return false;
    dim3 block(32,8), grid((w+31)/32,(h+7)/8);
    switch(view.layout) {
        case GGML_CUDA_FRAME_RGBA: fit<GGML_CUDA_FRAME_RGBA><<<grid,block,0,stream>>>(view,dst,w,h,norm); break;
        case GGML_CUDA_FRAME_BGRA: fit<GGML_CUDA_FRAME_BGRA><<<grid,block,0,stream>>>(view,dst,w,h,norm); break;
        case GGML_CUDA_FRAME_NV12: fit<GGML_CUDA_FRAME_NV12><<<grid,block,0,stream>>>(view,dst,w,h,norm); break;
        case GGML_CUDA_FRAME_I420: fit<GGML_CUDA_FRAME_I420><<<grid,block,0,stream>>>(view,dst,w,h,norm); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}
}
