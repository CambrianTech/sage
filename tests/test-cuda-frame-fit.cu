// Standalone GPU test from repository root: nvcc -std=c++17 tests/test-cuda-frame-fit.cu -o test-frame-fit
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include "../ggml/include/ggml-cuda.h"
#include "../ggml/src/ggml-cuda/frame-fit.cuh"
#define REQUIRE(expr) do {if (!(expr)) {fprintf(stderr,"failed line %d: %s\n",__LINE__,#expr);exit(1);}}while(false)
#define GPU(op) do {auto e=(op); if(e!=cudaSuccess){fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(false)

template<class T> struct Plane {
    cudaArray_t array{};
    cudaTextureObject_t texture{};
    Plane(const T * data, int w, int h, cudaStream_t stream) {
        auto desc = cudaCreateChannelDesc<T>();
        GPU(cudaMallocArray(&array,&desc,w,h));
        GPU(cudaMemcpy2DToArrayAsync(array,0,0,data,w*sizeof(T),w*sizeof(T),h,cudaMemcpyHostToDevice,stream));
        cudaResourceDesc r{};
        r.resType = cudaResourceTypeArray;
        r.res.array.array = array;
        cudaTextureDesc t{};
        t.normalizedCoords = 1;
        t.filterMode = cudaFilterModeLinear;
        t.readMode = cudaReadModeNormalizedFloat;
        t.addressMode[0]=t.addressMode[1]=cudaAddressModeClamp;
        GPU(cudaCreateTextureObject(&texture,&r,&t,nullptr));
    }
    ~Plane(){cudaDestroyTextureObject(texture);cudaFreeArray(array);}
};
int main() {
    cudaStream_t stream, producer;
    GPU(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));
    GPU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t ready;
    GPU(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    const uchar4 rgba[]={{255,0,0,255},{0,0,255,255},{0,255,0,255},{255,255,255,255}};
    const unsigned char ys[]={16,235,16,235}, us[]={128}, vs[]={128};
    const uchar2 uvs[]={{128,128}};
    Plane<uchar4> packed(rgba,2,2,producer);
    Plane<unsigned char> y(ys,2,2,producer),u(us,1,1,producer),v(vs,1,1,producer);
    Plane<uchar2> uv(uvs,1,1,producer);
    GPU(cudaEventRecord(ready,producer));
    float *dst=nullptr;
    GPU(cudaMalloc(&dst,3*4*sizeof(float)));
    const float mean[]={0.5f,0.25f,0},dev[]={0.25f,0.25f,0.5f};
    ggml_cuda_frame_view view{GGML_CUDA_FRAME_RGBA,0,{packed.texture},0,0,1,1,{},ready};
    auto check=[&](unsigned w,unsigned h,const float *expect){
        REQUIRE(frame_fit::launch(stream,0,view,dst,w,h,mean,dev));
        float got[12];
        GPU(cudaMemcpyAsync(got,dst,3*w*h*sizeof(float),cudaMemcpyDeviceToHost,stream));
        GPU(cudaStreamSynchronize(stream));
        for(unsigned i=0;i<3*w*h;++i) REQUIRE(std::fabs(got[i]-expect[i])<0.0001f);
    };
    float planar[]={2,-2,-2,2,-1,-1,3,3,0,2,0,2};
    check(2,2,planar);
    float mid[]={0,1,1};check(1,1,mid);
    view.right=view.bottom=0.5f;
    float red[]={2,-1,0};check(1,1,red);
    view.layout=GGML_CUDA_FRAME_BGRA;
    float blue[]={-2,-1,2};check(1,1,blue);
    view={GGML_CUDA_FRAME_NV12,0,{y.texture,uv.texture},0,0,1,1,
        {{255.f/219,0,1,-16.f/219-128.f/255},
         {255.f/219,-0.5f,-0.5f,-16.f/219+128.f/255},
         {255.f/219,1,0,-16.f/219-128.f/255}},ready};
    float gray[]={-2,2,-2,2,-1,3,-1,3,0,2,0,2};check(2,2,gray);
    view.layout=GGML_CUDA_FRAME_I420;
    REQUIRE(!frame_fit::valid(view,0));
    view.planes[1]=u.texture;view.planes[2]=v.texture;check(2,2,gray);
    REQUIRE(!frame_fit::valid(view,1));
    view.left=NAN; REQUIRE(!frame_fit::valid(view,0));
    view.left=1; REQUIRE(!frame_fit::valid(view,0));
    view.left=0;view.yuv[0][1]=NAN;REQUIRE(!frame_fit::valid(view,0));
    GPU(cudaFree(dst));GPU(cudaEventDestroy(ready));GPU(cudaStreamDestroy(producer));GPU(cudaStreamDestroy(stream));
    puts("PASS: RGBA planar, bilinear, ROI, BGRA, NV12, I420, 5 refusals");
}
