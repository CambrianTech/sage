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
    // Identity, followed by a two-tap half-size filter. Crop is a view of the same tables.
    const int tables[] = {0,1,1,1, 1<<22,1<<22, 0,2, 1<<21,1<<21};
    int *coeff;
    void *scratch;
    GPU(cudaMalloc(&coeff,sizeof(tables)));
    GPU(cudaMalloc(&scratch,4*sizeof(uchar4)));
    GPU(cudaMemcpyAsync(coeff,tables,sizeof(tables),cudaMemcpyHostToDevice,producer));
    GPU(cudaEventRecord(ready,producer));
    const ggml_cuda_frame_axis full{0,2,2,1,coeff,coeff+4};
    const ggml_cuda_frame_axis half{0,2,1,2,coeff+6,coeff+8};
    const ggml_cuda_frame_axis first{0,1,1,1,coeff,coeff+4};
    ggml_cuda_frame_fit fit{full,full,scratch,4*sizeof(uchar4)};
    float *dst=nullptr;
    GPU(cudaMalloc(&dst,3*4*sizeof(float)));
    const float mean[]={0.5f,0.25f,0},dev[]={0.25f,0.25f,0.5f};
    ggml_cuda_frame_view view{GGML_CUDA_FRAME_RGBA,0,{packed.texture},2,2,{},ready};
    auto check=[&](unsigned w,unsigned h,const float *expect){
        REQUIRE(frame_fit::launch(stream,0,view,fit,dst,w,h,mean,dev));
        float got[12];
        GPU(cudaMemcpyAsync(got,dst,3*w*h*sizeof(float),cudaMemcpyDeviceToHost,stream));
        GPU(cudaStreamSynchronize(stream));
        for(unsigned i=0;i<3*w*h;++i) REQUIRE(std::fabs(got[i]-expect[i])<0.0001f);
    };
    float planar[]={2,-2,-2,2,-1,-1,3,3,0,2,0,2};
    check(2,2,planar);
    fit.across=fit.down=half;
    const float m=128.f/255.f;
    float mid[]={(m-.5f)*4,(m-.25f)*4,m*2};check(1,1,mid);
    fit.across=fit.down=first;
    float red[]={2,-1,0};check(1,1,red);
    fit.across.origin=1;
    float right[]={-2,-1,2};check(1,1,right);
    fit.across.origin=2;
    REQUIRE(!frame_fit::launch(stream,0,view,fit,dst,1,1,mean,dev));
    fit.across.origin=0;
    view.quarter_turns=1;
    float green[]={-2,3,0};check(1,1,green);
    view.quarter_turns=0;
    view.layout=GGML_CUDA_FRAME_BGRA;
    float blue[]={-2,-1,2};check(1,1,blue);
    view={GGML_CUDA_FRAME_NV12,0,{y.texture,uv.texture},2,2,
        {{255.f/219,0,1,-16.f/219-128.f/255},
         {255.f/219,-0.5f,-0.5f,-16.f/219+128.f/255},
         {255.f/219,1,0,-16.f/219-128.f/255}},ready};
    fit.across=fit.down=full;
    float gray[]={-2,2,-2,2,-1,3,-1,3,0,2,0,2};check(2,2,gray);
    view.layout=GGML_CUDA_FRAME_I420;
    REQUIRE(!frame_fit::valid(view,0));
    view.planes[1]=u.texture;view.planes[2]=v.texture;check(2,2,gray);
    REQUIRE(!frame_fit::valid(view,1));
    view.quarter_turns=4; REQUIRE(!frame_fit::valid(view,0));
    view.quarter_turns=0;view.width=0; REQUIRE(!frame_fit::valid(view,0));
    view.width=2;view.yuv[0][1]=NAN;REQUIRE(!frame_fit::valid(view,0));
    GPU(cudaFree(coeff));GPU(cudaFree(scratch));GPU(cudaFree(dst));GPU(cudaEventDestroy(ready));GPU(cudaStreamDestroy(producer));GPU(cudaStreamDestroy(stream));
    puts("PASS: RGBA planar, Q22 reduction, ROI, rotation, BGRA, NV12, I420, 6 refusals");
}
