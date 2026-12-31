// Standalone from the repository root: nvcc -std=c++17 -Iggml/include tests/test-cuda-frame-fit.cu -o test-frame-fit
#include "../ggml/src/ggml-cuda/frame-fit.cuh"
#include <cstdio>
#include <cstdlib>

#define REQUIRE(x) do { if (!(x)) { fprintf(stderr,"failed line %d: %s\n",__LINE__,#x); exit(1); } } while(false)
#define GPU(x) REQUIRE((x) == cudaSuccess)

int main() {
    using namespace sage_fit;
    int device;
    GPU(cudaGetDevice(&device));
    cudaStream_t stream;
    GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Hold a second slot with two padded rows of BGRA. The first slot
    // and all padding are zero. A wrong base, stride or channel must fail.
    unsigned char *host, *mapped;
    GPU(cudaHostAlloc(&host, 4096, cudaHostAllocMapped));
    GPU(cudaHostGetDevicePointer(&mapped, host, 0));
    std::memset(host, 0, 4096);
    int table[6+768] = {0,1,1,1,1<<22,1<<22};
    for (int i=0; i<768; ++i) {
        float value = float(i);
        std::memcpy(table+6+i,&value,sizeof(value));
    }
    for (int i=0; i<4; ++i) {
        auto *pixel = host+2048+12*(i/2)+4*(i%2);
        for (int c=0;c<3;++c) pixel[2-c]=10*i+c+1;
    }
    int *coefficients;
    uchar4 *scratch;
    float *output;
    GPU(cudaMalloc(&coefficients,sizeof(table)));
    GPU(cudaMalloc(&scratch,16));
    GPU(cudaMalloc(&output,13*sizeof(float)));
    GPU(cudaMemcpyAsync(coefficients,table,sizeof(table),cudaMemcpyHostToDevice,stream));
    GPU(cudaMemsetAsync(output,0,13*sizeof(float),stream));
    struct Parameters { Fit across[3]; unsigned count; Planes planar; } args{};
    args.count=1;
    args.across[0]={0,4,12,2,1,0,2,2,2,{1,0,4},{1,0,4},6,0,{1,4}};
    ggml_cuda_frame_job job{device,mapped+2048,coefficients,scratch,16,nullptr,&args,sizeof(args)};
    ggml_cuda_frame_target dst{output,stream,2,2,device};
    Submission s{};
    --job.passes_bytes;
    REQUIRE(!prepare(&job,s));
    ++job.passes_bytes;
    REQUIRE(prepare(&job,s));
    --s.scratch_bytes;
    REQUIRE(!queue(&dst,&s));
    ++s.scratch_bytes;
    s.scratch = reinterpret_cast<uchar4 *>(reinterpret_cast<unsigned char *>(scratch) + 1);
    REQUIRE(!conforms(s,dst));
    s.scratch = scratch;
    ++s.device;
    REQUIRE(!queue(&dst,&s));
    --s.device;
    REQUIRE(queue(&dst,&s));
    float got[13];
    GPU(cudaMemcpyAsync(got,output,sizeof(got),cudaMemcpyDeviceToHost,stream));
    GPU(cudaStreamSynchronize(stream));
    for (int c=0;c<3;++c)
        for (int i=0;i<4;++i) REQUIRE(got[4*c+i]==float(256*c+10*i+c+1));
    REQUIRE(got[12]==0);
    GPU(cudaFree(output));
    GPU(cudaFree(scratch));
    GPU(cudaFree(coefficients));
    GPU(cudaFreeHost(host));
    GPU(cudaStreamDestroy(stream));
    puts("CUDA frame: held offset, row stride, planar BGRA, capacity, device and end guard passed");
}
