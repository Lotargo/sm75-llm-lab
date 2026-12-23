// Qwen3 dense TQK6/7. One warp decodes a 128-weight circular trellis.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

template<int K> __device__ __forceinline__ float4 unpack(
        const unsigned char* block, const short4* table, int lane) {
    constexpr int bytes=4*K;
    const unsigned char* stream=block+2;
    const int bit=(31-lane)*K, i=bit/8;
    unsigned int window=stream[i] | (unsigned(stream[(i+1)%bytes])<<8) |
        (unsigned(stream[(i+2)%bytes])<<16);
    short4 v=table[(window>>(bit%8))&32767];
    float s=__half2float(*reinterpret_cast<const __half*>(block))*(1.f/8192.f);
    return make_float4(s*v.x,s*v.y,s*v.z,s*v.w);
}

template<int K> __global__ void expand(const unsigned char* w,const short4* table,
                                     float4* y, int count) {
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<count) y[i]=unpack<K>(w+(i/32)*(2+4*K),table,i%32);
}

__device__ __forceinline__ float reduce(float x){
    #pragma unroll
    for(int offset=16;offset;offset>>=1)
        x+=__shfl_down_sync(0xffffffff,x,offset);
    return x;
}

template<int K> __global__ void gemv(const unsigned char* w,const short4* table,
        const float4* x,float* y,int blocks) {
    __shared__ float sums[8];
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    float sum=0;
    for(int b=warp;b<blocks;b+=8){
        float4 v=unpack<K>(w+(blockIdx.x*blocks+b)*(2+4*K),table,lane);
        float4 a=x[32*b+lane];
        sum+=v.x*a.x+v.y*a.y+v.z*a.z+v.w*a.w;
    }
    sum=reduce(sum);
    if(!lane) sums[warp]=sum;
    __syncthreads();
    if(warp==0){
        sum=reduce(lane<8?sums[lane]:0.f);
        if(!lane) y[blockIdx.x]=sum;
    }
}

extern "C" __declspec(dllexport) int project(const unsigned char* w,const short4* lut,
        const float4* x,float* out,int n,int blocks,int bits,cudaStream_t stream){
    const int count=n*blocks*32;
    if(bits!=6 && bits!=7) return cudaErrorInvalidValue;
    if(x){
        if(bits==6) gemv<6><<<n,256,0,stream>>>(w,lut,x,out,blocks);
        else gemv<7><<<n,256,0,stream>>>(w,lut,x,out,blocks);
    }else{
        float4* dst=reinterpret_cast<float4*>(out);
        if(bits==6) expand<6><<<(count+255)/256,256,0,stream>>>(w,lut,dst,count);
        else expand<7><<<(count+255)/256,256,0,stream>>>(w,lut,dst,count);
    }
    return cudaGetLastError();
}
