// Local Qwen3 adapter. Link unmodified Strata kernels from the pinned checkout.
#include <cuda_runtime.h>
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/dp4a.hpp"
#define API extern "C" __declspec(dllexport) int
namespace sk = strata::kernels;

API cr_norm(float *x, const float *w, int rows, int cols, cudaStream_t stream) {
    sk::rms_norm_weighted(x,w,rows,cols,1e-6f,stream);
    return cudaGetLastError();
}
API silu(float *x, int size, cudaStream_t stream) {
    sk::silu_inplace(x,size,stream);
    return cudaGetLastError();
}
API head(const float *x,const uint16_t *w,uint16_t *tmp,float *out,int n,int k,cudaStream_t stream) {
    sk::f32_to_bf16_bulk(x,tmp,k,stream);
    sk::bf16_gemv(tmp,w,out,k,n,stream);
    return cudaGetLastError();
}
// One normalized regular H4^tensor4 per 256 consecutive channels.
// A radix-4 butterfly subtracts twice the reflected element from the sum.
__global__ void rotate256(const float* x,float* y) {
    __shared__ float buf[256];
    const int t=threadIdx.x, i=blockIdx.x*256+t;
    float a=x[i];
    #pragma unroll
    for(int s=1;s<=64;s*=4){
        buf[t]=a;
        __syncthreads();
        int b=t & ~(3*s);
        float lo=buf[b]+buf[b+s], hi=buf[b+2*s]+buf[b+3*s];
        a=(lo+hi)*0.5f-buf[t^(3*s)];
        __syncthreads();
    }
    y[i]=a;
}
__global__ void to_i8(const float* y,signed char* q,float* scale,int k) {
    int t=threadIdx.x, row=blockIdx.x*k;
    float mx=1.e-9f;
    for(int j=t;j<k;j+=256) mx=fmaxf(mx,fabsf(y[row+j]));
    __shared__ float sh[8];
    for(int d=16;d;d/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    if((t&31)==0) sh[t/32]=mx;
    __syncthreads();
    mx=sh[t&7];
    for(int d=4;d;d/=2) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    float s=mx/127.f;
    if(!t) scale[blockIdx.x]=s;
    for(int j=t;j<k;j+=256) q[row+j]=(signed char)__float2int_rn(y[row+j]/s);
}
API pack(const float* x,float* tmp,signed char* q,float* scale,int rows,int k,cudaStream_t stream){
    rotate256<<<rows*(k/256),256,0,stream>>>(x,tmp);
    to_i8<<<rows,256,0,stream>>>(tmp,q,scale,k);
    return cudaGetLastError();
}
// Matrix-vector path. One warp per output, 16 weight bytes per lane.
__global__ void gemv(const int4* x,const int4* w,const float* sx,const float* sw,float* out,int n,int k16){
    int lane=threadIdx.x%32, i=blockIdx.x*8+threadIdx.x/32;
    if(i>=n)return;
    int a=0,b=0,c=0,d=0;
    for(int j=lane;j<k16;j+=32){
        int4 v=x[j], u=w[i*k16+j];
        a=STRATA_DP4A(u.x,v.x,a); b=STRATA_DP4A(u.y,v.y,b);
        c=STRATA_DP4A(u.z,v.z,c); d=STRATA_DP4A(u.w,v.w,d);
    }
    a+=b+c+d;
    for(int s=16;s;s/=2) a+=__shfl_down_sync(0xffffffffu,a,s);
    if(!lane)out[i]=float(a)*sx[0]*sw[i];
}
API mv(const int4* x,const int4* w,const float* sx,const float* sw,float* out,int n,int k,cudaStream_t stream){
    gemv<<<(n+7)/8,256,0,stream>>>(x,w,sx,sw,out,n,k/16);
    return cudaGetLastError();
}
