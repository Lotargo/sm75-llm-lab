#include "../strata-q4/engine/src/kernels/cuda/cr75.cu"
extern "C" __declspec(dllexport) void test75(int l,const void*x,float*y,int m,int ld,int fmt,void*cs){
 cr75_init(); if(!cr75_run(l,x,y,m,ld,fmt,cs))abort();
}

template<int B> void bench(Layer& a,const void*x,float*y,int m,int mode,cudaStream_t cs){
 pack75<B><<<m*16,256,0,cs>>>(x,q,scales,K,0);
 if(!mode)mv75<B><<<dim3(N/8,m),256,0,cs>>>(q,a.w,scales,a.s,y);
 else tc75<B><<<dim3(N/128,(m+31)/32),128,0,cs>>>(q,a.w,scales,a.s,y,m);
 check(cudaPeekAtLastError());
}
extern "C" __declspec(dllexport) void bench75(int l,const void*x,float*y,int m,int mode,void*cs){
 cr75_init();
 if(l==0)bench<4>(layers[l],x,y,m,mode,(cudaStream_t)cs);
 else bench<8>(layers[l],x,y,m,mode,(cudaStream_t)cs);
}
