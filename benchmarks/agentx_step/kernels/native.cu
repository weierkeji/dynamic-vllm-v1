// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <vector>
#include <cstdio>
using U=unsigned long long;
using P=unsigned char*;
using namespace std;
#define D(a) do{CUresult rc=(a);if(rc!=CUDA_SUCCESS){const char* txt="";cuGetErrorString(rc,&txt); fprintf(stderr,"AX Driver %d %s\n",__LINE__,txt);return (int)rc;}}while(0)
#define C(a) do{cudaError_t rc=(a);if(rc!=cudaSuccess){fprintf(stderr,"AX Cuda %d %s\n",__LINE__,cudaGetErrorString(rc));return (int)rc;}}while(0)
extern "C" int create(U n,U d,U *out){
    CUmemAllocationProp prop{};
    prop.type=CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location={CU_MEM_LOCATION_TYPE_DEVICE,(int)d};
    prop.requestedHandleTypes=CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    prop.allocFlags.gpuDirectRDMACapable=1;
    D(cuMemCreate(out,n,&prop,0));return 0;
}
extern "C" int exportfd(U h,U* out){
    int fd=-1;
    D(cuMemExportToShareableHandle(&fd,h,CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,0));
    *out=fd;return 0;
}
extern "C" int fromfd(U fd,U* out){
    D(cuMemImportFromShareableHandle(out,(void*)fd,CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));return 0;
}
extern "C" int reserve(U n,U* out){D(cuMemAddressReserve(out,n,0,0,0));return 0;}
extern "C" int assign(U addr,U n,U h,U d){
    D(cuMemMap(addr,n,0,h,0));
    CUmemAccessDesc a{};
    a.location={CU_MEM_LOCATION_TYPE_DEVICE,(int)d};a.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    D(cuMemSetAccess(addr,n,&a,1));return 0;
}
extern "C" int detach(U addr,U n){D(cuMemUnmap(addr,n));return 0;}
extern "C" int giveup(U h){D(cuMemRelease(h));return 0;}
extern "C" int wipe(P addr,U n){C(cudaMemset(addr,0,n));C(cudaDeviceSynchronize());return 0;}
struct Part{U src,dst,n,width,rev;};
struct Tile{P s,d;int n,w;};
constexpr int Q=262144;
constexpr int B=16;
struct Plan {Tile *data;int count;};
template<int mode> __global__ void transfer(const Tile* jobs,U* errors){
    Tile t=jobs[blockIdx.x/B];
    bool aligned=(((U)t.s|(U)t.d|t.n|abs(t.w))&15)==0;
    int stride=aligned?16:1;
    U bad=0;
    for(int i=(blockIdx.x%B*blockDim.x+threadIdx.x)*stride;i<t.n;i+=stride*B*blockDim.x){
        int k=t.w==0 ? 0:(i/abs(t.w))*abs(t.w);
        P s=t.s+i+(t.w<0?k:0);
        P d=t.d+i+(t.w>0?k:0);
        if(aligned){
            auto x=*(uint4*)s;
            if(mode==1){
                auto y=*(uint4*)d;
                bad+=x.x!=y.x||x.y!=y.y||x.z!=y.z||x.w!=y.w;
            }else *(uint4*)d=x;
        }else if(mode==1)bad+=*s!=*d;
        else *d=*s;
    }
    if(mode==1 && bad)atomicAdd(errors,bad);
}
extern "C" int prepare(Part* ps,U len,U* out){
    vector<Tile> ts;
    for(U j=0;j<len;j++){
        auto p=ps[j];
        if(p.width && (Q%p.width || p.n%p.width))return 777;
        for(U k=0;k<p.n;k+=Q)ts.push_back({(P)(p.src+k+(p.rev&&p.width?k:0)),
            (P)(p.dst+k+(!p.rev&&p.width?k:0)),int(min<U>(Q,p.n-k)),int(p.width)*(p.rev?-1:1)});
    }
    if(ts.empty())return 778;
    auto plan=new Plan;
    plan->count=ts.size();
    C(cudaMalloc(&plan->data,ts.size()*sizeof(Tile)));
    C(cudaMemcpy(plan->data,ts.data(),ts.size()*sizeof(Tile),cudaMemcpyHostToDevice));
    *out=(U)plan;return 0;
}
extern "C" int run(Plan* p){transfer<0><<<B*p->count,256>>>(p->data,nullptr);C(cudaGetLastError());C(cudaDeviceSynchronize());return 0;}
extern "C" int verify(Plan* p,U* count){
    U* tmp; C(cudaMalloc(&tmp,8)); C(cudaMemset(tmp,0,8));
    transfer<1><<<B*p->count,256>>>(p->data,tmp);C(cudaGetLastError());
    C(cudaMemcpy(count,tmp,8,cudaMemcpyDeviceToHost));C(cudaFree(tmp));return 0;
}
extern "C" int upload(Part* parts,U len){
    for(U j=0;j<len;j++){
        auto p=parts[j];C(cudaMemcpyAsync((P)p.dst,(P)p.src,p.n,cudaMemcpyHostToDevice,0));
    }
    C(cudaDeviceSynchronize());return 0;
}
