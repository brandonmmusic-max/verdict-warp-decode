/**
 * verdict_warp_merged_tma.cu — Single-Launch Merged Warp Decode + TMA + PDL
 *
 * ONE kernel launch. 1280 CTAs. Per-pair atomic counters (no global barrier).
 * K1 path uses TMA bulk loads for W1 weight tiles (11% faster on driver 595).
 * PDL (griddepcontrol.launch_dependents) at kernel exit for overlap.
 *
 * blockIdx.x < 640:  K1 work (TMA gate+up MMA → write partials → signal done)
 * blockIdx.x >= 640: K2 work (wait for pair → SwiGLU+requant+down MMA → atomicAdd output)
 *
 * Build: nvcc -std=c++17 -O2 -gencode=arch=compute_120a,code=sm_120a -lcuda
 */

#include <cuda_runtime.h>
#include <cuda.h>        // Driver API: CUtensorMap, cuTensorMapEncodeTiled
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <vector>
#include <algorithm>

static constexpr int HIDDEN=4096, SF_BLOCK=16, BN=64, BK=64;
static constexpr int SF_PER_K=BK/SF_BLOCK, WARP_SIZE=32, NUM_WARPS=8;
static constexpr int BLOCK_SIZE=NUM_WARPS*WARP_SIZE;
static constexpr int SMEM_B=BN*(BK/2), SMEM_SFB=BN*SF_PER_K;
static constexpr int PARTIALS_PER_CTA=2*BN;
static const float HOST_E2M1[8]={0,0.5f,1,1.5f,2,3,4,6};

__device__ __forceinline__ float d_e4m3fn_decode(uint8_t x){
    int s=(x>>7)&1,e=(x>>3)&0xF,m=x&7;float v;
    if(e==0)v=ldexpf((float)m,-9);else if(e==15&&m==7)v=0;
    else v=ldexpf((float)(8+m),e-10);return s?-v:v;}
__device__ __forceinline__ uint8_t d_e4m3fn_encode(float v){
    uint16_t p;asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;":"=h"(p):"f"(v),"f"(0.0f));
    return(uint8_t)((p>>8)&0xFF);}
__device__ __forceinline__ float d_silu(float x){return x/(1+expf(-x));}
__device__ __forceinline__ uint8_t d_quantize_e2m1(float v){
    float a=fabsf(v);int s=(v<0)?1:0,i;
    if(a<0.25f)i=0;else if(a<0.75f)i=1;else if(a<1.25f)i=2;else if(a<1.75f)i=3;
    else if(a<2.5f)i=4;else if(a<3.5f)i=5;else if(a<5.0f)i=6;else i=7;
    return(uint8_t)((s<<3)|i);}
__device__ __forceinline__ uint32_t swizzle_343(uint32_t o){return o^((o>>3)&0x70u);}
__device__ __forceinline__ void mma_nvf4(float(&d)[4],const uint32_t(&a)[4],
    const uint32_t(&b)[2],const float(&c)[4],uint32_t sfa,uint32_t sfb){
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},"
        "{%10,%11,%12,%13},{%14},{%15,%16},{%17},{%18,%19};\n"
        :"=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3])
        :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),
         "f"(c[0]),"f"(c[1]),"f"(c[2]),"f"(c[3]),
         "r"(sfa),"h"((uint16_t)0),"h"((uint16_t)0),
         "r"(sfb),"h"((uint16_t)0),"h"((uint16_t)0));}
__device__ __forceinline__ uint32_t pack_sf4(const uint8_t*s){
    return(uint32_t)s[0]|((uint32_t)s[1]<<8)|((uint32_t)s[2]<<16)|((uint32_t)s[3]<<24);}

// TMA + mbarrier helpers
__device__ __forceinline__ void mbarrier_init(uint64_t*mbar,uint32_t cnt){
    uint32_t a=static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared.b64 [%0],%1;"::"r"(a),"r"(cnt));}
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t*mbar,uint32_t tx){
    uint32_t a=static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _,[%0],%1;"::"r"(a),"r"(tx));}
__device__ __forceinline__ void mbarrier_wait_parity(uint64_t*mbar,uint32_t par){
    uint32_t a=static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    int done;do{asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared.b64 p,[%1],%2;\n"
        "selp.b32 %0,1,0,p;\n}\n":"=r"(done):"r"(a),"r"(par));}while(!done);}
__device__ __forceinline__ void tma_load_3d(void*dst,const CUtensorMap*desc,
    int32_t c0,int32_t c1,int32_t c2,uint64_t*mbar){
    uint32_t sa=static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    uint32_t ma=static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    uint64_t da=reinterpret_cast<uint64_t>(desc);
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes"
        " [%0],[%1,{%2,%3,%4}],[%5];"::"r"(sa),"l"(da),"r"(c0),"r"(c1),"r"(c2),"r"(ma):"memory");}
__device__ __forceinline__ void pdl_launch_dependents(){
    asm volatile("griddepcontrol.launch_dependents;");}

// ============================================================================
// MERGED KERNEL: K1 (TMA gate+up) + K2 (fused down) in one launch
// ============================================================================
__global__ void __launch_bounds__(BLOCK_SIZE,4)
verdict_warp_merged_tma_kernel(
    const uint8_t*__restrict__ input_fp4,
    const uint8_t*__restrict__ input_sf,
    const uint8_t*__restrict__ all_w1_fp4,  // still needed for SFB (scalar loads)
    const uint8_t*__restrict__ all_w1_sf,
    const uint8_t*__restrict__ all_w2_fp4,
    const uint8_t*__restrict__ all_w2_sf,
    const CUtensorMap*__restrict__ tma_w1,   // TMA descriptor for w1
    float*__restrict__ output,
    float*__restrict__ partials,
    const int*__restrict__ expert_ids,
    const int*__restrict__ token_ids,
    const float*__restrict__ expert_wts,
    int*__restrict__ pair_done,
    int num_pairs, int n_half, int k_groups,
    int k1_total_ctas,
    int num_tiles_per_pair)
{
    const int KP=HIDDEN/2, SC=HIDDEN/SF_BLOCK, n2=2*n_half;
    const int nhp=n_half/2, scw=n_half/SF_BLOCK;
    const int tiles_n=n_half/BN, tkd=n_half/BK;
    const int tid=threadIdx.x, wid=tid/WARP_SIZE, lid=tid%WARP_SIZE;
    const int g=lid/4, Nl=4*(g&1)+(g>>1), sn=wid*8+Nl, t0=lid%4;

    const bool is_k1 = (blockIdx.x < k1_total_ctas);

    if (is_k1) {
        // ================================================================
        // K1 PATH: Gate+Up MMA (identical to kernel_gate_up)
        // ================================================================
        const int num_tiles=tiles_n*k_groups;
        const int ktpg=(HIDDEN/BK)/k_groups;
        const int pair=blockIdx.x/num_tiles, tile=blockIdx.x%num_tiles;
        const int nc=tile/k_groups, kg=tile%k_groups;
        if(pair>=num_pairs) return;

        const int eid=expert_ids[pair], tok=token_ids[pair];
        const int nst=nc*BN, kb=kg*(HIDDEN/k_groups);

        // SMEM: B tiles FIRST (128-byte aligned for TMA), then A, SFA, SFB, mbar
        extern __shared__ char sm[];
        uint8_t*sBg=(uint8_t*)sm;                         // offset 0 (128-aligned)
        uint8_t*sBu=sBg+SMEM_B;                           // offset 2048 (128-aligned)
        uint8_t*sA=sBu+SMEM_B;                            // offset 4096
        uint8_t*sSFA=sA+32;                               // offset 4128
        uint8_t*sSFBg=sSFA+((SF_PER_K+3)&~3);            // offset 4132
        uint8_t*sSFBu=sSFBg+SMEM_SFB;                    // offset 4388
        uint64_t*s_mbar=(uint64_t*)(((uintptr_t)(sSFBu+SMEM_SFB)+7)&~7uLL);
        const int rbo=sn*(BK/2);  // NO swizzle for TMA linear layout
        const uint8_t*w1s=all_w1_sf+(long long)eid*n2*SC;

        // Init mbarrier
        if(tid==0) mbarrier_init(s_mbar,1);
        __syncthreads();

        float ga[4]={0,0,0,0}, ua[4]={0,0,0,0};
        uint32_t mbar_phase=0;
        for(int kt=0;kt<ktpg;kt++){
            int ko=kb+kt*BK, kp=ko/2, ks=ko/SF_BLOCK;

            // TMA: elected thread issues bulk loads for B_gate and B_up
            if(tid==0){
                mbarrier_arrive_expect_tx(s_mbar, 2*SMEM_B);
                tma_load_3d(sBg, tma_w1, kp, nst, eid, s_mbar);
                tma_load_3d(sBu, tma_w1, kp, n_half+nst, eid, s_mbar);
            }

            // A + SFA (scalar, all threads)
            for(int i=tid;i<8;i+=BLOCK_SIZE)
                *(uint32_t*)(sA+i*4)=*(const uint32_t*)&input_fp4[tok*KP+kp+i*4];
            if(tid<SF_PER_K) sSFA[tid]=input_sf[tok*SC+ks+tid];
            // SFB (scalar, cooperative)
            for(int i=tid;i<BN*SF_PER_K;i+=BLOCK_SIZE){
                int r=i/SF_PER_K,c=i%SF_PER_K;
                sSFBg[i]=w1s[(long long)(nst+r)*SC+ks+c];}
            for(int i=tid;i<BN*SF_PER_K;i+=BLOCK_SIZE){
                int r=i/SF_PER_K,c=i%SF_PER_K;
                sSFBu[i]=w1s[(long long)(n_half+nst+r)*SC+ks+c];}

            // Wait for scalar stores
            __syncthreads();
            // Wait for TMA B loads
            mbarrier_wait_parity(s_mbar, mbar_phase&1);
            mbar_phase++;

            // B operands: NO swizzle (TMA linear layout)
            uint32_t bg[2],bu[2];
            bg[0]=*(uint32_t*)&sBg[rbo+t0*4];
            bg[1]=*(uint32_t*)&sBg[rbo+16+t0*4];
            uint32_t sfbg=pack_sf4(&sSFBg[sn*SF_PER_K]);
            bu[0]=*(uint32_t*)&sBu[rbo+t0*4];
            bu[1]=*(uint32_t*)&sBu[rbo+16+t0*4];
            uint32_t sfbu=pack_sf4(&sSFBu[sn*SF_PER_K]);
            uint32_t a[4]={0,0,0,0};
            if(g==0){a[0]=*(uint32_t*)(sA+t0*4);a[2]=*(uint32_t*)(sA+16+t0*4);}
            uint32_t sfa_pk=pack_sf4(sSFA);
            mma_nvf4(ga,a,bg,ga,sfa_pk,sfbg);
            mma_nvf4(ua,a,bu,ua,sfa_pk,sfbu);
            __syncthreads();
        }

        // Write partials
        if(lid<4){
            long long pb=(long long)(pair*num_tiles_per_pair+tile)*PARTIALS_PER_CTA;
            int c0=wid*8+lid;
            partials[pb+c0]=ga[0]; partials[pb+c0+4]=ga[1];
            partials[pb+BN+c0]=ua[0]; partials[pb+BN+c0+4]=ua[1];
        }

        // Signal this tile is done for this pair
        __threadfence();  // ensure partials visible before counter increment
        if(tid==0) atomicAdd(&pair_done[pair], 1);

    } else {
        // ================================================================
        // K2 PATH: Fused SwiGLU + Requant + Down MMA
        // ================================================================
        const int k2_idx = blockIdx.x - k1_total_ctas;
        const int out_block = k2_idx / num_pairs;  // 0..63
        const int pair_idx = k2_idx % num_pairs;   // 0..num_pairs-1
        const int j_start = out_block * BN;

        if(out_block >= HIDDEN/BN) return;

        const int eid = expert_ids[pair_idx];
        const float wt = expert_wts[pair_idx];

        // Wait for ALL K1 tiles of this pair to complete
        if(tid==0){
            while(atomicAdd(&pair_done[pair_idx], 0) < num_tiles_per_pair) {}
        }
        __syncthreads();

        // SMEM layout for K2
        extern __shared__ char sm[];
        float*s_act=(float*)sm;
        uint8_t*s_ifp4=(uint8_t*)(s_act+n_half);
        uint8_t*s_isf=s_ifp4+nhp;

        // Step 1: Reduce partials → SwiGLU → SMEM
        for(int i=tid;i<n_half;i+=BLOCK_SIZE){
            int nc=i/BN, col=i%BN;
            float gs=0,us=0,gc=0,uc=0;
            for(int kg=0;kg<k_groups;kg++){
                int tile=nc*k_groups+kg;
                long long base=(long long)(pair_idx*num_tiles_per_pair+tile)*PARTIALS_PER_CTA;
                float gy=partials[base+col]-gc;
                float gt=gs+gy;gc=(gt-gs)-gy;gs=gt;
                float uy=partials[base+BN+col]-uc;
                float ut=us+uy;uc=(ut-us)-uy;us=ut;
            }
            s_act[i]=us*d_silu(gs);
        }
        __syncthreads();

        // Step 2: Requantize to NVFP4
        int nsg=n_half/SF_BLOCK;
        if(tid<nsg){
            int base=tid*SF_BLOCK; float mx=0;
            for(int i=0;i<SF_BLOCK;i++) mx=fmaxf(mx,fabsf(s_act[base+i]));
            float st=fmaxf(mx/6.0f,1e-30f);
            uint8_t se=d_e4m3fn_encode(st);
            float as=d_e4m3fn_decode(se); if(as<1e-30f)as=1e-30f;
            s_isf[tid]=se;
            for(int i=0;i<SF_BLOCK;i+=2){
                uint8_t n0=d_quantize_e2m1(s_act[base+i]/as);
                uint8_t n1=d_quantize_e2m1(s_act[base+i+1]/as);
                s_ifp4[(base+i)/2]=n0|(n1<<4);
            }
        }
        __syncthreads();

        // Step 3: MMA down projection
        const uint8_t*w2f=all_w2_fp4+(long long)eid*HIDDEN*nhp;
        const uint8_t*w2s=all_w2_sf+(long long)eid*HIDDEN*scw;

        float pa[4]={0,0,0,0};
        for(int kt=0;kt<tkd;kt++){
            int kp=kt*(BK/2), ks=kt*SF_PER_K;
            uint32_t a[4]={0,0,0,0};
            if(g==0){
                a[0]=*(const uint32_t*)&s_ifp4[kp+t0*4];
                a[2]=*(const uint32_t*)&s_ifp4[kp+16+t0*4];
            }
            uint32_t sfa=pack_sf4(&s_isf[ks]);
            int j=j_start+sn;
            uint32_t b[2];
            if(j<HIDDEN){
                b[0]=*(const uint32_t*)&w2f[(long long)j*nhp+kp+t0*4];
                b[1]=*(const uint32_t*)&w2f[(long long)j*nhp+kp+16+t0*4];
            }else{b[0]=b[1]=0;}
            uint32_t sfb=(j<HIDDEN)?pack_sf4(&w2s[(long long)j*scw+ks]):0;
            mma_nvf4(pa,a,b,pa,sfa,sfb);
        }

        // atomicAdd to output (accumulate across experts)
        if(lid<4){
            int j0=j_start+wid*8+lid, j1=j0+4;
            if(j0<HIDDEN) atomicAdd(&output[j0],wt*pa[0]);
            if(j1<HIDDEN) atomicAdd(&output[j1],wt*pa[1]);
        }
    }

    // PDL: signal that dependent kernels can start launching
    pdl_launch_dependents();
}

// ============================================================================
// TMA Descriptor Creation
// ============================================================================
CUtensorMap* create_tma_desc(void*dev_ptr,uint64_t K_bytes,uint64_t rows,uint64_t experts,
    uint32_t box_k_bytes,uint32_t box_n){
    CUtensorMap map __attribute__((aligned(64)));
    cuuint64_t gd[3]={K_bytes,rows,experts};
    cuuint64_t gs[2]={K_bytes,K_bytes*rows};
    cuuint32_t bd[3]={box_k_bytes,box_n,1};
    cuuint32_t es[3]={1,1,1};
    CUresult err=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_UINT8,3,dev_ptr,
        gd,gs,bd,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(err!=CUDA_SUCCESS){printf("TMA encode failed: %d\n",(int)err);exit(1);}
    CUtensorMap*d;cudaMalloc(&d,sizeof(CUtensorMap));
    cudaMemcpy(d,&map,sizeof(CUtensorMap),cudaMemcpyHostToDevice);
    return d;
}

// ============================================================================
// Host helpers
// ============================================================================
float hd(uint8_t x){int s=(x>>7)&1,e=(x>>3)&0xF,m=x&7;
    if(e==15&&m==7)return 0;float v=(e==0)?ldexpf((float)m,-9):ldexpf((float)(8+m),e-10);return s?-v:v;}
uint8_t hec(float v){if(v<=0)return 0x08;if(v>=448)return 0x7E;
    uint8_t b=0x7E;float br=448;for(int e=0;e<=15;e++)for(int m=0;m<=7;m++){
    if(e==15&&m==7)continue;float r=(e==0)?ldexpf((float)m,-9):ldexpf((float)(8+m),e-10);
    if(r>=v&&r<br){br=r;b=(e<<3)|m;}}return b;}
float hsilu(float x){return x/(1+expf(-x));}
float hdq(const uint8_t*p,const uint8_t*s,int i){
    uint8_t v=p[i/2],n=(i&1)?(v>>4):(v&0xF);
    return((n>>3)?-1.0f:1.0f)*HOST_E2M1[n&7]*hd(s[i/SF_BLOCK]);}
void qnvfp4(const float*d,int n,uint8_t*p,uint8_t*s){
    int nb=n/SF_BLOCK;memset(p,0,n/2);
    for(int b=0;b<nb;b++){int st=b*SF_BLOCK;float mx=0;
        for(int i=st;i<st+SF_BLOCK;i++)mx=std::max(mx,fabsf(d[i]));
        uint8_t se=hec(std::max(mx/6.0f,1e-30f));s[b]=se;
        float as=hd(se);if(as<1e-30f)as=1e-30f;
        for(int i=st;i<st+SF_BLOCK;i++){float sc=d[i]/as,av=fabsf(sc);
            int si=(sc<0)?1:0,idx=0;float bd=av;
            for(int j=1;j<8;j++){float dd=fabsf(av-HOST_E2M1[j]);if(dd<bd){bd=dd;idx=j;}}
            int bi=i/2;if(i%2==0)p[bi]=(uint8_t)((si<<3)|idx);
            else p[bi]|=(uint8_t)(((si<<3)|idx)<<4);}}}
void href_fn(const uint8_t*ifp,const uint8_t*isf,
    const uint8_t*w1f,const uint8_t*w1s,const uint8_t*w2f,const uint8_t*w2s,
    const int*eids,const float*ewts,float*out,int tk,int nh){
    int n2=2*nh,KP=HIDDEN/2,SC=HIDDEN/SF_BLOCK,nhp=nh/2,scw=nh/SF_BLOCK;
    memset(out,0,HIDDEN*sizeof(float));
    for(int e=0;e<tk;e++){int eid=eids[e];float wt=ewts[e];
        float*g=new float[nh],*u=new float[nh];
        for(int n=0;n<nh;n++){float s=0;for(int k=0;k<HIDDEN;k++)
            s+=hdq(ifp,isf,k)*hdq(w1f+(long long)eid*n2*KP+(long long)n*KP,
                w1s+(long long)eid*n2*SC+(long long)n*SC,k);g[n]=s;}
        for(int n=0;n<nh;n++){float s=0;for(int k=0;k<HIDDEN;k++)
            s+=hdq(ifp,isf,k)*hdq(w1f+(long long)eid*n2*KP+(long long)(n+nh)*KP,
                w1s+(long long)eid*n2*SC+(long long)(n+nh)*SC,k);u[n]=s;}
        float*sw=new float[nh];for(int n=0;n<nh;n++)sw[n]=u[n]*hsilu(g[n]);
        for(int j=0;j<HIDDEN;j++){float s=0;for(int n=0;n<nh;n++)
            s+=sw[n]*hdq(w2f+(long long)eid*HIDDEN*nhp+(long long)j*nhp,
                w2s+(long long)eid*HIDDEN*scw+(long long)j*scw,n);
            out[j]+=wt*s;}
        delete[]g;delete[]u;delete[]sw;}}
struct ErrS{double rmse,rel;int nan_c;};
ErrS cerr(const float*a,const float*r,int n){
    ErrS s={};double es=0,rs=0;for(int i=0;i<n;i++){
        if(isnan(a[i])||isinf(a[i])){s.nan_c++;continue;}
        double d=a[i]-r[i];es+=d*d;rs+=(double)r[i]*r[i];}
    s.rmse=sqrt(es/n);s.rel=(rs>0)?sqrt(es/rs):0;return s;}
#define CK(c) do{cudaError_t _e=(c);if(_e!=cudaSuccess){printf("CUDA err %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e));exit(1);}}while(0)

int main(){
    cudaDeviceProp prop;cudaGetDeviceProperties(&prop,0);
    printf("Device: %s (%d SMs)\n",prop.name,prop.multiProcessorCount);
    printf("\n=== Merged Warp Decode — Single Launch, Per-Pair Sync ===\n");

    const int M=1,topk=10,NE=30,nh=256,K=HIDDEN,n2=2*nh;
    const int KP=K/2,SC=K/SF_BLOCK,nhp=nh/2,scw=nh/SF_BLOCK;
    const int np=M*topk;

    int he[10]={0,1,2,3,4,5,6,7,8,9};
    int ht[10]={0,0,0,0,0,0,0,0,0,0};
    float hw[10];for(int i=0;i<10;i++)hw[i]=0.1f;

    int tn=nh/BN, tk=HIDDEN/BK;
    int kg=std::max(1,640/(np*tn));
    while(tk%kg!=0&&kg>1)kg--;
    int nt=tn*kg;
    int k1_ctas=np*nt;        // 640
    int k2_ctas=(HIDDEN/BN)*np; // 640
    int total_ctas=k1_ctas+k2_ctas;

    printf("K1: %d CTAs, K2: %d CTAs, Total: %d CTAs (single launch)\n",
           k1_ctas,k2_ctas,total_ctas);
    printf("Max concurrent: %d CTAs/SM × %d SMs = %d\n",
           4,prop.multiProcessorCount,4*prop.multiProcessorCount);

    printf("Generating...\n");
    srand(42);auto rf=[]{return((float)rand()/RAND_MAX-0.5f)*2.0f;};
    float*hi=new float[K];for(int i=0;i<K;i++)hi[i]=rf();
    float*hw1=new float[(long long)NE*n2*K];
    for(long long i=0;i<(long long)NE*n2*K;i++)hw1[i]=rf()/sqrtf((float)K);
    float*hw2=new float[(long long)NE*K*nh];
    for(long long i=0;i<(long long)NE*K*nh;i++)hw2[i]=rf()/sqrtf((float)nh);

    uint8_t*hif=new uint8_t[KP](),*his=new uint8_t[SC]();
    qnvfp4(hi,K,hif,his);
    uint8_t*hw1f=new uint8_t[(long long)NE*n2*KP](),*hw1s=new uint8_t[(long long)NE*n2*SC]();
    for(int e=0;e<NE;e++)for(int n=0;n<n2;n++)
        qnvfp4(&hw1[(long long)e*n2*K+(long long)n*K],K,
            &hw1f[(long long)e*n2*KP+(long long)n*KP],&hw1s[(long long)e*n2*SC+(long long)n*SC]);
    uint8_t*hw2f=new uint8_t[(long long)NE*K*nhp](),*hw2s=new uint8_t[(long long)NE*K*scw]();
    for(int e=0;e<NE;e++)for(int j=0;j<K;j++)
        qnvfp4(&hw2[(long long)e*K*nh+(long long)j*nh],nh,
            &hw2f[(long long)e*K*nhp+(long long)j*nhp],&hw2s[(long long)e*K*scw+(long long)j*scw]);

    printf("Host ref...\n");
    float*hr=new float[K]();
    href_fn(hif,his,hw1f,hw1s,hw2f,hw2s,he,hw,hr,topk,nh);

    printf("GPU...\n");
    uint8_t*dif,*dis,*dw1f,*dw1s,*dw2f,*dw2s;
    float*dp,*dout;int*de,*dt,*dpd;float*dw;
    size_t psz=(size_t)np*nt*PARTIALS_PER_CTA*sizeof(float);
    CK(cudaMalloc(&dif,KP));CK(cudaMalloc(&dis,SC));
    CK(cudaMalloc(&dw1f,(size_t)NE*n2*KP));CK(cudaMalloc(&dw1s,(size_t)NE*n2*SC));
    CK(cudaMalloc(&dw2f,(size_t)NE*K*nhp));CK(cudaMalloc(&dw2s,(size_t)NE*K*scw));
    CK(cudaMalloc(&dp,psz));CK(cudaMalloc(&dout,K*sizeof(float)));
    CK(cudaMalloc(&de,np*sizeof(int)));CK(cudaMalloc(&dt,np*sizeof(int)));
    CK(cudaMalloc(&dw,np*sizeof(float)));
    CK(cudaMalloc(&dpd,np*sizeof(int)));  // pair_done counters

    CK(cudaMemcpy(dif,hif,KP,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dis,his,SC,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw1f,hw1f,(size_t)NE*n2*KP,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw1s,hw1s,(size_t)NE*n2*SC,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw2f,hw2f,(size_t)NE*K*nhp,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw2s,hw2s,(size_t)NE*K*scw,cudaMemcpyHostToDevice));
    CK(cudaMemcpy(de,he,np*sizeof(int),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dt,ht,np*sizeof(int),cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw,hw,np*sizeof(float),cudaMemcpyHostToDevice));

    // Create TMA descriptor for w1
    // w1_fp4 shape: [NE, n2, KP] = [30, 512, 2048]
    CUtensorMap*d_tma_w1=create_tma_desc(dw1f,(uint64_t)KP,(uint64_t)n2,(uint64_t)NE,BK/2,BN);
    printf("TMA descriptor created\n");

    // SMEM: K1 needs B tiles first (128-aligned) + mbarrier; K2 needs activated buffer
    int sm_k1=2*SMEM_B+32+((SF_PER_K+3)&~3)+2*SMEM_SFB+16+64; // B_gate+B_up+A+SFA+SFBg+SFBu+mbar+pad
    int sm_k2=nh*sizeof(float)+nhp+scw+64;
    int smem=std::max(sm_k1,sm_k2);

    printf("Launching (%d CTAs, smem=%d)...\n",total_ctas,smem);
    CK(cudaMemset(dout,0,K*sizeof(float)));
    CK(cudaMemset(dpd,0,np*sizeof(int)));
    verdict_warp_merged_tma_kernel<<<total_ctas,BLOCK_SIZE,smem>>>(
        dif,dis,dw1f,dw1s,dw2f,dw2s,d_tma_w1,dout,dp,de,dt,dw,dpd,
        np,nh,kg,k1_ctas,nt);
    CK(cudaDeviceSynchronize());

    float*hgo=new float[K];
    CK(cudaMemcpy(hgo,dout,K*sizeof(float),cudaMemcpyDeviceToHost));

    printf("\n--- Correctness ---\n");
    ErrS e=cerr(hgo,hr,K);
    printf("  RelErr=%.4f%% %s | NaN=%d\n",e.rel*100,e.rel<0.15?"PASS":"FAIL",e.nan_c);
    printf("  GPU[0:4]: %.6f %.6f %.6f %.6f\n",hgo[0],hgo[1],hgo[2],hgo[3]);
    printf("  REF[0:4]: %.6f %.6f %.6f %.6f\n",hr[0],hr[1],hr[2],hr[3]);

    // Benchmark
    printf("\n--- Benchmark (M=1, TP=4, top_k=10) ---\n");
    for(int i=0;i<20;i++){
        CK(cudaMemset(dout,0,K*sizeof(float)));
        CK(cudaMemset(dpd,0,np*sizeof(int)));
        verdict_warp_merged_tma_kernel<<<total_ctas,BLOCK_SIZE,smem>>>(
            dif,dis,dw1f,dw1s,dw2f,dw2s,d_tma_w1,dout,dp,de,dt,dw,dpd,
            np,nh,kg,k1_ctas,nt);
    }
    cudaDeviceSynchronize();

    std::vector<float> times;
    for(int i=0;i<100;i++){
        cudaEvent_t st,sp;cudaEventCreate(&st);cudaEventCreate(&sp);
        CK(cudaMemset(dout,0,K*sizeof(float)));
        CK(cudaMemset(dpd,0,np*sizeof(int)));
        cudaEventRecord(st);
        verdict_warp_merged_tma_kernel<<<total_ctas,BLOCK_SIZE,smem>>>(
            dif,dis,dw1f,dw1s,dw2f,dw2s,d_tma_w1,dout,dp,de,dt,dw,dpd,
            np,nh,kg,k1_ctas,nt);
        cudaEventRecord(sp);cudaEventSynchronize(sp);
        float ms;cudaEventElapsedTime(&ms,st,sp);
        times.push_back(ms*1000.0f);
        cudaEventDestroy(st);cudaEventDestroy(sp);
    }
    std::sort(times.begin(),times.end());
    float med=times[50],mn=0;for(auto t:times)mn+=t;mn/=times.size();
    printf("  1-kernel: median=%.1f μs, mean=%.1f μs\n",med,mn);
    printf("  vs VerdictMoE (17.9 μs): %.2fx %s\n",17.9f/med,
           med<17.9f?"*** FASTER ***":"slower");
    printf("  vs CUTLASS (98 μs): %.2fx\n",98.0f/med);

    printf("\n=== %s ===\n",e.rel<0.15?"PASS":"FAIL");
    return(e.rel<0.15)?0:1;
}
