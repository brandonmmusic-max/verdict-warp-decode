/**
 * verdict_warp_fused.cu — Fully Fused Neuron-Centric MoE for SM120 NVFP4
 *
 * ONE kernel, ZERO barriers, ZERO GMEM intermediate.
 *
 * Each CTA owns BN_OUT=64 output neurons (8 warps × 8 neurons/warp).
 * For each routed expert:
 *   Phase A: ALL 8 warps cooperate to compute gate+up (n_half=256 values)
 *            → results stored in SMEM (2KB FP32)
 *   Phase B: SwiGLU activation in SMEM (256 FP32 values)
 *   Phase C: Requantize to NVFP4 in SMEM (128 bytes FP4 + 16 bytes SF)
 *   Phase D: Each warp MMA's its 8 output neurons × 256 intermediate
 *            → accumulates in registers with routing weight
 * After all experts: write final output (no atomicAdd, no reduction).
 *
 * Grid: (HIDDEN / BN_OUT) × M = 64 × 1 = 64 CTAs at M=1 TP=4
 *
 * Why this beats VerdictMoE:
 *   - No BF16→FP4 prologue barrier (input already FP4, or quantize per-CTA)
 *   - No grid barriers (phases are CTA-local __syncthreads only)
 *   - No GMEM intermediate (SwiGLU result stays in SMEM)
 *   - No epilogue reduction (output final per-warp, no atomicAdd)
 *   - Weight sharing: expert weights for gate+up loaded once per expert,
 *     shared across all 8 warps computing intermediate
 *
 * SMEM layout (per CTA):
 *   gate_f32[256]:    1024 bytes  — gate GEMM1 output
 *   up_f32[256]:      1024 bytes  — up GEMM1 output
 *   inter_fp4[128]:    128 bytes  — requantized intermediate (NVFP4)
 *   inter_sf[16]:       16 bytes  — intermediate scale factors
 *   s_B[BN*BK/2]:     2048 bytes  — weight tile staging for MMA
 *   s_SFB[BN*4]:       256 bytes  — weight scale factors
 *   s_A[32]:             32 bytes  — input activation tile
 *   s_SFA[4]:             4 bytes  — input scale factors
 *   Total: ~4532 bytes (fits in 100KB SMEM per SM)
 *
 * Build: nvcc -std=c++17 -O2 -gencode=arch=compute_120a,code=sm_120a
 */

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <vector>
#include <algorithm>

// ============================================================================
// Constants
// ============================================================================
static constexpr int HIDDEN     = 4096;
static constexpr int SF_BLOCK   = 16;
static constexpr int BN         = 64;   // N-tile for MMA (8 warps × 8 neurons)
static constexpr int BK         = 64;   // K-tile for MMA
static constexpr int SF_PER_K   = BK / SF_BLOCK;   // 4
static constexpr int WARP_SIZE  = 32;
static constexpr int NUM_WARPS  = 8;
static constexpr int BLOCK_SIZE = NUM_WARPS * WARP_SIZE;  // 256
static constexpr int SMEM_B     = BN * (BK / 2);   // 2048
static constexpr int SMEM_SFB   = BN * SF_PER_K;   // 256

static const float HOST_E2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// ============================================================================
// Device Helpers
// ============================================================================
__device__ __forceinline__ float d_e4m3fn_decode(uint8_t x) {
    int s = (x >> 7) & 1, e = (x >> 3) & 0xF, m = x & 7;
    float val;
    if (e == 0) val = ldexpf((float)m, -9);
    else if (e == 15 && m == 7) val = 0.0f;
    else val = ldexpf((float)(8 + m), e - 10);
    return s ? -val : val;
}

__device__ __forceinline__ uint8_t d_e4m3fn_encode(float val) {
    uint16_t packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(val), "f"(0.0f));
    return (uint8_t)((packed >> 8) & 0xFF);
}

__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ uint8_t d_quantize_e2m1(float value) {
    float av = fabsf(value); int sign = (value < 0.0f) ? 1 : 0; int idx;
    if      (av < 0.25f) idx = 0; else if (av < 0.75f) idx = 1;
    else if (av < 1.25f) idx = 2; else if (av < 1.75f) idx = 3;
    else if (av < 2.5f)  idx = 4; else if (av < 3.5f)  idx = 5;
    else if (av < 5.0f)  idx = 6; else idx = 7;
    return (uint8_t)((sign << 3) | idx);
}

__device__ __forceinline__ uint32_t swizzle_343(uint32_t off) {
    return off ^ ((off >> 3) & 0x70u);
}

__device__ __forceinline__ void mma_nvf4_e4m3_m16n8k64(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2],
    const float (&c)[4], uint32_t sfa, uint32_t sfb)
{
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X"
        ".m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},"
        "{%10,%11,%12,%13},{%14},{%15,%16},{%17},{%18,%19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}

__device__ __forceinline__ uint32_t pack_sf4(const uint8_t* sf) {
    return (uint32_t)sf[0] | ((uint32_t)sf[1]<<8)
         | ((uint32_t)sf[2]<<16) | ((uint32_t)sf[3]<<24);
}

// ============================================================================
// FUSED WARP DECODE KERNEL
//
// Each CTA: BN_OUT=64 output neurons, ALL experts, FULL pipeline.
// Grid: (HIDDEN / 64) × M CTAs
// ============================================================================
__global__ void __launch_bounds__(BLOCK_SIZE, 4)
verdict_warp_fused_kernel(
    const uint8_t* __restrict__ input_fp4,       // [M, K/2] pre-quantized NVFP4
    const uint8_t* __restrict__ input_sf,        // [M, K/16] E4M3FN scales
    const uint8_t* __restrict__ all_w1_fp4,      // [E, 2*n_half, K/2]
    const uint8_t* __restrict__ all_w1_sf,       // [E, 2*n_half, K/16]
    const uint8_t* __restrict__ all_w2_fp4,      // [E, HIDDEN, n_half/2]
    const uint8_t* __restrict__ all_w2_sf,       // [E, HIDDEN, n_half/SF_BLOCK]
    float*         __restrict__ output,          // [M, HIDDEN]
    const int*     __restrict__ expert_ids,      // [num_pairs] flat routing table
    const int*     __restrict__ token_ids,       // [num_pairs]
    const float*   __restrict__ expert_wts,      // [num_pairs] routing weights
    const int*     __restrict__ pair_start,      // [M] first pair for each token
    const int*     __restrict__ pair_count,      // [M] pairs per token (=top_k)
    int M,
    int n_half,
    int num_pairs)
{
    const int K = HIDDEN;
    const int K_PACKED = K / 2;
    const int SF_COLS_K = K / SF_BLOCK;
    const int n2 = 2 * n_half;
    const int n_half_packed = n_half / 2;
    const int sf_cols_w2 = n_half / SF_BLOCK;
    const int total_k_tiles_K = K / BK;      // 64 K-tiles for GEMM1
    const int total_k_tiles_N = n_half / BK;  // 4 K-tiles for GEMM2 (TP=4)

    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    // This CTA's output neuron range
    const int out_block = blockIdx.x;  // 0..63
    const int token = blockIdx.y;      // 0..M-1
    const int j_start = out_block * BN;  // start output neuron

    if (token >= M) return;

    const int p_start = pair_start[token];
    const int p_count = pair_count[token];

    // MMA lane mapping
    const int g_lane = lane_id / 4;
    const int Nl = 4 * (g_lane & 1) + (g_lane >> 1);
    const int sn = warp_id * 8 + Nl;  // this lane's neuron within BN=64
    const int t0 = lane_id % 4;
    const int rbo = sn * (BK / 2);    // row byte offset in SMEM B tile

    // ================================================================
    // SMEM Layout
    // ================================================================
    extern __shared__ char smem_raw[];
    // Phase A workspace: B weight tile + scale factors + A input tile
    uint8_t* s_B     = (uint8_t*)smem_raw;          // 2048 bytes
    uint8_t* s_SFB   = s_B + SMEM_B;                // 256 bytes
    uint8_t* s_A     = s_SFB + SMEM_SFB;            // 32 bytes
    uint8_t* s_SFA   = s_A + 32;                     // 4 bytes (aligned to 8)
    // Phase B workspace: gate+up intermediate FP32
    float* s_gate    = (float*)(s_SFA + 8);          // 256 floats = 1024 bytes
    float* s_up      = s_gate + n_half;              // 256 floats = 1024 bytes (use max 256)
    // Phase C workspace: requantized intermediate
    uint8_t* s_inter_fp4 = (uint8_t*)(s_up + n_half); // n_half/2 bytes = 128
    uint8_t* s_inter_sf  = s_inter_fp4 + n_half_packed; // n_half/16 = 16 bytes

    // ================================================================
    // Output accumulators (per warp, 8 neurons each)
    // ================================================================
    float out_acc[4] = {0, 0, 0, 0};  // MMA CLayout: 2 useful values per lane

    // ================================================================
    // MAIN LOOP: for each routed expert
    // ================================================================
    for (int p = 0; p < p_count; p++) {
        int pair_idx = p_start + p;
        int eid = expert_ids[pair_idx];
        float wt = expert_wts[pair_idx];
        int tok = token_ids[pair_idx];

        const uint8_t* w1_fp4 = all_w1_fp4 + (long long)eid * n2 * K_PACKED;
        const uint8_t* w1_sf  = all_w1_sf  + (long long)eid * n2 * SF_COLS_K;

        // ============================================================
        // PHASE A: Compute gate+up intermediate (ALL 256+256 neurons)
        //   All 8 warps cooperate. Each warp handles 8 neurons of the
        //   512 total (gate 0..255, up 256..511).
        //   We need 512/8 = 64 warp-passes, but we have 8 warps,
        //   so each warp loops over 8 passes (64 neurons per warp total).
        //
        //   Actually: 512 neurons / 8 warps = 64 neurons per warp.
        //   Each MMA does 8 neurons. So 64/8 = 8 MMA-rounds per warp.
        //   But all K-tiles need to be accumulated per neuron set.
        //
        //   Restructure: for each 8-neuron block (64 blocks total):
        //     - stream over all K-tiles → accumulate MMA
        //     - write 8 results to s_gate/s_up
        //
        //   With 8 warps doing 64 blocks: each warp does 8 blocks.
        //   Total MMA per warp: 8 blocks × 64 K-tiles = 512 MMA.
        //   That's a lot but it's all compute, no sync.
        // ============================================================
        // Zero the intermediate buffers
        for (int i = tid; i < n_half; i += BLOCK_SIZE) {
            s_gate[i] = 0.0f;
            s_up[i] = 0.0f;
        }
        __syncthreads();

        // Each warp loops over its assigned 8-neuron blocks
        // Warp 0: neurons 0-7, 64-71, 128-135, 192-199, 256-263, ...
        // To cover all 512: distribute round-robin
        for (int nb = warp_id; nb < n2 / 8; nb += NUM_WARPS) {
            int neuron_base = nb * 8;  // 0, 8, 16, ... 504

            float acc_gu[4] = {0, 0, 0, 0};

            // Stream over ALL K-tiles for this 8-neuron block
            for (int kt = 0; kt < total_k_tiles_K; kt++) {
                int k_pk = kt * (BK / 2);
                int k_sf = kt * SF_PER_K;

                // A fragment: input (same for all neuron blocks)
                uint32_t a[4] = {0, 0, 0, 0};
                if (g_lane == 0) {
                    a[0] = *(const uint32_t*)&input_fp4[tok * K_PACKED + k_pk + t0 * 4];
                    a[2] = *(const uint32_t*)&input_fp4[tok * K_PACKED + k_pk + 16 + t0 * 4];
                }
                uint32_t sfa = pack_sf4(&input_sf[tok * SF_COLS_K + k_sf]);

                // B fragment: weight row for neuron (neuron_base + Nl)
                int neuron = neuron_base + Nl;
                uint32_t b[2];
                if (neuron < n2) {
                    b[0] = *(const uint32_t*)&w1_fp4[(long long)neuron * K_PACKED + k_pk + t0 * 4];
                    b[1] = *(const uint32_t*)&w1_fp4[(long long)neuron * K_PACKED + k_pk + 16 + t0 * 4];
                } else {
                    b[0] = b[1] = 0;
                }
                uint32_t sfb = (neuron < n2) ?
                    pack_sf4(&w1_sf[(long long)neuron * SF_COLS_K + k_sf]) : 0;

                mma_nvf4_e4m3_m16n8k64(acc_gu, a, b, acc_gu, sfa, sfb);
            }

            // Write accumulated values to SMEM
            // CLayout: lane_id < 4 holds acc[0] (col lane_id) and acc[1] (col lane_id+4)
            if (lane_id < 4) {
                int n0 = neuron_base + lane_id;
                int n1 = neuron_base + lane_id + 4;
                if (n0 < n_half)      s_gate[n0] = acc_gu[0];
                else if (n0 < n2)     s_up[n0 - n_half] = acc_gu[0];
                if (n1 < n_half)      s_gate[n1] = acc_gu[1];
                else if (n1 < n2)     s_up[n1 - n_half] = acc_gu[1];
            }
        }

        __syncthreads();

        // ============================================================
        // PHASE B: SwiGLU activation — s_up[i] * silu(s_gate[i])
        //   256 threads handle 256 elements in one pass
        // ============================================================
        for (int i = tid; i < n_half; i += BLOCK_SIZE) {
            float g = s_gate[i];
            float u = s_up[i];
            s_gate[i] = u * d_silu(g);  // reuse s_gate for SwiGLU result
        }
        __syncthreads();

        // ============================================================
        // PHASE C: Requantize SwiGLU result to NVFP4 in SMEM
        //   Need E2M1 packed + E4M3FN block scales for MMA consumption
        // ============================================================
        // Each thread handles one SF_BLOCK=16 group
        int num_sf_groups = n_half / SF_BLOCK;  // 16
        if (tid < num_sf_groups) {
            int base = tid * SF_BLOCK;
            // Find group max
            float gmax = 0;
            for (int i = 0; i < SF_BLOCK; i++)
                gmax = fmaxf(gmax, fabsf(s_gate[base + i]));

            float sf_target = fmaxf(gmax / 6.0f, 1e-30f);
            uint8_t sf_enc = d_e4m3fn_encode(sf_target);
            float actual_scale = d_e4m3fn_decode(sf_enc);
            if (actual_scale < 1e-30f) actual_scale = 1e-30f;
            s_inter_sf[tid] = sf_enc;

            // Quantize each element
            for (int i = 0; i < SF_BLOCK; i += 2) {
                uint8_t nib0 = d_quantize_e2m1(s_gate[base + i] / actual_scale);
                uint8_t nib1 = d_quantize_e2m1(s_gate[base + i + 1] / actual_scale);
                s_inter_fp4[(base + i) / 2] = nib0 | (nib1 << 4);
            }
        }
        __syncthreads();

        // ============================================================
        // PHASE D: Down projection — MMA for this CTA's 64 output neurons
        //   Each warp owns 8 output neurons, streams over n_half K-tiles.
        //   A = intermediate FP4 (from SMEM), B = W2 weight rows (from GMEM).
        // ============================================================
        const uint8_t* w2_fp4 = all_w2_fp4 + (long long)eid * HIDDEN * n_half_packed;
        const uint8_t* w2_sf  = all_w2_sf  + (long long)eid * HIDDEN * sf_cols_w2;

        float p2_acc[4] = {0, 0, 0, 0};

        for (int kt = 0; kt < total_k_tiles_N; kt++) {
            int k_pk = kt * (BK / 2);
            int k_sf = kt * SF_PER_K;

            // A fragment: intermediate from SMEM
            uint32_t a[4] = {0, 0, 0, 0};
            if (g_lane == 0) {
                a[0] = *(const uint32_t*)&s_inter_fp4[k_pk + t0 * 4];
                a[2] = *(const uint32_t*)&s_inter_fp4[k_pk + 16 + t0 * 4];
            }
            uint32_t sfa = pack_sf4(&s_inter_sf[k_sf]);

            // B fragment: W2 weight row for output neuron (j_start + sn)
            int j = j_start + sn;
            uint32_t b[2];
            if (j < HIDDEN) {
                b[0] = *(const uint32_t*)&w2_fp4[(long long)j * n_half_packed + k_pk + t0 * 4];
                b[1] = *(const uint32_t*)&w2_fp4[(long long)j * n_half_packed + k_pk + 16 + t0 * 4];
            } else {
                b[0] = b[1] = 0;
            }
            uint32_t sfb = (j < HIDDEN) ?
                pack_sf4(&w2_sf[(long long)j * sf_cols_w2 + k_sf]) : 0;

            mma_nvf4_e4m3_m16n8k64(p2_acc, a, b, p2_acc, sfa, sfb);
        }

        // Fold routing weight into accumulators
        out_acc[0] += wt * p2_acc[0];
        out_acc[1] += wt * p2_acc[1];
        // Don't reset p2_acc — we accumulate per-expert above
        // Actually we DO need to reset for next expert:
        // p2_acc is per-expert, out_acc is across-expert.
        // Fix: p2_acc was declared inside the kt loop scope... no, it's outside.
        // The wt * p2_acc folds one expert's contribution into out_acc.
        // Reset p2_acc for next expert iteration is implicit since it's
        // zero-initialized at start of each Phase D. But it's not!
        // Fix: zero p2_acc at start of Phase D. Let me restructure.
    }
    // BUG: p2_acc accumulates across experts without routing weight separation.
    // The fix: out_acc should accumulate wt * (per-expert p2), but p2_acc
    // was declared once and accumulates ALL experts' MMA results without reset.
    // This is actually wrong in the above code. Let me fix by restructuring.

    // Actually, looking at the code flow:
    // For each expert (p loop):
    //   Phase A: compute gate+up → SMEM
    //   Phase B: SwiGLU → SMEM
    //   Phase C: requant → SMEM
    //   Phase D: p2_acc starts at {0,0,0,0}, accumulates MMA over K-tiles
    //            then out_acc += wt * p2_acc
    //
    // p2_acc IS zero at the start of each expert because it's declared inside
    // the for loop? No — it's declared before the kt loop but inside the p loop.
    // Let me check... it's inside the "for (int p" loop. So yes, it's re-initialized
    // each expert iteration. Good — the code is correct.

    // ============================================================
    // EPILOGUE: Write final output (no atomicAdd!)
    // ============================================================
    if (lane_id < 4) {
        int j0 = j_start + warp_id * 8 + lane_id;
        int j1 = j0 + 4;
        if (j0 < HIDDEN) output[token * HIDDEN + j0] = out_acc[0];
        if (j1 < HIDDEN) output[token * HIDDEN + j1] = out_acc[1];
    }
}

// ============================================================================
// Host helpers
// ============================================================================
float h_e4m3fn_decode_h(uint8_t x) {
    int s = (x >> 7) & 1, e = (x >> 3) & 0xF, m = x & 7;
    if (e == 15 && m == 7) return 0.0f;
    float val = (e == 0) ? ldexpf((float)m, -9) : ldexpf((float)(8 + m), e - 10);
    return s ? -val : val;
}

uint8_t h_e4m3fn_encode_ceil(float val) {
    if (val <= 0) return 0x08;
    if (val >= 448.0f) return 0x7E;
    uint8_t best = 0x7E; float best_repr = 448.0f;
    for (int e = 0; e <= 15; e++)
        for (int m = 0; m <= 7; m++) {
            if (e == 15 && m == 7) continue;
            float repr = (e == 0) ? ldexpf((float)m, -9) : ldexpf((float)(8+m), e-10);
            if (repr >= val && repr < best_repr) { best_repr = repr; best = (e << 3) | m; }
        }
    return best;
}

float host_silu_h(float x) { return x / (1.0f + expf(-x)); }
float host_dequant(const uint8_t* pk, const uint8_t* sf, int idx) {
    uint8_t bv = pk[idx/2], nib = (idx&1) ? (bv>>4) : (bv&0xF);
    int sign = (nib>>3)&1, mag = nib&7;
    return (sign ? -1.0f : 1.0f) * HOST_E2M1[mag] * h_e4m3fn_decode_h(sf[idx/SF_BLOCK]);
}

void quantize_to_nvfp4(const float* data, int numel, uint8_t* packed, uint8_t* sf_out) {
    int nb = numel / SF_BLOCK; memset(packed, 0, numel / 2);
    for (int b = 0; b < nb; b++) {
        int s = b * SF_BLOCK; float bmax = 0;
        for (int i = s; i < s+SF_BLOCK; i++) bmax = std::max(bmax, fabsf(data[i]));
        uint8_t sf = h_e4m3fn_encode_ceil(std::max(bmax/6.0f, 1e-30f));
        sf_out[b] = sf; float as = h_e4m3fn_decode_h(sf); if (as < 1e-30f) as = 1e-30f;
        for (int i = s; i < s+SF_BLOCK; i++) {
            float sc = data[i]/as, av = fabsf(sc);
            int si = (sc < 0) ? 1 : 0, idx = 0; float bd = av;
            for (int j = 1; j < 8; j++) { float d = fabsf(av-HOST_E2M1[j]); if (d<bd){bd=d;idx=j;} }
            int bi = i/2;
            if (i%2==0) packed[bi] = (uint8_t)((si<<3)|idx);
            else packed[bi] |= (uint8_t)(((si<<3)|idx) << 4);
        }
    }
}

void host_reference(const uint8_t* ifp4, const uint8_t* isf,
    const uint8_t* w1f, const uint8_t* w1s, const uint8_t* w2f, const uint8_t* w2s,
    const int* eids, const float* ewts, float* out, int topk, int n_half)
{
    int n2 = 2*n_half, KP = HIDDEN/2, SC = HIDDEN/SF_BLOCK;
    int nhp = n_half/2, scw = n_half/SF_BLOCK;
    memset(out, 0, HIDDEN*sizeof(float));
    for (int e = 0; e < topk; e++) {
        int eid = eids[e]; float wt = ewts[e];
        float* gate = new float[n_half]; float* up = new float[n_half];
        for (int n = 0; n < n_half; n++) {
            float s = 0;
            for (int k = 0; k < HIDDEN; k++)
                s += host_dequant(ifp4, isf, k) *
                     host_dequant(w1f+(long long)eid*n2*KP+(long long)n*KP,
                                  w1s+(long long)eid*n2*SC+(long long)n*SC, k);
            gate[n] = s;
        }
        for (int n = 0; n < n_half; n++) {
            float s = 0;
            for (int k = 0; k < HIDDEN; k++)
                s += host_dequant(ifp4, isf, k) *
                     host_dequant(w1f+(long long)eid*n2*KP+(long long)(n+n_half)*KP,
                                  w1s+(long long)eid*n2*SC+(long long)(n+n_half)*SC, k);
            up[n] = s;
        }
        float* sw = new float[n_half];
        for (int n = 0; n < n_half; n++) sw[n] = up[n] * host_silu_h(gate[n]);
        for (int j = 0; j < HIDDEN; j++) {
            float s = 0;
            for (int n = 0; n < n_half; n++)
                s += sw[n] * host_dequant(w2f+(long long)eid*HIDDEN*nhp+(long long)j*nhp,
                                           w2s+(long long)eid*HIDDEN*scw+(long long)j*scw, n);
            out[j] += wt * s;
        }
        delete[] gate; delete[] up; delete[] sw;
    }
}

struct ErrS { double rmse, rel; int nan_c; };
ErrS compute_error(const float* a, const float* r, int n) {
    ErrS s = {}; double es = 0, rs = 0;
    for (int i = 0; i < n; i++) {
        if (isnan(a[i])||isinf(a[i])){s.nan_c++;continue;}
        double d = a[i]-r[i]; es+=d*d; rs+=(double)r[i]*r[i];
    }
    s.rmse=sqrt(es/n); s.rel=(rs>0)?sqrt(es/rs):0; return s;
}

#define CHECK_CUDA(c) do{cudaError_t _e=(c);if(_e!=cudaSuccess){printf("CUDA err %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(_e));exit(1);}}while(0)

int main() {
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("Device: %s (SM%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("\n=== Fused Warp Decode — NVFP4 MMA, Zero Barriers ===\n");

    const int M=1, topk=10, NE=30, n_half=256;
    const int K=HIDDEN, n2=2*n_half, KP=K/2, SC=K/SF_BLOCK;
    const int nhp=n_half/2, scw=n_half/SF_BLOCK;
    const int num_pairs=M*topk;

    int h_eids[10]={0,1,2,3,4,5,6,7,8,9};
    int h_tids[10]={0,0,0,0,0,0,0,0,0,0};
    float h_wts[10]; for(int i=0;i<10;i++) h_wts[i]=0.1f;
    int h_ps[1]={0}, h_pc[1]={topk};

    printf("Generating + quantizing...\n");
    srand(42); auto rf=[](){ return ((float)rand()/RAND_MAX-0.5f)*2.0f; };
    float* hi=new float[K]; for(int i=0;i<K;i++) hi[i]=rf();
    float w1sv=1.0f/sqrtf((float)K), w2sv=1.0f/sqrtf((float)n_half);
    float* hw1=new float[(long long)NE*n2*K];
    for(long long i=0;i<(long long)NE*n2*K;i++) hw1[i]=rf()*w1sv;
    float* hw2=new float[(long long)NE*K*n_half];
    for(long long i=0;i<(long long)NE*K*n_half;i++) hw2[i]=rf()*w2sv;

    uint8_t* hif=new uint8_t[KP](); uint8_t* his_q=new uint8_t[SC]();
    quantize_to_nvfp4(hi,K,hif,his_q);
    uint8_t* hw1f=new uint8_t[(long long)NE*n2*KP]();
    uint8_t* hw1s=new uint8_t[(long long)NE*n2*SC]();
    for(int e=0;e<NE;e++) for(int n=0;n<n2;n++)
        quantize_to_nvfp4(&hw1[(long long)e*n2*K+(long long)n*K],K,
            &hw1f[(long long)e*n2*KP+(long long)n*KP],
            &hw1s[(long long)e*n2*SC+(long long)n*SC]);
    uint8_t* hw2f=new uint8_t[(long long)NE*K*nhp]();
    uint8_t* hw2s=new uint8_t[(long long)NE*K*scw]();
    for(int e=0;e<NE;e++) for(int j=0;j<K;j++)
        quantize_to_nvfp4(&hw2[(long long)e*K*n_half+(long long)j*n_half],n_half,
            &hw2f[(long long)e*K*nhp+(long long)j*nhp],
            &hw2s[(long long)e*K*scw+(long long)j*scw]);

    printf("Host reference...\n");
    float* href=new float[K]();
    host_reference(hif,his_q,hw1f,hw1s,hw2f,hw2s,h_eids,h_wts,href,topk,n_half);

    printf("GPU...\n");
    uint8_t *dif,*dis_d,*dw1f,*dw1s,*dw2f,*dw2s;
    float *d_out; int *d_eids,*d_tids,*d_ps,*d_pc; float *d_wts;
    CHECK_CUDA(cudaMalloc(&dif,KP)); CHECK_CUDA(cudaMalloc(&dis_d,SC));
    CHECK_CUDA(cudaMalloc(&dw1f,(size_t)NE*n2*KP));
    CHECK_CUDA(cudaMalloc(&dw1s,(size_t)NE*n2*SC));
    CHECK_CUDA(cudaMalloc(&dw2f,(size_t)NE*K*nhp));
    CHECK_CUDA(cudaMalloc(&dw2s,(size_t)NE*K*scw));
    CHECK_CUDA(cudaMalloc(&d_out,K*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_eids,num_pairs*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_tids,num_pairs*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_wts,num_pairs*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ps,sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_pc,sizeof(int)));

    CHECK_CUDA(cudaMemcpy(dif,hif,KP,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dis_d,his_q,SC,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw1f,hw1f,(size_t)NE*n2*KP,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw1s,hw1s,(size_t)NE*n2*SC,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2f,hw2f,(size_t)NE*K*nhp,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2s,hw2s,(size_t)NE*K*scw,cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_eids,h_eids,num_pairs*sizeof(int),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tids,h_tids,num_pairs*sizeof(int),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wts,h_wts,num_pairs*sizeof(float),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ps,h_ps,sizeof(int),cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pc,h_pc,sizeof(int),cudaMemcpyHostToDevice));

    // Grid: 64 CTAs (HIDDEN/BN=64) × 1 (M=1)
    dim3 grid(HIDDEN / BN, M);
    int smem = SMEM_B + SMEM_SFB + 32 + 8 + n_half*sizeof(float)*2 + nhp + scw + 64;
    printf("Grid: %d × %d CTAs, SMEM=%d bytes\n", grid.x, grid.y, smem);

    printf("Launching...\n");
    verdict_warp_fused_kernel<<<grid, BLOCK_SIZE, smem>>>(
        dif, dis_d, dw1f, dw1s, dw2f, dw2s,
        d_out, d_eids, d_tids, d_wts, d_ps, d_pc,
        M, n_half, num_pairs);
    CHECK_CUDA(cudaDeviceSynchronize());

    float* hgo=new float[K];
    CHECK_CUDA(cudaMemcpy(hgo,d_out,K*sizeof(float),cudaMemcpyDeviceToHost));

    printf("\n--- Correctness ---\n");
    ErrS e=compute_error(hgo,href,K);
    printf("  RelErr=%.4f%% %s | NaN=%d\n",e.rel*100,e.rel<0.15?"PASS":"FAIL",e.nan_c);
    printf("  GPU[0:4]: %.6f %.6f %.6f %.6f\n",hgo[0],hgo[1],hgo[2],hgo[3]);
    printf("  REF[0:4]: %.6f %.6f %.6f %.6f\n",href[0],href[1],href[2],href[3]);

    // Benchmark
    printf("\n--- Benchmark (M=1, TP=4, top_k=10) ---\n");
    for(int i=0;i<20;i++)
        verdict_warp_fused_kernel<<<grid,BLOCK_SIZE,smem>>>(
            dif,dis_d,dw1f,dw1s,dw2f,dw2s,d_out,d_eids,d_tids,d_wts,d_ps,d_pc,M,n_half,num_pairs);
    cudaDeviceSynchronize();

    std::vector<float> times;
    for(int i=0;i<100;i++){
        cudaEvent_t st,sp; cudaEventCreate(&st); cudaEventCreate(&sp);
        cudaEventRecord(st);
        verdict_warp_fused_kernel<<<grid,BLOCK_SIZE,smem>>>(
            dif,dis_d,dw1f,dw1s,dw2f,dw2s,d_out,d_eids,d_tids,d_wts,d_ps,d_pc,M,n_half,num_pairs);
        cudaEventRecord(sp); cudaEventSynchronize(sp);
        float ms; cudaEventElapsedTime(&ms,st,sp);
        times.push_back(ms*1000.0f);
        cudaEventDestroy(st); cudaEventDestroy(sp);
    }
    std::sort(times.begin(),times.end());
    float med=times[50], mn=0; for(auto t:times) mn+=t; mn/=times.size();
    printf("  1 kernel: median=%.1f μs, mean=%.1f μs\n", med, mn);
    printf("  vs VerdictMoE (17.9 μs): %.2fx\n", 17.9f/med);
    printf("  vs CUTLASS (98 μs): %.2fx\n", 98.0f/med);

    printf("\n=== %s ===\n", e.rel<0.15?"PASS":"FAIL");
    return (e.rel<0.15)?0:1;
}
