/**
 * verdict_warp_decode_mma.cu — Neuron-Centric Warp Decode with NVFP4 MMA
 *
 * Cursor's warp-decode architecture + SM120 FP4 MMA tensor cores.
 *
 * Key insight: the mma.sync.aligned.kind::mxf4nvf4.m16n8k64 instruction
 * computes a 16×8 tile, but at M=1 only row 0 matters → 8 output neurons
 * per MMA call. Each warp owns 8 output neurons and streams over K.
 *
 * Two kernels:
 *   1. Gate+Up: Each warp → 8 intermediate neurons, all K-tiles, one expert
 *   2. Down: Each warp → 8 output neurons, loops over ALL experts,
 *      accumulates with routing weights. NO atomicAdd.
 *
 * Critical difference from VerdictMoE:
 *   - NO shared memory staging for weights (direct GMEM → register)
 *   - NO grid barriers
 *   - Down kernel accumulates across experts per-warp (no scatter/reduce)
 *   - Scale factors loaded directly from GMEM (4 bytes → pack_sf4)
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

static constexpr int HIDDEN    = 4096;
static constexpr int SF_BLOCK  = 16;
static constexpr int BK        = 64;       // K-tile size for MMA
static constexpr int SF_PER_K  = BK / SF_BLOCK;  // 4
static constexpr int WARP_SIZE = 32;
static constexpr int NUM_WARPS = 8;
static constexpr int BLOCK_SIZE = NUM_WARPS * WARP_SIZE;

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

__device__ __forceinline__ uint32_t pack_sf4_gmem(const uint8_t* sf) {
    // Load 4 consecutive scale factor bytes from GMEM
    return (uint32_t)sf[0] | ((uint32_t)sf[1]<<8)
         | ((uint32_t)sf[2]<<16) | ((uint32_t)sf[3]<<24);
}

// ============================================================================
// KERNEL 1: Gate + Up with MMA — neuron-centric, no SMEM
//
// Each warp owns 8 gate neurons OR 8 up neurons for one (token, expert) pair.
// Streams over ALL K-tiles using MMA. No shared memory, no cross-warp sync.
//
// Grid: ceil(n2 * num_pairs / (NUM_WARPS * 8)) CTAs is wrong because
// each CTA's 8 warps each handle 8 neurons = 64 neurons per CTA.
// Total neurons to compute: n2 * num_pairs.
// CTAs needed: ceil(n2 * num_pairs / 64).
//
// But we need to be careful: different pairs have different experts.
// So we map: warp_global_id → (pair_idx, neuron_block_idx)
// where neuron_block_idx selects which 8 neurons this warp handles.
// ============================================================================
__global__ void __launch_bounds__(BLOCK_SIZE, 4)
moe_gate_up_mma(
    const uint8_t* __restrict__ input_fp4,    // [M, K/2]
    const uint8_t* __restrict__ input_sf,     // [M, K/16]
    const uint8_t* __restrict__ w1_fp4,       // [E, 2*n_half, K/2]
    const uint8_t* __restrict__ w1_sf,        // [E, 2*n_half, K/16]
    float*         __restrict__ intermediate, // [num_pairs, 2*n_half]
    const int*     __restrict__ expert_ids,   // [num_pairs]
    const int*     __restrict__ token_ids,    // [num_pairs]
    int num_pairs,
    int n_half)
{
    const int K = HIDDEN;
    const int K_PACKED = K / 2;
    const int SF_COLS = K / SF_BLOCK;
    const int n2 = 2 * n_half;
    const int total_k_tiles = K / BK;  // 64
    const int BK_PACKED = BK / 2;  // 32 bytes per K-tile

    // Each warp handles 8 neurons. Total warps needed: n2 * num_pairs / 8
    const int warp_id_local = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_global = blockIdx.x * NUM_WARPS + warp_id_local;
    const int total_warp_items = (n2 / 8) * num_pairs;
    if (warp_global >= total_warp_items) return;

    const int pair_idx = warp_global / (n2 / 8);
    const int neuron_block = warp_global % (n2 / 8);  // which 8-neuron block
    const int neuron_base = neuron_block * 8;

    const int eid = expert_ids[pair_idx];
    const int tok = token_ids[pair_idx];

    // MMA lane mapping: which of the 8 neurons does this lane own?
    // CLayout for mma.sync m16n8k64:
    //   g_lane = lane_id / 4  (0..7 — the "group" index)
    //   Nl = 4*(g_lane & 1) + (g_lane >> 1)  — column mapping
    //   t0 = lane_id % 4 — K-position within 32-byte row
    const int g_lane = lane_id / 4;
    const int Nl = 4 * (g_lane & 1) + (g_lane >> 1);
    const int neuron = neuron_base + Nl;
    const int t0 = lane_id % 4;

    // Accumulator
    float acc[4] = {0, 0, 0, 0};

    // Stream over ALL K-tiles
    for (int kt = 0; kt < total_k_tiles; kt++) {
        const int k_pk = kt * BK_PACKED;
        const int k_sf = kt * SF_PER_K;

        // A fragment: input activation (same for all neurons in this pair)
        // Only g_lane==0 loads actual data; other lanes get zeros (M=1 GEMV)
        uint32_t a[4] = {0, 0, 0, 0};
        if (g_lane == 0) {
            a[0] = *(const uint32_t*)&input_fp4[tok * K_PACKED + k_pk + t0 * 4];
            a[2] = *(const uint32_t*)&input_fp4[tok * K_PACKED + k_pk + 16 + t0 * 4];
        }
        uint32_t sfa = pack_sf4_gmem(&input_sf[tok * SF_COLS + k_sf]);

        // B fragment: weight row for this neuron (direct GMEM → register)
        // Each lane loads its portion of the 8-neuron × 64-K tile
        uint32_t b[2];
        if (neuron < n2) {
            b[0] = *(const uint32_t*)&w1_fp4[(long long)eid * n2 * K_PACKED
                                              + (long long)neuron * K_PACKED + k_pk + t0 * 4];
            b[1] = *(const uint32_t*)&w1_fp4[(long long)eid * n2 * K_PACKED
                                              + (long long)neuron * K_PACKED + k_pk + 16 + t0 * 4];
        } else {
            b[0] = b[1] = 0;
        }

        // Scale factor for B (per-neuron, SF_PER_K=4 bytes per K-tile)
        uint32_t sfb = 0;
        if (neuron < n2)
            sfb = pack_sf4_gmem(&w1_sf[(long long)eid * n2 * SF_COLS
                                       + (long long)neuron * SF_COLS + k_sf]);

        // MMA: acc += A × B with block scales
        mma_nvf4_e4m3_m16n8k64(acc, a, b, acc, sfa, sfb);
    }

    // Write output: lane_id < 4 writes the accumulated values
    // CLayout output mapping: lane_id < 4 → columns c0 and c0+4
    if (lane_id < 4) {
        int c0 = warp_id_local * 8 + lane_id;       // Wait — this is the CTA-local mapping
        // For warp-decode, each warp is independent. The output mapping is:
        // acc[0] → neuron_base + (lane_id)
        // acc[1] → neuron_base + (lane_id + 4)
        // This comes from the CLayout: the first 4 lanes write 2 columns each.
        int out_n0 = neuron_base + lane_id;
        int out_n1 = neuron_base + lane_id + 4;
        if (out_n0 < n2)
            intermediate[pair_idx * n2 + out_n0] = acc[0];
        if (out_n1 < n2)
            intermediate[pair_idx * n2 + out_n1] = acc[1];
    }
}

// ============================================================================
// KERNEL 2: SiLU activation (same as before)
// ============================================================================
__global__ void moe_swiglu_activation(
    const float* __restrict__ intermediate,
    float*       __restrict__ activated,
    int num_pairs, int n_half)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_pairs * n_half) return;
    int pair = idx / n_half, col = idx % n_half;
    float gate_val = intermediate[pair * 2 * n_half + col];
    float up_val   = intermediate[pair * 2 * n_half + n_half + col];
    activated[pair * n_half + col] = d_silu(gate_val) * up_val;
}

// ============================================================================
// KERNEL 3: Down projection with MMA — neuron-centric, loops over experts
//
// Each warp owns 8 OUTPUT neurons for ONE token.
// Loops over ALL routed experts, accumulating with routing weights.
// NO atomicAdd — each warp writes directly to output.
//
// MMA on intermediate: A = activated (1 × n_half), B = w2 rows (8 × n_half)
// But intermediate is FP32, not NVFP4. We need to requantize to NVFP4 first.
//
// Actually — the intermediate is FP32 from the SiLU. For MMA we need NVFP4
// inputs. We have two options:
//   a) Requantize intermediate to NVFP4 (like VerdictMoE does)
//   b) Use scalar FP32 dot product for the down projection
//
// Option (a) preserves MMA throughput. Option (b) is simpler but scalar.
// VerdictMoE uses (a) — requant to E4M3 intermediate, then NVFP4 MMA for GEMM2.
// Let's do (a) for performance parity.
//
// But doing requant inside a warp-decode loop (per expert) is complex.
// For the first version, let's use scalar dot product to prove correctness,
// then optimize with requant+MMA if the architecture wins.
// ============================================================================
__global__ void __launch_bounds__(BLOCK_SIZE, 4)
moe_down_mma(
    const float*   __restrict__ activated,    // [num_pairs, n_half] FP32
    const uint8_t* __restrict__ w2_fp4,       // [E, HIDDEN, n_half/2]
    const uint8_t* __restrict__ w2_sf,        // [E, HIDDEN, n_half/SF_BLOCK]
    float*         __restrict__ output,       // [M, HIDDEN]
    const int*     __restrict__ expert_ids,   // [num_pairs]
    const int*     __restrict__ token_ids,    // [num_pairs]
    const float*   __restrict__ expert_wts,   // [num_pairs]
    const int*     __restrict__ pair_start,   // [M]
    const int*     __restrict__ pair_count,   // [M]
    int M, int n_half, int top_k)
{
    const int n_half_packed = n_half / 2;
    const int sf_cols_w2 = n_half / SF_BLOCK;
    const int total_output_neurons = M * HIDDEN;

    // Each warp owns 8 output neurons
    const int warp_id_local = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_global = blockIdx.x * NUM_WARPS + warp_id_local;
    const int total_warps = (total_output_neurons + 7) / 8;
    if (warp_global >= total_warps) return;

    const int token = (warp_global * 8) / HIDDEN;
    const int j_base = (warp_global * 8) % HIDDEN;  // base output neuron
    if (token >= M) return;

    const int p_start = pair_start[token];
    const int p_count = pair_count[token];

    // Each lane handles n_half/32 intermediate elements for the dot product
    const int elems_per_lane = n_half / WARP_SIZE;

    // 8 output accumulators (one per neuron in the block)
    // We compute 8 dot products in parallel across the warp
    float out_acc[8] = {0,0,0,0,0,0,0,0};

    for (int p = 0; p < p_count; p++) {
        int pair_idx = p_start + p;
        int eid = expert_ids[pair_idx];
        float wt = expert_wts[pair_idx];
        const float* act = activated + pair_idx * n_half;

        // For each of the 8 output neurons, compute dot product with activated
        for (int nn = 0; nn < 8; nn++) {
            int j = j_base + nn;
            if (j >= HIDDEN) break;

            const uint8_t* w_row = w2_fp4 + (long long)eid * HIDDEN * n_half_packed
                                   + (long long)j * n_half_packed;
            const uint8_t* w_sf_row = w2_sf + (long long)eid * HIDDEN * sf_cols_w2
                                      + (long long)j * sf_cols_w2;

            float local_acc = 0.0f;
            for (int i = 0; i < elems_per_lane; i++) {
                int k = lane_id * elems_per_lane + i;
                int byte_idx = k / 2;
                int nibble = k % 2;
                int sf_idx = k / SF_BLOCK;

                uint8_t packed = w_row[byte_idx];
                uint8_t nib = nibble ? (packed >> 4) : (packed & 0xF);
                int sign = (nib >> 3) & 1, mag = nib & 7;
                // Inline dequant: E2M1 value × E4M3FN scale
                uint8_t sf_byte = w_sf_row[sf_idx];
                int se = (sf_byte >> 3) & 0xF, sm = sf_byte & 7;
                float sf_val;
                if (se == 0) sf_val = ldexpf((float)sm, -9);
                else if (se == 15 && sm == 7) sf_val = 0.0f;
                else sf_val = ldexpf((float)(8 + sm), se - 10);
                if ((sf_byte >> 7) & 1) sf_val = -sf_val;

                // E2M1 table: 0, 0.5, 1, 1.5, 2, 3, 4, 6
                float e2m1_vals[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
                float w_val = e2m1_vals[mag] * sf_val;
                if (sign) w_val = -w_val;

                local_acc += w_val * act[k];
            }

            // Warp reduction
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                local_acc += __shfl_xor_sync(0xFFFFFFFF, local_acc, offset);

            // Lane 0 accumulates
            if (lane_id == 0)
                out_acc[nn] += wt * local_acc;
        }
    }

    // Lane 0 writes final output (no atomicAdd needed!)
    if (lane_id == 0) {
        for (int nn = 0; nn < 8; nn++) {
            int j = j_base + nn;
            if (j < HIDDEN)
                output[token * HIDDEN + j] = out_acc[nn];
        }
    }
}

// ============================================================================
// Host helpers (same as verdict_warp_decode.cu)
// ============================================================================
float h_e4m3fn_decode(uint8_t x) {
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

float host_silu(float x) { return x / (1.0f + expf(-x)); }
float host_dequant_fp4(const uint8_t* pk, const uint8_t* sf, int idx) {
    uint8_t bv = pk[idx/2];
    uint8_t nib = (idx&1) ? (bv>>4) : (bv&0xF);
    int sign = (nib>>3)&1, mag = nib&7;
    return (sign ? -1.0f : 1.0f) * HOST_E2M1[mag] * h_e4m3fn_decode(sf[idx/SF_BLOCK]);
}

void quantize_to_nvfp4_e4m3(const float* data, int numel, uint8_t* packed, uint8_t* sf_out) {
    int nb = numel / SF_BLOCK;
    memset(packed, 0, numel / 2);
    for (int b = 0; b < nb; b++) {
        int s = b * SF_BLOCK;
        float bmax = 0;
        for (int i = s; i < s+SF_BLOCK; i++) bmax = std::max(bmax, fabsf(data[i]));
        uint8_t sf = h_e4m3fn_encode_ceil(std::max(bmax/6.0f, 1e-30f));
        sf_out[b] = sf;
        float as = h_e4m3fn_decode(sf);
        if (as < 1e-30f) as = 1e-30f;
        for (int i = s; i < s+SF_BLOCK; i++) {
            float sc = data[i]/as, av = fabsf(sc);
            int sign_ = (sc < 0) ? 1 : 0, idx_ = 0;
            float bd = av;
            for (int j = 1; j < 8; j++) { float d = fabsf(av-HOST_E2M1[j]); if (d<bd){bd=d;idx_=j;} }
            uint8_t fp4 = (uint8_t)((sign_<<3)|idx_);
            int bi = i/2;
            if (i%2==0) packed[bi] = fp4; else packed[bi] |= (fp4<<4);
        }
    }
}

void host_reference(const uint8_t* ifp4, const uint8_t* isf,
    const uint8_t* w1f, const uint8_t* w1s, const uint8_t* w2f, const uint8_t* w2s,
    const int* eids, const float* ewts, float* out, int topk, int n_half)
{
    int n2 = 2 * n_half, K_PACKED = HIDDEN / 2, SF_COLS = HIDDEN / SF_BLOCK;
    int n_half_packed = n_half / 2, sf_cols_w2 = n_half / SF_BLOCK;
    memset(out, 0, HIDDEN * sizeof(float));
    for (int e = 0; e < topk; e++) {
        int eid = eids[e]; float wt = ewts[e];
        float* gate = new float[n_half]; float* up = new float[n_half];
        for (int n = 0; n < n_half; n++) {
            float s = 0;
            for (int k = 0; k < HIDDEN; k++)
                s += host_dequant_fp4(ifp4, isf, k) *
                     host_dequant_fp4(w1f + (long long)eid * n2 * K_PACKED + (long long)n * K_PACKED,
                                      w1s + (long long)eid * n2 * SF_COLS + (long long)n * SF_COLS, k);
            gate[n] = s;
        }
        for (int n = 0; n < n_half; n++) {
            float s = 0;
            for (int k = 0; k < HIDDEN; k++)
                s += host_dequant_fp4(ifp4, isf, k) *
                     host_dequant_fp4(w1f + (long long)eid * n2 * K_PACKED + (long long)(n+n_half) * K_PACKED,
                                      w1s + (long long)eid * n2 * SF_COLS + (long long)(n+n_half) * SF_COLS, k);
            up[n] = s;
        }
        float* sw = new float[n_half];
        for (int n = 0; n < n_half; n++) sw[n] = up[n] * host_silu(gate[n]);
        for (int j = 0; j < HIDDEN; j++) {
            float s = 0;
            for (int n = 0; n < n_half; n++)
                s += sw[n] * host_dequant_fp4(w2f + (long long)eid * HIDDEN * n_half_packed + (long long)j * n_half_packed,
                                               w2s + (long long)eid * HIDDEN * sf_cols_w2 + (long long)j * sf_cols_w2, n);
            out[j] += wt * s;
        }
        delete[] gate; delete[] up; delete[] sw;
    }
}

struct ErrS { double rmse, rel; int nan_c; };
ErrS compute_error(const float* a, const float* r, int n) {
    ErrS s = {}; double es = 0, rs = 0;
    for (int i = 0; i < n; i++) {
        if (isnan(a[i]) || isinf(a[i])) { s.nan_c++; continue; }
        double d = a[i] - r[i]; es += d * d; rs += (double)r[i] * r[i];
    }
    s.rmse = sqrt(es / n); s.rel = (rs > 0) ? sqrt(es / rs) : 0; return s;
}

#define CHECK_CUDA(c) do { cudaError_t _e = (c); if (_e != cudaSuccess) { \
    printf("CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); exit(1); } } while(0)

// ============================================================================
// Main
// ============================================================================
int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Device: %s (SM%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("\n=== Warp Decode MMA — Neuron-Centric NVFP4 ===\n");

    const int M = 1, topk = 10, NE = 30, n_half = 256;
    const int K = HIDDEN, n2 = 2 * n_half;
    const int K_PACKED = K / 2, SF_COLS = K / SF_BLOCK;
    const int n_half_packed = n_half / 2, sf_cols_w2 = n_half / SF_BLOCK;
    const int num_pairs = M * topk;

    int h_eids[10] = {0,1,2,3,4,5,6,7,8,9};
    int h_tids[10] = {0,0,0,0,0,0,0,0,0,0};
    float h_wts[10]; for (int i = 0; i < 10; i++) h_wts[i] = 0.1f;
    int h_pstart[1] = {0}, h_pcount[1] = {topk};

    printf("Generating + quantizing data...\n");
    srand(42);
    auto rf = []() { return ((float)rand() / RAND_MAX - 0.5f) * 2.0f; };
    float* hi = new float[K]; for (int i = 0; i < K; i++) hi[i] = rf();
    float w1sv = 1.0f/sqrtf((float)K), w2sv = 1.0f/sqrtf((float)n_half);
    float* hw1 = new float[(long long)NE*n2*K];
    for (long long i = 0; i < (long long)NE*n2*K; i++) hw1[i] = rf()*w1sv;
    float* hw2 = new float[(long long)NE*K*n_half];
    for (long long i = 0; i < (long long)NE*K*n_half; i++) hw2[i] = rf()*w2sv;

    uint8_t* hif = new uint8_t[K_PACKED](); uint8_t* his = new uint8_t[SF_COLS]();
    quantize_to_nvfp4_e4m3(hi, K, hif, his);
    uint8_t* hw1f = new uint8_t[(long long)NE*n2*K_PACKED]();
    uint8_t* hw1s = new uint8_t[(long long)NE*n2*SF_COLS]();
    for (int e = 0; e < NE; e++)
        for (int n = 0; n < n2; n++)
            quantize_to_nvfp4_e4m3(&hw1[(long long)e*n2*K+(long long)n*K], K,
                &hw1f[(long long)e*n2*K_PACKED+(long long)n*K_PACKED],
                &hw1s[(long long)e*n2*SF_COLS+(long long)n*SF_COLS]);
    uint8_t* hw2f = new uint8_t[(long long)NE*K*n_half_packed]();
    uint8_t* hw2s = new uint8_t[(long long)NE*K*sf_cols_w2]();
    for (int e = 0; e < NE; e++)
        for (int j = 0; j < K; j++)
            quantize_to_nvfp4_e4m3(&hw2[(long long)e*K*n_half+(long long)j*n_half], n_half,
                &hw2f[(long long)e*K*n_half_packed+(long long)j*n_half_packed],
                &hw2s[(long long)e*K*sf_cols_w2+(long long)j*sf_cols_w2]);

    printf("Computing host reference...\n");
    float* href = new float[K]();
    host_reference(hif, his, hw1f, hw1s, hw2f, hw2s, h_eids, h_wts, href, topk, n_half);

    printf("Uploading to GPU...\n");
    uint8_t *dif, *dis, *dw1f, *dw1s, *dw2f, *dw2s;
    float *d_inter, *d_act, *d_out;
    int *d_eids, *d_tids, *d_ps, *d_pc;
    float *d_wts;
    CHECK_CUDA(cudaMalloc(&dif, K_PACKED)); CHECK_CUDA(cudaMalloc(&dis, SF_COLS));
    CHECK_CUDA(cudaMalloc(&dw1f, (size_t)NE*n2*K_PACKED));
    CHECK_CUDA(cudaMalloc(&dw1s, (size_t)NE*n2*SF_COLS));
    CHECK_CUDA(cudaMalloc(&dw2f, (size_t)NE*K*n_half_packed));
    CHECK_CUDA(cudaMalloc(&dw2s, (size_t)NE*K*sf_cols_w2));
    CHECK_CUDA(cudaMalloc(&d_inter, num_pairs*n2*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act, num_pairs*n_half*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, K*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_eids, num_pairs*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_tids, num_pairs*sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_wts, num_pairs*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ps, sizeof(int))); CHECK_CUDA(cudaMalloc(&d_pc, sizeof(int)));

    CHECK_CUDA(cudaMemcpy(dif, hif, K_PACKED, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dis, his, SF_COLS, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw1f, hw1f, (size_t)NE*n2*K_PACKED, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw1s, hw1s, (size_t)NE*n2*SF_COLS, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2f, hw2f, (size_t)NE*K*n_half_packed, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2s, hw2s, (size_t)NE*K*sf_cols_w2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_eids, h_eids, num_pairs*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tids, h_tids, num_pairs*sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wts, h_wts, num_pairs*sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ps, h_pstart, sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pc, h_pcount, sizeof(int), cudaMemcpyHostToDevice));

    // Grid sizes
    int gu_total_warps = (n2 / 8) * num_pairs;  // 64 * 10 = 640
    int gu_grid = (gu_total_warps + NUM_WARPS - 1) / NUM_WARPS;
    int sw_grid = (num_pairs * n_half + 255) / 256;
    int dn_total_warps = (M * HIDDEN + 7) / 8;  // 512
    int dn_grid = (dn_total_warps + NUM_WARPS - 1) / NUM_WARPS;

    printf("Launching...\n");
    printf("  Gate+Up MMA: %d warps, %d CTAs\n", gu_total_warps, gu_grid);
    printf("  SiLU: %d CTAs\n", sw_grid);
    printf("  Down (scalar): %d warps, %d CTAs\n", dn_total_warps, dn_grid);

    // Launch
    moe_gate_up_mma<<<gu_grid, BLOCK_SIZE>>>(
        dif, dis, dw1f, dw1s, d_inter, d_eids, d_tids, num_pairs, n_half);
    moe_swiglu_activation<<<sw_grid, 256>>>(d_inter, d_act, num_pairs, n_half);
    CHECK_CUDA(cudaMemset(d_out, 0, K * sizeof(float)));
    moe_down_mma<<<dn_grid, BLOCK_SIZE>>>(
        d_act, dw2f, dw2s, d_out, d_eids, d_tids, d_wts,
        d_ps, d_pc, M, n_half, topk);
    CHECK_CUDA(cudaDeviceSynchronize());

    float* hgo = new float[K];
    CHECK_CUDA(cudaMemcpy(hgo, d_out, K * sizeof(float), cudaMemcpyDeviceToHost));

    printf("\n--- Correctness ---\n");
    ErrS e = compute_error(hgo, href, K);
    printf("  RelErr=%.4f%% %s | NaN=%d\n", e.rel*100, e.rel < 0.15 ? "PASS" : "FAIL", e.nan_c);
    printf("  GPU[0:4]: %.6f %.6f %.6f %.6f\n", hgo[0], hgo[1], hgo[2], hgo[3]);
    printf("  REF[0:4]: %.6f %.6f %.6f %.6f\n", href[0], href[1], href[2], href[3]);

    // Benchmark
    printf("\n--- Benchmark (M=1, TP=4, top_k=10) ---\n");
    for (int i = 0; i < 20; i++) {
        moe_gate_up_mma<<<gu_grid, BLOCK_SIZE>>>(
            dif, dis, dw1f, dw1s, d_inter, d_eids, d_tids, num_pairs, n_half);
        moe_swiglu_activation<<<sw_grid, 256>>>(d_inter, d_act, num_pairs, n_half);
        moe_down_mma<<<dn_grid, BLOCK_SIZE>>>(
            d_act, dw2f, dw2s, d_out, d_eids, d_tids, d_wts,
            d_ps, d_pc, M, n_half, topk);
    }
    cudaDeviceSynchronize();

    std::vector<float> times;
    for (int i = 0; i < 100; i++) {
        cudaEvent_t st, sp;
        cudaEventCreate(&st); cudaEventCreate(&sp);
        cudaEventRecord(st);
        moe_gate_up_mma<<<gu_grid, BLOCK_SIZE>>>(
            dif, dis, dw1f, dw1s, d_inter, d_eids, d_tids, num_pairs, n_half);
        moe_swiglu_activation<<<sw_grid, 256>>>(d_inter, d_act, num_pairs, n_half);
        moe_down_mma<<<dn_grid, BLOCK_SIZE>>>(
            d_act, dw2f, dw2s, d_out, d_eids, d_tids, d_wts,
            d_ps, d_pc, M, n_half, topk);
        cudaEventRecord(sp); cudaEventSynchronize(sp);
        float ms; cudaEventElapsedTime(&ms, st, sp);
        times.push_back(ms * 1000.0f);
        cudaEventDestroy(st); cudaEventDestroy(sp);
    }
    std::sort(times.begin(), times.end());
    printf("  Total: median=%.1f μs, mean=%.1f μs\n", times[50],
           [&](){ float s=0; for(auto t:times)s+=t; return s/times.size(); }());
    printf("  vs VerdictMoE Sprint 9 (17.9 μs): %.2fx\n", 17.9f / times[50]);
    printf("  vs CUTLASS (98 μs): %.2fx\n", 98.0f / times[50]);

    printf("\n=== %s ===\n", e.rel < 0.15 ? "PASS" : "FAIL");

    delete[] hi; delete[] hw1; delete[] hw2; delete[] hif; delete[] his;
    delete[] hw1f; delete[] hw1s; delete[] hw2f; delete[] hw2s; delete[] href; delete[] hgo;
    return (e.rel < 0.15) ? 0 : 1;
}
