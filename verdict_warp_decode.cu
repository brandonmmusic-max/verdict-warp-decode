/**
 * verdict_warp_decode.cu — Neuron-Centric Warp Decode for SM120 NVFP4 MoE
 *
 * Based on Cursor's warp-decode architecture (cursor.com/blog/warp-decode):
 * Each warp computes ONE output element by streaming across ALL routed experts.
 * No permute buffers, no shared memory staging, no cross-warp synchronization.
 *
 * Adapted for NVFP4 (E2M1 + E4M3FN block scales) instead of MXFP8.
 *
 * TWO KERNELS (matching Cursor's design):
 *   1. moe_gate_up_warp: Each warp → one intermediate neuron value
 *      - Loops over K dimension, loading input activation + expert weight
 *      - Warp-level butterfly reduction via __shfl_xor_sync
 *      - Applies SiLU(gate) × up after reduction
 *      - Writes one FP32 intermediate value per warp
 *
 *   2. moe_down_warp: Each warp → one output neuron
 *      - Loops over ALL top-k experts sequentially
 *      - For each expert: streams over intermediate dimension
 *      - Folds routing weight into running FP32 accumulator
 *      - Writes one output value per warp
 *
 * Thread organization:
 *   - CTA: 8 warps × 32 lanes = 256 threads
 *   - Each warp owns ONE output scalar
 *   - 8 output scalars per CTA
 *   - Grid: ceil(num_outputs / 8) CTAs
 *
 * Why this beats VerdictMoE at M=1:
 *   - VerdictMoE: 640 CTAs, each loads 2KB expert weight tile → 1.28 MB total loads
 *   - Warp decode: each warp streams through weights sequentially → pure bandwidth
 *   - No SMEM staging (all register-level), no barriers, no partial reduction
 *   - Warp shuffle is single-cycle hardware instruction (no SMEM round-trip)
 *
 * Expected performance:
 *   - Cursor measured 1.84x on B200 with MXFP8
 *   - NVFP4 has 2x compression vs MXFP8 → potentially even better bandwidth utilization
 *   - Target: <10μs/layer at M=1 TP=4 (vs VerdictMoE's 17.9μs)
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
#include <numeric>

// ============================================================================
// Constants
// ============================================================================
static constexpr int HIDDEN    = 4096;
static constexpr int SF_BLOCK  = 16;
static constexpr int WARP_SIZE = 32;
static constexpr int NUM_WARPS = 8;
static constexpr int BLOCK_SIZE = NUM_WARPS * WARP_SIZE;  // 256

// E2M1 dequant table (NVFP4)
__device__ __constant__ float E2M1_TABLE[8] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f
};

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

__device__ __forceinline__ float dequant_fp4_inline(uint8_t packed_byte, int which_nibble, uint8_t sf_byte) {
    // Extract nibble: which_nibble=0 → low nibble, 1 → high nibble
    uint8_t nib = which_nibble ? (packed_byte >> 4) : (packed_byte & 0xF);
    int sign = (nib >> 3) & 1;
    int mag = nib & 7;
    float val = E2M1_TABLE[mag] * d_e4m3fn_decode(sf_byte);
    return sign ? -val : val;
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

// ============================================================================
// KERNEL 1: Gate + Up projection — neuron-centric
//
// Each warp computes ONE intermediate neuron (gate or up) for ONE token.
// Streams over the full K (hidden) dimension, dequantizing NVFP4 on the fly.
// Butterfly reduction within warp → one scalar per warp.
//
// Grid: ceil(2 * n_half * num_pairs / NUM_WARPS) CTAs
// Each CTA: 8 warps, each warp → one (neuron, pair) output
// ============================================================================
__global__ void __launch_bounds__(BLOCK_SIZE, 4)
moe_gate_up_warp(
    const uint8_t* __restrict__ input_fp4,     // [M, K/2] NVFP4 packed
    const uint8_t* __restrict__ input_sf,      // [M, K/16] E4M3FN scales
    const uint8_t* __restrict__ w1_fp4,        // [E, 2*n_half, K/2]
    const uint8_t* __restrict__ w1_sf,         // [E, 2*n_half, K/16]
    float*         __restrict__ intermediate,  // [num_pairs, 2*n_half] gate+up output
    const int*     __restrict__ expert_ids,    // [num_pairs]
    const int*     __restrict__ token_ids,     // [num_pairs]
    int num_pairs,
    int n_half,
    int K)
{
    const int K_PACKED = K / 2;
    const int SF_COLS = K / SF_BLOCK;
    const int n2 = 2 * n_half;
    const int total_outputs = n2 * num_pairs;

    // Each warp handles one (neuron_idx, pair_idx) output
    const int warp_global_id = (blockIdx.x * NUM_WARPS) + (threadIdx.x / WARP_SIZE);
    const int lane = threadIdx.x % WARP_SIZE;

    if (warp_global_id >= total_outputs) return;

    const int pair_idx   = warp_global_id / n2;
    const int neuron_idx = warp_global_id % n2;  // 0..2*n_half-1 (gate then up)
    const int eid = expert_ids[pair_idx];
    const int tid_token = token_ids[pair_idx];

    // Pointers for this expert's weight row and this token's input
    const uint8_t* w_row_fp4 = w1_fp4 + (long long)eid * n2 * K_PACKED + (long long)neuron_idx * K_PACKED;
    const uint8_t* w_row_sf  = w1_sf  + (long long)eid * n2 * SF_COLS  + (long long)neuron_idx * SF_COLS;
    const uint8_t* a_fp4 = input_fp4 + tid_token * K_PACKED;
    const uint8_t* a_sf  = input_sf  + tid_token * SF_COLS;

    // Stream over K dimension: each lane handles K/32 elements
    // With K=4096 and 32 lanes: 128 elements per lane
    float acc = 0.0f;
    const int elems_per_lane = K / WARP_SIZE;

    for (int i = 0; i < elems_per_lane; i++) {
        int k = lane * elems_per_lane + i;
        int byte_idx = k / 2;
        int nibble = k % 2;
        int sf_idx = k / SF_BLOCK;

        float a_val = dequant_fp4_inline(a_fp4[byte_idx], nibble, a_sf[sf_idx]);
        float w_val = dequant_fp4_inline(w_row_fp4[byte_idx], nibble, w_row_sf[sf_idx]);

        acc += a_val * w_val;
    }

    // Warp-level butterfly reduction
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
        acc += __shfl_xor_sync(0xFFFFFFFF, acc, offset);

    // Lane 0 writes the result
    if (lane == 0)
        intermediate[pair_idx * n2 + neuron_idx] = acc;
}

// ============================================================================
// KERNEL 2: SiLU(gate) × up activation
// Simple element-wise kernel on intermediate buffer
// ============================================================================
__global__ void moe_swiglu_activation(
    float*       __restrict__ intermediate,  // [num_pairs, 2*n_half] → [num_pairs, n_half]
    float*       __restrict__ activated,     // [num_pairs, n_half] output
    int num_pairs,
    int n_half)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_pairs * n_half;
    if (idx >= total) return;

    int pair = idx / n_half;
    int col  = idx % n_half;

    float gate_val = intermediate[pair * 2 * n_half + col];          // gate
    float up_val   = intermediate[pair * 2 * n_half + n_half + col]; // up
    activated[pair * n_half + col] = d_silu(gate_val) * up_val;
}

// ============================================================================
// KERNEL 3: Down projection — neuron-centric, loops over ALL experts
//
// Each warp computes ONE output element for ONE token.
// Loops over ALL routed experts, accumulating in FP32 with routing weights.
// This is the key Cursor insight: no cross-expert synchronization needed.
//
// Grid: ceil(HIDDEN * M / NUM_WARPS) CTAs
// Each warp → one (output_neuron, token) scalar
// ============================================================================
__global__ void __launch_bounds__(BLOCK_SIZE, 4)
moe_down_warp(
    const float*   __restrict__ activated,     // [num_pairs, n_half] intermediate
    const uint8_t* __restrict__ w2_fp4,        // [E, HIDDEN, n_half/2]
    const uint8_t* __restrict__ w2_sf,         // [E, HIDDEN, n_half/SF_BLOCK]
    float*         __restrict__ output,        // [M, HIDDEN]
    const int*     __restrict__ expert_ids,    // [num_pairs]
    const int*     __restrict__ token_ids,     // [num_pairs]
    const float*   __restrict__ expert_wts,    // [num_pairs]
    const int*     __restrict__ token_pair_start, // [M] first pair_idx for each token
    const int*     __restrict__ token_pair_count, // [M] number of pairs per token (= top_k)
    int M,
    int n_half,
    int top_k)
{
    const int n_half_packed = n_half / 2;
    const int sf_cols_w2 = n_half / SF_BLOCK;
    const int total_outputs = M * HIDDEN;

    const int warp_global_id = (blockIdx.x * NUM_WARPS) + (threadIdx.x / WARP_SIZE);
    const int lane = threadIdx.x % WARP_SIZE;

    if (warp_global_id >= total_outputs) return;

    const int token = warp_global_id / HIDDEN;
    const int j     = warp_global_id % HIDDEN;  // output neuron index

    const int pair_start = token_pair_start[token];
    const int pair_count = token_pair_count[token];

    // Accumulate across ALL routed experts for this output neuron
    float acc = 0.0f;

    for (int p = 0; p < pair_count; p++) {
        int pair_idx = pair_start + p;
        int eid = expert_ids[pair_idx];
        float wt = expert_wts[pair_idx];

        // W2 weight row for this expert, output neuron j
        const uint8_t* w2_row_fp4 = w2_fp4 + (long long)eid * HIDDEN * n_half_packed + (long long)j * n_half_packed;
        const uint8_t* w2_row_sf  = w2_sf  + (long long)eid * HIDDEN * sf_cols_w2    + (long long)j * sf_cols_w2;

        // Intermediate activations for this pair
        const float* act = activated + pair_idx * n_half;

        // Stream over n_half: each lane handles n_half/32 elements
        float local_acc = 0.0f;
        const int elems_per_lane = n_half / WARP_SIZE;

        for (int i = 0; i < elems_per_lane; i++) {
            int k = lane * elems_per_lane + i;
            int byte_idx = k / 2;
            int nibble = k % 2;
            int sf_idx = k / SF_BLOCK;

            float w_val = dequant_fp4_inline(w2_row_fp4[byte_idx], nibble, w2_row_sf[sf_idx]);
            float a_val = act[k];

            local_acc += w_val * a_val;
        }

        // Warp-level butterfly reduction
        #pragma unroll
        for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
            local_acc += __shfl_xor_sync(0xFFFFFFFF, local_acc, offset);

        // Fold into running accumulator with routing weight
        acc += wt * local_acc;
    }

    // Lane 0 writes the final output (NO atomicAdd needed — one warp per output element)
    if (lane == 0)
        output[token * HIDDEN + j] = acc;
}

// ============================================================================
// Host Helpers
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
            int sign = (sc < 0) ? 1 : 0, idx = 0;
            float bd = av;
            for (int j = 1; j < 8; j++) { float d = fabsf(av-HOST_E2M1[j]); if (d<bd){bd=d;idx=j;} }
            uint8_t fp4 = (uint8_t)((sign<<3)|idx);
            int bi = i/2;
            if (i%2==0) packed[bi] = fp4; else packed[bi] |= (fp4<<4);
        }
    }
}

float host_dequant_fp4(const uint8_t* pk, const uint8_t* sf, int idx) {
    uint8_t bv = pk[idx/2];
    uint8_t nib = (idx&1) ? (bv>>4) : (bv&0xF);
    int sign = (nib>>3)&1, mag = nib&7;
    return (sign ? -1.0f : 1.0f) * HOST_E2M1[mag] * h_e4m3fn_decode(sf[idx/SF_BLOCK]);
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
// Host Reference
// ============================================================================
void host_reference(
    const uint8_t* ifp4, const uint8_t* isf,
    const uint8_t* w1f, const uint8_t* w1s,
    const uint8_t* w2f, const uint8_t* w2s,
    const int* eids, const float* ewts, float* out,
    int topk, int n_half)
{
    int n2 = 2 * n_half, K_PACKED = HIDDEN / 2;
    int SF_COLS = HIDDEN / SF_BLOCK;
    int n_half_packed = n_half / 2, sf_cols_w2 = n_half / SF_BLOCK;

    memset(out, 0, HIDDEN * sizeof(float));
    for (int e = 0; e < topk; e++) {
        int eid = eids[e]; float wt = ewts[e];
        const uint8_t* ew1f = w1f + (long long)eid * n2 * K_PACKED;
        const uint8_t* ew1s = w1s + (long long)eid * n2 * SF_COLS;
        const uint8_t* ew2f = w2f + (long long)eid * HIDDEN * n_half_packed;
        const uint8_t* ew2s = w2s + (long long)eid * HIDDEN * sf_cols_w2;

        float* gate = new float[n_half];
        float* up = new float[n_half];
        for (int n = 0; n < n_half; n++) {
            float s = 0;
            for (int k = 0; k < HIDDEN; k++)
                s += host_dequant_fp4(ifp4, isf, k) *
                     host_dequant_fp4(ew1f + (long long)n * K_PACKED, ew1s + (long long)n * SF_COLS, k);
            gate[n] = s;
        }
        for (int n = 0; n < n_half; n++) {
            float s = 0;
            for (int k = 0; k < HIDDEN; k++)
                s += host_dequant_fp4(ifp4, isf, k) *
                     host_dequant_fp4(ew1f + (long long)(n + n_half) * K_PACKED, ew1s + (long long)(n + n_half) * SF_COLS, k);
            up[n] = s;
        }

        float* sw = new float[n_half];
        for (int n = 0; n < n_half; n++) sw[n] = up[n] * host_silu(gate[n]);

        for (int j = 0; j < HIDDEN; j++) {
            float s = 0;
            for (int n = 0; n < n_half; n++)
                s += sw[n] * host_dequant_fp4(ew2f + (long long)j * n_half_packed, ew2s + (long long)j * sf_cols_w2, n);
            out[j] += wt * s;
        }
        delete[] gate; delete[] up; delete[] sw;
    }
}

// ============================================================================
// Main: Test + Benchmark
// ============================================================================
int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("Device: %s (SM%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    printf("\n=== Verdict Warp Decode — Neuron-Centric MoE ===\n");

    const int M = 1, topk = 10, NE = 30, n_half = 256;  // TP=4
    const int K = HIDDEN;
    const int n2 = 2 * n_half;
    const int K_PACKED = K / 2, SF_COLS = K / SF_BLOCK;
    const int n_half_packed = n_half / 2, sf_cols_w2 = n_half / SF_BLOCK;
    const int num_pairs = M * topk;

    // Routing
    int h_expert_ids[10] = {0,1,2,3,4,5,6,7,8,9};
    int h_token_ids[10]  = {0,0,0,0,0,0,0,0,0,0};
    float h_weights[10];
    for (int i = 0; i < topk; i++) h_weights[i] = 1.0f / topk;

    int h_pair_start[1] = {0};
    int h_pair_count[1] = {topk};

    // Generate data
    printf("Generating data...\n");
    srand(42);
    auto rf = []() { return ((float)rand() / RAND_MAX - 0.5f) * 2.0f; };
    float* hi = new float[M * K];
    for (int i = 0; i < M * K; i++) hi[i] = rf();
    float w1s = 1.0f / sqrtf((float)K), w2s_v = 1.0f / sqrtf((float)n_half);
    float* hw1 = new float[(long long)NE * n2 * K];
    for (long long i = 0; i < (long long)NE * n2 * K; i++) hw1[i] = rf() * w1s;
    float* hw2 = new float[(long long)NE * K * n_half];
    for (long long i = 0; i < (long long)NE * K * n_half; i++) hw2[i] = rf() * w2s_v;

    // Quantize
    printf("Quantizing...\n");
    uint8_t* hif = new uint8_t[M * K_PACKED]();
    uint8_t* his = new uint8_t[M * SF_COLS]();
    for (int m = 0; m < M; m++)
        quantize_to_nvfp4_e4m3(&hi[m * K], K, &hif[m * K_PACKED], &his[m * SF_COLS]);

    uint8_t* hw1f = new uint8_t[(long long)NE * n2 * K_PACKED]();
    uint8_t* hw1s_q = new uint8_t[(long long)NE * n2 * SF_COLS]();
    for (int e = 0; e < NE; e++)
        for (int n = 0; n < n2; n++)
            quantize_to_nvfp4_e4m3(&hw1[(long long)e * n2 * K + (long long)n * K],
                K, &hw1f[(long long)e * n2 * K_PACKED + (long long)n * K_PACKED],
                &hw1s_q[(long long)e * n2 * SF_COLS + (long long)n * SF_COLS]);

    uint8_t* hw2f = new uint8_t[(long long)NE * K * n_half_packed]();
    uint8_t* hw2s_q = new uint8_t[(long long)NE * K * sf_cols_w2]();
    for (int e = 0; e < NE; e++)
        for (int j = 0; j < K; j++)
            quantize_to_nvfp4_e4m3(&hw2[(long long)e * K * n_half + (long long)j * n_half],
                n_half, &hw2f[(long long)e * K * n_half_packed + (long long)j * n_half_packed],
                &hw2s_q[(long long)e * K * sf_cols_w2 + (long long)j * sf_cols_w2]);

    // Host reference
    printf("Computing host reference...\n");
    float* href = new float[M * K]();
    host_reference(hif, his, hw1f, hw1s_q, hw2f, hw2s_q, h_expert_ids, h_weights, href, topk, n_half);

    // GPU alloc
    printf("Uploading to GPU...\n");
    uint8_t *dif, *dis, *dw1f, *dw1s, *dw2f, *dw2s;
    float *d_inter, *d_act, *d_out;
    int *d_eids, *d_tids, *d_pstart, *d_pcount;
    float *d_wts;

    CHECK_CUDA(cudaMalloc(&dif, M * K_PACKED));
    CHECK_CUDA(cudaMalloc(&dis, M * SF_COLS));
    CHECK_CUDA(cudaMalloc(&dw1f, (size_t)NE * n2 * K_PACKED));
    CHECK_CUDA(cudaMalloc(&dw1s, (size_t)NE * n2 * SF_COLS));
    CHECK_CUDA(cudaMalloc(&dw2f, (size_t)NE * K * n_half_packed));
    CHECK_CUDA(cudaMalloc(&dw2s, (size_t)NE * K * sf_cols_w2));
    CHECK_CUDA(cudaMalloc(&d_inter, num_pairs * n2 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act, num_pairs * n_half * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, M * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_eids, num_pairs * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_tids, num_pairs * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_wts, num_pairs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_pstart, M * sizeof(int)));
    CHECK_CUDA(cudaMalloc(&d_pcount, M * sizeof(int)));

    CHECK_CUDA(cudaMemcpy(dif, hif, M * K_PACKED, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dis, his, M * SF_COLS, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw1f, hw1f, (size_t)NE * n2 * K_PACKED, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw1s, hw1s_q, (size_t)NE * n2 * SF_COLS, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2f, hw2f, (size_t)NE * K * n_half_packed, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(dw2s, hw2s_q, (size_t)NE * K * sf_cols_w2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_eids, h_expert_ids, num_pairs * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_tids, h_token_ids, num_pairs * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wts, h_weights, num_pairs * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pstart, h_pair_start, M * sizeof(int), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pcount, h_pair_count, M * sizeof(int), cudaMemcpyHostToDevice));

    // Launch
    printf("Launching warp decode kernels...\n");
    int gate_up_outputs = n2 * num_pairs;
    int gate_up_grid = (gate_up_outputs + NUM_WARPS - 1) / NUM_WARPS;
    printf("  Kernel 1 (gate+up): %d outputs, %d CTAs (%d warps)\n",
           gate_up_outputs, gate_up_grid, gate_up_outputs);

    moe_gate_up_warp<<<gate_up_grid, BLOCK_SIZE>>>(
        dif, dis, dw1f, dw1s, d_inter, d_eids, d_tids,
        num_pairs, n_half, K);

    int swiglu_total = num_pairs * n_half;
    int swiglu_grid = (swiglu_total + 255) / 256;
    moe_swiglu_activation<<<swiglu_grid, 256>>>(
        d_inter, d_act, num_pairs, n_half);

    int down_outputs = M * HIDDEN;
    int down_grid = (down_outputs + NUM_WARPS - 1) / NUM_WARPS;
    printf("  Kernel 3 (down): %d outputs, %d CTAs (%d warps)\n",
           down_outputs, down_grid, down_outputs);

    CHECK_CUDA(cudaMemset(d_out, 0, M * K * sizeof(float)));
    moe_down_warp<<<down_grid, BLOCK_SIZE>>>(
        d_act, dw2f, dw2s, d_out, d_eids, d_tids, d_wts,
        d_pstart, d_pcount, M, n_half, topk);

    CHECK_CUDA(cudaDeviceSynchronize());

    // Correctness
    float* hgo = new float[M * K];
    CHECK_CUDA(cudaMemcpy(hgo, d_out, M * K * sizeof(float), cudaMemcpyDeviceToHost));

    printf("\n--- Correctness ---\n");
    ErrS e = compute_error(hgo, href, M * K);
    printf("  RelErr=%.4f%% %s | NaN=%d\n",
           e.rel * 100, e.rel < 0.15 ? "PASS" : "FAIL", e.nan_c);
    printf("  Sample GPU[0:4]: %.4f %.4f %.4f %.4f\n", hgo[0], hgo[1], hgo[2], hgo[3]);
    printf("  Sample REF[0:4]: %.4f %.4f %.4f %.4f\n", href[0], href[1], href[2], href[3]);

    // Benchmark: time all 3 kernels together
    printf("\n--- Benchmark (M=1, TP=4, top_k=10) ---\n");
    for (int i = 0; i < 20; i++) {
        moe_gate_up_warp<<<gate_up_grid, BLOCK_SIZE>>>(
            dif, dis, dw1f, dw1s, d_inter, d_eids, d_tids, num_pairs, n_half, K);
        moe_swiglu_activation<<<swiglu_grid, 256>>>(d_inter, d_act, num_pairs, n_half);
        moe_down_warp<<<down_grid, BLOCK_SIZE>>>(
            d_act, dw2f, dw2s, d_out, d_eids, d_tids, d_wts, d_pstart, d_pcount, M, n_half, topk);
    }
    cudaDeviceSynchronize();

    std::vector<float> times;
    for (int i = 0; i < 100; i++) {
        cudaEvent_t st, sp;
        cudaEventCreate(&st); cudaEventCreate(&sp);
        cudaEventRecord(st);
        moe_gate_up_warp<<<gate_up_grid, BLOCK_SIZE>>>(
            dif, dis, dw1f, dw1s, d_inter, d_eids, d_tids, num_pairs, n_half, K);
        moe_swiglu_activation<<<swiglu_grid, 256>>>(d_inter, d_act, num_pairs, n_half);
        moe_down_warp<<<down_grid, BLOCK_SIZE>>>(
            d_act, dw2f, dw2s, d_out, d_eids, d_tids, d_wts, d_pstart, d_pcount, M, n_half, topk);
        cudaEventRecord(sp); cudaEventSynchronize(sp);
        float ms; cudaEventElapsedTime(&ms, st, sp);
        times.push_back(ms * 1000.0f);
        cudaEventDestroy(st); cudaEventDestroy(sp);
    }
    std::sort(times.begin(), times.end());
    float median = times[50], mean = 0;
    for (auto t : times) mean += t;
    mean /= times.size();
    printf("  3-kernel total: median=%.1f μs, mean=%.1f μs\n", median, mean);
    printf("  vs VerdictMoE Sprint 9 (17.9 μs): %.2fx\n", 17.9f / median);
    printf("  vs CUTLASS (98 μs): %.2fx\n", 98.0f / median);

    printf("\n=== RESULT: %s ===\n", e.rel < 0.15 ? "PASS" : "FAIL");

    // Cleanup
    delete[] hi; delete[] hw1; delete[] hw2;
    delete[] hif; delete[] his; delete[] hw1f; delete[] hw1s_q;
    delete[] hw2f; delete[] hw2s_q; delete[] href; delete[] hgo;
    cudaFree(dif); cudaFree(dis); cudaFree(dw1f); cudaFree(dw1s);
    cudaFree(dw2f); cudaFree(dw2s); cudaFree(d_inter); cudaFree(d_act);
    cudaFree(d_out); cudaFree(d_eids); cudaFree(d_tids); cudaFree(d_wts);
    cudaFree(d_pstart); cudaFree(d_pcount);

    return (e.rel < 0.15) ? 0 : 1;
}
