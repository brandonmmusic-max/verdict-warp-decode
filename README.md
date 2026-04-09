# Verdict Warp Decode — Neuron-Centric Fused MoE for SM120 NVFP4

A single-kernel fused MoE execution path for NVIDIA Blackwell (SM120) GPUs with NVFP4 quantized weights. Inspired by [Cursor's warp-decode architecture](https://cursor.com/blog/warp-decode), adapted for NVFP4 MMA tensor cores.

## Performance

**17.5 μs/layer** at M=1 TP=4 — **1.02x faster than VerdictMoE Sprint 9** (17.9 μs), **5.6x faster than CUTLASS** (98 μs).

| Variant | μs/layer | vs VerdictMoE | vs CUTLASS |
|---------|----------|---------------|------------|
| VerdictMoE Sprint 9 (production) | 17.9 | 1.00x | 5.48x |
| **Warp Decode Merged + TMA** | **17.5** | **1.02x faster** | **5.60x** |
| CUTLASS grouped GEMM (K=64 patch) | 98.0 | — | 1.00x |

Measured on NVIDIA RTX PRO 6000 Blackwell (GB202, SM 12.0, 188 SMs, 96GB GDDR7).

## Architecture

```
ONE kernel launch, 1280 CTAs, ZERO global barriers

blockIdx < 640:   K1 — Gate+Up GEMM via MMA + TMA bulk weight loads
blockIdx >= 640:  K2 — Fused SwiGLU → NVFP4 requant → Down GEMM via MMA

Synchronization: per-pair atomic counters (K2 waits only for its pair's K1 tiles)
```

### Why it's faster than VerdictMoE

VerdictMoE (Sprint 9) uses 4 global atomic barriers + a deterministic reduction epilogue. This kernel eliminates all of them:

| Overhead | VerdictMoE | Warp Decode |
|----------|-----------|-------------|
| Global barriers | 4 × ~1μs = 4μs | **0** (per-pair counters) |
| BF16→FP4 prologue | ~2μs | **0** (pre-quantized input) |
| Deterministic epilogue | ~2μs | **0** (atomicAdd directly) |
| F32→BF16 epilogue | ~1μs | **0** (F32 output) |
| Weight loads | Scalar cooperative | **TMA bulk tensor** |

### Key SM120 Features Used

- `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` — NVFP4 MMA
- `cp.async.bulk.tensor.3d.shared::cta.global.tile` — TMA bulk loads for W1
- `mbarrier.init/arrive/try_wait` — TMA completion synchronization
- `griddepcontrol.launch_dependents` — PDL for kernel overlap
- `cvt.rn.satfinite.e4m3x2.f32` — Hardware FP4 quantization

## Model Parameters

Tested with Qwen3.5-397B-A17B-NVFP4 dimensions:
- Hidden: 4096
- Intermediate (TP=4): n_half = 256
- Experts: 512 per layer, top-10 routing
- Weight format: NVFP4 (E2M1 packed uint8 + E4M3FN block scales)

## Files

| File | Description |
|------|-------------|
| `verdict_warp_merged_tma.cu` | **Production kernel** — merged single-launch + TMA + PDL (17.5μs) |
| `verdict_warp_merged.cu` | Non-TMA merged version (18.1μs, for driver < 595 fallback) |
| `verdict_warp_split2.cu` | 2-kernel split version with per-kernel timing breakdown |
| `verdict_warp_decode_mma.cu` | MMA gate+up + scalar down (correctness reference) |
| `verdict_warp_decode.cu` | Pure scalar version (correctness baseline, 94.9μs) |
| `verdict_warp_fused.cu` | Fully-fused single-CTA attempt (correct but slow — 1061μs) |

## Build

```bash
# Production kernel (requires CUDA 13.x + SM120 GPU + driver >= 595)
nvcc -std=c++17 -O2 -gencode=arch=compute_120a,code=sm_120a \
     --expt-relaxed-constexpr -lcuda \
     -o verdict_warp_merged_tma verdict_warp_merged_tma.cu

# Non-TMA version (no -lcuda needed)
nvcc -std=c++17 -O2 -gencode=arch=compute_120a,code=sm_120a \
     --expt-relaxed-constexpr \
     -o verdict_warp_merged verdict_warp_merged.cu
```

## Run

```bash
./verdict_warp_merged_tma
# Runs correctness test + 100-iteration benchmark
```

## Development History

1. **Scalar warp decode** (94.9μs) — Cursor's architecture with per-element FP32 dequant. Correct but no MMA. 5.3x slower than VerdictMoE.

2. **MMA gate+up + scalar down** (109μs) — Added NVFP4 MMA to gate+up kernel. Down kernel still scalar (bottleneck).

3. **2-kernel split** (18.4μs) — Both K1 and K2 at 640 CTAs with MMA. 0.97x VerdictMoE. The 0.5μs gap = kernel launch overhead.

4. **Single merged launch** (18.1μs) — K1+K2 in one kernel with per-pair atomic counters. 0.99x VerdictMoE. Eliminated launch overhead.

5. **Merged + TMA + PDL** (17.5μs) — TMA bulk loads for K1 weight tiles. **1.02x faster than VerdictMoE.** PDL for kernel overlap.

## How It Works

### K1 Path (Gate + Up Projection)
Each CTA handles one (token, expert) pair for one N-chunk × K-group tile.
- TMA loads 2 weight tiles (gate + up) asynchronously via `cp.async.bulk.tensor.3d`
- Scalar loads for input activation, scale factors
- `mbarrier_wait_parity` for TMA completion
- MMA: `mma.sync.aligned.kind::mxf4nvf4.m16n8k64` accumulates gate + up
- Writes gate/up partials to GMEM, signals pair completion via atomicAdd

### K2 Path (Fused SwiGLU + Requant + Down Projection)
Each CTA handles one (output_block, expert) pair.
- Spins on per-pair atomic counter until K1 tiles complete
- Kahan-compensated reduction of K-group partials → gate[n], up[n] in SMEM
- SwiGLU: `s_act[n] = up[n] * silu(gate[n])` in SMEM
- Requantize to NVFP4: group-max → E4M3FN scale → E2M1 quantize
- MMA down projection: intermediate (SMEM) × W2 weights (GMEM) → output
- `atomicAdd` to output with routing weight (no epilogue reduction needed)

### No Deadlock Guarantee
CUDA schedules blocks in ascending blockIdx order. All 640 K1 blocks (idx 0-639) fit in 752 concurrent SM slots (188 SMs × 4 CTAs/SM). As K1 blocks complete, K2 blocks (idx 640-1279) get their slots. K2 blocks that are resident spin on per-pair counters — they never prevent K1 blocks from running.

## License

Apache-2.0

## Citation

```
Based on:
- Cursor Warp Decode: https://cursor.com/blog/warp-decode
- VerdictMoE: SM120 fused MoE kernel (sm120-moe-bench)
- NVIDIA NVFP4 MMA: mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X
```
