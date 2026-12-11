# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: @hiteshwadhwani
- Branch of the public fork that holds the final code: submit/opt-nemotron

## What changed and why

A semantics-preserving Stage 1–3 optimization stack accelerates Nemotron-3.5-Lightning EP8 SFT by **2.2266× (+122.66%)** without altering the model, dataset, seed, FP32 gradient reduction, or reentrant checkpointing contract:

- **Tensor-Core Mamba-2 SSD & CUDA Graphs (`halo/kernels/mamba_ssd.py`, `halo/models/families/nemotron_h.py`)**: Clean-room Triton + cuBLAS chunk scan with BF16 Tensor-Core contractions (`out_dtype=torch.float32` accumulation), FP64 `dA_cs`/reverse-cumsum, FP32 state passing, fused lower/upper-triangular diagonal kernels eliminating the `[B, C, H, L, L]` `M` buffer, large-batch activation shrink (`-1,056 MiB`/Mamba layer when `B*T >= 8192`), and per-layer Mamba body CUDA Graphs with isolated graph pools (`B*T <= 4096`).
- **Fused RMSNorm & Grouped Gated RMSNorm (`halo/kernels/fused_rms_norm.py`, `halo/kernels/gated_rms_norm.py`)**: Vectorized single-pass Triton `NemotronHRMSNorm` and atomic-free 64-split `NemotronHRMSNormGated` plus `fused_gated_rms_norm_linear` for `B*T > 4096` (drops saved `norm_out` `-352 MiB`/Mamba layer and eliminates FP32 norm casts).
- **Memory-Efficient MoE FFN, Shared MLP & Fast Triton Glue (`halo/kernels/moe_ffn.py`, `halo/kernels/fused_relu2.py`, `halo/kernels/moe_permute.py`, `halo/kernels/fp32_out_linear.py`, `halo/kernels/pad_last_dim.py`)**: Vectorized row-based routed MoE FFN and shared MLP dropping cheap intermediates (`-52.5%` / `-2.7 GiB` per MoE layer), fast cached-launcher Triton ReLU², vectorized Triton MoE gather/early-exit reduce, BF16→FP32 Tensor-Core router GEMM, and Triton DeepEP wire zero-padding.
- **Heterogeneous `ms/GiB` Adaptive GC & Allocator Tuning (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`, `halo/runtime/process_group.py`)**: Programmatic `expandable_segments:True` (reclaiming ~36 GiB fragmentation), zero-sync step-2 CUDA-event probe with exact `fwd_retained` accounting, deterministic 0-1 knapsack with EP skew and `max_length` scaling, and one-time step-2 `empty_cache()`.
- **Intranode DeepEP V1, NVLS SHARP & FSDP2 (`halo/distributed/expert_parallel/deepep/`, `halo/distributed/grad_reduce.py`, `halo/distributed/fsdp.py`)**: Intranode NVLink `auto -> legacy` DeepEP V1 (64 SMs), SM90+ NCCL NVLS SHARP (`AVG -> SUM + divisor` in bucketed gradient sync), FSDP2 coalescing (16 layers/unit) with 2-unit forward prefetch, and side-stream shared-expert overlap.
- **Bounded/Filtered Liger FLCE & SM90 `AdamWBF16` (`halo/model_loading/liger/cross_entropy.py`, `halo/optimizers/adamw_bf16.py`, `halo/kernels/triton_launch.py`)**: Pre-filtered `-100` chunked Liger FLCE (~2048 rows/chunk), Hopper SM90 multi-tensor `AdamWBF16` (`378 → ~2` launches/step), and cached `CudaLauncher` Triton dispatch.

All 7 reference correctness checks passed on every repeat of all 11 points.

## Result

On 8×H200 with `nemotron-3.5-lightning-sft-ep8`, 25 steps per launch and 3 interleaved repeats per side, the geometric mean over the row's 11 distinct points rose from **6,558.7 to 14,603.5 tokens/s/GPU**, a **122.66%** (`2.2266×`) gain. All 11 points were outside noise with zero regressions and peak allocated memory `≤ 129.1 GiB`.

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---:|---:|
| seq 1k, batch 1 | 2407.1 | 5805.0 |
| seq 1k, largest batch that fits (32) | 8152.4 | 18749.1 |
| seq 2k, batch 1 | 4762.9 | 9999.3 |
| seq 2k, largest batch that fits (20) | 8195.9 | 18229.9 |
| seq 4k, batch 1 | 6429.0 | 14244.1 |
| seq 4k, largest batch that fits (11) | 8125.3 | 17597.8 |
| seq 8k, batch 1 | 7276.9 | 16934.8 |
| seq 8k, largest batch that fits (6) | 7944.6 | 16863.0 |
| seq 16k, batch 1 | 7487.1 | 17600.2 |
| seq 16k, largest batch that fits (3) | 7668.3 | 16187.4 |
| seq 32k, batch 1 | 7273.3 | 15921.5 |
| seq 32k, largest batch that fits (1) | 7273.3 | 15921.5 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

Run from the checkout on 8×H200. The command takes ~2.3 minutes from an empty scratch root (with cached HF weights); the `seq 4k, batch 1` point measured 14,244.1 tokens/s/GPU in the 3-repeat official sweep.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Measured on Nemotron 3.5 Lightning full SFT at EP8 on 8×H200 across all 11 official sweep points (3 repeats per side, seed 42). Adaptive GC with `expandable_segments` and selective MoE/Mamba activation compression intentionally trades spare H200 HBM (peaking at `≤ 129.1 GiB` allocated) to eliminate backward recompute; every point remains comfortably within 140.4 GiB H200 VRAM with zero OOMs. LoRA, other layouts and other model families were not measured in the official sweep (though adaptive GC, `expandable_segments`/NVLS, FSDP2 coalescing/prefetch, bounded FLCE, and SM90 `AdamWBF16` generalize across Halo).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hiteshwadhwani, 2026-12-02
