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

A semantics-preserving Stage 1 + Stage 2 optimization stack doubles Nemotron-3.5-Lightning EP8 SFT throughput without altering the model, dataset, seed, FP32 gradient reduction, or reentrant checkpointing contract:

- **Tensor-Core Mamba-2 SSD (`halo/kernels/mamba_ssd.py`)**: Clean-room Triton + cuBLAS chunk scan with BF16 Tensor-Core contractions (`out_dtype=torch.float32` accumulation), FP64 `dA_cs`/reverse-cumsum, FP32 state passing, fused lower/upper-triangular diagonal kernels eliminating the `[B, C, H, L, L]` `M` buffer, divisibility-preserving `do_not_specialize`, and load-time warmup (`HALO_MAMBA_SSD_MATMUL_MODE=bf16|tf32|fp32`).
- **Fused grouped gated RMSNorm (`halo/kernels/gated_rms_norm.py`)**: Single-pass Triton forward and atomic-free 64-split backward matching `NemotronHRMSNormGated`'s exact FP32 variance and input-dtype cast contract.
- **Heterogeneous `ms/GiB` Adaptive GC (`halo/models/gradient_checkpointing_plan.py`, `halo/callbacks/gradient_checkpointing_plan.py`)**: Zero-sync step-2 CUDA-event probe, single int64 MAX collective, deterministic 0-1 knapsack with EP MoE skew and worst-case `max_length` scaling, and a one-time step-2 `empty_cache()` flush to safely uncheckpoint layers within HBM budget from step 3 onward.
- **Bounded & filtered Liger FLCE (`halo/model_loading/liger/cross_entropy.py`)**: Pre-filters `-100` ignored rows before the vocabulary projection and bounds chunks to ~2048 rows while preserving global `num_items_in_batch`, token accuracy, and all-ignored graph connectivity.
- **FSDP2 coalescing & prefetch (`halo/distributed/fsdp.py`)**: Coalesces 16 decoder layers per `SHARD_GRAD_OP` unit with 2-unit forward prefetch.
- **SM90 multi-tensor `AdamWBF16` & fast Triton launch (`halo/optimizers/adamw_bf16.py`, `halo/kernels/triton_launch.py`)**: Enables bit-exact Hopper `(9, 0)` multi-tensor `AdamWBF16` launches (`378 → ~2` per step) and dispatches hot compiled Triton kernels via cached `CudaLauncher` with raw CUDA streams.
- **EP / MoE systems (`halo/kernels/pad_last_dim.py`, `halo/kernels/fp32_out_linear.py`, `halo/distributed/grad_reduce.py`, `halo/models/families/nemotron_h.py`)**: Vectorized Triton DeepEP wire zero-padding, BF16→FP32 Tensor-Core router linear projection (shared across FP32-router EP families), bucketed post-backward EP router gradient sync, side-stream shared-expert overlap, and fused routed/shared ReLU².

All 7 reference correctness checks passed on every repeat of all 11 points.

## Result

On 8×H200 with `nemotron-3.5-lightning-sft-ep8`, 25 steps per launch and 3 interleaved repeats per side, the geometric mean over the row's 11 distinct points rose from **6,550.1 to 13,117.6 tokens/s/GPU**, a **100.27%** (`2.0027×`) gain. All 11 points were outside noise with zero regressions and peak allocated memory `≤ 99.4 GiB`.

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---:|---:|
| seq 1k, batch 1 | 2386.4 | 4667.2 |
| seq 1k, largest batch that fits (32) | 8147.6 | 16206.8 |
| seq 2k, batch 1 | 4754.0 | 9000.5 |
| seq 2k, largest batch that fits (20) | 8193.0 | 15995.5 |
| seq 4k, batch 1 | 6424.6 | 13807.3 |
| seq 4k, largest batch that fits (11) | 8126.2 | 15729.6 |
| seq 8k, batch 1 | 7279.5 | 16448.3 |
| seq 8k, largest batch that fits (6) | 7953.7 | 15387.8 |
| seq 16k, batch 1 | 7481.1 | 15832.5 |
| seq 16k, largest batch that fits (3) | 7660.1 | 14820.9 |
| seq 32k, batch 1 | 7258.9 | 14087.8 |
| seq 32k, largest batch that fits (1) | 7258.9 | 14087.8 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

Run from the checkout on 8×H200. The command takes ~2.3 minutes from an empty scratch root (with cached HF weights); the `seq 4k, batch 1` point measured 13,807.3 tokens/s/GPU in the 3-repeat official sweep.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Measured on Nemotron 3.5 Lightning full SFT at EP8 on 8×H200 across all 11 official sweep points (3 repeats per side, seed 42). Adaptive GC intentionally trades spare H200 HBM (peaking at `≤ 99.4 GiB` allocated) to eliminate backward recompute; every point remains comfortably within 140.4 GiB H200 VRAM with zero OOMs. LoRA, other layouts and other model families were not measured in the official sweep (though adaptive GC, FSDP2 coalescing/prefetch, bounded FLCE, and SM90 `AdamWBF16` generalize across Halo).

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hiteshwadhwani, 2026-12-02
