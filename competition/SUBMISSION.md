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

Three changes reduce Nemotron-H's MoE and Mamba work without changing its configuration:

- `_grouped_chunk_scan` formed the per-group causal mask with `repeat_interleave`, then multiplied it by the decay. It now forms the same product with a broadcast over the group's heads, removing a full per-head temporary in every Mamba layer.
- The shared expert runs on a side stream when the model's configuration enables overlap, instead of serializing the shared and routed branches.
- Routed experts use Liger's fused ReLU² in the autocast-off path. Shared experts use a fused Triton ReLU² in the autocast path, with kernel warm-up before the side stream starts.

All reference correctness checks passed on every repeat.

## Result

On 8×H200 with `nemotron-3.5-lightning-sft-ep8`, 25 steps per launch and 3 repeats per side, the geometric mean over the row's 11 distinct points rose from **6,547.4 to 6,873.1 tokens/s/GPU**, a **4.97%** gain. Ten points were outside noise. The 1k batch-1 point was within noise; the 2k batch-1 point measured 0.978×.

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---:|---:|
| seq 1k, batch 1 | 2381.3 | 2330.3 |
| seq 1k, largest batch that fits (32) | 8154.3 | 8690.0 |
| seq 2k, batch 1 | 4740.4 | 4634.9 |
| seq 2k, largest batch that fits (20) | 8188.1 | 8729.3 |
| seq 4k, batch 1 | 6432.3 | 6777.0 |
| seq 4k, largest batch that fits (11) | 8119.2 | 8651.1 |
| seq 8k, batch 1 | 7275.6 | 7771.9 |
| seq 8k, largest batch that fits (6) | 7951.7 | 8477.6 |
| seq 16k, batch 1 | 7479.1 | 7960.5 |
| seq 16k, largest batch that fits (3) | 7663.4 | 8149.3 |
| seq 32k, batch 1 | 7262.4 | 7706.1 |
| seq 32k, largest batch that fits (1) | 7262.4 | 7706.1 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

Run from the checkout on 8×H200. The command takes 2.7 minutes from an empty scratch root and Hugging Face cache.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Measured on Nemotron 3.5 Lightning full SFT at EP8 on 8×H200. The 1k batch-1 point was within noise; the 2k batch-1 point was 0.978×. LoRA, other layouts and other model families were not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hiteshwadhwani, 2026-12-02
