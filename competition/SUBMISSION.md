# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: <!-- @github-handle -->
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

`_grouped_chunk_scan` formed the per-group causal mask with `repeat_interleave`, then multiplied it by the decay. This materialized a full per-head temporary in every Mamba layer. The change forms the same product with a broadcast over the group's heads, removing that temporary. Outputs and gradients are unchanged within the existing test tolerance.

## Result

On 8×H200 with `nemotron-3.5-lightning-sft-ep8`, 25 steps per launch and 3 repeats per side, the geometric mean over the row's 11 distinct points rose from **6,547.3 to 6,768.1 tokens/s/GPU**, a **3.37%** gain. Nine points were outside noise; the 1k and 2k batch-1 points were within noise. All correctness checks passed.

| Point | Base tokens/s/GPU | Head tokens/s/GPU |
|---|---:|---:|
| seq 1k, batch 1 | 2372.0 | 2442.5 |
| seq 1k, largest batch that fits (32) | 8157.8 | 8496.8 |
| seq 2k, batch 1 | 4754.5 | 4777.5 |
| seq 2k, largest batch that fits (20) | 8183.3 | 8534.6 |
| seq 4k, batch 1 | 6434.1 | 6652.5 |
| seq 4k, largest batch that fits (11) | 8124.5 | 8466.8 |
| seq 8k, batch 1 | 7274.6 | 7583.8 |
| seq 8k, largest batch that fits (6) | 7953.8 | 8298.3 |
| seq 16k, batch 1 | 7477.1 | 7799.4 |
| seq 16k, largest batch that fits (3) | 7663.5 | 7992.2 |
| seq 32k, batch 1 | 7263.0 | 7554.0 |
| seq 32k, largest batch that fits (1) | 7263.0 | 7554.0 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

Run from the checkout on 8×H200. The command takes 7.8 minutes from an empty scratch root and Hugging Face cache.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

Measured on Nemotron 3.5 Lightning full SFT at EP8 on 8×H200. The 1k and 2k batch-1 points were within noise. LoRA, other layouts and other model families were not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hiteshwadhwani, 2026-12-02
