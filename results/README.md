# Results

Generated on an NVIDIA A10 (24 GB) on 2026-12-15.

| File | Contents |
|---|---|
| `summary.json` | Aggregated acceptance, speedup, best configs, baseline throughput |
| `summary.csv` | One row per target × domain × config |
| `poster_numbers.md` | Human-readable headline numbers |
| `raw/base.jsonl` | 1,080 raw runs (one JSON object per prompt × config) |
| `figures/*.png` | 300 dpi poster figures |

## Setup

- Draft: `Qwen2.5-0.5B-Instruct` in bf16
- Targets: general, Coder and Math 1.5B in **fp32** (fp16/bf16 flipped near-ties and broke exact match)
- Decoding: greedy, 128 new tokens, batch 1, 3 timed repeats, `repetition_penalty=1.0`
- Prompts: 10 test prompts per domain × 4 domains; 40 prompts, 1,080 runs
- Attention: eager (SDPA differed numerically from the manual loop)

## Headline

- Exact greedy match: **1.000** (840/840 speculative runs)
- Acceptance at K = 4: code 0.85 / math 0.80–0.83 / chat 0.45–0.53 / writing 0.46–0.48
- Worst cell: math target on code prompts, 0.54
- Best config: confidence gate τ = 0.7, acceptance 0.88–0.96
- Wall-clock speedup: **0.62–0.66×** target-only (47 tok/s baseline → 31 tok/s best spec)

## Batch scaling (general target, K = 4, same prompt repeated)

| batch | target-only tok/s | speculative tok/s | speedup | acceptance |
|---:|---:|---:|---:|---:|
| 1 | 45.0 | 24.5 | 0.541 | 0.643 |
| 2 | 86.7 | 47.5 | 0.552 | 0.657 |
| 4 | 169.3 | 92.1 | 0.547 | 0.648 |
| 8 | 329.2 | 184.2 | 0.565 | 0.661 |
| 16 | 637.0 | 361.4 | 0.564 | 0.655 |
| 32 | 1097.9 | 619.9 | 0.570 | 0.663 |

Throughput scales 24× from batch 1 to 32, but the speedup ratio stays flat at 0.54–0.57×.
Outputs remain token-identical to target-only greedy at every batch size. This is
identical-prompt batching (a cost-scaling probe), not ragged serving traffic.
Reproduce with `python scripts/batch_scaling.py --config config.local.yaml`.

## Reproduce

```bash
bash run_all.sh --stage core --config config.local.yaml \
  --limit-per-domain 10 --repeats 3
```

The run resumes from `raw/base.jsonl`; delete it to start over.
