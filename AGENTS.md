# specdec-transfer — AGENTS.md

## What this is

MDS5110 Track F5 research project: **One Draft, Three Teachers**. It measures whether one
`Qwen2.5-0.5B-Instruct` draft transfers across three 1.5B targets (general, code, math), and whether
the resulting acceptance becomes wall-clock speedup on a single NVIDIA A10.

Public repository: <https://github.com/asdukw/specdec-transfer>

## Layout

| Path | Purpose |
|---|---|
| `src/specdec/decoding.py` | target-only and speculative greedy decoding |
| `src/specdec/evaluate.py` | evaluation runner and JSONL checkpointing |
| `src/specdec/analyze.py` | aggregation, figures and poster numbers |
| `src/specdec/distill.py` | optional LoRA re-alignment protocol |
| `poster/make_poster.py` | A2 poster generator, auto-filled from `results/summary.json` |
| `data/fallback_prompts.jsonl` | offline prompt set (160 prompts) |

## Commands

```bash
python -m specdec.run_all --stage smoke
bash run_all.sh --stage core --config config.local.yaml
$env:PYTHONPATH = "src"
python -m specdec.run_all --stage analyze --config config.yaml
python poster/make_poster.py --results results/summary.json
pwsh poster/export.ps1
```

## Hard rules

- Never commit model weights, `results/`, `tmp_data/`, `.env`, API keys or private checkpoints.
- On the A10, use `bf16` (or `fp16` only where verified). `fp16` produced NaN logits and token-0
  output on this setup; `bf16` produced normal text. The default `load_model` uses eager attention.
- Record `exact_match` honestly. If bf16 has punctuation near-ties, report the measured rate and
  explain them; do not claim 100% token-identical when the data says otherwise.
- The poster's Result 3 switches automatically: with a `distill` block it uses the distillation
  curve; without one it uses `fig_acceptance_vs_speedup.png`.
- Keep the 10-prompt/domain core run reproducible; extending to 20/domain is a new run, not a
  silent change to the reported numbers.

## Current state

- Core bf16 run is in progress on an A10 (10 test prompts/domain, 3 repeats).
- `poster/` contains the A2 layout draft; final numbers and the acceptance-vs-speedup figure will be
  added after the run completes.
- The optional target-specific LoRA distillation is a protocol, not yet a measured result.
