# One Draft, Three Teachers

**Measuring the draft–target gap in speculative decoding**

MDS5110 Final Project · Track F5 · Zhou Zongyu (226040383) · Fang Xi (226040370)

Code and reproducibility: <https://github.com/asdukw/specdec-transfer>

**Status (Dec 15):** the core run is complete on an NVIDIA A10 (target fp32, draft bf16; 10 test
prompts per domain, 3 repeats, 1,080 runs). All 840 speculative runs are token-identical to
target-only greedy decoding. The poster in `poster/` is filled with these numbers.

**Headline:** acceptance is 0.85 on code and math prompts but 0.45–0.53 on chat and writing. A
confidence gate raises acceptance to 0.96, yet wall-clock speedup is only 0.62–0.66× target-only:
at batch 1 the draft and Python verification loop cost more than parallel verification saves.

## Research question

Speculative decoding makes a small **draft** model propose a short block of tokens and a larger
**target** model verify the block in one forward pass. The method is lossless under greedy decoding,
but its speedup depends on one quantity: how often the target accepts the draft's tokens.

In practice the draft is usually a smaller sibling of one target. What happens when the same draft
has to serve several targets from the same family, each specialised for a different domain? Does the
draft have to be retrained for every teacher, and if so, how many target-generated tokens does it
take to buy back the lost acceptance?

We study one draft, `Qwen2.5-0.5B-Instruct`, and three 1.5B targets:

| Target | Specialisation |
|---|---|
| `Qwen2.5-1.5B-Instruct` | general chat |
| `Qwen2.5-Coder-1.5B-Instruct` | code |
| `Qwen2.5-Math-1.5B-Instruct` | mathematics |

All four models share the Qwen2 tokenizer, so token-level acceptance is directly comparable.

## Three questions

1. **Transfer.** How much does acceptance and speedup drop when one general draft serves three
   specialised targets across code, math, chat and long-form writing?
2. **Adaptive drafting.** Fixed draft length `K` is a single operating point. Can a training-free
   confidence gate choose `K` per step, and recover speed without changing the output?
3. **Distillation (bonus, not measured here).** How many target-generated tokens are needed to
   re-align the draft to each target, and does each target need its own adapter? The pipeline is
   implemented in `src/specdec/distill.py`; this run reports no distillation numbers.

## What is measured

- **Acceptance rate**: accepted draft tokens / proposed draft tokens.
- **Speedup**: median wall-clock tokens/s relative to target-only decoding.
- **Output equivalence**: greedy speculative output must be token-identical to target-only greedy
  output. This is checked for every prompt and every configuration.
- **Memory**: peak allocated GPU memory.
- **Distillation curve** (protocol implemented, not run in the reported core): acceptance and
  speedup after 0 / 50k / 100k / 200k target-generated tokens. No such curve is reported here.

## Quick start

### 1. Local smoke test (CPU, tiny models)

```bash
python -m pip install -r requirements.txt
python -m specdec.run_all --stage smoke
```

The smoke test downloads two tiny random Llama models, runs target-only and speculative greedy
decoding, and asserts token-level equality. It does not measure meaningful speed.

### 2. Remote GPU run

```bash
# Optional in mainland China:
export HF_ENDPOINT=https://hf-mirror.com

bash run_all.sh --stage prepare
bash run_all.sh --stage smoke-gpu
bash run_all.sh --stage core          # eval + figures; no distillation
bash run_all.sh --stage distill
bash run_all.sh --stage distill-eval
bash run_all.sh --stage analyze
```

Or run everything:

```bash
bash run_all.sh --stage all
```

For a fast end-to-end check before the full run:

```bash
bash run_all.sh --stage all --quick
```

`--quick` uses fewer prompts, 32 generated tokens and a 20k-token distillation budget. It is a
pipeline test, not a result.

If the clock is tight, run `core` first: it produces the acceptance heatmap, the K sweep and the
main poster numbers. Distillation is the optional third result; add it only after `core` finishes.

### 2b. What the reported run actually used

The `prepare` stage tries HumanEval, GSM8K and Alpaca first. In the reported run those downloads
failed inside the cluster, so the pipeline fell back to the bundled 160 hand-written prompts
(`data/fallback_prompts.jsonl`). Every row in `results/raw/base.jsonl` has
`prompt_source: "fallback"`. The numbers are therefore a controlled comparison on a fixed prompt
set, not a benchmark score on a public test split.

### 3. Bring the results back

The run writes everything under `results/`:

```
results/
  raw/*.jsonl          # one row per prompt × configuration
  summary.csv          # aggregated metrics
  summary.json         # numbers consumed by the poster
  poster_numbers.md    # human-readable key numbers
  figures/*.png        # 300 dpi figures for the poster
```

Download `results/` (usually < 5 MB) and regenerate the poster locally:

```powershell
python poster/make_poster.py --results results/summary.json
pwsh poster/export.ps1
```

## Experiment matrix

| Factor | Values |
|---|---|
| Target | general, code, math |
| Domain | code, math, chat, writing |
| Draft | Qwen2.5-0.5B-Instruct (shared) |
| Decoding | target-only, fixed K = 2/4/6/8, confidence gate over τ ∈ {0.5, 0.7, 0.9}; calibrated gate optional |
| Distillation | optional; not part of the current core run |
| Prompts | 10 test prompts per domain in the current core run (full config supports 20) |
| Prompt source | the reported run used the bundled 160 hand-written prompts; the HumanEval / GSM8K / Alpaca loaders failed and fell back |
| Repeats | 3 timed runs per prompt/configuration |

## Repository layout

| Path | Purpose |
|---|---|
| `src/specdec/decoding.py` | target-only, manual and speculative greedy decoding |
| `src/specdec/evaluate.py` | experiment runner and JSONL logging |
| `src/specdec/distill.py` | target-data generation and LoRA training |
| `src/specdec/calibrate.py` | acceptance-feature collection and gate fitting |
| `src/specdec/analyze.py` | aggregation, figures, poster numbers |
| `src/specdec/run_all.py` | stage runner |
| `data/` | prompt sets and fallback prompts |
| `poster/` | A2 poster generator, logo, export script |
| `results/` | generated at runtime (git-ignored) |

## Practical notes

- **GPU memory.** The 1.5B target fits on a 16 GB GPU even in fp32 (~6 GB); the 0.5B draft runs in
  bf16. The default evaluation is batch size 1.
- **Model download.** Set `HF_ENDPOINT=https://hf-mirror.com` if the Hugging Face Hub is slow.
  `python -m specdec.run_all --stage download` prefetches all four models.
- **Resume.** Every stage appends to JSONL and skips completed `(target, domain, prompt, config)`
  rows. Re-running a stage after an interruption is safe.
- **Fair timing.** The runner warms up each configuration, synchronises CUDA, repeats three times,
  and reports the median. It also records a manual target-only loop that uses the same Python
  forward primitives as the speculative loop, so the algorithmic gain can be separated from
  `model.generate` overhead.

## Honest limitations

- Greedy decoding only; stochastic speculative sampling is not implemented.
- Batch size 1; serving throughput under batching is not measured.
- Three sibling targets share one tokenizer; a different-family target with a compatible tokenizer
  is left to future work.
- LoRA adapters are small; full fine-tuning may recover more acceptance.
- The adaptive gate is a small controller, not a new decoding algorithm.

## License

Course project. Code is released for reproducibility; model weights follow their upstream licenses.
