# Remote run sheet

This folder is self-contained. Upload the zip, unzip it, and run the stages below. The default
experiment uses one 16 GB GPU; an 8 GB GPU works with `--dtype float16` and the default batch size 1.

## 1. Setup

```bash
cd specdec-transfer
python -m pip install -r requirements.txt
```

If you are in mainland China and the Hugging Face Hub is slow:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

If `torch` is already installed with the right CUDA version, do not reinstall it; the requirement
will be satisfied. If `pip` tries to replace CUDA torch, install the matching wheel first.

## 2. Two-minute smoke test

```bash
bash run_all.sh --stage smoke
```

This uses two tiny random models on CPU and asserts token-level equality between target-only and
speculative greedy decoding. It does not measure meaningful speed.

Then test the real models:

```bash
bash run_all.sh --stage smoke-gpu
```

This downloads the draft and the first target, runs two prompts, and checks exact match.

## 3. Main run (poster numbers)

```bash
bash run_all.sh --stage core
```

This prepares prompts, runs target-only / fixed-K / confidence-gate configurations, and writes:

```
results/summary.json
results/summary.csv
results/poster_numbers.md
results/figures/*.png
```

Expected time on a 16 GB GPU: roughly 1–3 hours, depending on the GPU and whether the models are
already cached.

## 4. Optional distillation result

```bash
bash run_all.sh --stage distill
bash run_all.sh --stage distill-eval
bash run_all.sh --stage analyze
```

This generates up to 200k target tokens per target, trains three LoRA adapters (budgets 50k, 100k,
200k), and evaluates them. Expected time: 3–6 hours on a 16 GB GPU. If time is short, edit
`config.yaml` to `token_budgets: [50000, 100000]` or run with `--quick`.

## 5. What to send back

Zip and download the `results/` folder:

```bash
tar -czf specdec-results.tgz results
```

That folder is small (raw JSONL + CSV + figures, usually < 10 MB). Do not send model weights.

On the local Windows machine:

```powershell
python poster/make_poster.py --results results/summary.json
pwsh poster/export.ps1
```

The poster generator fills the main-result numbers, setup counts and figures automatically.

## 6. Resume / troubleshooting

- **Interrupted run.** Re-run the same stage. The runner appends JSONL and skips completed
  `(target, domain, prompt, config)` rows.
- **CUDA OOM.** Use `--dtype float16`; keep batch size 1. For distillation, reduce
  `distill.batch_size` to 1 and `distill.max_length` to 384.
- **Tokenizer mismatch.** The runner asserts that all four models share the same vocabulary. If it
  fails, check that `config.yaml` points to Qwen2.5 siblings and not a different family.
- **Dataset download failure.** The runner falls back to `data/fallback_prompts.jsonl`; the
  experiment still runs, but the prompts are hand-written rather than HumanEval/GSM8K/Alpaca.
- **bf16 unsupported.** The runner automatically falls back to float16 on GPUs without bf16.
- **Adapter load failure.** Check `results/adapters/<model>_<budget>/adapter_config.json` exists;
  re-run only the failed `distill` target by editing `config.yaml` or passing `--targets`.
- **`transformers` version.** The code supports both v4 and v5 cache APIs. Pin
  `transformers>=4.46,<6` if you hit an unrelated API change.

## 7. What not to change

- Keep the prompt split (`dev` / `test` / `train`) and the seed (42) for a fair comparison.
- Keep `max_new_tokens` identical across targets and configurations.
- Do not evaluate on `train` prompts.
- Do not report a speedup without the exact-match check.

## 8. File map

| Path | Purpose |
|---|---|
| `src/specdec/decoding.py` | target-only, manual and speculative greedy decoding |
| `src/specdec/evaluate.py` | experiment runner + JSONL logging |
| `src/specdec/distill.py` | target-data generation + LoRA training |
| `src/specdec/calibrate.py` | optional calibrated gate |
| `src/specdec/analyze.py` | aggregation, figures, poster numbers |
| `poster/make_poster.py` | A2 poster generator |
| `poster/specdec-poster.pdf` | current layout draft |
| `poster/pitch.md` | 4-minute pitch + Q&A |
| `data/fallback_prompts.jsonl` | offline prompt set |
