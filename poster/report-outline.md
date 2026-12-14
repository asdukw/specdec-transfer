# Six-page report outline

The course limit is six pages of main text in the official template. This outline keeps the
experiment logic in the same order as the poster and leaves room for figures and tables.

## Page 1 · Motivation and question (~550 words)

- The cost of autoregressive decoding; speculative decoding as a lossless draft–verify loop.
- The deployment assumption: a draft is trained for one target.
- The gap: no controlled measurement of one draft across several specialised siblings.
- Research questions Q1–Q3 and hypotheses H1–H3.
- Contributions: cross-target acceptance measurement, token-cost curve, training-free gate.

## Page 2 · Related work (~500 words)

- Leviathan et al. (2023) and Chen et al. (2023): speculative decoding and speculative sampling.
- DistillSpec (Zhou et al., 2023): distillation for draft–target alignment.
- EAGLE / EAGLE-3 (Li et al., 2024/2025): trained draft heads on target hidden states.
- Adaptive / dynamic speculative decoding: why fixed K is a known pain point; position this work as
  a controlled measurement, not a new decoder.
- Qwen2.5 family: shared tokenizer, specialised siblings.

## Page 3 · Method (~650 words)

- Greedy speculative decoding algorithm, with a pseudocode block.
- Exactness argument: target verification accepts the longest matching prefix; correction token is
  the target's greedy token; therefore the output sequence equals target-only greedy decoding.
- Confidence gate: draft top-1 probability, threshold tau, dev-set tuning.
- LoRA distillation: data generation, prompt masking, adapter configuration, token budgets.
- Cache handling: crop after verification; synchronise draft and target.

## Page 4 · Experimental setup (~450 words + table)

- Models and tokenizer compatibility check.
- Prompt sources and split sizes (dev/test; four domains).
- Decoding settings, repeats, warm-up, median and p95.
- Metrics: acceptance, speedup, exact match, peak memory.
- Hardware, library versions, seeds, and what was not measured (batch > 1, stochastic).

## Page 5 · Results (~700 words + figures)

- Table 1: acceptance by target × domain at K = 4.
- Figure 1: heatmap.
- Figure 2: speedup vs K, with adaptive gate points.
- Figure 3: distillation token-cost curve.
- Main result: transfer is uneven; gate recovers most speed; distillation has diminishing returns.
- Error analysis: rejected-token categories (formatting vs content), domain effects.

## Page 6 · Discussion, limitations, conclusion (~500 words)

- Why sibling targets isolate specialisation; why a different-family test is future work.
- Threats: batch one, LoRA only, greedy only, prompt sample size.
- Practical recommendation: measure, gate, then distil.
- Conclusion and takeaway.
- Contribution statement: team project (Zhou Zongyu and Fang Xi); describe each member's code, experiment and writing contributions.
- Generative-AI use statement: name the models used for coding/editing and what was verified.
- Reproducibility: repository, commands, seeds, versions.

## Figure/table checklist

- [ ] Table: model names, parameter counts, tokenizer size, licence.
- [ ] Table: acceptance × domain × target at K = 4.
- [ ] Figure: system diagram (draft → target → accept/correct).
- [ ] Figure: acceptance heatmap.
- [ ] Figure: speedup vs K.
- [ ] Figure: distillation curve.
- [ ] Appendix: exact-match counts, per-domain sample counts, GPU model.
