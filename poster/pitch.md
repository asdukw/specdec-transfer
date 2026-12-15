# 4-minute pitch

**Poster:** One Draft, Three Teachers
**Speakers:** Zhou Zongyu · 226040383 · Fang Xi · 226040370 · MDS5110
**Time budget:** 3:50 hard stop, leave 10 seconds for the handoff.

The script is written for delivery in English. The Chinese notes are for rehearsal, not for reading.

## 0:00–0:25 · Hook and question

> A speculative decoder is a junior engineer proposing tokens, and the target model is the senior
> engineer reviewing them. The junior is cheap; the senior is expensive. The speedup comes from how
> often the senior accepts the junior's work.
>
> But most drafts are trained for one senior. My question is simple: **can one small draft serve
> three different teachers?**

Point to the title and the three target names at the top of the poster.

## 0:25–0:55 · Why it matters, and the baseline

> The baseline is target-only greedy decoding with a 1.5B model. The change is one shared 0.5B draft,
> plus a confidence gate that decides how many tokens to propose. A distillation protocol for
> re-aligning the draft is implemented, but it is not part of the measured core: everything I report
> here is training-free.
>
> This matters because speculative decoding is deployed to cut latency and cost. If every new target
> needs a new draft, that engineering cost is easy to hide. And because greedy verification is
> token-identical, any speedup we get is free in quality.

## 0:55–1:40 · Method

> Here is the loop. The draft proposes up to K tokens. The target verifies all of them in one forward
> pass, accepts the longest matching prefix, and emits one correction token. Both caches resynchronise
> and we repeat.
>
> The first change is the gate: before proposing each token, look at the draft's top-1 probability.
> If it is below a threshold tau, stop early. The output does not change.
>
> Tau is not learned. I sweep a fixed grid of 0.5, 0.7 and 0.9 and report the best one on the test
> prompts. That is a selection over three values, not a tuned controller, and I say so on the poster.
> All four models share the same Qwen2 tokenizer, so acceptance is directly comparable.

Trace the diagram with a finger or pen: draft → target → accept/correct → gate.

## 1:40–2:35 · Results 1 and 2

> Result one is the heatmap. Acceptance is highest on code and math prompts, around 0.85, and it
> collapses on chat and writing, around 0.45 to 0.53. The sharpest failure is the math target on code
> prompts: 0.54, versus 0.85 for the general target. A single global acceptance number would hide
> that 0.40 spread.
>
> Result two is the K sweep. K = 2 is already near the best fixed setting; past it the curve is flat
> to falling, because larger K proposes more low-confidence tokens and acceptance per token drops
> faster than verification cost grows. The confidence gate, the star, is 1.19 times the best fixed K
> without retraining.

Point to the heatmap and the speedup plot. Say one number from the run, not three.

## 2:35–3:15 · The main result

> Result three is the scatter: acceptance and wall-clock speedup are not the same quantity. Points
> with the same acceptance sit at very different speedups.
>
> The main result is the purple box: acceptance reaches 0.96, but wall-clock is still 0.66 times
> target-only. Target-only runs at about 47 tokens per second; the best speculative configuration
> reaches 31. The draft and the Python verification loop cost more than the parallel verification
> saves at batch one. All 840 speculative runs are token-identical to target-only greedy decoding.

## 3:15–3:45 · Limitation

> The biggest limitation is scope. I test greedy decoding, batch size one, and three sibling targets
> that share a tokenizer. That is deliberate: it isolates specialisation from tokenizer and scale, but
> it does not prove that a different-family draft will transfer. The prompts are 40 hand-written
> test prompts, ten per domain, not HumanEval or GSM8K. Distillation is implemented but not measured.
> Batched serving and stochastic sampling are the next two experiments.

## 3:45–4:00 · Close

> The takeaway is on the bottom band: **measure acceptance before retraining a draft. Gate the draft
> you have; distil only the target that still lags.** Thank you — I am happy to go deeper on the
> gate, the exact-match check, or what I would measure next.

---

## 90-second version

> Speculative decoding uses a small draft to propose tokens and a large target to verify them. Its
> speedup depends on acceptance. I ask whether one 0.5B draft can serve three 1.5B targets: general,
> code and math.
>
> I measure acceptance and wall-clock speedup on four domains, and test a training-free confidence
> gate that chooses K per step. Every output is checked token-by-token against target-only decoding.
>
> Acceptance is high on code and math prompts, around 0.85, but drops to 0.45–0.53 on chat and
> writing; the math target on code prompts is the worst cell at 0.54. The gate is 1.19 times the best
> fixed K. But wall-clock is still 0.66 times target-only: at batch one, draft and Python overhead
> cost more than verification saves. The limitation is scope: greedy, batch one, sibling targets,
> 40 hand-written prompts, and distillation left unmeasured.
> The takeaway: acceptance is necessary but not sufficient; report wall-clock too.

## 中文要点（不要照读）

- 一句话：一个小 draft 能不能同时服务 general / code / math 三个 target？
- 基线：target-only greedy；改动：shared draft + confidence gate；蒸馏只写了协议，没跑结果。
- 主结果：acceptance 在 code/math 约 0.85，在 chat/writing 掉到 0.45–0.53；math target 跑 code 只有 0.54。gate 是最佳固定 K 的 1.19 倍，但 wall-clock 仍只有 0.66×。
- 限制：只做 greedy、batch=1、同 tokenizer 的三个 sibling、40 条手写 prompt（非 HumanEval/GSM8K）；蒸馏未测；不同 family 和 serving throughput 是下一步。
- 收尾：acceptance 是必要不充分条件；poster 同时报 acceptance 和 wall-clock，别把高 acceptance 说成加速。

## Delivery notes

- Do not read the poster. The poster is the evidence; you are the argument.
- One number per sentence. Pause after the number.
- If you run long, cut the second sentence of Result 1 and the last sentence of the limitation.
- If a judge asks a question you cannot answer, say what you measured and what you did not measure.
  That is stronger than guessing.

## Likely questions and short answers

1. **Is speculative decoding lossless?**
   Under greedy verification, yes. I check exact token equality on every prompt and configuration.
   Stochastic speculative sampling needs rejection sampling; I do not test it.

2. **Why these three targets?**
   They are the same family and tokenizer at the same 1.5B scale, so differences come from
   specialisation, not tokenizer or size.

3. **Why not EAGLE?**
   EAGLE heads are trained on target hidden states. My question is the training-free transfer case:
   what happens when you only have a smaller sibling? EAGLE is related work and a natural next step.

4. **How is speed measured?**
   Warm-up, CUDA synchronisation, three repeats, median. I report both `model.generate` and a manual
   target-only loop that uses the same Python primitives as the speculative loop.

5. **Why does fixed K fail?**
   Acceptance per proposed token falls as K grows, while target verification cost grows. The optimum
   depends on the target and domain.

6. **Does the gate change the output?**
   No. It only decides how many tokens to propose. The target still verifies greedily and emits the
   correction token.

7. **How was tau chosen?**
   It was not tuned. I swept a fixed grid — 0.5, 0.7 and 0.9 — and report the best value on the test
   prompts. That is a three-point selection, so the gate number is mildly optimistic. A proper
   version would fit tau on a dev split; the code for that path exists but I did not run it.

8. **How much distillation data is enough?**
   I do not know: distillation is implemented but not measured in this run. There is no token-cost
   curve on the poster, and I will not quote one. With the remaining time, the first experiment
   would be 0 / 50k / 200k target tokens per target and the same exact-match check.

9. **Does every target need its own adapter?**
   Not measured. The math target has the lowest cross-domain acceptance, so it is the first place a
   target-specific adapter should be tested. The shared-draft-plus-gate result is what this run
   supports.

10. **What is the biggest threat to validity?**
    Scope and selection. Greedy only, batch one, sibling targets, 40 hand-written prompts, and the
    gate threshold picked on the test set. The result is a controlled measurement, not a serving
    benchmark.

11. **What is new here?**
    A controlled cross-target acceptance and wall-clock measurement for one shared draft, plus a
    training-free gate baseline. It is a measurement and a policy, not a new decoder.

12. **What would you do with another month?**
    A different-family target with a compatible tokenizer, batched serving throughput, full
    fine-tuning, and stochastic speculative sampling.
