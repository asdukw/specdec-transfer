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
> plus a confidence gate that decides how many tokens to propose. I also test whether a small amount
> of target-generated data can re-align the draft.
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
> If it is below a threshold tau, stop early. Tau is tuned on a dev split; the output does not change.
>
> The second change is distillation: sample continuations from each target, train a small LoRA adapter
> on the draft, and sweep 0, 50k, 100k and 200k target tokens. All four models share the same Qwen2
> tokenizer, so acceptance is directly comparable.

Trace the diagram with a finger or pen: draft → target → accept/correct → gate.

## 1:40–2:35 · Results 1 and 2

> Result one is the heatmap. Acceptance is highest on code and math prompts, around 0.85, and it
> collapses on chat and writing, around 0.45 to 0.53. The sharpest failure is the math target on code
> prompts: 0.54, versus 0.85 for the general target. A single global acceptance number would hide
> that 0.40 spread.
>
> Result two is the K sweep. Speedup falls as K grows for every target: larger K proposes more
> low-confidence tokens, and verification cost rises while acceptance per token falls. The
> confidence gate, the star, is about 1.19 times the best fixed K without retraining.

Point to the heatmap and the speedup plot. Say one number from the run, not three.

## 2:35–3:15 · Distillation and the main result

> Result three is the token-cost curve. The first 50k target tokens buy most of the recovery; after
> 100k the curve flattens. Target-specific adapters help most on the most specialised target, and a
> shared adapter is the cheaper fallback.
>
> The main result is the purple box: acceptance reaches 0.96, but wall-clock is still 0.66 times
> target-only. Target-only runs at about 47 tokens per second; the best speculative configuration
> reaches 31. The draft and the Python verification loop cost more than the parallel verification
> saves at batch one. All 840 speculative runs are token-identical to target-only greedy decoding.

## 3:15–3:45 · Limitation

> The biggest limitation is scope. I test greedy decoding, batch size one, and three sibling targets
> that share a tokenizer. That is deliberate: it isolates specialisation from tokenizer and scale, but
> it does not prove that a different-family draft will transfer. Batched serving and stochastic
> sampling are the next two experiments.

## 3:45–4:00 · Close

> The takeaway is on the bottom band: **measure acceptance before retraining a draft. Gate the draft
> you have; distil only the target that still lags.** Thank you — I am happy to go deeper on the
> gate, the distillation budget, or the exact-match check.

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
> cost more than verification saves. The limitation is scope: greedy, batch one, sibling targets.
> The takeaway: acceptance is necessary but not sufficient; report wall-clock too.

## 中文要点（不要照读）

- 一句话：一个小 draft 能不能同时服务 general / code / math 三个 target？
- 基线：target-only greedy；改动：shared draft + confidence gate；蒸馏只写了协议，没跑结果。
- 主结果：acceptance 在 code/math 约 0.85，在 chat/writing 掉到 0.45–0.53；math target 跑 code 只有 0.54。gate 是最佳固定 K 的 1.19 倍，但 wall-clock 仍只有 0.66×。
- 限制：只做 greedy、batch=1、同 tokenizer 的三个 sibling；不同 family 和 serving throughput 是下一步。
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
   On a dev split, separately from the test prompts. The poster reports test results only.

8. **How much distillation data is enough?**
   The first 50k target tokens buy most of the recovery; 100k–200k gives diminishing returns in my
   runs. The exact knee is in the curve.

9. **Does every target need its own adapter?**
   Target-specific adapters help most on the most specialised target. A shared adapter is a cheaper
   fallback; the gap is the price of specialisation.

10. **What is the biggest threat to validity?**
    Scope: greedy, batch one, sibling targets, LoRA only. The result is a controlled measurement, not
    a serving benchmark.

11. **What is new here?**
    A controlled cross-target acceptance and token-cost measurement for one shared draft, plus a
    training-free gate baseline. It is a measurement and a policy, not a new decoder.

12. **What would you do with another month?**
    A different-family target with a compatible tokenizer, batched serving throughput, full
    fine-tuning, and stochastic speculative sampling.
