"""Measure how per-token cost scales with batch size, for target-only and speculative decoding.

This is a *cost-scaling* microbenchmark, not a serving benchmark. Every row in a batch gets
the same prompt, so all rows accept the same number of draft tokens and the KV caches stay
rectangular. That isolates the question the poster asks: does batching amortise the fixed
per-call cost of the draft model, or does the draft stay expensive?

Usage:
    python scripts/batch_scaling.py --config config.local.yaml --out results/batch_scaling.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from specdec.data import DOMAINS, group_by_domain, load_prompts
from specdec.utils import (
    crop_cache,
    encode_prompt,
    load_model,
    load_tokenizer,
    resolve_dtype,
    sync,
)


@torch.inference_mode()
def target_only_batch(
    model, prompt_ids: torch.Tensor, max_new_tokens: int
) -> tuple[list[list[int]], int]:
    out = model(input_ids=prompt_ids, use_cache=True)
    cache = out.past_key_values
    logits = out.logits[:, -1, :]
    batch = prompt_ids.shape[0]
    generated: list[list[int]] = [[] for _ in range(batch)]
    forwards = 1
    for _ in range(max_new_tokens):
        tokens = logits.argmax(dim=-1)
        for row in range(batch):
            generated[row].append(int(tokens[row]))
        out = model(input_ids=tokens.unsqueeze(1), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        logits = out.logits[:, -1, :]
        forwards += 1
    return generated, forwards


@torch.inference_mode()
def speculative_batch(
    target,
    draft,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    k: int,
) -> tuple[list[list[int]], dict[str, int]]:
    batch = prompt_ids.shape[0]
    prompt_len = prompt_ids.shape[1]

    target_out = target(input_ids=prompt_ids, use_cache=True)
    target_cache = target_out.past_key_values
    target_logits = target_out.logits[:, -1, :]
    draft_out = draft(input_ids=prompt_ids, use_cache=True)
    draft_cache = draft_out.past_key_values
    draft_logits = draft_out.logits[:, -1, :]

    generated: list[list[int]] = [[] for _ in range(batch)]
    stats = {"proposed": 0, "accepted": 0, "rounds": 0, "draft_forwards": 1, "target_forwards": 1}

    while len(generated[0]) < max_new_tokens:
        proposals: list[torch.Tensor] = []
        steps = min(k, max_new_tokens - len(generated[0]))
        for _ in range(steps):
            token = draft_logits.argmax(dim=-1)
            proposals.append(token)
            draft_out = draft(
                input_ids=token.unsqueeze(1), past_key_values=draft_cache, use_cache=True
            )
            draft_cache = draft_out.past_key_values
            draft_logits = draft_out.logits[:, -1, :]
            stats["draft_forwards"] += 1

        proposed = torch.stack(proposals, dim=1)
        accepted = 0
        verify_logits = None
        if bool((target_logits.argmax(dim=-1) == proposed[:, 0]).all()):
            accepted = 1
            target_out = target(input_ids=proposed, past_key_values=target_cache, use_cache=True)
            target_cache = target_out.past_key_values
            verify_logits = target_out.logits
            stats["target_forwards"] += 1
            for idx in range(1, steps):
                if bool((verify_logits[:, idx - 1].argmax(dim=-1) == proposed[:, idx]).all()):
                    accepted += 1
                else:
                    break

        stats["proposed"] += steps
        stats["accepted"] += accepted
        stats["rounds"] += 1

        if accepted == steps:
            for row in range(batch):
                generated[row].extend(proposed[row].tolist())
            if len(generated[0]) >= max_new_tokens:
                break
            correction = verify_logits[:, -1, :].argmax(dim=-1)
        else:
            for row in range(batch):
                generated[row].extend(proposed[row, :accepted].tolist())
            if accepted == 0:
                correction = target_logits.argmax(dim=-1)
            else:
                correction = verify_logits[:, accepted - 1, :].argmax(dim=-1)

        cache_len = prompt_len + len(generated[0])
        target_cache = crop_cache(target_cache, cache_len)
        target_out = target(
            input_ids=correction.unsqueeze(1), past_key_values=target_cache, use_cache=True
        )
        target_cache = target_out.past_key_values
        target_logits = target_out.logits[:, -1, :]
        stats["target_forwards"] += 1

        draft_cache = crop_cache(draft_cache, cache_len)
        draft_out = draft(
            input_ids=correction.unsqueeze(1), past_key_values=draft_cache, use_cache=True
        )
        draft_cache = draft_out.past_key_values
        draft_logits = draft_out.logits[:, -1, :]
        stats["draft_forwards"] += 1

        for row in range(batch):
            generated[row].append(int(correction[row]))

    return generated, stats


def timeit(fn, repeats: int) -> tuple[float, Any]:
    sync("cuda")
    timings = []
    result = None
    for _ in range(repeats):
        sync("cuda")
        start = time.perf_counter()
        result = fn()
        sync("cuda")
        timings.append(time.perf_counter() - start)
    return statistics.median(timings), result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config.local.yaml"))
    parser.add_argument("--out", default=str(ROOT / "results" / "batch_scaling.json"))
    parser.add_argument("--batches", default="1,2,4,8,16,32")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--prompts-per-domain", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    with Path(args.config).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    device = cfg["device"]
    draft_name = cfg["models"]["draft"]
    target_name = cfg["models"]["targets"]["general"]
    max_new_tokens = int(cfg["eval"]["max_new_tokens"])
    draft_dtype = resolve_dtype(cfg["dtype"], device)
    target_dtype = resolve_dtype(cfg.get("target_dtype", cfg["dtype"]), device)

    tokenizer = load_tokenizer(target_name)
    prompts = load_prompts(ROOT / cfg["data"]["prompts"], split="test")
    grouped = group_by_domain(prompts)
    selected = []
    for domain in DOMAINS:
        selected.extend(grouped.get(domain, [])[: args.prompts_per_domain])
    print(f"[batch] {len(selected)} prompts, target={target_name}", flush=True)

    target = load_model(target_name, target_dtype, device)
    draft = load_model(draft_name, draft_dtype, device)

    encoded = [
        encode_prompt(tokenizer, row["text"], device, int(cfg["data"]["max_prompt_tokens"]))
        for row in selected
    ]

    rows = []
    for batch in [int(value) for value in args.batches.split(",")]:
        for prompt in encoded:
            prompt_ids = prompt.repeat(batch, 1)
            target_only_batch(target, prompt_ids, 4)
            speculative_batch(target, draft, prompt_ids, 4, args.k)

            base_time, base_result = timeit(
                lambda ids=prompt_ids, model=target: target_only_batch(model, ids, max_new_tokens),
                args.repeats,
            )
            spec_time, spec_result = timeit(
                lambda ids=prompt_ids, tgt=target, drf=draft: speculative_batch(
                    tgt, drf, ids, max_new_tokens, args.k
                ),
                args.repeats,
            )
            base_tokens = sum(len(row) for row in base_result[0])
            spec_tokens = sum(len(row) for row in spec_result[0])
            identical = base_result[0] == spec_result[0]
            stats = spec_result[1]
            row = {
                "batch": batch,
                "target": target_name,
                "k": args.k,
                "n_prompts": batch,
                "max_new_tokens": max_new_tokens,
                "base_time_s": base_time,
                "spec_time_s": spec_time,
                "base_tokens_per_s": base_tokens / base_time,
                "spec_tokens_per_s": spec_tokens / spec_time,
                "speedup": (spec_tokens / spec_time) / (base_tokens / base_time),
                "identical": identical,
                "acceptance": stats["accepted"] / stats["proposed"] if stats["proposed"] else 0.0,
                "draft_forwards": stats["draft_forwards"],
                "target_forwards": stats["target_forwards"],
            }
            rows.append(row)
            print(
                f"[batch] B={batch:2d} base={row['base_tokens_per_s']:6.1f} tok/s "
                f"spec={row['spec_tokens_per_s']:6.1f} tok/s speedup={row['speedup']:.3f} "
                f"acc={row['acceptance']:.3f} identical={identical}",
                flush=True,
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    for batch in sorted({row["batch"] for row in rows}):
        subset = [row for row in rows if row["batch"] == batch]
        summary[batch] = {
            "base_tokens_per_s": statistics.median(r["base_tokens_per_s"] for r in subset),
            "spec_tokens_per_s": statistics.median(r["spec_tokens_per_s"] for r in subset),
            "speedup": statistics.median(r["speedup"] for r in subset),
            "acceptance": statistics.mean(r["acceptance"] for r in subset),
            "identical": all(r["identical"] for r in subset),
        }
    payload = {
        "meta": {
            "target": target_name,
            "draft": draft_name,
            "k": args.k,
            "max_new_tokens": max_new_tokens,
            "repeats": args.repeats,
            "note": "Identical-prompt batching: measures per-token cost scaling, not serving throughput.",
        },
        "by_batch": summary,
        "rows": rows,
    }
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[batch] wrote {out}", flush=True)

    del target, draft
    gc.collect()
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
