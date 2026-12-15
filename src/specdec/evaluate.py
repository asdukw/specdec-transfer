from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .data import DOMAINS, group_by_domain, load_prompts
from .decoding import (
    CalibratedGate,
    ConfidenceGate,
    GenerationStats,
    speculative_generate,
    target_generate,
    target_manual,
)
from .utils import (
    append_jsonl,
    ensure_dir,
    load_model,
    load_tokenizer,
    peak_memory_gb,
    read_json,
    read_jsonl,
    reset_peak_memory,
    resolve_dtype,
    set_seed,
    Timer,
)


def build_configs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    eval_cfg = cfg["eval"]
    configs: list[dict[str, Any]] = [
        {"name": "target_generate", "kind": "target_generate"},
        {"name": "target_manual", "kind": "target_manual"},
    ]
    for k in eval_cfg["ks"]:
        configs.append({"name": f"spec_k{k}", "kind": "spec", "k": int(k), "gate": None})
    max_k = max(int(k) for k in eval_cfg["ks"])
    for threshold in eval_cfg["entropy_thresholds"]:
        configs.append(
            {
                "name": f"spec_conf_{threshold}",
                "kind": "spec",
                "k": max_k,
                "gate": {"kind": "confidence", "threshold": float(threshold)},
            }
        )
    return configs


def _make_gate(
    spec: dict[str, Any],
    calibration: dict[str, Any] | None,
) -> ConfidenceGate | CalibratedGate | None:
    gate = spec.get("gate")
    if not gate:
        return None
    if gate["kind"] == "confidence":
        return ConfidenceGate(float(gate["threshold"]))
    if gate["kind"] == "calibrated":
        if calibration is None:
            raise ValueError("calibrated gate requested but no calibration file was provided")
        return CalibratedGate(calibration, float(gate["threshold"]))
    raise ValueError(f"unknown gate: {gate!r}")


def _assert_compatible(
    target_tokenizer: PreTrainedTokenizerBase,
    draft_tokenizer: PreTrainedTokenizerBase,
) -> None:
    if target_tokenizer.get_vocab().keys() != draft_tokenizer.get_vocab().keys():
        raise ValueError("target and draft tokenizers have different vocabularies")
    probe = "The quick brown fox jumps over the lazy dog. 12345"
    left = target_tokenizer.encode(probe)
    right = draft_tokenizer.encode(probe)
    if left != right:
        raise ValueError("target and draft tokenizers encode the probe differently")


def _run_one(
    config: dict[str, Any],
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None,
    pad_token_id: int | None,
    calibration: dict[str, Any] | None,
    domain: str,
    target_name: str,
) -> tuple[list[int], GenerationStats]:
    kind = config["kind"]
    if kind == "target_generate":
        return target_generate(target, prompt_ids, max_new_tokens, eos_token_id, pad_token_id)
    if kind == "target_manual":
        return target_manual(target, prompt_ids, max_new_tokens, eos_token_id)
    gate = _make_gate(config, calibration)
    return speculative_generate(
        target=target,
        draft=draft,
        prompt_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        k=int(config["k"]),
        eos_token_id=eos_token_id,
        gate=gate,
        domain=domain,
        target_name=target_name,
    )


def run_eval(
    cfg: dict[str, Any],
    target_names: list[str],
    draft_name: str,
    prompts_path: str | Path,
    output_path: str | Path,
    adapter_dir: str | Path | None = None,
    max_new_tokens: int | None = None,
    repeats: int | None = None,
    limit_per_domain: int | None = None,
    configs: list[dict[str, Any]] | None = None,
    calibration_dir: str | Path | None = None,
) -> Path:
    device = cfg["device"]
    draft_dtype = resolve_dtype(cfg["dtype"], device)
    target_dtype = resolve_dtype(cfg.get("target_dtype", cfg["dtype"]), device)
    max_new_tokens = int(max_new_tokens or cfg["eval"]["max_new_tokens"])
    repeats = int(repeats or cfg["eval"]["repeats"])
    configs = configs or build_configs(cfg)
    prompts = load_prompts(prompts_path, split="test")
    grouped = group_by_domain(prompts)
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    existing = {
        (row["target"], row["domain"], row["prompt_id"], row["config"])
        for row in read_jsonl(output_path)
    }
    set_seed(int(cfg["seed"]))

    target_tokenizer = load_tokenizer(target_names[0])
    draft_tokenizer = load_tokenizer(draft_name)
    _assert_compatible(target_tokenizer, draft_tokenizer)

    for target_name in target_names:
        print(f"[eval] target={target_name} draft={draft_name} adapter={adapter_dir}", flush=True)
        target = load_model(target_name, target_dtype, device)
        draft = load_model(draft_name, draft_dtype, device)
        if adapter_dir:
            from peft import PeftModel

            draft = PeftModel.from_pretrained(draft, str(adapter_dir))
            draft.eval()

        calibration = None
        if calibration_dir:
            calibration = read_json(Path(calibration_dir) / f"{target_name.split('/')[-1]}.json")

        # Warm up the CUDA kernels once per target/config.
        warmup_prompt = grouped[DOMAINS[0]][0]
        warmup_ids = _encode(target_tokenizer, warmup_prompt["text"], device, cfg)
        for config in configs:
            if (
                (config.get("gate") or {}).get("kind") == "calibrated"
                and calibration is None
            ):
                continue
            _run_one(
                config,
                target,
                draft,
                warmup_ids,
                min(8, max_new_tokens),
                target_tokenizer.eos_token_id,
                target_tokenizer.pad_token_id,
                calibration,
                warmup_prompt["domain"],
                target_name,
            )

        for domain in DOMAINS:
            rows = grouped.get(domain, [])
            if limit_per_domain:
                rows = rows[:limit_per_domain]
            for prompt in tqdm(rows, desc=f"{target_name.split('/')[-1]}/{domain}"):
                prompt_ids = _encode(target_tokenizer, prompt["text"], device, cfg)
                baseline: list[int] | None = None
                for config in configs:
                    if (
                        (config.get("gate") or {}).get("kind") == "calibrated"
                        and calibration is None
                    ):
                        continue
                    key = (target_name, domain, prompt["id"], config["name"])
                    is_baseline = config["kind"] == "target_generate"
                    if key in existing and not is_baseline:
                        continue
                    runs = []
                    for _ in range(max(1, repeats)):
                        reset_peak_memory(device)
                        with Timer(device) as timer:
                            generated, stats = _run_one(
                                config,
                                target,
                                draft,
                                prompt_ids,
                                max_new_tokens,
                                target_tokenizer.eos_token_id,
                                target_tokenizer.pad_token_id,
                                calibration,
                                domain,
                                target_name,
                            )
                        runs.append((timer.elapsed, peak_memory_gb(device), generated, stats))
                    runs.sort(key=lambda item: item[0])
                    elapsed, mem, generated, stats = runs[len(runs) // 2]
                    if is_baseline:
                        baseline = generated

                    exact = generated == baseline if baseline is not None else None
                    tokens_per_s = len(generated) / elapsed if elapsed and elapsed > 0 else float("nan")
                    row = {
                        "target": target_name,
                        "draft": draft_name,
                        "adapter": str(adapter_dir) if adapter_dir else "",
                        "domain": domain,
                        "prompt_id": prompt["id"],
                        "prompt_source": prompt.get("source", ""),
                        "config": config["name"],
                        "kind": config["kind"],
                        "k": config.get("k"),
                        "gate": config.get("gate"),
                        "max_new_tokens": max_new_tokens,
                        "n_new_tokens": len(generated),
                        "time_s": elapsed,
                        "tokens_per_s": tokens_per_s,
                        "peak_mem_gb": mem,
                        "exact_match": exact,
                        "generated": generated[:64],
                        **stats.as_dict(),
                    }
                    if key not in existing:
                        append_jsonl(output_path, [row])
                    existing.add(key)

        del target, draft
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return output_path


def _encode(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    device: str,
    cfg: dict[str, Any],
) -> torch.Tensor:
    from .utils import encode_prompt

    return encode_prompt(
        tokenizer,
        text,
        device,
        max_length=int(cfg["data"]["max_prompt_tokens"]),
    )
