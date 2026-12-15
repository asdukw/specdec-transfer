from __future__ import annotations

import argparse
import copy
import gc
import os
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

from .analyze import analyze
from .calibrate import run_calibration
from .data import prepare_prompts
from .decoding import speculative_generate, target_manual
from .distill import run_distillation
from .evaluate import build_configs, run_eval
from .utils import (
    ensure_dir,
    load_model,
    load_tokenizer,
    read_json,
    resolve_dtype,
    set_seed,
    write_json,
)


ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path, quick: bool = False) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["_root"] = str(ROOT)
    targets = cfg["models"]["targets"]
    if "general" in targets:
        general = os.environ.get("GENERAL_TARGET", targets["general"])
        if "{{" in str(general) or "SECRET" in str(general):
            general = cfg["models"].get("general_fallback", "Qwen/Qwen2.5-1.5B-Instruct")
            print(f"[config] general target falls back to {general}", flush=True)
        targets["general"] = general
    if quick:
        cfg = copy.deepcopy(cfg)
        cfg["data"]["eval_per_domain"] = 2
        cfg["data"]["dev_per_domain"] = 1
        cfg["data"]["train_per_domain"] = 5
        cfg["eval"]["max_new_tokens"] = 32
        cfg["eval"]["repeats"] = 1
        cfg["eval"]["ks"] = [2, 4]
        cfg["eval"]["entropy_thresholds"] = [0.7]
        cfg["distill"]["token_budgets"] = [20000]
        cfg["distill"]["batch_size"] = 2
        cfg["distill"]["max_new_tokens"] = 64
    return cfg


def _path(cfg: dict[str, Any], value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def stage_prepare(cfg: dict[str, Any], force: bool = False) -> Path:
    prompts_path = _path(cfg, cfg["data"]["prompts"])
    if prompts_path.exists() and not force:
        print(f"[prepare] using existing {prompts_path}", flush=True)
        return prompts_path
    return prepare_prompts(
        data_dir=prompts_path.parent,
        fallback_path=_path(cfg, cfg["data"]["fallback"]),
        eval_per_domain=int(cfg["data"]["eval_per_domain"]),
        dev_per_domain=int(cfg["data"]["dev_per_domain"]),
        train_per_domain=int(cfg["data"]["train_per_domain"]),
        seed=int(cfg["seed"]),
    )


def stage_smoke(cfg: dict[str, Any]) -> None:
    from transformers import AutoConfig, AutoModelForCausalLM

    name = "hf-internal-testing/tiny-random-LlamaForCausalLM"
    tokenizer = load_tokenizer(name)
    config = AutoConfig.from_pretrained(name)
    config.pad_token_id = tokenizer.pad_token_id
    set_seed(0)
    target = AutoModelForCausalLM.from_config(config).eval()
    set_seed(1)
    draft = AutoModelForCausalLM.from_config(config).eval()
    prompts = [
        "The quick brown fox jumps over the lazy dog.",
        "Once upon a time, in a small town by the sea,",
        "def add(a, b):",
        "Question: What is 17 + 25? Answer:",
        "Write a short sentence about the weather:",
    ]
    for text in prompts:
        ids = tokenizer(text, return_tensors="pt").input_ids
        base, _ = target_manual(target, ids, 16, tokenizer.eos_token_id)
        for k in (1, 2, 4):
            spec, stats = speculative_generate(
                target,
                draft,
                ids,
                16,
                k,
                tokenizer.eos_token_id,
                domain="smoke",
                target_name="tiny",
            )
            if base != spec:
                raise AssertionError(
                    f"smoke mismatch for K={k}: {base[:8]} != {spec[:8]}"
                )
            print(
                f"[smoke] K={k} len={len(spec)} acceptance={stats.acceptance:.2f} "
                f"proposed={stats.proposed}",
                flush=True,
            )
    print("[smoke] all outputs are token-identical to target-only greedy decoding", flush=True)


def stage_smoke_gpu(cfg: dict[str, Any]) -> None:
    device = cfg["device"]
    draft_dtype = resolve_dtype(cfg["dtype"], device)
    target_dtype = resolve_dtype(cfg.get("target_dtype", cfg["dtype"]), device)
    target_name = next(iter(cfg["models"]["targets"].values()))
    draft_name = cfg["models"]["draft"]
    tokenizer = load_tokenizer(target_name)
    target = load_model(target_name, target_dtype, device)
    draft = load_model(draft_name, draft_dtype, device)
    prompts = [
        "Explain why a cache can make a program faster.",
        "Write a Python function that returns the sum of a list.",
    ]
    for text in prompts:
        ids = tokenizer(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            ),
            return_tensors="pt",
        ).input_ids.to(device)
        base, _ = target_manual(target, ids, 32, tokenizer.eos_token_id)
        for k in (2, 4):
            spec, stats = speculative_generate(
                target,
                draft,
                ids,
                32,
                k,
                tokenizer.eos_token_id,
                domain="smoke",
                target_name=target_name,
            )
            if base != spec:
                raise AssertionError(f"GPU smoke mismatch for K={k}")
            print(
                f"[smoke-gpu] K={k} acceptance={stats.acceptance:.2f} "
                f"accepted={stats.accepted}/{stats.proposed}",
                flush=True,
            )
    print("[smoke-gpu] outputs match target-only greedy decoding", flush=True)
    del target, draft
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()


def stage_download(cfg: dict[str, Any]) -> None:
    from huggingface_hub import snapshot_download

    names = [cfg["models"]["draft"], *cfg["models"]["targets"].values()]
    for name in names:
        print(f"[download] {name}", flush=True)
        snapshot_download(repo_id=name)


def _target_names(cfg: dict[str, Any], selected: list[str] | None) -> list[str]:
    targets = cfg["models"]["targets"]
    if not selected:
        return list(targets.values())
    resolved = []
    for name in selected:
        resolved.append(targets.get(name, name))
    return resolved


def stage_eval(
    cfg: dict[str, Any],
    target_names: list[str],
    limit_per_domain: int | None,
    max_new_tokens: int | None,
    repeats: int | None,
    use_calibration: bool,
) -> Path:
    prompts_path = stage_prepare(cfg)
    configs = build_configs(cfg)
    calibration_dir = _path(cfg, cfg["output"]["dir"]) / "calibration"
    if use_calibration and (calibration_dir / "manifest.json").exists():
        for threshold in cfg["eval"]["calibrated_thresholds"]:
            configs.append(
                {
                    "name": f"spec_cal_{threshold}",
                    "kind": "spec",
                    "k": max(int(k) for k in cfg["eval"]["ks"]),
                    "gate": {"kind": "calibrated", "threshold": float(threshold)},
                }
            )
    output = _path(cfg, cfg["output"]["raw_dir"]) / "base.jsonl"
    return run_eval(
        cfg,
        target_names=target_names,
        draft_name=cfg["models"]["draft"],
        prompts_path=prompts_path,
        output_path=output,
        max_new_tokens=max_new_tokens,
        repeats=repeats,
        limit_per_domain=limit_per_domain,
        configs=configs,
        calibration_dir=calibration_dir if use_calibration else None,
    )


def stage_calibrate(cfg: dict[str, Any], target_names: list[str]) -> None:
    stage_prepare(cfg)
    gates = run_calibration(
        cfg,
        target_names=target_names,
        draft_name=cfg["models"]["draft"],
        results_dir=_path(cfg, cfg["output"]["dir"]),
    )
    write_json(
        _path(cfg, cfg["output"]["dir"]) / "calibration" / "manifest.json",
        {name: str(path) for name, path in gates.items()},
    )


def stage_distill(cfg: dict[str, Any], target_names: list[str]) -> None:
    stage_prepare(cfg)
    run_distillation(
        cfg,
        target_names=target_names,
        draft_name=cfg["models"]["draft"],
        results_dir=_path(cfg, cfg["output"]["dir"]),
    )


def stage_distill_eval(
    cfg: dict[str, Any],
    target_names: list[str],
    limit_per_domain: int | None,
    max_new_tokens: int | None,
    repeats: int | None,
) -> None:
    prompts_path = stage_prepare(cfg)
    results_dir = _path(cfg, cfg["output"]["dir"])
    budgets = [int(value) for value in cfg["distill"]["token_budgets"]]
    for target_name in target_names:
        short = target_name.split("/")[-1]
        for budget in budgets:
            adapter_dir = results_dir / "adapters" / f"{short}_{budget}"
            if not adapter_dir.exists():
                print(f"[distill-eval] missing adapter {adapter_dir}", flush=True)
                continue
            configs = [
                {"name": "target_generate", "kind": "target_generate"},
                {"name": "target_manual", "kind": "target_manual"},
                {
                    "name": f"distill_{budget}_k4",
                    "kind": "spec",
                    "k": 4,
                    "gate": None,
                },
                {
                    "name": f"distill_{budget}_conf_0.7",
                    "kind": "spec",
                    "k": max(int(k) for k in cfg["eval"]["ks"]),
                    "gate": {"kind": "confidence", "threshold": 0.7},
                },
            ]
            output = results_dir / "raw" / f"distill_{short}_{budget}.jsonl"
            run_eval(
                cfg,
                target_names=[target_name],
                draft_name=cfg["models"]["draft"],
                prompts_path=prompts_path,
                output_path=output,
                adapter_dir=adapter_dir,
                max_new_tokens=max_new_tokens,
                repeats=repeats,
                limit_per_domain=limit_per_domain,
                configs=configs,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Speculative decoding transfer experiments")
    parser.add_argument(
        "--stage",
        default="all",
        choices=[
            "prepare",
            "smoke",
            "smoke-gpu",
            "download",
            "eval",
            "calibrate",
            "distill",
            "distill-eval",
            "analyze",
            "core",
            "all",
        ],
    )
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--force", action="store_true", help="rebuild prompts")
    parser.add_argument("--targets", nargs="*", default=None)
    parser.add_argument("--limit-per-domain", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--with-calibration", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, quick=args.quick)
    ensure_dir(_path(cfg, cfg["output"]["dir"]))
    targets = _target_names(cfg, args.targets)
    print(f"[run] stage={args.stage} targets={targets} quick={args.quick}", flush=True)

    if args.stage == "prepare":
        stage_prepare(cfg, force=args.force)
    elif args.stage == "smoke":
        stage_smoke(cfg)
    elif args.stage == "smoke-gpu":
        stage_smoke_gpu(cfg)
    elif args.stage == "download":
        stage_download(cfg)
    elif args.stage == "eval":
        stage_eval(
            cfg,
            targets,
            args.limit_per_domain,
            args.max_new_tokens,
            args.repeats,
            args.with_calibration,
        )
    elif args.stage == "calibrate":
        stage_calibrate(cfg, targets)
    elif args.stage == "distill":
        stage_distill(cfg, targets)
    elif args.stage == "distill-eval":
        stage_distill_eval(
            cfg,
            targets,
            args.limit_per_domain,
            args.max_new_tokens,
            args.repeats,
        )
    elif args.stage == "analyze":
        analyze(cfg)
    elif args.stage == "core":
        stage_prepare(cfg, force=args.force)
        if args.with_calibration:
            stage_calibrate(cfg, targets)
        stage_eval(
            cfg,
            targets,
            args.limit_per_domain,
            args.max_new_tokens,
            args.repeats,
            args.with_calibration,
        )
        analyze(cfg)
    elif args.stage == "all":
        stage_prepare(cfg, force=args.force)
        if args.with_calibration:
            stage_calibrate(cfg, targets)
        stage_eval(
            cfg,
            targets,
            args.limit_per_domain,
            args.max_new_tokens,
            args.repeats,
            args.with_calibration,
        )
        stage_distill(cfg, targets)
        stage_distill_eval(
            cfg,
            targets,
            args.limit_per_domain,
            args.max_new_tokens,
            args.repeats,
        )
        analyze(cfg)
    print("[run] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
