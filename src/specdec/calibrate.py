from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .data import DOMAINS, group_by_domain, load_prompts
from .decoding import speculative_generate
from .evaluate import _encode
from .utils import (
    append_jsonl,
    ensure_dir,
    load_model,
    load_tokenizer,
    read_jsonl,
    resolve_dtype,
    set_seed,
    write_json,
)


FEATURE_NAMES = ["pmax", "margin", "entropy", "step", "domain_code"]


def collect_features(
    cfg: dict[str, Any],
    target_name: str,
    draft_name: str,
    output_path: str | Path,
    k: int = 8,
) -> Path:
    device = cfg["device"]
    draft_dtype = resolve_dtype(cfg["dtype"], device)
    target_dtype = resolve_dtype(cfg.get("target_dtype", cfg["dtype"]), device)
    tokenizer = load_tokenizer(target_name)
    draft_tokenizer = load_tokenizer(draft_name)
    if tokenizer.get_vocab().keys() != draft_tokenizer.get_vocab().keys():
        raise ValueError("tokenizer mismatch")
    target = load_model(target_name, target_dtype, device)
    draft = load_model(draft_name, draft_dtype, device)
    prompts = load_prompts(cfg["data"]["prompts"], split="dev")
    grouped = group_by_domain(prompts)
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    set_seed(int(cfg["seed"]))

    for domain in DOMAINS:
        for prompt in grouped.get(domain, []):
            prompt_ids = _encode(tokenizer, prompt["text"], device, cfg)
            _, stats = speculative_generate(
                target=target,
                draft=draft,
                prompt_ids=prompt_ids,
                max_new_tokens=int(cfg["eval"]["max_new_tokens"]),
                k=k,
                eos_token_id=tokenizer.eos_token_id,
                collect_features=True,
                domain=domain,
                target_name=target_name,
            )
            rows = []
            for feature in stats.features:
                row = dict(feature)
                row["prompt_id"] = prompt["id"]
                rows.append(row)
            append_jsonl(output_path, rows)
    del target, draft
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return output_path


def fit_gate(features_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    rows = [row for row in read_jsonl(features_path) if "accepted" in row]
    if not rows:
        raise RuntimeError(f"no calibration rows in {features_path}")
    domain_order = list(DOMAINS)
    X, y = [], []
    for row in rows:
        domain = str(row.get("domain", ""))
        domain_code = domain_order.index(domain) if domain in domain_order else 0
        X.append(
            [
                float(row["pmax"]),
                float(row["margin"]),
                float(row["entropy"]),
                float(row["step"]),
                float(domain_code),
            ]
        )
        y.append(1 if row["accepted"] else 0)
    X_array = np.asarray(X, dtype=np.float64)
    y_array = np.asarray(y, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X_array, y_array, test_size=0.2, random_state=42, stratify=y_array
    )
    scaler = StandardScaler().fit(X_train)
    probe = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        scaler.transform(X_train), y_train
    )
    probabilities = probe.predict_proba(scaler.transform(X_test))[:, 1]
    metrics = {
        "n_rows": int(len(y_array)),
        "accept_rate": float(y_array.mean()),
        "holdout_auc": float(roc_auc_score(y_test, probabilities)),
        "holdout_brier": float(brier_score_loss(y_test, probabilities)),
    }

    scaler = StandardScaler().fit(X_array)
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        scaler.transform(X_array), y_array
    )
    params = {
        "feature_names": FEATURE_NAMES,
        "domain_order": domain_order,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "metrics": metrics,
    }
    write_json(output_path, params)
    print(f"[calibrate] gate {output_path}: {metrics}", flush=True)
    return params


def run_calibration(
    cfg: dict[str, Any],
    target_names: list[str],
    draft_name: str,
    results_dir: str | Path,
) -> dict[str, Path]:
    results_dir = Path(results_dir)
    feature_dir = ensure_dir(results_dir / "calibration_features")
    gate_dir = ensure_dir(results_dir / "calibration")
    outputs: dict[str, Path] = {}
    for target_name in target_names:
        short = target_name.split("/")[-1]
        features_path = feature_dir / f"{short}.jsonl"
        collect_features(
            cfg,
            target_name,
            draft_name,
            features_path,
            k=max(int(k) for k in cfg["eval"]["ks"]),
        )
        gate_path = gate_dir / f"{short}.json"
        fit_gate(features_path, gate_path)
        outputs[short] = gate_path
    return outputs
