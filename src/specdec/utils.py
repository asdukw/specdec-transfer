from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_dtype(name: str, device: str) -> torch.dtype:
    if name == "auto":
        return torch.bfloat16 if device.startswith("cuda") else torch.float32
    dtype = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }[name]
    if dtype == torch.bfloat16 and device.startswith("cuda"):
        supported = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        if torch.cuda.is_available() and not supported:
            print("[utils] bf16 unsupported on this GPU; using float16", flush=True)
            return torch.float16
    return dtype


def load_tokenizer(name: str, **kwargs: Any) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(
    name: str,
    dtype: torch.dtype,
    device: str,
    attn_implementation: str = "eager",
) -> AutoModelForCausalLM:
    kwargs: dict[str, Any] = {
        "device_map": device,
        "low_cpu_mem_usage": True,
        "attn_implementation": attn_implementation,
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, **kwargs)
    model.eval()
    model.config.use_cache = True
    return model


def chat_prompt(tokenizer: AutoTokenizer, text: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": text}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text


def encode_prompt(
    tokenizer: AutoTokenizer,
    text: str,
    device: str,
    max_length: int = 512,
) -> torch.Tensor:
    prompt = chat_prompt(tokenizer, text)
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        add_special_tokens=False,
    )
    return encoded.input_ids.to(device)


def cache_len(cache: Any) -> int:
    if cache is None:
        return 0
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return int(cache[0][0].shape[-2])


def crop_cache(cache: Any, target_len: int) -> Any:
    """Crop a Hugging Face cache to `target_len` tokens, across v4/v5 APIs."""
    current = cache_len(cache)
    if current <= target_len:
        return cache
    remove = current - target_len
    if hasattr(cache, "crop"):
        major = int(transformers.__version__.split(".")[0])
        if major >= 5:
            cache.crop(-remove)
        else:
            cache.crop(target_len)
        return cache
    if isinstance(cache, tuple):
        return tuple((k[:, :, :target_len, :], v[:, :, :target_len, :]) for k, v in cache)
    raise TypeError(f"Unsupported cache type: {type(cache)!r}")


def strip_eos(tokens: list[int], eos_token_id: int | None) -> list[int]:
    if eos_token_id is None or eos_token_id not in tokens:
        return tokens
    return tokens[: tokens.index(eos_token_id)]


def sync(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_peak_memory(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_memory_gb(device: str) -> float:
    if device.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024**3)
    return 0.0


def append_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: str | Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values, dtype=float), q))


def median(values: list[float]) -> float:
    if not values:
        return float("nan")
    return float(np.median(np.asarray(values, dtype=float)))


class Timer:
    def __init__(self, device: str):
        self.device = device
        self.start = 0.0

    def __enter__(self) -> "Timer":
        sync(self.device)
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        sync(self.device)
        self.elapsed = time.perf_counter() - self.start
