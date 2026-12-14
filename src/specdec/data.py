from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .utils import ensure_dir, read_jsonl


DOMAINS = ("code", "math", "chat", "writing")

WRITING_HINTS = (
    "write",
    "compose",
    "story",
    "poem",
    "letter",
    "scene",
    "dialogue",
    "describe a",
    "create a",
)


def _format_code(prompt: str) -> str:
    return (
        "Complete the following Python function. Return only the code.\n\n"
        f"```python\n{prompt.strip()}\n```"
    )


def _format_math(question: str) -> str:
    return (
        "Solve the following math problem. Show your reasoning, then write the final answer "
        f"on its own line.\n\n{question.strip()}"
    )


def _format_chat(instruction: str) -> str:
    return instruction.strip()


def _format_writing(prompt: str) -> str:
    return f"Write a short scene or story (about 150 words) based on this prompt:\n\n{prompt.strip()}"


def _try_load_dataset(name: str, split: str, **kwargs: Any):
    try:
        from datasets import load_dataset

        return load_dataset(name, split=split, **kwargs)
    except Exception as exc:  # pragma: no cover - network-dependent fallback
        print(f"[data] could not load {name} ({split}): {exc}", flush=True)
        return None


def _sample(items: list[dict[str, str]], limit: int, rng: random.Random) -> list[dict[str, str]]:
    rng.shuffle(items)
    return items[:limit]


def _dataset_items(domain: str, train_per_domain: int) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    if domain == "code":
        dataset = _try_load_dataset("openai/openai_humaneval", "test")
        if dataset is not None:
            for row in dataset:
                items.append({"text": _format_code(row["prompt"]), "source": "humaneval"})
    elif domain == "math":
        dataset = _try_load_dataset("openai/gsm8k", "test", name="main")
        if dataset is not None:
            for row in dataset:
                items.append({"text": _format_math(row["question"]), "source": "gsm8k"})
    elif domain in {"chat", "writing"}:
        dataset = _try_load_dataset("tatsu-lab/alpaca", "train")
        if dataset is not None:
            for row in dataset:
                instruction = (row.get("instruction") or "").strip()
                if not instruction:
                    continue
                is_writing = any(hint in instruction.lower() for hint in WRITING_HINTS)
                if domain == "writing" and is_writing:
                    items.append({"text": _format_writing(instruction), "source": "alpaca"})
                elif domain == "chat" and not is_writing:
                    items.append({"text": _format_chat(instruction), "source": "alpaca"})
    return items[: max(train_per_domain + 60, 80)]


def _fallback_items(path: Path, domain: str) -> list[dict[str, str]]:
    rows = read_jsonl(path)
    return [
        {"text": row["text"], "source": "fallback"}
        for row in rows
        if row.get("domain") == domain
    ]


def prepare_prompts(
    data_dir: str | Path,
    fallback_path: str | Path,
    eval_per_domain: int = 20,
    dev_per_domain: int = 10,
    train_per_domain: int = 200,
    seed: int = 42,
) -> Path:
    data_dir = ensure_dir(data_dir)
    fallback_path = Path(fallback_path)
    rng = random.Random(seed)
    output: list[dict[str, str]] = []

    for domain in DOMAINS:
        items = _dataset_items(domain, train_per_domain)
        if len(items) < dev_per_domain + eval_per_domain + 10:
            print(f"[data] using fallback prompts for {domain}", flush=True)
            items = _fallback_items(fallback_path, domain)
        if not items:
            raise RuntimeError(f"No prompts available for domain {domain!r}")
        rng.shuffle(items)

        needed = dev_per_domain + eval_per_domain + train_per_domain
        if len(items) < needed:
            # Repeat prompts for distillation only; evaluation prompts stay unique.
            items = items * ((needed // len(items)) + 1)
        items = items[:needed]

        splits = (
            [("dev", dev_per_domain), ("test", eval_per_domain), ("train", train_per_domain)]
        )
        offset = 0
        for split, count in splits:
            for idx, item in enumerate(items[offset : offset + count]):
                output.append(
                    {
                        "id": f"{domain}_{split}_{idx:03d}",
                        "domain": domain,
                        "split": split,
                        "text": item["text"],
                        "source": item["source"],
                    }
                )
            offset += count

    out_path = data_dir / "prompts.jsonl"
    with out_path.open("w", encoding="utf-8") as handle:
        for row in output:
            import json

            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[data] wrote {len(output)} prompts to {out_path}", flush=True)
    return out_path


def load_prompts(
    path: str | Path,
    split: str | None = None,
    domains: tuple[str, ...] = DOMAINS,
) -> list[dict[str, str]]:
    rows = read_jsonl(path)
    return [
        row
        for row in rows
        if (split is None or row["split"] == split) and row["domain"] in domains
    ]


def group_by_domain(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["domain"], []).append(row)
    return grouped
