from __future__ import annotations

import gc
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .data import load_prompts
from .utils import (
    chat_prompt,
    ensure_dir,
    load_model,
    load_tokenizer,
    read_jsonl,
    resolve_dtype,
    set_seed,
)


def generate_target_data(
    cfg: dict[str, Any],
    target_name: str,
    token_budget: int,
    output_path: str | Path,
) -> Path:
    device = cfg["device"]
    dtype = resolve_dtype(cfg.get("target_dtype", cfg["dtype"]), device)
    tokenizer = load_tokenizer(target_name)
    model = load_model(target_name, dtype, device)
    prompts = load_prompts(cfg["data"]["prompts"], split="train")
    if not prompts:
        prompts = load_prompts(cfg["data"]["prompts"], split="dev")
    rng = random.Random(int(cfg["seed"]))
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    existing = read_jsonl(output_path)
    total = sum(int(row.get("tokens", 0)) for row in existing)
    if total >= token_budget:
        print(f"[distill] {target_name}: {total} tokens already cached", flush=True)
        return output_path

    batch_size = int(cfg["distill"]["batch_size"])
    max_new_tokens = int(cfg["distill"]["max_new_tokens"])
    temperature = float(cfg["distill"]["temperature"])
    top_p = float(cfg["distill"]["top_p"])
    pbar = tqdm(total=token_budget, initial=total, desc=f"distill-data {target_name.split('/')[-1]}")

    while total < token_budget:
        rng.shuffle(prompts)
        batch = prompts[:batch_size]
        texts = [chat_prompt(tokenizer, row["text"]) for row in batch]
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=int(cfg["data"]["max_prompt_tokens"]),
            add_special_tokens=False,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "temperature": max(temperature, 1e-5),
            "top_p": top_p,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        with torch.inference_mode():
            output = model.generate(**encoded, **generation_kwargs)
        input_len = encoded["input_ids"].shape[1]
        rows = []
        for idx, row in enumerate(batch):
            new_tokens = output[idx, input_len:].tolist()
            response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            n_tokens = len(tokenizer(response, add_special_tokens=False).input_ids)
            if n_tokens == 0:
                continue
            rows.append(
                {
                    "target": target_name,
                    "prompt": row["text"],
                    "response": response,
                    "tokens": n_tokens,
                }
            )
            total += n_tokens
        with output_path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        pbar.update(sum(row["tokens"] for row in rows))

    pbar.close()
    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return output_path


def subset_by_budget(
    tokenizer: PreTrainedTokenizerBase,
    rows: list[dict[str, Any]],
    budget: int,
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    total = 0
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            n_tokens = len(tokenizer(row["response"], add_special_tokens=False).input_ids)
            if total >= budget:
                break
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            total += n_tokens
    print(f"[distill] subset {output_path.name}: {total} response tokens", flush=True)
    return output_path


class DistillDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
        token_budget: int,
    ):
        self.examples: list[dict[str, torch.Tensor]] = []
        total = 0
        for row in rows:
            messages = [{"role": "user", "content": row["prompt"]}]
            if getattr(tokenizer, "chat_template", None):
                prompt_ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True
                )
                if hasattr(prompt_ids, "keys"):
                    prompt_ids = prompt_ids["input_ids"]
                elif isinstance(prompt_ids, list) and prompt_ids and isinstance(prompt_ids[0], list):
                    prompt_ids = prompt_ids[0]
            else:
                prompt_ids = tokenizer(row["prompt"], add_special_tokens=False).input_ids
            response_ids = tokenizer(row["response"], add_special_tokens=False).input_ids
            eos = tokenizer.eos_token_id
            if eos is not None:
                response_ids = response_ids + [eos]
            if len(prompt_ids) + len(response_ids) > max_length:
                keep = max(1, max_length - len(prompt_ids))
                response_ids = response_ids[:keep]
            input_ids = prompt_ids + response_ids
            labels = [-100] * len(prompt_ids) + response_ids
            if len(input_ids) < 2:
                continue
            self.examples.append(
                {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "labels": torch.tensor(labels, dtype=torch.long),
                    "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
                }
            )
            total += len(response_ids)
            if total >= token_budget:
                break
        if not self.examples:
            raise RuntimeError("distillation dataset is empty")
        print(f"[distill] dataset: {len(self.examples)} examples, {total} response tokens", flush=True)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.examples[index]


class PadCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        max_len = max(len(item["input_ids"]) for item in features)
        input_ids, labels, masks = [], [], []
        for item in features:
            pad = max_len - len(item["input_ids"])
            input_ids.append(
                torch.cat(
                    [
                        item["input_ids"],
                        torch.full((pad,), self.pad_token_id, dtype=torch.long),
                    ]
                )
            )
            labels.append(
                torch.cat([item["labels"], torch.full((pad,), -100, dtype=torch.long)])
            )
            masks.append(
                torch.cat([item["attention_mask"], torch.zeros(pad, dtype=torch.long)])
            )
        return {
            "input_ids": torch.stack(input_ids),
            "labels": torch.stack(labels),
            "attention_mask": torch.stack(masks),
        }


def train_lora(
    cfg: dict[str, Any],
    draft_name: str,
    data_path: str | Path,
    output_dir: str | Path,
    token_budget: int,
) -> Path:
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import Trainer, TrainingArguments

    device = cfg["device"]
    dtype = resolve_dtype(cfg["dtype"], device)
    tokenizer = load_tokenizer(draft_name)
    model = load_model(draft_name, dtype, device)
    rows = read_jsonl(data_path)
    dataset = DistillDataset(
        rows=rows,
        tokenizer=tokenizer,
        max_length=int(cfg["distill"]["max_length"]),
        token_budget=token_budget,
    )
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(cfg["distill"]["lora_r"]),
        lora_alpha=int(cfg["distill"]["lora_alpha"]),
        lora_dropout=float(cfg["distill"]["lora_dropout"]),
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    output_dir = ensure_dir(output_dir)
    args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=int(cfg["distill"]["grad_accum"]),
        learning_rate=float(cfg["distill"]["learning_rate"]),
        num_train_epochs=float(cfg["distill"]["epochs"]),
        lr_scheduler_type="cosine",
        warmup_steps=0,
        logging_steps=10,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        optim="adamw_torch",
        seed=int(cfg["seed"]),
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=PadCollator(tokenizer.pad_token_id),
    )
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[distill] saved adapter to {output_dir}", flush=True)
    del model, trainer
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return output_dir


def run_distillation(
    cfg: dict[str, Any],
    target_names: list[str],
    draft_name: str,
    results_dir: str | Path,
) -> dict[str, list[Path]]:
    results_dir = Path(results_dir)
    data_dir = ensure_dir(results_dir / "distill_data")
    adapter_root = ensure_dir(results_dir / "adapters")
    budgets = [int(value) for value in cfg["distill"]["token_budgets"]]
    max_budget = max(budgets)
    tokenizer = load_tokenizer(draft_name)
    produced: dict[str, list[Path]] = {}

    for target_name in target_names:
        short = target_name.split("/")[-1]
        data_path = data_dir / f"{short}.jsonl"
        generate_target_data(cfg, target_name, max_budget, data_path)
        rows = read_jsonl(data_path)
        produced[short] = []
        for budget in budgets:
            subset_path = data_dir / f"{short}_{budget}.jsonl"
            subset_by_budget(tokenizer, rows, budget, subset_path)
            adapter_dir = adapter_root / f"{short}_{budget}"
            train_lora(cfg, draft_name, subset_path, adapter_dir, budget)
            produced[short].append(adapter_dir)
    return produced
