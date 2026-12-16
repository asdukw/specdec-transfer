from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .utils import crop_cache, strip_eos


Gate = Callable[[dict[str, float]], bool]


@dataclass
class GenerationStats:
    proposed: int = 0
    accepted: int = 0
    rounds: int = 0
    draft_forwards: int = 0
    target_forwards: int = 0
    features: list[dict[str, Any]] = field(default_factory=list)

    @property
    def acceptance(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "proposed": self.proposed,
            "accepted": self.accepted,
            "rounds": self.rounds,
            "draft_forwards": self.draft_forwards,
            "target_forwards": self.target_forwards,
            "acceptance": self.acceptance,
        }


def _distribution_features(logits: torch.Tensor) -> dict[str, float]:
    probs = torch.softmax(logits.float(), dim=-1)
    top2 = torch.topk(probs, k=2, dim=-1).values[0]
    entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)[0]
    values = torch.stack((top2[0], top2[0] - top2[1], entropy)).tolist()
    return {
        "pmax": float(values[0]),
        "margin": float(values[1]),
        "entropy": float(values[2]),
    }


def _top1_probability(logits: torch.Tensor) -> float:
    probs = torch.softmax(logits.float(), dim=-1)
    return float(probs.max(dim=-1).values[0])


def _eos_hit(token: int, eos_token_id: int | None) -> bool:
    return eos_token_id is not None and token == eos_token_id


@torch.inference_mode()
def target_generate(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None,
    pad_token_id: int | None,
) -> tuple[list[int], GenerationStats]:
    output = model.generate(
        input_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=1.0,
        use_cache=True,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
    )
    generated = output[0, prompt_ids.shape[1] :].tolist()
    return strip_eos(generated, eos_token_id), GenerationStats(target_forwards=len(generated))


@torch.inference_mode()
def target_manual(
    model: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None,
) -> tuple[list[int], GenerationStats]:
    output = model(input_ids=prompt_ids, use_cache=True)
    cache = output.past_key_values
    logits = output.logits[:, -1, :]
    generated: list[int] = []
    stats = GenerationStats(target_forwards=1)
    for _ in range(max_new_tokens):
        token = int(torch.argmax(logits, dim=-1)[0])
        generated.append(token)
        if _eos_hit(token, eos_token_id):
            break
        output = model(
            input_ids=torch.tensor([[token]], device=prompt_ids.device),
            past_key_values=cache,
            use_cache=True,
        )
        cache = output.past_key_values
        logits = output.logits[:, -1, :]
        stats.target_forwards += 1
    return strip_eos(generated, eos_token_id), stats


@torch.inference_mode()
def speculative_generate(
    target: PreTrainedModel,
    draft: PreTrainedModel,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    k: int,
    eos_token_id: int | None,
    gate: Gate | None = None,
    collect_features: bool = False,
    domain: str = "",
    target_name: str = "",
) -> tuple[list[int], GenerationStats]:
    """Greedy speculative decoding with optional adaptive draft length.

    The output is token-identical to `target_manual` under greedy verification.
    `gate(features)` returns True to stop drafting before the next token.
    """
    prompt_len = prompt_ids.shape[1]

    target_out = target(input_ids=prompt_ids, use_cache=True)
    target_cache = target_out.past_key_values
    target_logits = target_out.logits[:, -1, :]

    draft_out = draft(input_ids=prompt_ids, use_cache=True)
    draft_cache = draft_out.past_key_values
    draft_logits = draft_out.logits[:, -1, :]

    generated: list[int] = []
    stats = GenerationStats(target_forwards=1, draft_forwards=1)

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        proposals: list[int] = []
        proposal_features: list[dict[str, float]] = []

        for step in range(min(k, remaining)):
            features: dict[str, float] | None = None
            if collect_features or gate is not None:
                if isinstance(gate, ConfidenceGate) and not collect_features:
                    if _top1_probability(draft_logits) < gate.threshold:
                        break
                else:
                    features = _distribution_features(draft_logits)
                    features["pos"] = float(prompt_len + len(generated) + step)
                    features["step"] = float(step)
                    if gate is not None and gate(features):
                        break
            token = int(torch.argmax(draft_logits, dim=-1)[0])
            proposals.append(token)
            if features is not None:
                proposal_features.append(features)
            draft_out = draft(
                input_ids=torch.tensor([[token]], device=prompt_ids.device),
                past_key_values=draft_cache,
                use_cache=True,
            )
            draft_cache = draft_out.past_key_values
            draft_logits = draft_out.logits[:, -1, :]
            stats.draft_forwards += 1

        if not proposals:
            # The gate refused the first token. Fall back to the target's greedy token.
            token = int(torch.argmax(target_logits, dim=-1)[0])
            generated.append(token)
            if _eos_hit(token, eos_token_id):
                break
            target_out = target(
                input_ids=torch.tensor([[token]], device=prompt_ids.device),
                past_key_values=target_cache,
                use_cache=True,
            )
            target_cache = target_out.past_key_values
            target_logits = target_out.logits[:, -1, :]
            stats.target_forwards += 1
            draft_cache = crop_cache(draft_cache, prompt_len + len(generated) - 1)
            draft_out = draft(
                input_ids=torch.tensor([[token]], device=prompt_ids.device),
                past_key_values=draft_cache,
                use_cache=True,
            )
            draft_cache = draft_out.past_key_values
            draft_logits = draft_out.logits[:, -1, :]
            stats.draft_forwards += 1
            continue

        stats.proposed += len(proposals)
        proposal_tensor = torch.tensor([proposals], device=prompt_ids.device)

        accepted = 0
        verify_logits = None
        if int(torch.argmax(target_logits, dim=-1)[0]) == proposals[0]:
            accepted = 1
            target_out = target(
                input_ids=proposal_tensor,
                past_key_values=target_cache,
                use_cache=True,
            )
            target_cache = target_out.past_key_values
            verify_logits = target_out.logits
            stats.target_forwards += 1
            for idx in range(1, len(proposals)):
                if int(torch.argmax(verify_logits[0, idx - 1])) == proposals[idx]:
                    accepted += 1
                else:
                    break

        stats.accepted += accepted
        stats.rounds += 1

        if collect_features:
            for idx, features in enumerate(proposal_features):
                row = dict(features)
                row.update(
                    {
                        "accepted": idx < accepted,
                        "domain": domain,
                        "target": target_name,
                    }
                )
                stats.features.append(row)

        if accepted == len(proposals):
            generated.extend(proposals)
            if len(generated) >= max_new_tokens or _eos_hit(proposals[-1], eos_token_id):
                break
            if verify_logits is None:
                target_out = target(
                    input_ids=proposal_tensor,
                    past_key_values=target_cache,
                    use_cache=True,
                )
                target_cache = target_out.past_key_values
                verify_logits = target_out.logits
                stats.target_forwards += 1
            correction = int(torch.argmax(verify_logits[:, -1, :], dim=-1)[0])
            target_base = target_cache
        else:
            generated.extend(proposals[:accepted])
            if accepted == 0:
                correction = int(torch.argmax(target_logits, dim=-1)[0])
                target_base = target_cache
            else:
                correction = int(torch.argmax(verify_logits[:, accepted - 1, :], dim=-1)[0])
                target_base = target_cache

        target_base = crop_cache(target_base, prompt_len + len(generated))
        target_out = target(
            input_ids=torch.tensor([[correction]], device=prompt_ids.device),
            past_key_values=target_base,
            use_cache=True,
        )
        target_cache = target_out.past_key_values
        target_logits = target_out.logits[:, -1, :]
        stats.target_forwards += 1

        draft_cache = crop_cache(draft_cache, prompt_len + len(generated))
        draft_out = draft(
            input_ids=torch.tensor([[correction]], device=prompt_ids.device),
            past_key_values=draft_cache,
            use_cache=True,
        )
        draft_cache = draft_out.past_key_values
        draft_logits = draft_out.logits[:, -1, :]
        stats.draft_forwards += 1

        generated.append(correction)
        if _eos_hit(correction, eos_token_id):
            break

    return strip_eos(generated[:max_new_tokens], eos_token_id), stats


class ConfidenceGate:
    """Stop drafting when the draft's top-1 probability is below a threshold."""

    def __init__(self, threshold: float):
        self.threshold = threshold

    def __call__(self, features: dict[str, float]) -> bool:
        return features["pmax"] < self.threshold


class CalibratedGate:
    """Stop drafting when a fitted acceptance model predicts low acceptance."""

    def __init__(self, params: dict[str, Any], threshold: float):
        self.mean = torch.tensor(params["mean"], dtype=torch.float32)
        self.scale = torch.tensor(params["scale"], dtype=torch.float32)
        self.coef = torch.tensor(params["coef"], dtype=torch.float32)
        self.intercept = float(params["intercept"])
        self.threshold = threshold
        self.feature_names = params["feature_names"]
        self.domain_order = params.get("domain_order", [])

    def __call__(self, features: dict[str, float]) -> bool:
        values = []
        for name in self.feature_names:
            if name == "domain_code":
                domain = str(features.get("domain", ""))
                values.append(float(self.domain_order.index(domain)) if domain in self.domain_order else 0.0)
            else:
                values.append(float(features[name]))
        vector = torch.tensor(values, dtype=torch.float32)
        z = float(((vector - self.mean) / self.scale) @ self.coef + self.intercept)
        probability = 1.0 / (1.0 + torch.exp(torch.tensor(-z)))
        return float(probability) < self.threshold
