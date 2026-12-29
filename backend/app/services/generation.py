from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from .model_runtime import load_gpt_model


def softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    return logits / temperature


def apply_top_k(logits: np.ndarray, top_k: int) -> np.ndarray:
    if top_k <= 0 or top_k >= logits.shape[-1]:
        return logits.copy()
    filtered = np.full_like(logits, -np.inf, dtype=np.float64)
    idx = np.argpartition(logits, -top_k)[-top_k:]
    filtered[idx] = logits[idx]
    return filtered


def apply_top_p(logits: np.ndarray, top_p: float) -> np.ndarray:
    if top_p >= 1.0:
        return logits.copy()
    if top_p <= 0.0:
        raise ValueError("top_p must be in (0, 1]")
    sorted_indices = np.argsort(logits)[::-1]
    sorted_logits = logits[sorted_indices]
    sorted_probs = softmax_np(sorted_logits)
    cumulative = np.cumsum(sorted_probs)

    # Always keep at least the single highest-probability token.
    keep_mask = cumulative - sorted_probs < top_p
    keep_mask[0] = True

    filtered = np.full_like(logits, -np.inf, dtype=np.float64)
    filtered[sorted_indices[keep_mask]] = sorted_logits[keep_mask]
    return filtered


def sample_from_logits(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    greedy: bool = False,
    rng: random.Random | None = None,
) -> tuple[int, np.ndarray, np.ndarray]:
    base = np.asarray(logits, dtype=np.float64)
    if greedy:
        probs = softmax_np(base)
        return int(np.argmax(probs)), base, probs

    scaled = apply_temperature(base, temperature)
    filtered = apply_top_k(scaled, top_k)
    filtered = apply_top_p(filtered, top_p)
    probs = softmax_np(filtered)

    chooser = rng if rng is not None else random.Random()
    r = chooser.random()
    acc = 0.0
    chosen = int(np.argmax(probs))
    for idx, p in enumerate(probs):
        acc += float(p)
        if r <= acc:
            chosen = idx
            break
    return chosen, filtered, probs


def _format_token_piece(tokenizer: Any, token_id: int) -> str:
    text = tokenizer.decode([token_id])
    return text.replace("\n", "\\n")


def _top_candidates(
    tokenizer: Any,
    raw_logits: np.ndarray,
    probs: np.ndarray,
    top_n: int,
) -> list[dict[str, Any]]:
    order = np.argsort(probs)[::-1][:top_n]
    return [
        {
            "token_id": int(idx),
            "token": _format_token_piece(tokenizer, int(idx)),
            "logit": round(float(raw_logits[idx]), 4),
            "probability": round(float(probs[idx]), 6),
        }
        for idx in order
        if math.isfinite(float(probs[idx])) and float(probs[idx]) > 0.0
    ]


def get_next_token_distribution(
    prompt: str,
    top_k: int = 10,
    temperature: float = 1.0,
) -> dict[str, Any]:
    import torch

    tokenizer, model = load_gpt_model()
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    last_logits = outputs.logits[0, -1].cpu().numpy().astype(np.float64)
    scaled = apply_temperature(last_logits, temperature)
    probs = softmax_np(scaled)
    candidates = _top_candidates(tokenizer, last_logits, probs, top_k)
    return {
        "model": getattr(model.config, "_name_or_path", "distilgpt2"),
        "language_scope": "English-focused",
        "prompt": prompt,
        "temperature": temperature,
        "top_k": top_k,
        "vocab_size": int(last_logits.shape[-1]),
        "candidates": candidates,
    }


def generate_single_step(
    prompt: str,
    *,
    strategy: str = "temperature",
    temperature: float = 1.0,
    top_k: int = 10,
    top_p: float = 0.9,
    seed: int | None = None,
    top_n_candidates: int = 8,
) -> dict[str, Any]:
    import torch

    tokenizer, model = load_gpt_model()
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    raw_logits = outputs.logits[0, -1].cpu().numpy().astype(np.float64)

    eff_k = top_k if strategy == "top_k" else 0
    eff_p = top_p if strategy == "top_p" else 1.0
    greedy = strategy == "greedy"
    rng = random.Random(seed) if seed is not None else None

    chosen_id, _, probs = sample_from_logits(
        raw_logits,
        temperature=temperature,
        top_k=eff_k,
        top_p=eff_p,
        greedy=greedy,
        rng=rng,
    )
    token_text = tokenizer.decode([chosen_id])
    return {
        "model": getattr(model.config, "_name_or_path", "distilgpt2"),
        "language_scope": "English-focused",
        "prompt": prompt,
        "strategy": strategy,
        "chosen_token_id": chosen_id,
        "chosen_token": token_text,
        "chosen_display": token_text.replace("\n", "\\n"),
        "chosen_probability": round(float(probs[chosen_id]), 6),
        "updated_text": prompt + token_text,
        "candidates": _top_candidates(tokenizer, raw_logits, probs, top_n_candidates),
    }


def compare_decoding_strategies(
    prompt: str,
    *,
    max_new_tokens: int = 12,
    seed: int = 42,
    configs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    import torch

    tokenizer, model = load_gpt_model()
    if not configs:
        configs = [
            {"label": "Temperature 0.3", "temperature": 0.3, "top_k": 0, "top_p": 1.0},
            {"label": "Top-k (k=10)", "temperature": 1.0, "top_k": 10, "top_p": 1.0},
            {"label": "Top-p (p=0.85)", "temperature": 1.0, "top_k": 0, "top_p": 0.85},
        ]

    base_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        first_logits = model(input_ids=base_ids).logits[0, -1].cpu().numpy().astype(np.float64)

    results = []
    for cfg in configs:
        rng = random.Random(seed)
        current_ids = base_ids.clone()
        generated_tokens: list[dict[str, Any]] = []

        # Compute first-step candidate distribution after filtering for side-by-side view.
        first_scaled = apply_temperature(first_logits, float(cfg["temperature"]))
        first_filtered = apply_top_k(first_scaled, int(cfg["top_k"]))
        first_filtered = apply_top_p(first_filtered, float(cfg["top_p"]))
        first_probs = softmax_np(first_filtered)
        first_candidates = _top_candidates(tokenizer, first_logits, first_probs, 6)

        for step in range(max_new_tokens):
            if step == 0:
                step_logits = first_logits
            else:
                with torch.no_grad():
                    step_logits = (
                        model(input_ids=current_ids).logits[0, -1].cpu().numpy().astype(np.float64)
                    )
            token_id, _, step_probs = sample_from_logits(
                step_logits,
                temperature=float(cfg["temperature"]),
                top_k=int(cfg["top_k"]),
                top_p=float(cfg["top_p"]),
                rng=rng,
            )
            piece = tokenizer.decode([token_id])
            generated_tokens.append(
                {
                    "step": step + 1,
                    "token_id": token_id,
                    "token": piece.replace("\n", "\\n"),
                    "probability": round(float(step_probs[token_id]), 4),
                }
            )
            next_tensor = torch.tensor([[token_id]], dtype=current_ids.dtype)
            current_ids = torch.cat([current_ids, next_tensor], dim=1)

        continuation = tokenizer.decode(current_ids[0, base_ids.shape[1] :], skip_special_tokens=True)
        results.append(
            {
                "label": cfg["label"],
                "temperature": cfg["temperature"],
                "top_k": cfg["top_k"],
                "top_p": cfg["top_p"],
                "continuation": continuation,
                "full_text": prompt + continuation,
                "first_step_candidates": first_candidates,
                "steps": generated_tokens,
            }
        )

    return {
        "model": getattr(model.config, "_name_or_path", "distilgpt2"),
        "language_scope": "English-focused",
        "prompt": prompt,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "results": results,
    }
