from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np


def _stable_token_embedding(token: str, dim: int) -> np.ndarray:
    """Deterministic pseudo-embedding for transparent educational attention demos."""
    digest = hashlib.sha256(token.lower().encode("utf-8")).digest()
    raw = np.frombuffer(digest, dtype=np.uint8).astype(np.float64)
    vals = np.resize(raw, dim)
    return np.round((vals / 127.5) - 1.0, 4)


def _deterministic_matrix(label: str, rows: int, cols: int) -> np.ndarray:
    seed = int(hashlib.sha256(label.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    return np.round(rng.normal(0.0, 1.0 / math.sqrt(rows), size=(rows, cols)), 4)


def _softmax_rows(scores: np.ndarray) -> np.ndarray:
    result = np.zeros_like(scores, dtype=np.float64)
    for i in range(scores.shape[0]):
        row = scores[i]
        finite_mask = np.isfinite(row)
        if not np.any(finite_mask):
            continue
        shifted = row[finite_mask] - np.max(row[finite_mask])
        exp = np.exp(shifted)
        probs = exp / np.sum(exp)
        result[i, finite_mask] = probs
    return result


def _round_matrix(arr: np.ndarray, decimals: int = 3) -> list[list[float | None]]:
    out: list[list[float | None]] = []
    for row in arr:
        out_row: list[float | None] = []
        for val in row:
            f = float(val)
            out_row.append(None if not math.isfinite(f) else round(f, decimals))
        out.append(out_row)
    return out


def compute_attention_demo(
    text: str,
    *,
    num_heads: int = 2,
    causal_mask: bool = False,
    d_model: int = 8,
) -> dict[str, Any]:
    tokens = [tok for tok in text.strip().split() if tok][:12]
    if not tokens:
        raise ValueError("Please provide at least one word/token.")
    if d_model % num_heads != 0:
        d_model = ((d_model + num_heads - 1) // num_heads) * num_heads

    d_k = d_model // num_heads
    seq_len = len(tokens)
    X = np.vstack([_stable_token_embedding(tok, d_model) for tok in tokens])

    heads: list[dict[str, Any]] = []
    head_outputs: list[np.ndarray] = []

    for h in range(num_heads):
        W_q = _deterministic_matrix(f"Wq-head-{h}-{d_model}-{d_k}", d_model, d_k)
        W_k = _deterministic_matrix(f"Wk-head-{h}-{d_model}-{d_k}", d_model, d_k)
        W_v = _deterministic_matrix(f"Wv-head-{h}-{d_model}-{d_k}", d_model, d_k)

        Q = X @ W_q
        K = X @ W_k
        V = X @ W_v

        raw_scores = Q @ K.T
        scaled_scores = raw_scores / math.sqrt(d_k)

        masked_scores = scaled_scores.copy()
        if causal_mask:
            upper = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
            masked_scores[upper] = -np.inf

        attn_weights = _softmax_rows(masked_scores)
        context = attn_weights @ V
        head_outputs.append(context)

        heads.append(
            {
                "head_index": h + 1,
                "d_k": d_k,
                "query": _round_matrix(Q),
                "key": _round_matrix(K),
                "value": _round_matrix(V),
                "dot_products": _round_matrix(raw_scores),
                "scaled_scores": _round_matrix(masked_scores),
                "attention_weights": _round_matrix(attn_weights),
                "output": _round_matrix(context),
            }
        )

    concatenated = np.concatenate(head_outputs, axis=1)
    return {
        "mode": "educational_demonstration",
        "disclaimer": (
            "Transparent educational calculation using deterministic synthetic embeddings and "
            "projection matrices. These are NOT internal attention weights extracted from a loaded model."
        ),
        "tokens": tokens,
        "seq_len": seq_len,
        "d_model": d_model,
        "num_heads": num_heads,
        "d_k": d_k,
        "causal_mask": causal_mask,
        "input_embeddings": _round_matrix(X),
        "heads": heads,
        "multi_head_output": _round_matrix(concatenated),
    }
