import math
import random
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.routes.module2 import router as module2_router
from app.services.architectures import get_architecture_comparison
from app.services.attention import compute_attention_demo
from app.services.generation import (
    apply_temperature,
    apply_top_k,
    apply_top_p,
    sample_from_logits,
    softmax_np,
)
from app.services.model_runtime import ModelUnavailableError

_test_app = FastAPI()
_test_app.include_router(module2_router)
client = TestClient(_test_app)


def test_module2_status_endpoint():
    response = client.get("/api/module2/status")
    assert response.status_code == 200
    data = response.json()
    assert data["module"] == 2
    assert data["device"] == "cpu"
    assert "English-focused" in data["language_notice"]
    assert set(data["models"].keys()) == {"gpt", "bert", "t5"}


def test_decoding_math_helpers():
    logits = np.array([2.0, 1.0, 0.0, -1.0], dtype=np.float64)

    hot = softmax_np(apply_temperature(logits, 2.0))
    cold = softmax_np(apply_temperature(logits, 0.5))
    assert math.isclose(float(hot.sum()), 1.0, rel_tol=1e-6)
    assert math.isclose(float(cold.sum()), 1.0, rel_tol=1e-6)
    assert cold[0] > hot[0]

    top2 = apply_top_k(logits, 2)
    assert np.isfinite(top2).sum() == 2

    top_p = apply_top_p(logits, 0.7)
    assert np.isfinite(top_p).sum() >= 1

    greedy_idx, _, _ = sample_from_logits(logits, greedy=True)
    assert greedy_idx == 0

    sampled_a, _, _ = sample_from_logits(logits, temperature=1.0, top_k=3, rng=random.Random(7))
    sampled_b, _, _ = sample_from_logits(logits, temperature=1.0, top_k=3, rng=random.Random(7))
    assert sampled_a == sampled_b


def test_attention_demo_math_and_causal_mask():
    result = compute_attention_demo("AI models learn language", num_heads=2, causal_mask=True, d_model=8)
    assert result["mode"] == "educational_demonstration"
    assert "NOT internal attention weights" in result["disclaimer"]
    assert result["seq_len"] == 4
    assert result["num_heads"] == 2
    assert len(result["heads"]) == 2

    head1 = result["heads"][0]
    weights = head1["attention_weights"]
    assert len(weights) == 4
    for i, row in enumerate(weights):
        assert math.isclose(sum(v for v in row if v is not None), 1.0, abs_tol=1e-2)
        for j, val in enumerate(row):
            if j > i:
                assert val == 0.0
    assert len(result["multi_head_output"]) == 4
    assert len(result["multi_head_output"][0]) == 8


def test_attention_demo_endpoint():
    response = client.post(
        "/api/module2/attention/demo",
        json={"text": "Attention connects every token", "num_heads": 2, "causal_mask": False, "d_model": 8},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "educational_demonstration"
    assert len(data["tokens"]) == 4


def test_architectures_metadata_endpoint():
    data = get_architecture_comparison()
    assert data["language_scope"] == "English-focused"
    families = [a["family"] for a in data["architectures"]]
    assert families == ["bert", "gpt", "t5"]

    response = client.get("/api/module2/architectures")
    assert response.status_code == 200
    assert len(response.json()["architectures"]) == 3


def test_module2_graceful_503_when_model_unavailable():
    with patch(
        "app.routes.module2.get_next_token_distribution",
        side_effect=ModelUnavailableError("missing transformers"),
    ):
        resp = client.post("/api/module2/next-token", json={"prompt": "Hello world"})
        assert resp.status_code == 503
        assert "missing transformers" in resp.json()["detail"]

    with patch(
        "app.routes.module2.run_architecture_demo",
        side_effect=ModelUnavailableError("missing cached model"),
    ):
        resp = client.post("/api/module2/architectures/demo", json={"family": "bert", "text": "A [MASK] test."})
        assert resp.status_code == 503
        assert "missing cached model" in resp.json()["detail"]
