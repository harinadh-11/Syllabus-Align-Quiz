import math
import random
from types import SimpleNamespace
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
from app.services.model_runtime import (
    ModelUnavailableError,
    _finalize_cpu_model,
    _load_model_pair,
    clear_model_caches,
    get_runtime_status,
    inspect_model_cache,
)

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


def test_inspect_model_cache_states(tmp_path):
    assert inspect_model_cache("distilgpt2", str(tmp_path))["status"] == "not_cached"

    slug_dir = tmp_path / "models--distilgpt2"
    (slug_dir / "snapshots").mkdir(parents=True)
    incomplete = inspect_model_cache("distilgpt2", str(tmp_path))
    assert incomplete["status"] == "incomplete"
    assert incomplete["cached"] is False

    snap = slug_dir / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "gpt2"}', encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"weights")
    (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
    complete = inspect_model_cache("distilgpt2", str(tmp_path))
    assert complete["status"] == "cached"
    assert complete["cached"] is True


def test_finalize_cpu_model_rejects_meta_tensors():
    class FakeMetaModel:
        def __init__(self):
            self.eval_called = False
            self.to_called = False

        def named_parameters(self):
            return [("transformer.wte.weight", SimpleNamespace(device=SimpleNamespace(type="meta")))]

        def named_buffers(self):
            return []

        def parameters(self):
            return [SimpleNamespace(device=SimpleNamespace(type="meta"))]

        def to(self, _device):
            self.to_called = True
            raise NotImplementedError("Cannot copy out of meta tensor")

        def eval(self):
            self.eval_called = True

    model = FakeMetaModel()
    try:
        _finalize_cpu_model(model, "distilgpt2")
        assert False, "Expected ModelUnavailableError for meta tensor"
    except ModelUnavailableError as exc:
        assert "meta tensor" in str(exc).lower()
    assert not model.to_called


def test_load_model_pair_uses_low_cpu_mem_usage_false_and_tracks_errors():
    clear_model_caches()
    captured = {}

    class FakeModel:
        def __init__(self):
            self.eval_called = False

        def named_parameters(self):
            return [("w", SimpleNamespace(device=SimpleNamespace(type="cpu")))]

        def named_buffers(self):
            return []

        def parameters(self):
            return [SimpleNamespace(device=SimpleNamespace(type="cpu"))]

        def to(self, _device):
            raise AssertionError("Should not call .to() when weights are already on cpu")

        def eval(self):
            self.eval_called = True

    fake_model = FakeModel()

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return SimpleNamespace(pad_token=None, eos_token="<|endoftext|>")

    class FakeAutoCausal:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            captured.update(kwargs)
            return fake_model

    fake_transformers = SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer,
        AutoModelForCausalLM=FakeAutoCausal,
    )

    with patch("app.services.model_runtime._has_package", return_value=True), patch.dict(
        "sys.modules", {"transformers": fake_transformers}
    ):
        tok, mod = _load_model_pair("gpt", "distilgpt2", "AutoModelForCausalLM")
        assert captured["low_cpu_mem_usage"] is False
        assert mod.eval_called is True
        assert tok.pad_token == "<|endoftext|>"

    class FailingAutoCausal:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            raise NotImplementedError("Cannot copy out of meta tensor; no data!")

    failing_transformers = SimpleNamespace(
        AutoTokenizer=FakeAutoTokenizer,
        AutoModelForCausalLM=FailingAutoCausal,
    )
    with patch("app.services.model_runtime._has_package", return_value=True), patch.dict(
        "sys.modules", {"transformers": failing_transformers}
    ):
        try:
            _load_model_pair("gpt", "distilgpt2", "AutoModelForCausalLM")
            assert False, "Expected ModelUnavailableError"
        except ModelUnavailableError as exc:
            assert "meta" in str(exc).lower()
            assert "low_cpu_mem_usage=False" in str(exc)

        status = get_runtime_status()
        assert status["models"]["gpt"]["status"] == "load_failed"
        assert status["models"]["gpt"]["ready"] is False
        assert "meta" in status["models"]["gpt"]["error"].lower()

    # Regression: a subsequent successful load must clear the prior load error so status reports ready.
    with patch("app.services.model_runtime._has_package", return_value=True), patch(
        "app.services.model_runtime.inspect_model_cache",
        return_value={"status": "cached", "cached": True, "detail": "ok"},
    ), patch.dict("sys.modules", {"transformers": fake_transformers}):
        _load_model_pair("gpt", "distilgpt2", "AutoModelForCausalLM")
        refreshed = get_runtime_status()
        assert refreshed["models"]["gpt"]["status"] == "ready"
        assert refreshed["models"]["gpt"]["ready"] is True
        assert refreshed["models"]["gpt"]["error"] is None
        assert refreshed["ready_for_inference"] is True

    clear_model_caches()
