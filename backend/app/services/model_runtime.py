from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..config import settings


class ModelUnavailableError(RuntimeError):
    """Raised when a local CPU model or required Python dependency is unavailable."""


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _is_cached(model_id: str) -> bool:
    cache_root = Path(settings.module2_cache_dir)
    if not cache_root.exists():
        return False
    slug = "models--" + model_id.replace("/", "--")
    return (cache_root / slug).exists()


def get_configured_models() -> dict[str, dict[str, Any]]:
    return {
        "gpt": {
            "id": settings.module2_gpt_model,
            "family": "decoder-only",
            "task": "Next-token prediction & autoregressive generation",
            "language_scope": "English-focused",
            "device": "cpu",
            "cached": _is_cached(settings.module2_gpt_model),
        },
        "bert": {
            "id": settings.module2_bert_model,
            "family": "encoder-only",
            "task": "Masked token prediction (bidirectional context)",
            "language_scope": "English-focused",
            "device": "cpu",
            "cached": _is_cached(settings.module2_bert_model),
        },
        "t5": {
            "id": settings.module2_t5_model,
            "family": "encoder-decoder",
            "task": "Text-to-text generation (e.g. summarize, translate, question)",
            "language_scope": "English-focused",
            "device": "cpu",
            "cached": _is_cached(settings.module2_t5_model),
        },
    }


def get_runtime_status() -> dict[str, Any]:
    deps = {
        "torch": _has_package("torch"),
        "transformers": _has_package("transformers"),
        "numpy": _has_package("numpy"),
        "sentencepiece": _has_package("sentencepiece"),
    }
    return {
        "module": 2,
        "title": "Foundations of Generative Models",
        "device": "cpu",
        "cache_dir": settings.module2_cache_dir,
        "local_files_only": settings.module2_local_files_only,
        "max_new_tokens": settings.module2_max_new_tokens,
        "language_notice": "Local demo models (distilgpt2, bert-base-uncased, t5-small) are English-focused.",
        "dependencies": deps,
        "ready_for_inference": deps["torch"] and deps["transformers"],
        "models": get_configured_models(),
    }


def _require_ml_deps(model_label: str, extra: tuple[str, ...] = ()) -> None:
    missing = [pkg for pkg in ("torch", "transformers", *extra) if not _has_package(pkg)]
    if missing:
        raise ModelUnavailableError(
            f"Cannot load {model_label}: missing Python package(s): {', '.join(missing)}. "
            f"Install them with `pip install {' '.join(missing)}` (or `pip install -r backend/requirements.txt`)."
        )


def _format_load_error(model_id: str, exc: Exception) -> ModelUnavailableError:
    return ModelUnavailableError(
        f"Failed to load CPU model '{model_id}' from cache '{settings.module2_cache_dir}': {exc}. "
        "Ensure model files are downloaded/cached locally or network access is available, "
        "and verify disk space and permissions."
    )


@lru_cache(maxsize=1)
def load_gpt_model():
    model_id = settings.module2_gpt_model
    _require_ml_deps(model_id)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            cache_dir=settings.module2_cache_dir,
            local_files_only=settings.module2_local_files_only,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            cache_dir=settings.module2_cache_dir,
            local_files_only=settings.module2_local_files_only,
        )
        model.to("cpu")
        model.eval()
        return tokenizer, model
    except ModelUnavailableError:
        raise
    except Exception as exc:
        raise _format_load_error(model_id, exc) from exc


@lru_cache(maxsize=1)
def load_bert_model():
    model_id = settings.module2_bert_model
    _require_ml_deps(model_id)
    try:
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            cache_dir=settings.module2_cache_dir,
            local_files_only=settings.module2_local_files_only,
        )
        model = AutoModelForMaskedLM.from_pretrained(
            model_id,
            cache_dir=settings.module2_cache_dir,
            local_files_only=settings.module2_local_files_only,
        )
        model.to("cpu")
        model.eval()
        return tokenizer, model
    except ModelUnavailableError:
        raise
    except Exception as exc:
        raise _format_load_error(model_id, exc) from exc


@lru_cache(maxsize=1)
def load_t5_model():
    model_id = settings.module2_t5_model
    _require_ml_deps(model_id, extra=("sentencepiece",))
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            cache_dir=settings.module2_cache_dir,
            local_files_only=settings.module2_local_files_only,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id,
            cache_dir=settings.module2_cache_dir,
            local_files_only=settings.module2_local_files_only,
        )
        model.to("cpu")
        model.eval()
        return tokenizer, model
    except ModelUnavailableError:
        raise
    except Exception as exc:
        raise _format_load_error(model_id, exc) from exc
