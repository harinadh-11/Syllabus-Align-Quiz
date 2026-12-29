from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..config import settings


class ModelUnavailableError(RuntimeError):
    """Raised when a local CPU model or required Python dependency is unavailable."""


# Tracks the most recent load failure per model key so /status reflects real usability.
_last_load_errors: dict[str, str] = {}

_WEIGHT_FILENAMES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)

_TOKENIZER_FILENAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "vocab.txt",
    "spiece.model",
    "merges.txt",
)


def clear_model_caches() -> None:
    """Clear in-process model caches and recorded load errors (useful for tests/retry)."""
    load_gpt_model.cache_clear()
    load_bert_model.cache_clear()
    load_t5_model.cache_clear()
    _last_load_errors.clear()


def _has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _snapshot_has_valid_weights(snapshot: Path) -> bool:
    for name in _WEIGHT_FILENAMES:
        candidate = snapshot / name
        if not candidate.exists():
            continue
        if name.endswith(".index.json"):
            if candidate.stat().st_size > 0:
                return True
        elif candidate.stat().st_size > 0:
            return True
    # Also allow sharded safetensors/bin files directly present in snapshot.
    for pattern in ("model-*.safetensors", "pytorch_model-*.bin"):
        for shard in snapshot.glob(pattern):
            if shard.stat().st_size > 0:
                return True
    return False


def inspect_model_cache(model_id: str, cache_dir: str | None = None) -> dict[str, Any]:
    """Verify whether a Hugging Face cache entry actually has usable config, weights, and tokenizer."""
    cache_root = Path(cache_dir or settings.module2_cache_dir)
    if not cache_root.exists():
        return {"status": "not_cached", "cached": False, "detail": "Cache directory does not exist."}

    slug = "models--" + model_id.replace("/", "--")
    model_dir = cache_root / slug
    if not model_dir.exists():
        return {"status": "not_cached", "cached": False, "detail": "Model is not present in local cache."}

    snapshots_dir = model_dir / "snapshots"
    if not snapshots_dir.exists():
        return {
            "status": "incomplete",
            "cached": False,
            "detail": f"Cache folder exists for '{model_id}', but no snapshots directory was found.",
        }

    snapshots = [p for p in snapshots_dir.iterdir() if p.is_dir()]
    if not snapshots:
        return {
            "status": "incomplete",
            "cached": False,
            "detail": f"Cache folder exists for '{model_id}', but no snapshot files were downloaded.",
        }

    for snap in snapshots:
        has_config = (snap / "config.json").exists() and (snap / "config.json").stat().st_size > 0
        has_weights = _snapshot_has_valid_weights(snap)
        has_tokenizer = any(
            (snap / tok).exists() and (snap / tok).stat().st_size > 0 for tok in _TOKENIZER_FILENAMES
        )
        if has_config and has_weights and has_tokenizer:
            return {
                "status": "cached",
                "cached": True,
                "detail": "Snapshot contains config, weights, and tokenizer files.",
            }

    return {
        "status": "incomplete",
        "cached": False,
        "detail": (
            f"Incomplete cache for '{model_id}': missing config.json, non-empty weight file "
            "(model.safetensors / pytorch_model.bin), or tokenizer files."
        ),
    }


def _model_extra_deps(key: str) -> tuple[str, ...]:
    return ("sentencepiece",) if key == "t5" else ()


def _model_status_entry(
    key: str,
    model_id: str,
    family: str,
    task: str,
    deps: dict[str, bool],
) -> dict[str, Any]:
    cache_info = inspect_model_cache(model_id)
    required = ("torch", "transformers", *_model_extra_deps(key))
    missing_deps = [pkg for pkg in required if not deps.get(pkg, False)]
    load_error = _last_load_errors.get(key)

    if missing_deps:
        status = "missing_deps"
        ready = False
        detail = f"Missing Python package(s): {', '.join(missing_deps)}."
    elif load_error:
        status = "load_failed"
        ready = False
        detail = load_error
    elif cache_info["cached"]:
        status = "ready"
        ready = True
        detail = cache_info["detail"]
    elif cache_info["status"] == "incomplete":
        status = "incomplete"
        ready = False
        detail = cache_info["detail"]
    elif settings.module2_local_files_only:
        status = "not_cached"
        ready = False
        detail = "Not cached locally and MODULE2_LOCAL_FILES_ONLY=true."
    else:
        status = "not_cached"
        ready = False
        detail = "Not cached locally yet; will download on first inference if network is available."

    return {
        "id": model_id,
        "family": family,
        "task": task,
        "language_scope": "English-focused",
        "device": "cpu",
        "cached": cache_info["cached"],
        "cache_status": cache_info["status"],
        "dependencies_ok": len(missing_deps) == 0,
        "missing_dependencies": missing_deps,
        "ready": ready,
        "status": status,
        "detail": detail,
        "error": load_error,
    }


def get_configured_models(deps: dict[str, bool] | None = None) -> dict[str, dict[str, Any]]:
    if deps is None:
        deps = {
            "torch": _has_package("torch"),
            "transformers": _has_package("transformers"),
            "numpy": _has_package("numpy"),
            "sentencepiece": _has_package("sentencepiece"),
        }
    return {
        "gpt": _model_status_entry(
            "gpt",
            settings.module2_gpt_model,
            "decoder-only",
            "Next-token prediction & autoregressive generation",
            deps,
        ),
        "bert": _model_status_entry(
            "bert",
            settings.module2_bert_model,
            "encoder-only",
            "Masked token prediction (bidirectional context)",
            deps,
        ),
        "t5": _model_status_entry(
            "t5",
            settings.module2_t5_model,
            "encoder-decoder",
            "Text-to-text generation (e.g. summarize, translate, question)",
            deps,
        ),
    }


def get_runtime_status() -> dict[str, Any]:
    deps = {
        "torch": _has_package("torch"),
        "transformers": _has_package("transformers"),
        "numpy": _has_package("numpy"),
        "sentencepiece": _has_package("sentencepiece"),
    }
    models = get_configured_models(deps)
    return {
        "module": 2,
        "title": "Foundations of Generative Models",
        "device": "cpu",
        "cache_dir": settings.module2_cache_dir,
        "local_files_only": settings.module2_local_files_only,
        "max_new_tokens": settings.module2_max_new_tokens,
        "language_notice": "Local demo models (distilgpt2, bert-base-uncased, t5-small) are English-focused.",
        "dependencies": deps,
        "ready_for_inference": any(info["ready"] for info in models.values()),
        "models": models,
    }


def _require_ml_deps(model_label: str, extra: tuple[str, ...] = ()) -> None:
    missing = [pkg for pkg in ("torch", "transformers", *extra) if not _has_package(pkg)]
    if missing:
        raise ModelUnavailableError(
            f"Cannot load {model_label}: missing Python package(s): {', '.join(missing)}. "
            f"Install them with `pip install {' '.join(missing)}` inside the project virtual environment."
        )


def _assert_no_meta_tensors(model: Any, model_id: str) -> None:
    meta_names: list[str] = []
    if hasattr(model, "named_parameters"):
        for name, param in model.named_parameters():
            if getattr(getattr(param, "device", None), "type", None) == "meta":
                meta_names.append(name)
    if hasattr(model, "named_buffers"):
        for name, buf in model.named_buffers():
            if getattr(getattr(buf, "device", None), "type", None) == "meta":
                meta_names.append(name)
    if meta_names:
        sample = ", ".join(meta_names[:5])
        raise ModelUnavailableError(
            f"Model '{model_id}' loaded with uninitialized meta tensor(s) ({sample}). "
            "The cached weights may be incomplete or incompatible with this transformers/torch version. "
            f"Remove only '{settings.module2_cache_dir}/models--{model_id.replace('/', '--')}' and re-download."
        )


def _finalize_cpu_model(model: Any, model_id: str) -> Any:
    _assert_no_meta_tensors(model, model_id)
    # Only move parameters if any tensor is not already on CPU (avoid .to() on meta tensors).
    if hasattr(model, "parameters"):
        needs_move = any(
            getattr(getattr(p, "device", None), "type", "cpu") != "cpu"
            for p in model.parameters()
        )
        if needs_move:
            model.to("cpu")
    model.eval()
    return model


def _format_load_error(model_id: str, exc: Exception) -> ModelUnavailableError:
    msg = str(exc)
    if "meta tensor" in msg.lower():
        return ModelUnavailableError(
            f"Failed to load CPU model '{model_id}' from cache '{settings.module2_cache_dir}': "
            "weights remained on the PyTorch 'meta' device (no data copied). "
            "Ensure the loader uses `low_cpu_mem_usage=False`, verify torch/transformers compatibility, "
            f"or re-download only 'models--{model_id.replace('/', '--')}'. Original error: {msg}"
        )
    return ModelUnavailableError(
        f"Failed to load CPU model '{model_id}' from cache '{settings.module2_cache_dir}': {msg}. "
        "Ensure model files are complete and cached locally (or network access is available), "
        "and verify disk space and permissions."
    )


def _load_model_pair(key: str, model_id: str, auto_model_cls_name: str, extra_deps: tuple[str, ...] = ()):
    _require_ml_deps(model_id, extra=extra_deps)
    cache_info = inspect_model_cache(model_id)
    if cache_info["status"] == "incomplete" and settings.module2_local_files_only:
        err = ModelUnavailableError(cache_info["detail"])
        _last_load_errors[key] = str(err)
        raise err

    try:
        import transformers

        tokenizer_cls = transformers.AutoTokenizer
        model_cls = getattr(transformers, auto_model_cls_name)

        tokenizer = tokenizer_cls.from_pretrained(
            model_id,
            cache_dir=settings.module2_cache_dir,
            local_files_only=settings.module2_local_files_only,
        )
        if key == "gpt" and tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Use low_cpu_mem_usage=False so weights are materialized directly on CPU
        # without leaving parameters on the PyTorch meta device.
        model = model_cls.from_pretrained(
            model_id,
            cache_dir=settings.module2_cache_dir,
            local_files_only=settings.module2_local_files_only,
            low_cpu_mem_usage=False,
        )
        model = _finalize_cpu_model(model, model_id)
        _last_load_errors.pop(key, None)
        return tokenizer, model
    except ModelUnavailableError as exc:
        _last_load_errors[key] = str(exc)
        raise
    except Exception as exc:
        wrapped = _format_load_error(model_id, exc)
        _last_load_errors[key] = str(wrapped)
        raise wrapped from exc


@lru_cache(maxsize=1)
def load_gpt_model():
    return _load_model_pair("gpt", settings.module2_gpt_model, "AutoModelForCausalLM")


@lru_cache(maxsize=1)
def load_bert_model():
    return _load_model_pair("bert", settings.module2_bert_model, "AutoModelForMaskedLM")


@lru_cache(maxsize=1)
def load_t5_model():
    return _load_model_pair(
        "t5",
        settings.module2_t5_model,
        "AutoModelForSeq2SeqLM",
        extra_deps=("sentencepiece",),
    )
