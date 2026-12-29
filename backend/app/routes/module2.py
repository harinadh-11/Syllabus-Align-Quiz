from fastapi import APIRouter, HTTPException

from ..schemas.module2 import (
    ArchitectureDemoRequest,
    AttentionDemoRequest,
    DecodeCompareRequest,
    GenerateStepRequest,
    NextTokenRequest,
)
from ..services.architectures import get_architecture_comparison, run_architecture_demo
from ..services.attention import compute_attention_demo
from ..services.generation import (
    compare_decoding_strategies,
    generate_single_step,
    get_next_token_distribution,
)
from ..services.model_runtime import ModelUnavailableError, get_runtime_status

router = APIRouter(prefix="/api/module2", tags=["module2"])


@router.get("/status")
def module2_status():
    return get_runtime_status()


@router.post("/next-token")
def next_token(payload: NextTokenRequest):
    try:
        return get_next_token_distribution(
            prompt=payload.prompt,
            top_k=payload.top_k,
            temperature=payload.temperature,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/generate/step")
def generate_step(payload: GenerateStepRequest):
    try:
        return generate_single_step(
            prompt=payload.prompt,
            strategy=payload.strategy,
            temperature=payload.temperature,
            top_k=payload.top_k,
            top_p=payload.top_p,
            seed=payload.seed,
            top_n_candidates=payload.top_n_candidates,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/decode/compare")
def decode_compare(payload: DecodeCompareRequest):
    try:
        cfg_dicts = [c.model_dump() for c in payload.configs] if payload.configs else None
        return compare_decoding_strategies(
            prompt=payload.prompt,
            max_new_tokens=payload.max_new_tokens,
            seed=payload.seed,
            configs=cfg_dicts,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/attention/demo")
def attention_demo(payload: AttentionDemoRequest):
    try:
        return compute_attention_demo(
            payload.text,
            num_heads=payload.num_heads,
            causal_mask=payload.causal_mask,
            d_model=payload.d_model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/architectures")
def architectures():
    return get_architecture_comparison()


@router.post("/architectures/demo")
def architecture_demo(payload: ArchitectureDemoRequest):
    try:
        return run_architecture_demo(
            payload.family,
            payload.text,
            max_new_tokens=payload.max_new_tokens,
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
