from fastapi import APIRouter, HTTPException

from ..schemas.module2 import GenerateStepRequest, NextTokenRequest
from ..services.generation import generate_single_step, get_next_token_distribution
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
