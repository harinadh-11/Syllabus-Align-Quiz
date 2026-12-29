from fastapi import APIRouter

from ..services.model_runtime import get_runtime_status

router = APIRouter(prefix="/api/module2", tags=["module2"])


@router.get("/status")
def module2_status():
    return get_runtime_status()
