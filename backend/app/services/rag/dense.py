from functools import lru_cache
from ...config import settings


@lru_cache(maxsize=1)
def encoder():
    from fastapi import HTTPException
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(settings.embedding_model, device="cpu", cache_folder="model_cache")
    except Exception as exc:
        raise HTTPException(503, "Cannot load the embedding model. Check dependencies and model cache.") from exc


def embed(texts, prefix="passage"):
    return encoder().encode([f"{prefix}: {t}" for t in texts], normalize_embeddings=True,
                            batch_size=16, show_progress_bar=False)
