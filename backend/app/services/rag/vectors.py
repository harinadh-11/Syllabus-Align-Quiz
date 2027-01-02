from functools import lru_cache
from ...config import settings
from .dense import embed


@lru_cache(maxsize=1)
def collection():
    import chromadb
    return chromadb.PersistentClient(path=settings.chroma_dir).get_or_create_collection(
        "lesson_chunks", configuration={"hnsw": {"space": "cosine"}})


def store(rows):
    collection().upsert(ids=[r["_id"] for r in rows],
                        embeddings=embed([r["text"] for r in rows]).tolist(),
                        metadatas=[{"version": r["version"]} for r in rows])


def nearest(query, versions, k):
    result = collection().query(query_embeddings=embed([query], "query").tolist(),
                                where={"version": {"$in": versions}}, n_results=k)
    return dict(zip(result["ids"][0], [1 - d for d in result["distances"][0]]))
