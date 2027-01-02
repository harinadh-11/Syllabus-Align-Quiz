from math import log2, sqrt
from time import perf_counter
import numpy as np
from .search import rank
from .dense import embed


def metrics(ids, relevant, k):
    hits = [i for i, key in enumerate(ids[:k], 1) if key in relevant]
    ideal = sum(1/log2(i+1) for i in range(1, min(len(relevant), k)+1))
    return {"hit": float(bool(hits)), "mrr": 1/hits[0] if hits else 0,
            "recall": len(hits)/len(relevant),
            "ndcg": sum(1/log2(i+1) for i in hits)/ideal if ideal else 0}


def evaluate(rows, cases, k):
    results = []
    for mode in ["tfidf", "bm25", "dense", "hybrid"]:
        values = []
        for question, labels in cases.items():
            start = perf_counter()
            found = rank(rows, question, mode, k)
            values.append(dict(metrics([r["_id"] for r in found], set(labels), k),
                               ms=1000*(perf_counter()-start)))
        results.append(dict(mode=mode, **{key: float(np.mean([v[key] for v in values])) for key in values[0]}))
    return results


def benchmark(rows, queries, k):
    import faiss
    x = embed([r["text"] for r in rows])
    q = embed(queries, "query")
    k = min(k, len(rows))
    d = x.shape[1]
    truth = np.argsort(-(q @ x.T), axis=1)[:, :k]
    n = max(1, int(sqrt(len(rows))))
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, n, faiss.METRIC_INNER_PRODUCT)
    ivf.train(x)
    graph = faiss.IndexHNSWFlat(d, 16, faiss.METRIC_INNER_PRODUCT)
    results = []
    for mode, index, levels in [("IVF", ivf, sorted({1,n})), ("HNSW", graph, [16,64])]:
        index.add(x)
        for level in levels:
            if mode == "IVF":
                index.nprobe = level
            else:
                graph.hnsw.efSearch = level
            start = perf_counter()
            _, ids = index.search(q, k)
            elapsed = 1000*(perf_counter()-start)/len(q)
            recall = np.mean([len(set(a)&set(b))/k for a,b in zip(ids, truth)])
            results.append(dict(mode=f"{mode} {level}", recall=float(recall), ms=elapsed))
    return results
