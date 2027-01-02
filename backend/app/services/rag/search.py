from .sparse import sparse
from .vectors import nearest


def rank(rows, query, mode, k):
    if not rows:
        return []
    scores = {}
    for method in (["dense", "bm25"] if mode == "hybrid" else [mode]):
        if method == "dense":
            values = nearest(query, list({r["version"] for r in rows}), min(len(rows), k * 4))
            values = {key: v for key, v in values.items() if v >= .75}
        else:
            raw = sparse([r["text"] for r in rows], query, method)
            values = {r["_id"]: float(v) for r, v in zip(rows, raw) if v > 0}
        for i, key in enumerate(sorted(values, key=values.get, reverse=True)):
            scores[key] = scores.get(key, 0) + (1 / (61 + i) if mode == "hybrid" else values[key])
    return sorted([dict(r, score=scores[r["_id"]]) for r in rows if r["_id"] in scores],
                  key=lambda r: -r["score"])[:k]
