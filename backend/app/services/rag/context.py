from .search import rank
from .dense import encoder


def gather(rows, request):
    evidence, missing = {}, []
    budget = 3000
    for topic in dict.fromkeys(t.strip() for t in request.query.splitlines() if t.strip()):
        found = []
        for row in rank(rows, topic, request.mode, request.k):
            key = row["_id"]
            if key not in evidence:
                cost = len(encoder().tokenizer.encode(row["text"]))
                if cost > budget:
                    continue
                budget -= cost
                evidence[key] = dict(row, topics=[])
            evidence[key]["topics"].append(topic)
            found.append(key)
            if len(found) == 2:
                break
        if not found:
            missing.append(topic)
    return list(evidence.values()), missing
