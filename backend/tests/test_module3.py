from types import SimpleNamespace
import json
import pytest
import numpy as np
from fastapi.testclient import TestClient
from mongomock_motor import AsyncMongoMockClient
from app.main import app
from app.routes import materials, module3
from app.services.rag import context, vectors, index, evaluation, generate
from app.services.rag.documents import windows, sections
from app.services.rag.sparse import sparse


class Tokenizer:
    def __call__(self, text, **kwargs):
        return {"offset_mapping": [(i, i+1) for i in range(len(text))]}

    def encode(self, text):
        return list(text)


def test_windows():
    doc = dict(original_text="abc def", edited_text="abc def", segments=[
        dict(location="Page 1", text="abc"), dict(location="Page 2", text="def")])
    chunks = list(windows(doc, Tokenizer(), 5, 3))
    assert chunks[0]["location"] == "Page 1 through Page 2"
    assert chunks[0]["text"][-3:] == chunks[1]["text"][:3]
    doc["edited_text"] = "new text"
    assert list(sections(doc)) == [("Edited text", "new text")]


@pytest.mark.parametrize("mode", ["bm25", "tfidf"])
def test_sparse(mode):
    assert sparse(["green", "\u0c28\u0c40\u0c30\u0c41"], "\u0c28\u0c40\u0c30\u0c41", mode).argmax() == 1
    assert sparse(["water"], "water", mode)[0] > 0


def test_metrics():
    values = evaluation.metrics(["x", "y"], {"y", "z"}, 2)
    assert values == pytest.approx(dict(hit=1, mrr=.5, recall=.5, ndcg=.3868528))
    assert evaluation.metrics([], {"x"}, 3)["hit"] == 0


def test_workflow(monkeypatch):
    db = AsyncMongoMockClient().classroom
    for m in [materials, index]:
        for name in ["materials", "extracted_contents"]:
            monkeypatch.setattr(m, name, db[name])
    for m in [index, module3]:
        monkeypatch.setattr(m, "db", db)
    for m in [index, context]:
        monkeypatch.setattr(m, "encoder", lambda: SimpleNamespace(tokenizer=Tokenizer()))
    retired = []
    monkeypatch.setattr(index, "store", lambda rows: None)
    monkeypatch.setattr(index, "collection", lambda: SimpleNamespace(delete=lambda where: retired.append(where)))
    answer = dict(question="What do leaves capture?", answer="Light", explanation="Plants need light.",
                  source=1, quote="capture light", choices=[])
    async def fake_post(*args, **kwargs):
        body = json.dumps({"items": [answer]})
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"message": {"content": body}})
    monkeypatch.setattr(generate.httpx.AsyncClient, "post", fake_post)
    with TestClient(app) as c:
        mid = c.post("/api/materials/text", json={"text": "Leaves capture light."}).json()["id"]
        path = "/api/module3/"
        assert c.post(path+"index/"+mid, json={}).status_code == 200
        req = dict(ids=[mid], query="leaves", mode="bm25", count=1, kind="Short answer")
        assert c.post(path+"search", json=req).json()[0]["text"] == "Leaves capture light."
        assert c.post(path+"create/quiz", json=req).status_code == 200
        answer["quote"] = "invented evidence"
        assert c.post(path+"create/quiz", json=req).status_code == 502
        assert c.put(f"/api/materials/{mid}/text", json={"text":"new content","language":"en"}).status_code == 200
        assert retired and c.post(path+"search", json=req).status_code == 409


def test_indexes(monkeypatch):
    monkeypatch.setattr(evaluation, "embed", lambda texts, *args: np.eye(4, dtype="float32")[:len(texts)])
    results = evaluation.benchmark([{"text":str(i)} for i in range(4)], ["0"], 1)
    assert all(r["recall"] == 1 for r in results)
