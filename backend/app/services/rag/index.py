from uuid import uuid4
from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool as worker
from ...database.mongo import db, extracted_contents, materials
from .dense import encoder
from .documents import windows
from .vectors import store, collection


async def retire(version):
    if version:
        await db.document_chunks.delete_many({"version": version})
        await worker(lambda: collection().delete(where={"version": version}))


async def build(mid, size, overlap, metadata):
    doc = await extracted_contents.find_one({"material_id": mid})
    material = await materials.find_one({"id": mid})
    if not doc or not material:
        raise HTTPException(404, "Material unavailable")
    version = uuid4().hex
    parts = await worker(lambda: list(windows(doc, encoder().tokenizer, size, overlap)))
    if not parts:
        raise HTTPException(422, "No readable text")
    rows = [dict(part, _id=f"{version}-{i}", version=version, material_id=mid,
                 filename=material["filename"], language=doc["language"], **metadata)
            for i, part in enumerate(parts)]
    old = doc.get("active")
    try:
        await worker(store, rows)
        await db.document_chunks.insert_many(rows)
        result = await extracted_contents.update_one(
            {"_id": doc["_id"], "edited_text": doc["edited_text"], "language": doc["language"], "active": old},
            {"$set": {"active": version}})
        if not result.matched_count:
            raise HTTPException(409, "Content changed during indexing. Retry.")
    except Exception:
        await retire(version)
        raise
    await retire(old)
    return rows


async def current(ids):
    docs = [d async for d in extracted_contents.find({"material_id": {"$in": ids}}, {"active": 1})]
    if len(docs) != len(set(ids)) or not all(d.get("active") for d in docs):
        raise HTTPException(409, "Index all selected materials after editing.")
    return [r async for r in db.document_chunks.find({"version": {"$in": [d["active"] for d in docs]}})]
