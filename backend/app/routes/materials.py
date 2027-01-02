from ..services.rag.index import retire
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from ..database.mongo import materials, extracted_contents, extraction_jobs
from ..schemas.material import TextMaterialIn, TextEditIn
from ..services.extraction import validate_upload, extract_file
from ..services.language import detect_language
from ..config import settings

router = APIRouter(prefix="/api/materials", tags=["materials"])

async def run_extraction(material_id: str, file_path: str):
    await extraction_jobs.update_one({"material_id": material_id}, {"$set": {"status": "processing", "updated_at": datetime.now(timezone.utc)}})
    try:
        sources = []
        text = extract_file(Path(file_path), sources)
        if not text.strip(): raise ValueError("No readable text found")
        await extracted_contents.replace_one({"material_id": material_id}, {"material_id": material_id, "segments": sources, "original_text": text, "edited_text": text, "language": detect_language(text)}, upsert=True)
        await extraction_jobs.update_one({"material_id": material_id}, {"$set": {"status": "done", "error": None, "updated_at": datetime.now(timezone.utc)}})
        await materials.update_one({"id": material_id}, {"$set": {"status": "done"}})
    except Exception as exc:
        await extraction_jobs.update_one({"material_id": material_id}, {"$set": {"status": "failed", "error": str(exc), "updated_at": datetime.now(timezone.utc)}})
        await materials.update_one({"id": material_id}, {"$set": {"status": "failed"}})

@router.post("/upload", status_code=202)
async def upload(background: BackgroundTasks, file: UploadFile = File(...)):
    content = await file.read()
    path = Path(settings.upload_dir); path.mkdir(parents=True, exist_ok=True)
    material_id = str(uuid4()); safe_name = Path(file.filename or "upload").name
    target = path / f"{material_id}_{safe_name}"
    target.write_bytes(content)
    try: validate_upload(target, len(content))
    except Exception as exc:
        target.unlink(missing_ok=True); raise HTTPException(400, str(exc))
    now = datetime.now(timezone.utc)
    await materials.insert_one({"id": material_id, "filename": safe_name, "file_path": str(target), "file_type": target.suffix.lower(), "status": "pending", "created_at": now})
    await extraction_jobs.insert_one({"material_id": material_id, "status": "pending", "error": None, "attempts": 0, "updated_at": now})
    background.add_task(run_extraction, material_id, str(target))
    return {"id": material_id, "status": "pending"}

@router.post("/text")
async def add_text(payload: TextMaterialIn):
    mid = str(uuid4()); lang = detect_language(payload.text) if payload.language == "auto" else payload.language
    now = datetime.now(timezone.utc)
    await materials.insert_one({"id": mid, "filename": payload.filename, "file_type": "text", "status": "done", "created_at": now})
    await extracted_contents.insert_one({"material_id": mid, "original_text": payload.text, "edited_text": payload.text, "language": lang})
    return {"id": mid, "status": "done", "language": lang}

@router.get("")
async def list_materials():
    return [{k:v for k,v in m.items() if k != "_id" and k != "file_path"} async for m in materials.find()]

@router.get("/{material_id}")
async def get_material(material_id: str):
    m = await materials.find_one({"id": material_id}, {"_id": 0, "file_path": 0})
    if not m: raise HTTPException(404, "Material not found")
    content = await extracted_contents.find_one({"material_id": material_id}, {"_id": 0})
    job = await extraction_jobs.find_one({"material_id": material_id}, {"_id": 0})
    return {"material": m, "content": content, "job": job}

@router.get("/{material_id}/status")
async def job_status(material_id: str):
    job = await extraction_jobs.find_one({"material_id": material_id}, {"_id": 0})
    if not job: raise HTTPException(404, "Extraction job not found")
    return job

@router.post("/{material_id}/retry", status_code=202)
async def retry(material_id: str, background: BackgroundTasks):
    m = await materials.find_one({"id": material_id})
    if not m: raise HTTPException(404, "Material not found")
    if m.get("status") != "failed": raise HTTPException(409, "Only failed jobs can be retried")
    await extraction_jobs.update_one({"material_id": material_id}, {"$set": {"status": "pending", "error": None}, "$inc": {"attempts": 1}})
    await materials.update_one({"id": material_id}, {"$set": {"status": "pending"}})
    background.add_task(run_extraction, material_id, m["file_path"])
    return {"id": material_id, "status": "pending"}

@router.put("/{material_id}/text")
async def edit_text(material_id: str, payload: TextEditIn):
    result = await extracted_contents.find_one_and_update({"material_id": material_id}, {"$set": {"edited_text": payload.text, "language": payload.language}, "$unset": {"active": ""}})
    if result is None: raise HTTPException(404, "Extracted text not found")
    await retire(result.get("active"))
    return {"saved": True}

@router.delete("/{material_id}", status_code=204)
async def delete_material(material_id: str):
    m = await materials.find_one_and_delete({"id": material_id})
    if not m: raise HTTPException(404, "Material not found")
    if m.get("file_path"): Path(m["file_path"]).unlink(missing_ok=True)
    doc = await extracted_contents.find_one_and_delete({"material_id": material_id})
    if doc:
        await retire(doc.get("active"))
    await extraction_jobs.delete_many({"material_id": material_id})
