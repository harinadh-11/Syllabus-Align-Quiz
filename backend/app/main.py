from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes.materials import router as materials_router
from .routes.tools import router as tools_router

app = FastAPI(title="Syllabus Align Quiz — Module 1", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(materials_router); app.include_router(tools_router)
@app.get("/api/health")
def health(): return {"status":"ok", "module":1}
