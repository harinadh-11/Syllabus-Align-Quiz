from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes.materials import router as materials_router
from .routes.tools import router as tools_router
from .routes.module2 import router as module2_router

app = FastAPI(title="Syllabus Align Quiz — Modules 1-3", version="0.3.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(materials_router); app.include_router(tools_router); app.include_router(module2_router)
@app.get("/api/health")
def health(): return {"status":"ok", "module":1}

from .routes.module3 import router as module3_router
app.include_router(module3_router)
