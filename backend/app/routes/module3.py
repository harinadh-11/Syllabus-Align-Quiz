from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from ..services.rag.index import build, current, worker
from ..services.rag.search import rank

router = APIRouter(prefix="/api/module3", tags=["Module III"])


class Index(BaseModel):
    size: int = Field(256, ge=32, le=480)
    overlap: int = Field(40, ge=0)
    grade: str = ""
    subject: str = ""
    chapter: str = ""


@router.post("/index/{mid}")
async def index(mid: str, p: Index):
    if p.overlap > p.size // 2:
        raise HTTPException(422, "Overlap cannot exceed half the window")
    return await build(mid, p.size, p.overlap, p.model_dump(exclude={"size", "overlap"}))


class Search(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    ids: list[str] = Field(min_length=1)
    query: str = Field(min_length=1, max_length=500)
    mode: Literal["dense", "hybrid", "bm25", "tfidf"] = "hybrid"
    k: int = Field(5, ge=1, le=15)


@router.post("/search")
async def search(p: Search):
    return await worker(rank, await current(p.ids), p.query, p.mode, p.k)


from ..services.rag.context import gather
from ..services.rag.generate import Evidence, generate


class Plan(Search):
    grade: str = ""
    subject: str = ""
    chapter: str = ""
    minutes: int = Field(45, ge=5, le=180)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    count: int = Field(5, ge=1, le=15)
    kind: Literal["MCQ", "True/False", "Short answer", "Fill in the blank"] = "MCQ"


class Step(Evidence):
    activity: str
    minutes: int = Field(gt=0)
    instruction: str


class Lesson(BaseModel):
    objectives: list[str]
    prerequisites: str
    items: list[Step]
    assessment: str
    homework: str


@router.post("/create/lesson")
async def lesson(p: Plan):
    rows, missing = await worker(gather, await current(p.ids), p)
    task = f"Lesson with introduction, teaching and practice totaling {p.minutes} minutes for grade {p.grade}, {p.subject}, {p.chapter}."
    output = await generate(Lesson, task, rows)
    if sum(item["minutes"] for item in output["items"]) != p.minutes:
        raise HTTPException(502, "Lesson duration mismatch. Retry.")
    return dict(output=output, sources=rows, missing=missing)
