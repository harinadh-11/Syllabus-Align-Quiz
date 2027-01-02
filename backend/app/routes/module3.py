from typing import Literal
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict
from ..services.rag.index import build, current, worker
from ..services.rag.search import rank
from ..services.rag.context import gather
from ..services.rag.generate import Evidence, generate
from ..database.mongo import db
from datetime import datetime, timezone
from ..services.rag.evaluation import evaluate, benchmark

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


class Question(Evidence):
    question: str = Field(min_length=3)
    choices: list[str]
    answer: str = Field(min_length=1)
    explanation: str = Field(min_length=1)


class Quiz(BaseModel):
    items: list[Question]


def validate_quiz(items, p):
    if len(items) != p.count or len({i["question"].strip().casefold() for i in items}) != p.count:
        raise HTTPException(502, "Incomplete or duplicate questions. Try fewer questions.")
    for item in items:
        choices = [v.strip().casefold() for v in item["choices"]]
        expected = {"MCQ": 4, "True/False": 2}.get(p.kind, 0)
        if (len(choices) != expected or len(set(choices)) != expected or "" in choices
                or (expected and item["answer"].strip().casefold() not in choices)
                or (expected == 2 and set(choices) != {"true", "false"})):
            raise HTTPException(502, "Invalid answer choices. Retry.")


@router.post("/create/quiz")
async def quiz(p: Plan):
    rows, missing = await worker(gather, await current(p.ids), p)
    task = (f"Make {p.count} unique {p.difficulty} {p.kind} questions for grade {p.grade}, "
            f"{p.subject}, {p.chapter}. Use four choices for MCQ, True and False for True/False, "
            "otherwise empty choices. Copy the correct choice as answer when choices exist.")
    output = await generate(Quiz, task, rows)
    validate_quiz(output["items"], p)
    return dict(output=output, sources=rows, missing=missing)


@router.post("/save")
async def save(draft: dict):
    if (not isinstance(draft.get("title"), str) or not isinstance(draft.get("body"), str)
            or not isinstance(draft.get("missing"), list) or not isinstance(draft.get("sources"), list)):
        raise HTTPException(422, "Invalid draft")
    await db.generations.insert_one({"draft": draft, "saved": datetime.now(timezone.utc)})
    return {"saved": True}


@router.get("/history")
async def history():
    return [r["draft"] async for r in db.generations.find().sort("saved", -1).limit(25)]


class Cases(BaseModel):
    ids: list[str] = Field(min_length=1)
    cases: dict[str, list[str]] = Field(min_length=1)
    k: int = Field(ge=1, le=15)


@router.post("/evaluate")
async def evaluate_cases(p: Cases):
    rows = await current(p.ids)
    valid = {r["_id"] for r in rows}
    if any(not labels or not set(labels) <= valid for labels in p.cases.values()):
        raise HTTPException(422, "Use current passage IDs from the selected materials.")
    return (await worker(evaluate, rows, p.cases, p.k) +
            await worker(benchmark, rows, list(p.cases), p.k))
