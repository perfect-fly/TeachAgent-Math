"""Loopback-only exercise application. It does not import the RAG/LLM stack."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.learning.corpus import DATA, ROOT
from src.learning.store import Practice, Problem, student_id


@lru_cache
def service():
    arm = os.getenv("TEACH_EDU_ARM")
    if arm:
        from src.education.service import StudyPractice

        return StudyPractice(
            Path(os.getenv("TEACH_EDU_DB", DATA / f"learning/education_{arm}.sqlite")), arm
        )
    return Practice(Path(os.getenv("TEACH_LOCAL_DB", DATA / "learning/local.sqlite")))


def identity(x_practice_key: str = Header(default="")):
    if len(x_practice_key) != 43:
        raise Problem("请创建本机档案", 401)
    return student_id(x_practice_key)


class Start(BaseModel):
    skip_id: str | None = Field(default=None, min_length=8, max_length=64)
    kp: str | None = Field(default=None, max_length=64)


class Action(BaseModel):
    id: str = Field(min_length=8, max_length=64)
    action: Literal["hint1", "hint2", "submit", "review", "reveal"]
    choice: Literal["A", "B", "C", "D"] | None = None


app = FastAPI(title="TeachAgent Math v3 · 本地练习", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def local_only(request: Request, call_next):
    if request.url.hostname not in ("localhost", "127.0.0.1", "::1", "testserver") or (
        request.client and request.client.host not in ("127.0.0.1", "::1", "testclient")
    ):
        return JSONResponse({"detail": "练习仅限本机访问"}, 403)
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail": "仅接受同源操作"}, 403)
    resp = await call_next(request)
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    if "/vendor/" not in request.url.path:
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.exception_handler(Problem)
async def error(request, exc):
    return JSONResponse({"detail": str(exc)}, exc.code)


@app.get("/")
def home():
    return FileResponse(ROOT / "app/practice/index.html")


@app.get("/health")
def health():
    return {"version": "teachagent-v3", "count": service().count}


@app.post("/new")
def create():
    return {"token": service().create()}


@app.post("/erase")
def erase(student: Annotated[str, Depends(identity)]):
    service().erase(student)
    return {"ok": True}


@app.get("/profile")
def profile(student: Annotated[str, Depends(identity)]):
    return service().profile(student)


@app.post("/start")
def start(body: Start, student: Annotated[str, Depends(identity)]):
    return service().start(student, body.kp, body.skip_id)


@app.post("/action")
def action(body: Action, student: Annotated[str, Depends(identity)]):
    return service().action(student, body.id, body.action, body.choice)


class Step(BaseModel):
    id: str = Field(min_length=8, max_length=64)
    value: int = Field(strict=True, ge=-9999, le=9999)


@app.post("/step")
def step(body: Step, student: Annotated[str, Depends(identity)]):
    instance = service()
    if not hasattr(instance, "check_step"):
        raise Problem("请打开教育实验单元", 404)
    return instance.check_step(student, body.id, body.value)


@app.get("/bank")
def bank(
    term: str = Query(default="", max_length=100),
    year: int | None = None,
    kp: str | None = None,
    page: int = Query(default=0, ge=0, le=20000),
):
    return service().search(term, year, kp, page)


class Lookup(BaseModel):
    qid: str = Field(max_length=48)


@app.post("/solution")
def solution(body: Lookup, student: Annotated[str, Depends(identity)]):
    return service().solution(student, body.qid)


@app.get("/graph")
def graph(term: str = Query(default="函数", max_length=64)):
    return service().graph(term.strip() or "函数")


app.mount("/assets", StaticFiles(directory=ROOT / "app/practice"), name="assets")
app.mount("/vendor", StaticFiles(directory=ROOT / "app/vendor"), name="vendor")
