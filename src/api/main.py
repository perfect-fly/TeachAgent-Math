"""FastAPI 服务：RAG 检索 + 讲解/引导生成 + sympy 非阻塞校验。

接口：
- GET  /api/health
- POST /api/search        {query, top_k}
- POST /api/chat          {query, history}
- POST /api/chat/guided   {query, level, history}
- POST /api/chat/stream   {query, mode, level, history}  (SSE)
"""
import json
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import BASE_DIR
from src.rag.conversation import active_context
from src.rag.answer_boundary import history_reserved, update_reserved
from src.rag.teaching_state import Observation, TeachingState, advance, messages, remember, guard

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

retriever = None
generator = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, generator
    from src.rag.retriever import Retriever
    from src.rag.generator import Generator
    from src.rag.sympy_tool import SympyTool

    logger.info("loading retriever (BGE-M3 + ChromaDB) ...")
    retriever = Retriever()
    logger.info("loading generator (DeepSeek) ...")
    generator = Generator(retriever, SympyTool())
    logger.info("ready")
    yield


app = FastAPI(title="MathRAG API", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchReq(BaseModel):
    query: str
    top_k: int = 5
    retrieval: Literal["v1", "hybrid"] = "v1"


class ChatReq(BaseModel):
    query: str
    mode: str = "explain"
    level: int = Field(default=1, ge=1, le=3)
    history: list = Field(default_factory=list)
    retrieval: Literal["v1", "hybrid"] | None = None
    teaching: Literal["v1", "stepwise"] = "v1"
    guidance: Literal["manual", "adaptive"] | None = None
    state: TeachingState | None = None
    observation: Observation | None = None


@app.get("/api/health")
def health():
    return {"status": "ok", "collection": getattr(getattr(retriever, "col", None), "count", lambda: None)() if retriever else None}


@app.post("/api/search")
def search(req: SearchReq):
    if retriever is None:
        return {"error": "retriever not ready"}
    try:
        return {"chunks": retriever.search(req.query, top_k=req.top_k, strategy=req.retrieval)}
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


def _answer(req: ChatReq, mode: str, level: int = 1):
    if mode == "guided" and (req.guidance or req.state is not None or req.observation is not None):
        policy = req.guidance or (req.state.guidance if req.state else "manual")
        try:
            state = advance(req.query, req.state, req.observation, manual=level if policy == "manual" else None)
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        history = messages(state) if req.state or (req.observation and req.observation.reset) else req.history
        if not req.state and not (req.observation and req.observation.reset):
            state.reserved = update_reserved(history_reserved(history), req.query)
            anchor = active_context(req.query, history)[2]
            if anchor:
                state.problem = anchor[:16000]
        result = generator.answer(req.query, mode=mode, level=state.level, history=history,
                                  retrieval=req.retrieval, teaching="stepwise", state=state)
        result = guard(result, state)
        if result["answer"].startswith("生成失败"):
            return dict(result, state=req.state.model_dump() if req.state else None, guidance=policy)
        return dict(result, state=remember(state, req.query, result["answer"]).model_dump(), guidance=policy)
    result = generator.answer(req.query, mode=mode, level=level, history=req.history, retrieval=req.retrieval, teaching=req.teaching)
    if mode == "guided":
        reserved = update_reserved(history_reserved(req.history), req.query)
        if reserved or level < 3:
            problem = active_context(req.query, req.history)[2] or req.query
            checked = guard(result, TeachingState(level=level, reserved=reserved, problem=problem[:16000]))
            if reserved or checked.get("guard_reason") in {"invented_turn", "named_equation", "named_result"}:
                return checked
    return result


@app.post("/api/chat")
def chat(req: ChatReq):
    if generator is None:
        return {"error": "generator not ready"}
    try:
        return _answer(req, "explain")
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/chat/guided")
def chat_guided(req: ChatReq):
    if generator is None:
        return {"error": "generator not ready"}
    try:
        return _answer(req, "guided", level=req.level)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/api/chat/stream")
def chat_stream(req: ChatReq):
    def gen():
        if generator is None:
            yield "data: {\"error\": \"generator not ready\"}\n\n"
            return
        try:
            result = _answer(req, req.mode, level=req.level)
        except HTTPException as error:
            yield "data: " + json.dumps({"error": error.detail}, ensure_ascii=False) + "\n\n"
            return
        except FileNotFoundError as error:
            yield "data: " + json.dumps({"error": str(error)}, ensure_ascii=False) + "\n\n"
            return
        for ch in result["answer"]:
            yield "data: " + json.dumps({"delta": ch}, ensure_ascii=False) + "\n\n"
        fields = ("citations", "verification", "retrieval", "retrieved_evidence_ids", "unresolved_evidence_ids",
                  "teaching", "steps", "next_question", "format_attempts", "state", "guidance", "guarded", "guard_reason")
        end = {key: result[key] for key in fields if key in result}
        yield "data: " + json.dumps({"done": True, **end}, ensure_ascii=False) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


# Keep the local practice service independent of paid text generation.
from src.api.practice import app as practice_app
app.mount("/practice", practice_app)

# 前端静态页
APP_DIR = BASE_DIR / "app"
if APP_DIR.exists():
    app.mount("/", StaticFiles(directory=str(APP_DIR), html=True), name="app")
