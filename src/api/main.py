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

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import BASE_DIR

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


class ChatReq(BaseModel):
    query: str
    mode: str = "explain"
    level: int = 1
    history: list = Field(default_factory=list)


@app.get("/api/health")
def health():
    return {"status": "ok", "collection": getattr(getattr(retriever, "col", None), "count", lambda: None)() if retriever else None}


@app.post("/api/search")
def search(req: SearchReq):
    if retriever is None:
        return {"error": "retriever not ready"}
    return {"chunks": retriever.search(req.query, top_k=req.top_k)}


@app.post("/api/chat")
def chat(req: ChatReq):
    if generator is None:
        return {"error": "generator not ready"}
    return generator.answer(req.query, mode="explain", history=req.history)


@app.post("/api/chat/guided")
def chat_guided(req: ChatReq):
    if generator is None:
        return {"error": "generator not ready"}
    return generator.answer(req.query, mode="guided", level=req.level, history=req.history)


@app.post("/api/chat/stream")
def chat_stream(req: ChatReq):
    def gen():
        if generator is None:
            yield "data: {\"error\": \"generator not ready\"}\n\n"
            return
        result = generator.answer(req.query, mode=req.mode, level=req.level, history=req.history)
        for ch in result["answer"]:
            yield "data: " + json.dumps({"delta": ch}, ensure_ascii=False) + "\n\n"
        yield "data: " + json.dumps(
            {"done": True, "citations": result["citations"], "verification": result["verification"]},
            ensure_ascii=False,
        ) + "\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


# 前端静态页
APP_DIR = BASE_DIR / "app"
if APP_DIR.exists():
    app.mount("/", StaticFiles(directory=str(APP_DIR), html=True), name="app")
