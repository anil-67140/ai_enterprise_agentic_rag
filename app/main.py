import re
import sqlite3
import threading
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel, Field

from app.config import settings
from app.graph import build_graph

app = FastAPI(title="Local Agentic RAG")
lock = threading.Lock()  # embedded Qdrant and SQLite: one request at a time
INJECTION = re.compile(r"ignore (all |your )?(previous |prior )?instructions|system prompt|developer mode", re.IGNORECASE)


class Query(BaseModel):
    q: str = Field(min_length=1, max_length=2000)
    thread_id: str = "default"


@lru_cache
def agent():
    Path(settings.storage).mkdir(exist_ok=True)
    db = sqlite3.connect(f"{settings.storage}/memory.db", check_same_thread=False)
    return build_graph(SqliteSaver(db))


@app.get("/health")
def health():
    return {"status": "ok", "model": settings.llm_model}


@app.post("/query")
def query(body: Query):
    if INJECTION.search(body.q):  # basic filter only, not real security
        return {"answer": "That request was blocked.", "sources": [], "steps": ["Blocked"], "seconds": 0}
    start = time.perf_counter()
    try:
        with lock:
            out = agent().invoke({"question": body.q}, {"configurable": {"thread_id": body.thread_id}})
    except Exception as e:
        raise HTTPException(503, f"{type(e).__name__}: {e}") from e
    return {"answer": out["answer"], "sources": out["docs"], "steps": out["steps"],
            "seconds": round(time.perf_counter() - start, 1)}
