"""FastAPI service: POST /ask -> grounded, cited answer over the indexed 10-K(s).

The pipeline (index load + models) is created once at startup and reused across requests.
"""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.pipeline import RAGPipeline

INDEX_DIR = os.getenv("INDEX_DIR", "data/index")
app = FastAPI(title="SEC 10-K RAG Analyst", version="0.1.0")
_pipe: RAGPipeline | None = None


def _get_pipe() -> RAGPipeline:
    global _pipe
    if _pipe is None:
        try:
            _pipe = RAGPipeline(INDEX_DIR)
        except Exception as e:  # index not built yet
            raise HTTPException(503, f"index not ready at {INDEX_DIR}: {e}")
    return _pipe


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    top_k: int = Field(5, ge=1, le=20)
    rerank: bool = True


@app.get("/health")
def health():
    return {"status": "ok", "index_dir": INDEX_DIR, "loaded": _pipe is not None}


@app.post("/ask")
def ask(req: AskRequest):
    pipe = _get_pipe()
    pipe.top_k, pipe.rerank = req.top_k, req.rerank
    return pipe.ask(req.question)
