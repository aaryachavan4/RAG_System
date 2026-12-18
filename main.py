"""FastAPI backend for the RAG system.

Run:   uvicorn main:app --reload
Docs:  http://127.0.0.1:8000/docs
"""

import logging
import os
import tempfile
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

import config
import db
import llm
import pipeline
from cache import AnswerCache

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
cache: AnswerCache | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global cache
    db.init_schema()
    cache = AnswerCache()
    yield


app = FastAPI(title="RAG System", description="Ask questions about your PDFs", lifespan=lifespan)


class Query(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000, examples=["What is the main topic of the document?"])


class Source(BaseModel):
    source: str
    chunk_no: int
    similarity: float
    preview: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    cached: bool
    provider: str


@app.get("/health")
def health():
    return {"status": "ok", "llm_provider": config.LLM_PROVIDER, "cache": bool(cache and cache.enabled)}


@app.get("/documents")
def documents():
    return db.list_documents()


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    """Upload a PDF: extract -> chunk -> embed -> store in pgvector."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(await file.read())
        path = tmp.name
    try:
        n = pipeline.ingest_pdf(path, source_name=file.filename)
    except ValueError as e:
        raise HTTPException(422, str(e))
    finally:
        os.unlink(path)
    if cache:
        cache.invalidate()
    return {"source": file.filename, "chunks_stored": n}


@app.post("/user_query", response_model=QueryResponse)
def query(q: Query):
    """Embed the question, retrieve the closest chunks, and answer only from them."""
    hit = cache.get(q.prompt) if cache else None
    if hit:
        db.log_prompt(q.prompt, hit["answer"], cached=True)
        return {**hit, "cached": True}

    chunks = db.search(pipeline.embed_one(q.prompt), k=config.TOP_K)
    try:
        answer = llm.answer(q.prompt, chunks)
    except Exception as e:
        logging.exception("LLM call failed")
        raise HTTPException(502, f"LLM error: {e}")

    result = {
        "answer": answer,
        "sources": [
            {"source": c["source"], "chunk_no": c["chunk_no"], "similarity": c["similarity"],
             "preview": c["text"][:200]}
            for c in chunks
        ],
        "provider": config.LLM_PROVIDER,
    }
    if cache and answer != llm.NO_ANSWER:
        cache.set(q.prompt, result)
    db.log_prompt(q.prompt, answer, cached=False)
    return {**result, "cached": False}
