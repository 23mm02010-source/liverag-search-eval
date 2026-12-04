"""FastAPI app for Incremental Hybrid Search, Grounded RAG, and Automated Evals."""

from __future__ import annotations

import inspect
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.corpus import SAMPLE_DELTA_BATCH
from app.db import SessionLocal, get_db, init_db
from app.evaluator import run_full_evaluation
from app.indexer import seed_initial_corpus, sync_documents
from app.models import ChunkRecord, DocumentRecord, SyncRunLog
from app.rag import answer_with_rag
from app.retriever import run_search
from app.schemas import (
    EvalReportResponse,
    RagQueryRequest,
    RagQueryResponse,
    SearchRequest,
    SearchResponse,
    SyncDeltaRequest,
    SyncStats,
)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
REPORT_PATH = Path(__file__).resolve().parent.parent / "eval_report.json"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQL tables and seed initial changing corpus on startup."""
    init_db()
    with SessionLocal() as db:
        seed_initial_corpus(db)
    yield


_fastapi_kwargs: dict = {}
if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
    _fastapi_kwargs["telemetry"] = {"tracing": False, "metrics": False, "logs": False}

app = FastAPI(
    title="Incremental Hybrid RAG & Search Evaluation Engine",
    version="1.0.0",
    description="Hash-tracked incremental indexing, BM25 + Vector RRF + Reranking, Cited RAG, and IR/LLM Evals.",
    lifespan=lifespan,
    **_fastapi_kwargs,
)


@app.get("/")
def serve_dashboard():
    """Serve the interactive Hybrid Search & Evaluation Dashboard."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return {"message": "Hybrid RAG & Eval Engine running. Visit /docs."}
    return FileResponse(index_path)


@app.get("/health")
def health(db: Session = Depends(get_db)) -> dict:
    """Return active corpus counts, recent sync logs, and Gemini configuration status."""
    settings = get_settings()
    active_docs = db.scalar(
        select(func.count(DocumentRecord.id)).where(DocumentRecord.is_active.is_(True))
    ) or 0
    total_chunks = db.scalar(
        select(func.count(ChunkRecord.id))
        .join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)
        .where(DocumentRecord.is_active.is_(True))
    ) or 0
    sync_runs = db.scalar(select(func.count(SyncRunLog.id))) or 0
    return {
        "status": "ok",
        "gemini_configured": settings.has_gemini_key,
        "active_docs": int(active_docs),
        "total_chunks": int(total_chunks),
        "sync_runs": int(sync_runs),
    }


@app.post("/index/sync", response_model=SyncStats)
def sync_index(payload: SyncDeltaRequest, db: Session = Depends(get_db)) -> SyncStats:
    """Incrementally sync incoming documents via SHA-256 content diffing."""
    return sync_documents(db, payload.documents, deactivate_missing=payload.deactivate_missing)


@app.post("/index/sync-demo-delta", response_model=SyncStats)
def sync_demo_delta(db: Session = Depends(get_db)) -> SyncStats:
    """Simulate a real-world corpus update: 1 unchanged skipped, 1 edited, 1 new doc inserted."""
    return sync_documents(db, SAMPLE_DELTA_BATCH, deactivate_missing=False)


@app.post("/search", response_model=SearchResponse)
def search(payload: SearchRequest, db: Session = Depends(get_db)) -> SearchResponse:
    """Compare bm25, vector, hybrid_rrf, and hybrid_reranked retrieval strategies."""
    return run_search(db, payload)


@app.post("/rag/query", response_model=RagQueryResponse)
def rag_query(payload: RagQueryRequest, db: Session = Depends(get_db)) -> RagQueryResponse:
    """Execute hybrid retrieval + strict citation-grounded RAG synthesis."""
    return answer_with_rag(db, payload)


@app.post("/eval/run", response_model=EvalReportResponse)
def run_eval(db: Session = Depends(get_db)) -> EvalReportResponse:
    """Run full 4-mode IR + RAG evaluation suite and persist eval_report.json."""
    return run_full_evaluation(db, save_path=REPORT_PATH)
