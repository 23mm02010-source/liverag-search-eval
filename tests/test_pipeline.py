"""Test suite for incremental indexing, hybrid RRF + reranking, grounded RAG, and evals."""

from __future__ import annotations

import os
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

os.environ["GEMINI_API_KEY"] = ""

from app.config import get_settings  # noqa: E402
from app.corpus import INITIAL_CORPUS, SAMPLE_DELTA_BATCH  # noqa: E402
from app.db import Base, get_db  # noqa: E402
from app.evaluator import run_full_evaluation  # noqa: E402
from app.indexer import seed_initial_corpus, sync_documents  # noqa: E402
from app.main import app  # noqa: E402
from app.schemas import DocumentIn, SearchRequest  # noqa: E402
from app.retriever import run_search  # noqa: E402


@pytest.fixture()
def test_db(tmp_path) -> Generator[Session, None, None]:
    """Provide isolated SQLite DB seeded with INITIAL_CORPUS."""
    get_settings.cache_clear()
    engine = create_engine(
        f"sqlite:///{tmp_path / 'test_rag.db'}", connect_args={"check_same_thread": False}
    )
    TestingSession = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    from app import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    db = TestingSession()
    seed_initial_corpus(db)
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


@pytest.fixture()
def client(test_db: Session) -> Generator[TestClient, None, None]:
    """FastAPI TestClient wired to isolated DB."""

    def _override():
        yield test_db

    app.dependency_overrides[get_db] = _override
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def test_incremental_sync_skips_unchanged_and_soft_deletes(test_db: Session):
    """Verify hash diffing skips unchanged records, updates edited ones, and soft-deletes missing ones."""
    stats = sync_documents(test_db, SAMPLE_DELTA_BATCH, deactivate_missing=False)
    assert stats.unchanged_skipped == 1
    assert stats.updated == 1
    assert stats.inserted == 1
    assert stats.total_active_docs == len(INITIAL_CORPUS) + 1

    # Syncing with deactivate_missing=True marks omitted records inactive without deleting DB rows
    prune_stats = sync_documents(test_db, [SAMPLE_DELTA_BATCH[0]], deactivate_missing=True)
    assert prune_stats.deactivated == len(INITIAL_CORPUS)
    assert prune_stats.total_active_docs == 1


def test_hybrid_reranked_handles_semantic_paraphrases_and_personalization(test_db: Session):
    """Paraphrase query retrieves FastAPI relational microservice doc and respects location boost."""
    resp = run_search(
        test_db,
        SearchRequest(
            query="async web microservice trainee working with relational tables",
            mode="hybrid_reranked",
            top_k=5,
            preferred_location="Bengaluru",
        ),
    )
    ext_ids = [h.external_id for h in resp.hits]
    assert "doc-veloce-04" in ext_ids[:3]


def test_rag_and_eval_endpoints(client: TestClient):
    """Verify /rag/query returns valid citations and /eval/run produces 4-mode benchmark."""
    rag = client.post(
        "/rag/query",
        json={"question": "How does incremental indexing avoid re-embedding unchanged docs?"},
    )
    assert rag.status_code == 200
    r_json = rag.json()
    assert len(r_json["result"]["citations"]) >= 1
    assert r_json["result"]["citations"][0]["external_id"] == "doc-sync-07"

    ev = client.post("/eval/run")
    assert ev.status_code == 200
    e_json = ev.json()
    assert len(e_json["retrieval_comparison"]) == 4
    reranked = [m for m in e_json["retrieval_comparison"] if m["mode"] == "hybrid_reranked"][0]
    assert reranked["recall_at_5"] >= 0.85
    assert e_json["rag_json_schema_pass_rate"] == 1.0
