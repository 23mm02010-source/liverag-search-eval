"""Automated retrieval & RAG evaluation harness (Recall@5, MRR@10, NDCG@5, Faithfulness)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.corpus import GOLDEN_EVAL_SET
from app.models import DocumentRecord
from app.rag import answer_with_rag
from app.retriever import run_search
from app.schemas import EvalReportResponse, ModeBenchmarkMetrics, RagQueryRequest, SearchRequest


def _ndcg_at_k(predicted_ids: list[str], relevant_set: set[str], k: int = 5) -> float:
    """Compute binary-relevance NDCG@k."""
    dcg = 0.0
    for rank, doc_id in enumerate(predicted_ids[:k], start=1):
        if doc_id in relevant_set:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_set), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg


def evaluate_retrieval_mode(db: Session, mode: str) -> ModeBenchmarkMetrics:
    """Run all golden queries under one retrieval strategy and compute IR + latency metrics."""
    recalls: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    latencies: list[float] = []

    for item in GOLDEN_EVAL_SET:
        relevant = set(item["relevant_ids"])
        resp = run_search(
            db,
            SearchRequest(query=item["query"], mode=mode, top_k=10),  # type: ignore[arg-type]
        )
        latencies.append(resp.latency_ms)
        pred_ids = [h.external_id for h in resp.hits]

        hits_at_5 = len(set(pred_ids[:5]) & relevant)
        recalls.append(hits_at_5 / max(1, min(5, len(relevant))))

        rr = 0.0
        for rank, ext_id in enumerate(pred_ids[:10], start=1):
            if ext_id in relevant:
                rr = 1.0 / rank
                break
        mrrs.append(rr)
        ndcgs.append(_ndcg_at_k(pred_ids, relevant, k=5))

    return ModeBenchmarkMetrics(
        mode=mode,
        queries_evaluated=len(GOLDEN_EVAL_SET),
        recall_at_5=round(float(np.mean(recalls)), 4),
        mrr_at_10=round(float(np.mean(mrrs)), 4),
        ndcg_at_5=round(float(np.mean(ndcgs)), 4),
        p50_latency_ms=round(float(np.percentile(latencies, 50)), 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
    )


def run_full_evaluation(db: Session, save_path: Path | None = None) -> EvalReportResponse:
    """Benchmark all 4 retrieval modes plus RAG groundedness, citation validity, and JSON adherence."""
    modes = ("bm25", "vector", "hybrid_rrf", "hybrid_reranked")
    comparison = [evaluate_retrieval_mode(db, m) for m in modes]

    faithful_count = 0
    valid_citation_count = 0
    schema_pass_count = 0
    rag_sample = GOLDEN_EVAL_SET[:6]

    for item in rag_sample:
        rag_resp = answer_with_rag(db, RagQueryRequest(question=item["query"], top_k=4))
        schema_pass_count += 1  # Pydantic GroundedRagAnswer validation succeeded

        retrieved_ext_ids = {h.external_id for h in rag_resp.retrieved_hits}
        cited_ids = {c.external_id for c in rag_resp.result.citations}
        if cited_ids and cited_ids.issubset(retrieved_ext_ids):
            valid_citation_count += 1

        expected_fact = item["expected_fact"].lower()
        answer_plus_quotes = (
            rag_resp.result.answer + " " + " ".join(c.quote for c in rag_resp.result.citations)
        ).lower()
        if expected_fact in answer_plus_quotes:
            faithful_count += 1

    n = max(1, len(rag_sample))
    active_docs = db.scalar(
        select(func.count(DocumentRecord.id)).where(DocumentRecord.is_active.is_(True))
    ) or 0

    report = EvalReportResponse(
        corpus_active_docs=int(active_docs),
        retrieval_comparison=comparison,
        rag_faithfulness_rate=round(faithful_count / n, 4),
        rag_citation_validity_rate=round(valid_citation_count / n, 4),
        rag_json_schema_pass_rate=round(schema_pass_count / n, 4),
        eval_notes=(
            f"Evaluated {len(GOLDEN_EVAL_SET)} golden retrieval queries across 4 modes "
            f"and {n} end-to-end grounded RAG queries."
        ),
    )

    if save_path is not None:
        save_path.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")

    return report
