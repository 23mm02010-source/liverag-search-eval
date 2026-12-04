"""Two-stage Hybrid Retrieval (BM25 + Dense Embeddings + RRF + Personalized Reranker)."""

from __future__ import annotations

import json
import time
from rank_bm25 import BM25Okapi
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.embeddings import _LOCAL_DIM, cosine_similarity, embed_texts, tokenize_lexical
from app.models import ChunkRecord, DocumentRecord
from app.schemas import SearchHit, SearchRequest, SearchResponse


def _compute_rerank_score(
    query_tokens: set[str],
    doc: DocumentRecord,
    chunk_text: str,
    base_rrf_score: float,
    req: SearchRequest,
) -> tuple[float, float]:
    """Compute stage-2 cross-feature + personalization boost over top RRF candidates."""
    title_tokens = set(tokenize_lexical(doc.title))
    tags = [t.lower() for t in json.loads(doc.tags_json or "[]")]
    tag_tokens = set(tokenize_lexical(" ".join(tags)))
    chunk_tokens = set(tokenize_lexical(chunk_text))

    title_cov = len(query_tokens & title_tokens) / max(1, len(query_tokens))
    tag_cov = len(query_tokens & tag_tokens) / max(1, len(query_tokens))
    chunk_cov = len(query_tokens & chunk_tokens) / max(1, len(query_tokens))

    boost = 0.35 * title_cov + 0.30 * tag_cov + 0.25 * chunk_cov

    # Personalization signals from caller profile/preferences
    if req.preferred_location and req.preferred_location.lower() in doc.location.lower():
        boost += 0.18
    if req.preferred_work_mode and req.preferred_work_mode.lower() == doc.work_mode.lower():
        boost += 0.15
    if req.preferred_tags:
        pref_set = {t.lower() for t in req.preferred_tags}
        overlap = len(pref_set & set(tags)) / max(1, len(pref_set))
        boost += 0.20 * overlap

    # Normalize RRF score onto comparable scale before adding stage-2 rerank signals
    final_score = round((base_rrf_score * 50.0) + (0.6 * boost), 4)
    return final_score, round(boost, 4)


def _build_hit(item: dict, final_score: float, rerank_boost: float) -> SearchHit:
    """Build a SearchHit schema cleanly from a ranked document candidate."""
    doc: DocumentRecord = item["doc"]
    return SearchHit(
        doc_id=doc.id,
        external_id=doc.external_id,
        title=doc.title,
        location=doc.location,
        work_mode=doc.work_mode,
        tags=json.loads(doc.tags_json or "[]"),
        snippet=doc.content[:360] + ("..." if len(doc.content) > 360 else ""),
        final_score=final_score,
        bm25_rank=item["bm25_rank"],
        vector_rank=item["vector_rank"],
        rerank_boost=rerank_boost,
    )


def run_search(db: Session, req: SearchRequest) -> SearchResponse:
    """Execute bm25, vector, hybrid_rrf, or hybrid_reranked retrieval over active chunks."""
    t0 = time.perf_counter()
    settings = get_settings()

    rows = db.execute(
        select(ChunkRecord, DocumentRecord)
        .join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)
        .where(DocumentRecord.is_active.is_(True))
    ).all()

    if not rows:
        return SearchResponse(query=req.query, mode=req.mode, latency_ms=0.0, hits=[])

    # 1. BM25 lexical ranking
    tokenized_corpus = [tokenize_lexical(chunk.text) for chunk, _ in rows]
    bm25 = BM25Okapi(tokenized_corpus)
    q_tokens = tokenize_lexical(req.query)
    bm25_scores = bm25.get_scores(q_tokens)
    bm25_order = sorted(range(len(rows)), key=lambda i: bm25_scores[i], reverse=True)
    bm25_rank_map = {idx: rank + 1 for rank, idx in enumerate(bm25_order)}

    # 2. Dense semantic vector ranking (match stored vector dimension cleanly)
    sample_vec = json.loads(rows[0][0].embedding_json or "[]")
    force_local = len(sample_vec) == _LOCAL_DIM
    query_vecs, _ = embed_texts([req.query], force_local=force_local)
    query_vec = query_vecs[0]
    vec_scores: list[float] = []
    for chunk, _ in rows:
        chunk_vec = json.loads(chunk.embedding_json or "[]")
        vec_scores.append(cosine_similarity(query_vec, chunk_vec))
    vec_order = sorted(range(len(rows)), key=lambda i: vec_scores[i], reverse=True)
    vec_rank_map = {idx: rank + 1 for rank, idx in enumerate(vec_order)}

    # 3. Aggregate at document level according to retrieval mode
    doc_candidates: dict[int, dict] = {}
    q_token_set = set(q_tokens)

    for idx, (chunk, doc) in enumerate(rows):
        b_rank = bm25_rank_map[idx]
        v_rank = vec_rank_map[idx]

        if req.mode == "bm25":
            base_score = float(bm25_scores[idx])
        elif req.mode == "vector":
            base_score = float(vec_scores[idx])
        else:
            # Reciprocal Rank Fusion (RRF)
            base_score = (1.0 / (settings.rrf_k + b_rank)) + (1.0 / (settings.rrf_k + v_rank))

        existing = doc_candidates.get(doc.id)
        if existing is None or base_score > existing["base_score"]:
            doc_candidates[doc.id] = {
                "doc": doc,
                "chunk": chunk,
                "base_score": base_score,
                "bm25_rank": b_rank,
                "vector_rank": v_rank,
            }

    ranked = sorted(doc_candidates.values(), key=lambda c: c["base_score"], reverse=True)

    # 4. Stage-2 Reranking + Personalization over top-15 candidates
    if req.mode == "hybrid_reranked":
        reranked_hits: list[SearchHit] = []
        for item in ranked[:15]:
            final_score, boost = _compute_rerank_score(
                q_token_set, item["doc"], item["chunk"].text, item["base_score"], req
            )
            reranked_hits.append(_build_hit(item, final_score, boost))
        reranked_hits.sort(key=lambda h: h.final_score, reverse=True)
        hits = reranked_hits[: req.top_k]
    else:
        hits = [_build_hit(item, round(float(item["base_score"]), 4), 0.0) for item in ranked[: req.top_k]]

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return SearchResponse(query=req.query, mode=req.mode, latency_ms=latency_ms, hits=hits)
