"""Pydantic v2 contracts for indexing, hybrid retrieval, grounded RAG, and evaluations."""

from typing import Literal
from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    """Input document or job posting to be synced incrementally into the index."""

    external_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    source: str = "curated_feed"
    category: str = "engineering"
    location: str = "Remote"
    work_mode: str = "remote"
    tags: list[str] = Field(default_factory=list)
    content: str = Field(..., min_length=10)


class SyncDeltaRequest(BaseModel):
    """Batch payload representing current snapshot of a changing corpus."""

    documents: list[DocumentIn]
    deactivate_missing: bool = False


class SyncStats(BaseModel):
    """Metrics from an incremental index sync run."""

    inserted: int
    updated: int
    unchanged_skipped: int
    deactivated: int
    total_active_docs: int
    total_chunks: int
    duration_ms: float


class SearchRequest(BaseModel):
    """Search query with retrieval strategy and optional personalization preferences."""

    query: str = Field(..., min_length=1)
    mode: Literal["bm25", "vector", "hybrid_rrf", "hybrid_reranked"] = "hybrid_reranked"
    top_k: int = Field(default=5, ge=1, le=20)
    preferred_location: str = ""
    preferred_work_mode: str = ""
    preferred_tags: list[str] = Field(default_factory=list)


class SearchHit(BaseModel):
    """Ranked search hit with component score breakdown for explainability."""

    doc_id: int
    external_id: str
    title: str
    location: str
    work_mode: str
    tags: list[str]
    snippet: str
    final_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_boost: float = 0.0


class SearchResponse(BaseModel):
    """Search results with latency telemetry."""

    query: str
    mode: str
    latency_ms: float
    hits: list[SearchHit]


class Citation(BaseModel):
    """Strict citation linking a claim back to a retrieved document."""

    external_id: str
    title: str
    quote: str = Field(description="Exact short phrase or fact drawn from the retrieved chunk.")


class GroundedRagAnswer(BaseModel):
    """Structured RAG response enforced via Pydantic schema."""

    answer: str = Field(description="Concise answer strictly grounded in retrieved context.")
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    insufficient_context: bool = Field(
        default=False, description="True if retrieved chunks lack information to answer."
    )


class RagQueryRequest(BaseModel):
    """RAG question-answering request."""

    question: str = Field(..., min_length=2)
    top_k: int = Field(default=4, ge=1, le=10)
    preferred_location: str = ""
    preferred_work_mode: str = ""


class RagQueryResponse(BaseModel):
    """RAG response containing grounded answer, citations, retrieval hits, and mode."""

    question: str
    generation_mode: Literal["gemini", "extractive_fallback"]
    retrieval_latency_ms: float
    total_latency_ms: float
    result: GroundedRagAnswer
    retrieved_hits: list[SearchHit]


class ModeBenchmarkMetrics(BaseModel):
    """Quantitative IR metrics for a single retrieval configuration."""

    mode: str
    queries_evaluated: int
    recall_at_5: float
    mrr_at_10: float
    ndcg_at_5: float
    p50_latency_ms: float
    p95_latency_ms: float


class EvalReportResponse(BaseModel):
    """Full retrieval + RAG quality benchmark report."""

    corpus_active_docs: int
    retrieval_comparison: list[ModeBenchmarkMetrics]
    rag_faithfulness_rate: float
    rag_citation_validity_rate: float
    rag_json_schema_pass_rate: float
    eval_notes: str
