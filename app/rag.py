"""Grounded RAG generation with strict Pydantic citations via Gemini or extractive fallback."""

from __future__ import annotations

import time
from sqlalchemy.orm import Session

from app.config import get_settings
from app.retriever import run_search
from app.schemas import (
    Citation,
    GroundedRagAnswer,
    RagQueryRequest,
    RagQueryResponse,
    SearchHit,
    SearchRequest,
)


def _extractive_fallback(question: str, hits: list[SearchHit]) -> GroundedRagAnswer:
    """Synthesize a deterministic citation-backed answer when Gemini API key is unset."""
    if not hits:
        return GroundedRagAnswer(
            answer="Insufficient indexed context to answer this question.",
            citations=[],
            confidence=0.1,
            insufficient_context=True,
        )

    top = hits[:2]
    summary_parts = [f"{h.title} ({h.location}, {h.work_mode}): {h.snippet}" for h in top]
    citations = [
        Citation(external_id=h.external_id, title=h.title, quote=h.snippet[:140]) for h in top
    ]
    return GroundedRagAnswer(
        answer="Based on top retrieved records: " + " | ".join(summary_parts),
        citations=citations,
        confidence=0.78,
        insufficient_context=False,
    )


def answer_with_rag(db: Session, req: RagQueryRequest) -> RagQueryResponse:
    """Retrieve via hybrid reranked search, then generate strict cited JSON output."""
    t0 = time.perf_counter()
    search_resp = run_search(
        db,
        SearchRequest(
            query=req.question,
            mode="hybrid_reranked",
            top_k=req.top_k,
            preferred_location=req.preferred_location,
            preferred_work_mode=req.preferred_work_mode,
        ),
    )

    settings = get_settings()
    generation_mode = "extractive_fallback"
    grounded_result: GroundedRagAnswer | None = None

    if settings.has_gemini_key and search_resp.hits:
        from app.llm import build_genai_client, candidate_models

        client = build_genai_client(settings.gemini_api_key, timeout_ms=20000)
        context_blocks = "\n\n".join(
            f"[{h.external_id}] {h.title} ({h.location}, {h.work_mode}) | Tags: {', '.join(h.tags)}\n{h.snippet}"
            for h in search_resp.hits
        )
        prompt = (
            "Answer the user question strictly using ONLY the retrieved records below. "
            "Cite exact external_id values in `citations`. If context is insufficient, set "
            "insufficient_context=true.\n\n"
            f"QUESTION: {req.question}\n\nRETRIEVED CONTEXT:\n{context_blocks}"
        )
        for model_name in candidate_models(settings.gemini_model):
            try:
                interaction = client.interactions.create(
                    model=model_name,
                    input=prompt,
                    timeout=20.0,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": GroundedRagAnswer.model_json_schema(),
                    },
                )
                grounded_result = GroundedRagAnswer.model_validate_json(interaction.output_text)
                generation_mode = "gemini"
                break
            except Exception:
                continue

    if grounded_result is None:
        grounded_result = _extractive_fallback(req.question, search_resp.hits)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return RagQueryResponse(
        question=req.question,
        generation_mode=generation_mode,  # type: ignore[arg-type]
        retrieval_latency_ms=search_resp.latency_ms,
        total_latency_ms=total_ms,
        result=grounded_result,
        retrieved_hits=search_resp.hits,
    )
