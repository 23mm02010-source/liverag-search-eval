"""Embeddings via Gemini API with semantic-concept local fallback for fast hybrid search."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Sequence

import numpy as np

from app.config import get_settings

_LOCAL_DIM = 384
_TOKEN_RE = re.compile(r"[a-z0-9\+\#\.\-@]+")
_EMBED_CACHE: dict[tuple[str, str], list[float]] = {}

# Concept clusters ensure local vectors capture semantic paraphrases (not just exact keywords).
_CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "concept_web_api": ("fastapi", "api", "apis", "microservice", "microservices", "web", "backend", "rest", "endpoint"),
    "concept_database": ("postgresql", "postgres", "sql", "relational", "tables", "schema", "sqlalchemy", "pgvector"),
    "concept_containers": ("docker", "container", "containers", "containerized", "compose", "kubernetes", "deployment"),
    "concept_agents": ("agent", "agents", "tool", "tools", "calling", "memory", "stateful", "langgraph", "assistant"),
    "concept_rag": ("rag", "retrieval", "grounded", "citations", "citation", "hallucination", "hallucinations", "context"),
    "concept_search": ("search", "semantic", "embeddings", "embedding", "vector", "bm25", "hybrid", "rrf", "rerank", "reranking"),
    "concept_evals": ("eval", "evals", "evaluation", "evaluations", "deepeval", "ragas", "ndcg", "recall", "faithfulness", "pytest", "benchmark"),
    "concept_frontend": ("react", "react.js", "frontend", "ui", "sse", "streaming"),
    "concept_parsing": ("pdf", "resume", "resumes", "extraction", "structured", "json", "pydantic", "schemas"),
    "concept_sync": ("incremental", "changing", "sha-256", "hash", "hashes", "sync", "deduplication", "soft-deletes", "expired"),
    "concept_entry": ("intern", "internship", "trainee", "junior", "entry", "sde-1"),
}

_TOKEN_TO_CONCEPTS: dict[str, list[str]] = {}
for concept_name, words in _CONCEPT_CLUSTERS.items():
    for w in words:
        _TOKEN_TO_CONCEPTS.setdefault(w, []).append(concept_name)


def tokenize_lexical(text: str) -> list[str]:
    """Exact lexical tokenization used by BM25 (preserves acronyms like SDE-1, pgvector, RRF)."""
    return _TOKEN_RE.findall(text.lower())


def compute_local_semantic_embedding(text: str, dim: int = _LOCAL_DIM) -> list[float]:
    """Build an L2-normalized semantic vector blending concept features and char n-grams."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_lexical(text)
    if not tokens:
        return vec.tolist()

    for tok in tokens:
        # Add concept cluster projections so synonyms map onto shared dimensions.
        for concept in _TOKEN_TO_CONCEPTS.get(tok, []):
            c_idx = int(hashlib.md5(concept.encode("utf-8")).hexdigest(), 16) % dim
            vec[c_idx] += 2.2

        # Add character 4-grams to capture morphological similarity (e.g., rerank / reranking).
        padded = f"<{tok}>"
        if len(padded) >= 4:
            for i in range(len(padded) - 3):
                gram = padded[i : i + 4]
                g_idx = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16) % dim
                vec[g_idx] += 0.35

        t_idx = int(hashlib.md5(f"tok:{tok}".encode("utf-8")).hexdigest(), 16) % dim
        vec[t_idx] += 0.8

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return [round(float(v), 6) for v in vec]


def embed_texts(texts: list[str], force_local: bool = False) -> tuple[list[list[float]], str]:
    """Generate dense embeddings via batched Gemini API when configured, else local semantic vectors."""
    if not texts:
        return [], "local_semantic"
    settings = get_settings()
    if settings.has_gemini_key and not force_local:
        try:
            from app.llm import build_genai_client

            model_name = settings.gemini_embedding_model
            missing_indices = [
                i for i, t in enumerate(texts) if (model_name, t[:6000]) not in _EMBED_CACHE
            ]
            if missing_indices:
                client = build_genai_client(settings.gemini_api_key, timeout_ms=15000)
                batch_inputs = [texts[i][:6000] for i in missing_indices]
                res = client.models.embed_content(model=model_name, contents=batch_inputs)
                for idx, emb in zip(missing_indices, res.embeddings or []):
                    _EMBED_CACHE[(model_name, texts[idx][:6000])] = [float(v) for v in emb.values]

            vectors = [_EMBED_CACHE[(model_name, t[:6000])] for t in texts]
            return vectors, "gemini"
        except Exception:
            pass
    return [compute_local_semantic_embedding(t) for t in texts], "local_semantic"


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity safely across vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0 or math.isnan(denom):
        return 0.0
    return max(0.0, float(np.dot(a, b) / denom))
