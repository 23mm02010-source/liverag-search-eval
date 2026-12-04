# LiveRAG — Incremental Hybrid Search & LLM Evaluation Engine

An end-to-end **Incremental Hybrid Retrieval, Reranking, Grounded RAG, and Automated Evaluation** system built with **Python**, **FastAPI**, **Pydantic v2**, **SQLAlchemy**, **BM25 (`rank-bm25`)**, **Embeddings** (`gemini-embedding-001` / semantic concept vectors), and **Docker**.

## Key Capabilities

1. **Incremental Index Sync (`POST /index/sync`):** Tracks SHA-256 content hashes across documents to skip unchanged items, re-chunk/re-embed only edited records, insert new records, and soft-delete expired items.
2. **Two-Stage Hybrid Retrieval + Personalization (`POST /search`):**
   - Stage 1: Exact lexical **BM25** + dense **vector cosine similarity** combined via **Reciprocal Rank Fusion (RRF)**.
   - Stage 2: Cross-feature reranker (title/tag/chunk coverage) + user personalization boosts (`preferred_location`, `preferred_work_mode`, `preferred_tags`).
3. **Citation-Grounded RAG (`POST /rag/query`):** Returns strict Pydantic JSON (`GroundedRagAnswer`) linking claims back to exact retrieved `external_id`s.
4. **Automated Search & RAG Evaluation Benchmark (`POST /eval/run`):** Benchmarks `bm25`, `vector`, `hybrid_rrf`, and `hybrid_reranked` across 16 golden queries (`Recall@5`, `MRR@10`, `NDCG@5`, `p50`/`p95` latency) plus RAG faithfulness, citation validity, and JSON schema adherence.

## Quick Start

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env   # Optional: add GEMINI_API_KEY
uvicorn app.main:app --port 8001 --reload
```

Run automated tests:
```bash
pytest -v
```
