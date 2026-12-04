"""Curated changing corpus, incremental delta snapshots, and golden evaluation queries."""

from app.schemas import DocumentIn

INITIAL_CORPUS: list[DocumentIn] = [
    DocumentIn(
        external_id="doc-elip-01",
        title="Elip (YC W25) — SDE Intern (AI Agents & Semantic Search)",
        source="yc_jobs",
        category="ai_agents",
        location="Gurugram / Bengaluru",
        work_mode="hybrid",
        tags=["Python", "FastAPI", "LLM", "Agents", "PostgreSQL", "Embeddings", "RAG", "Docker"],
        content=(
            "Join Elip (YC W25) to build an AI career agent used by thousands of job seekers. "
            "Responsibilities include building LLM-powered conversational agents with tool use and memory, "
            "matching candidates through retrieval, ranking and personalisation, and developing semantic search "
            "over a large constantly changing jobs index. Screening covers LLM prompting, structured outputs, "
            "PostgreSQL table design, Python backends, and LLM evaluations."
        ),
    ),
    DocumentIn(
        external_id="doc-pgvec-02",
        title="Guide: Hybrid Search in PostgreSQL using pgvector HNSW and BM25 RRF",
        source="engineering_docs",
        category="search",
        location="Remote",
        work_mode="remote",
        tags=["PostgreSQL", "pgvector", "HNSW", "BM25", "RRF", "SQL", "FastAPI"],
        content=(
            "Combining lexical BM25 scoring with dense pgvector HNSW cosine similarity via Reciprocal Rank Fusion "
            "(RRF) fixes two production failure modes: pure semantic search misses exact acronyms like SDE-1 or "
            "error codes, while pure keyword search misses paraphrases. Serve hybrid SQL queries behind an async FastAPI endpoint."
        ),
    ),
    DocumentIn(
        external_id="doc-kinetix-03",
        title="Kinetix Labs — AI Evaluation & RAG Intern",
        source="startup_board",
        category="evals",
        location="Remote",
        work_mode="remote",
        tags=["RAG", "DeepEval", "RAGAS", "Python", "Faithfulness", "Recall@K", "FastAPI"],
        content=(
            "Build automated LLM evaluation pipelines measuring faithfulness, context precision, context recall, "
            "and JSON schema adherence. Compare vector-only retrieval against hybrid RRF and cross-encoder reranking "
            "over golden query test sets before deploying prompt updates to production."
        ),
    ),
    DocumentIn(
        external_id="doc-veloce-04",
        title="Veloce AI — Async Python Microservice & Relational Schema Intern",
        source="startup_board",
        category="backend",
        location="Bengaluru",
        work_mode="onsite",
        tags=["Python", "FastAPI", "PostgreSQL", "SQLAlchemy", "Pydantic", "Docker"],
        content=(
            "Design normalized relational tables and indexed queries for document ingestion workers. "
            "Build asynchronous web microservices using Pydantic validation, connection pooling, and containerized "
            "Docker Compose deployments."
        ),
    ),
    DocumentIn(
        external_id="doc-sutra-05",
        title="SutraFlow — Conversational Tool-Calling Agent Intern",
        source="startup_board",
        category="ai_agents",
        location="Bengaluru",
        work_mode="hybrid",
        tags=["LangGraph", "Function Calling", "Memory", "Pydantic", "Python", "FastAPI"],
        content=(
            "Develop stateful multi-turn customer assistants with persistent conversation checkpointers, "
            "deterministic JSON outputs, and server-sent events (SSE) streaming for tool execution traces."
        ),
    ),
    DocumentIn(
        external_id="doc-kartiq-06",
        title="KartIQ — Two-Stage Retrieval & Personalized Ranking Intern",
        source="startup_board",
        category="search",
        location="Bengaluru",
        work_mode="onsite",
        tags=["Recommendations", "Reranking", "Cross-Encoder", "Embeddings", "Python", "Personalization"],
        content=(
            "Own candidate generation and stage-two re-ranking for marketplace product discovery. "
            "Incorporate user click logs, saved-item signals, and recency decay to personalize top-10 rankings "
            "and track NDCG@10 improvements."
        ),
    ),
    DocumentIn(
        external_id="doc-sync-07",
        title="Architecture Note: Incremental Indexing for Constantly Changing Corpora",
        source="engineering_docs",
        category="indexing",
        location="Remote",
        work_mode="remote",
        tags=["Indexing", "SHA-256", "CDC", "Embeddings", "Soft-Delete", "SQL"],
        content=(
            "Re-embedding an entire 100k document index hourly wastes compute and API budget. "
            "Compute SHA-256 content hashes per document: skip unchanged items, re-chunk and re-embed only modified "
            "records, insert newly arrived postings, and mark expired postings inactive via soft-deletes."
        ),
    ),
    DocumentIn(
        external_id="doc-neev-08",
        title="NeevCloud — Junior Search Infrastructure Engineer (SDE-1)",
        source="startup_board",
        category="backend",
        location="Gurugram",
        work_mode="hybrid",
        tags=["SDE-1", "Python", "FastAPI", "PostgreSQL", "pgvector", "Docker", "CI/CD"],
        content=(
            "Operate low-latency vector and full-text search microservices in Gurugram. Optimize p95 query latency "
            "using EXPLAIN ANALYZE, HNSW index tuning, and containerized FastAPI deployments."
        ),
    ),
    DocumentIn(
        external_id="doc-lexa-09",
        title="LexaDocs — Grounded Citation RAG Engineer",
        source="startup_board",
        category="rag",
        location="Remote",
        work_mode="remote",
        tags=["RAG", "Citations", "Hallucination", "Pydantic", "Python", "Evaluations"],
        content=(
            "Eliminate unsupported claims in legal question answering by enforcing strict chunk citations, "
            "abstention when context is missing, and automated groundedness checks on every pull request."
        ),
    ),
    DocumentIn(
        external_id="doc-meridian-10",
        title="Meridian HealthTech — Full-Stack AI Copilot Intern",
        source="startup_board",
        category="fullstack",
        location="Remote",
        work_mode="remote",
        tags=["React.js", "Python", "FastAPI", "SSE", "PostgreSQL", "Structured Outputs"],
        content=(
            "Ship an interactive clinician assistant pairing a React frontend with streaming FastAPI endpoints, "
            "structured Pydantic patient summaries, and PostgreSQL audit logs."
        ),
    ),
    DocumentIn(
        external_id="doc-finpulse-11",
        title="FinPulse — API Security & Query Optimization Intern",
        source="startup_board",
        category="backend",
        location="Gurugram",
        work_mode="hybrid",
        tags=["PostgreSQL", "Pagination", "Caching", "Rate Limiting", "REST APIs", "Python"],
        content=(
            "Optimize hierarchical financial record queries using keyset pagination, response caching, "
            "and API-key rate limiting under high concurrent traffic."
        ),
    ),
    DocumentIn(
        external_id="doc-promptops-12",
        title="PromptOps India — LLM Regression Testing & Docker Intern",
        source="startup_board",
        category="evals",
        location="Remote",
        work_mode="remote",
        tags=["pytest", "Docker", "LLM Evals", "CI/CD", "FastAPI", "Python"],
        content=(
            "Treat LLM prompts like testable code: build pytest regression suites validating tool-call accuracy, "
            "schema validity, and p95 response latency inside Dockerized CI pipelines."
        ),
    ),
    DocumentIn(
        external_id="doc-saarthi-13",
        title="Saarthi Talent — Founding AI Career Matchmaker Intern",
        source="startup_board",
        category="ai_agents",
        location="Bengaluru",
        work_mode="onsite",
        tags=["Agents", "Job Matching", "Memory", "Embeddings", "FastAPI", "PostgreSQL"],
        content=(
            "Build conversational talent matching agents that remember candidate preferences across weeks, "
            "rank relevant startups, and surface skill gaps directly from uploaded resumes."
        ),
    ),
    DocumentIn(
        external_id="doc-docupilot-14",
        title="DocuPilot — PDF Parsing & Structured Extraction Intern",
        source="startup_board",
        category="rag",
        location="Remote",
        work_mode="remote",
        tags=["PDF", "Gemini", "Structured Outputs", "Pydantic", "Python", "FastAPI"],
        content=(
            "Convert unstructured PDF resumes and invoices into strict validated Pydantic models using "
            "Gemini structured output JSON schemas and automated extraction accuracy checks."
        ),
    ),
    DocumentIn(
        external_id="doc-quant-15",
        title="QuantEdge — Tabular ML & Churn Forecasting Intern",
        source="startup_board",
        category="data_science",
        location="Mumbai",
        work_mode="onsite",
        tags=["Scikit-Learn", "Random Forest", "Pandas", "ARIMA", "Streamlit"],
        content=(
            "Train classical tabular churn classifiers and time-series forecasting models with SMOTE resampling "
            "and Streamlit reporting dashboards."
        ),
    ),
    DocumentIn(
        external_id="doc-hyperscale-16",
        title="HyperScale Corp — Senior Distributed Inference Architect",
        source="enterprise_board",
        category="systems",
        location="Bengaluru",
        work_mode="hybrid",
        tags=["Kubernetes", "Rust", "Kafka", "Distributed Systems", "GPU"],
        content=(
            "Requires 6+ years building multi-region GPU inference clusters, custom C++/Rust model servers, "
            "and Kafka streaming backbones."
        ),
    ),
]

# Incremental delta batch used to test/demo "constantly changing index" behavior
SAMPLE_DELTA_BATCH: list[DocumentIn] = [
    # Unchanged doc (should be skipped without re-embedding)
    INITIAL_CORPUS[0],
    # Modified doc (hash changes -> re-chunk & re-embed only this doc)
    DocumentIn(
        external_id="doc-kinetix-03",
        title="Kinetix Labs — AI Evaluation & RAG Intern (Updated Stipend)",
        source="startup_board",
        category="evals",
        location="Remote",
        work_mode="remote",
        tags=["RAG", "DeepEval", "RAGAS", "Python", "Faithfulness", "Recall@K", "FastAPI", "Cross-Encoder"],
        content=(
            "Updated role: Build automated LLM evaluation pipelines measuring faithfulness, context precision, "
            "recall@5, and JSON schema adherence. Compare vector-only retrieval against hybrid RRF and cross-encoder "
            "reranking. Stipend increased to Rs 60,000/mo."
        ),
    ),
    # Brand new doc arriving in the changing index
    DocumentIn(
        external_id="doc-new-17",
        title="VectorForge (YC S26) — Hybrid Retrieval & Reranking Intern",
        source="yc_jobs",
        category="search",
        location="Remote",
        work_mode="remote",
        tags=["BM25", "Embeddings", "Reranker", "FastAPI", "Python", "PostgreSQL"],
        content=(
            "Newly posted remote internship optimizing multi-tenant hybrid retrieval latency, incremental vector "
            "upserts, and cross-encoder reranking benchmarks for developer search APIs."
        ),
    ),
]

# Golden evaluation queries with known relevant external_ids for IR metrics (Recall@5, MRR@10, NDCG@5)
GOLDEN_EVAL_SET: list[dict] = [
    {
        "query": "YC W25 AI career agent internship with tool use and memory",
        "relevant_ids": ["doc-elip-01", "doc-saarthi-13", "doc-sutra-05"],
        "expected_fact": "Elip",
    },
    {
        "query": "pgvector HNSW cosine similarity with BM25 Reciprocal Rank Fusion",
        "relevant_ids": ["doc-pgvec-02", "doc-neev-08"],
        "expected_fact": "Reciprocal Rank Fusion",
    },
    {
        "query": "evaluating RAG faithfulness context precision and recall@k benchmarks",
        "relevant_ids": ["doc-kinetix-03", "doc-lexa-09", "doc-promptops-12"],
        "expected_fact": "faithfulness",
    },
    {
        "query": "async web microservice trainee working with relational tables and containers",
        "relevant_ids": ["doc-veloce-04", "doc-neev-08"],
        "expected_fact": "FastAPI",
    },
    {
        "query": "avoiding re-embedding unchanged documents in a constantly changing index",
        "relevant_ids": ["doc-sync-07"],
        "expected_fact": "SHA-256",
    },
    {
        "query": "SDE-1 Gurugram low latency search EXPLAIN ANALYZE",
        "relevant_ids": ["doc-neev-08", "doc-finpulse-11"],
        "expected_fact": "Gurugram",
    },
    {
        "query": "preventing AI hallucinations with chunk citations and abstention",
        "relevant_ids": ["doc-lexa-09", "doc-kinetix-03"],
        "expected_fact": "citations",
    },
    {
        "query": "streaming SSE React frontend paired with Python structured outputs",
        "relevant_ids": ["doc-meridian-10", "doc-sutra-05"],
        "expected_fact": "React",
    },
    {
        "query": "two-stage marketplace discovery reranking with user click signals NDCG",
        "relevant_ids": ["doc-kartiq-06", "doc-pgvec-02"],
        "expected_fact": "NDCG",
    },
    {
        "query": "extracting typed JSON schemas from uploaded PDF resumes",
        "relevant_ids": ["doc-docupilot-14", "doc-elip-01"],
        "expected_fact": "Pydantic",
    },
    {
        "query": "pytest regression suite for LLM tool calling and p95 latency in CI",
        "relevant_ids": ["doc-promptops-12", "doc-kinetix-03"],
        "expected_fact": "pytest",
    },
    {
        "query": "hierarchical PostgreSQL pagination caching and API-key rate limiting",
        "relevant_ids": ["doc-finpulse-11", "doc-veloce-04"],
        "expected_fact": "pagination",
    },
    {
        "query": "multi-turn conversational assistant with checkpointer state persistence",
        "relevant_ids": ["doc-sutra-05", "doc-saarthi-13", "doc-elip-01"],
        "expected_fact": "multi-turn",
    },
    {
        "query": "matching candidates to startups by analyzing resume skill gaps",
        "relevant_ids": ["doc-saarthi-13", "doc-elip-01"],
        "expected_fact": "skill gaps",
    },
    {
        "query": "classical tabular churn prediction with SMOTE and ARIMA",
        "relevant_ids": ["doc-quant-15"],
        "expected_fact": "SMOTE",
    },
    {
        "query": "multi-region GPU inference cluster Rust Kafka distributed systems",
        "relevant_ids": ["doc-hyperscale-16"],
        "expected_fact": "Kafka",
    },
]
