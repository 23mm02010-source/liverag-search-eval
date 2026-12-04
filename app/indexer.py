"""Incremental hash-tracked indexing engine for a constantly changing corpus."""

from __future__ import annotations

import hashlib
import json
import time
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.corpus import INITIAL_CORPUS
from app.embeddings import embed_texts
from app.models import ChunkRecord, DocumentRecord, SyncRunLog
from app.schemas import DocumentIn, SyncStats


def compute_content_hash(doc: DocumentIn) -> str:
    """Compute canonical SHA-256 fingerprint across searchable fields."""
    payload = json.dumps(
        {
            "title": doc.title.strip(),
            "location": doc.location.strip(),
            "work_mode": doc.work_mode.strip(),
            "tags": sorted(t.strip() for t in doc.tags),
            "content": doc.content.strip(),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def chunk_document(doc: DocumentIn, max_words: int = 120) -> list[str]:
    """Split a document with contextual header into overlapping word chunks."""
    header = f"{doc.title} | Location: {doc.location} ({doc.work_mode}) | Tags: {', '.join(doc.tags)}"
    words = doc.content.split()
    if len(words) <= max_words:
        return [f"{header}\n{doc.content.strip()}"]

    chunks: list[str] = []
    step = max(40, max_words - 25)
    for start in range(0, len(words), step):
        slice_words = words[start : start + max_words]
        chunks.append(f"{header}\n{' '.join(slice_words)}")
        if start + max_words >= len(words):
            break
    return chunks


def sync_documents(
    db: Session,
    documents: list[DocumentIn],
    deactivate_missing: bool = False,
) -> SyncStats:
    """Incrementally insert, update, skip unchanged, and optionally soft-delete documents."""
    t0 = time.perf_counter()
    inserted = 0
    updated = 0
    unchanged_skipped = 0
    deactivated = 0

    existing_rows = db.scalars(select(DocumentRecord)).all()
    by_ext_id = {row.external_id: row for row in existing_rows}
    seen_ext_ids: set[str] = set()

    # Collect chunks needing embedding in a single batched pass
    pending_docs: list[tuple[DocumentRecord, list[str], bool]] = []

    for doc in documents:
        seen_ext_ids.add(doc.external_id)
        new_hash = compute_content_hash(doc)
        existing = by_ext_id.get(doc.external_id)

        if existing is not None and existing.content_hash == new_hash and existing.is_active:
            unchanged_skipped += 1
            continue

        chunks = chunk_document(doc)
        if existing is None:
            record = DocumentRecord(
                external_id=doc.external_id,
                title=doc.title,
                source=doc.source,
                category=doc.category,
                location=doc.location,
                work_mode=doc.work_mode,
                tags_json=json.dumps(doc.tags),
                content=doc.content,
                content_hash=new_hash,
                is_active=True,
            )
            db.add(record)
            db.flush()
            pending_docs.append((record, chunks, True))
            inserted += 1
        else:
            existing.title = doc.title
            existing.source = doc.source
            existing.category = doc.category
            existing.location = doc.location
            existing.work_mode = doc.work_mode
            existing.tags_json = json.dumps(doc.tags)
            existing.content = doc.content
            existing.content_hash = new_hash
            existing.is_active = True
            # Replace old chunks only when document changed
            existing.chunks.clear()
            db.flush()
            pending_docs.append((existing, chunks, False))
            updated += 1

    if pending_docs:
        all_texts = [chunk for _, chunks, _ in pending_docs for chunk in chunks]
        vectors, _ = embed_texts(all_texts)
        vec_idx = 0
        for record, chunks, _ in pending_docs:
            for idx, chunk_text in enumerate(chunks):
                db.add(
                    ChunkRecord(
                        document_id=record.id,
                        chunk_index=idx,
                        text=chunk_text,
                        embedding_json=json.dumps(vectors[vec_idx]),
                    )
                )
                vec_idx += 1

    if deactivate_missing:
        for ext_id, row in by_ext_id.items():
            if ext_id not in seen_ext_ids and row.is_active:
                row.is_active = False
                deactivated += 1

    db.flush()
    total_active = db.scalar(
        select(func.count(DocumentRecord.id)).where(DocumentRecord.is_active.is_(True))
    ) or 0
    total_chunks = db.scalar(
        select(func.count(ChunkRecord.id))
        .join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)
        .where(DocumentRecord.is_active.is_(True))
    ) or 0

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    db.add(
        SyncRunLog(
            inserted=inserted,
            updated=updated,
            unchanged_skipped=unchanged_skipped,
            deactivated=deactivated,
            duration_ms=duration_ms,
        )
    )
    db.commit()

    return SyncStats(
        inserted=inserted,
        updated=updated,
        unchanged_skipped=unchanged_skipped,
        deactivated=deactivated,
        total_active_docs=int(total_active),
        total_chunks=int(total_chunks),
        duration_ms=duration_ms,
    )


def seed_initial_corpus(db: Session) -> SyncStats | None:
    """Seed initial corpus on first startup if empty."""
    has_any = db.scalar(select(DocumentRecord.id).limit(1))
    if has_any is not None:
        return None
    return sync_documents(db, INITIAL_CORPUS, deactivate_missing=False)
