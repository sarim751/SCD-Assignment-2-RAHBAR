"""Stage 5: Store. The only code in the whole system that writes to Chroma."""

from __future__ import annotations

import os
from collections import Counter
from typing import Any

from .config import IndexerSettings
from .models import Chunk


def get_client(settings: IndexerSettings) -> Any:
    import chromadb  # the thin client, from chromadb-client in requirements.txt
    from chromadb.config import Settings as ChromaSettings

    return chromadb.HttpClient(
        host=settings.chroma_host,
        port=settings.chroma_port,
        settings=ChromaSettings(anonymized_telemetry=False),
    )


def _flush_redis() -> None:
    """Invalidate and flush the semantic cache after index mutations."""
    try:
        import redis

        redis_host = os.environ.get("REDIS_HOST", "redis")
        redis_port = int(os.environ.get("REDIS_PORT", "6379"))
        r = redis.Redis(host=redis_host, port=redis_port, socket_timeout=2)
        r.flushdb()
    except Exception:
        pass


def get_or_create_collection(client: Any, settings: IndexerSettings, dim: int = 768) -> Any:
    collection_metadata = {
        "embed_model": settings.embed_model,
        "embedding_model": settings.embed_model,
        "dimension": dim,
    }
    try:
        return client.get_or_create_collection(
            name=settings.collection,
            metadata=collection_metadata,
        )
    except Exception:
        return client.create_collection(
            name=settings.collection,
            metadata=collection_metadata,
        )


def delete_document_chunks(settings: IndexerSettings, document_id: str, client: Any | None = None) -> int:
    """Delete all chunks belonging to `document_id` from Chroma. Returns count deleted."""
    cli = client or get_client(settings)
    try:
        collection = cli.get_collection(name=settings.collection)
    except Exception:
        return 0

    existing = collection.get(where={"document_id": document_id}, include=[])
    ids = existing.get("ids") or []
    if not ids:
        # Fallback for legacy chunks without document_id metadata (matched by source)
        existing = collection.get(where={"source": document_id}, include=[])
        ids = existing.get("ids") or []

    if ids:
        collection.delete(ids=ids)
        _flush_redis()
    return len(ids)


def set_document_superseded(
    settings: IndexerSettings,
    document_id: str,
    superseded: bool,
    doc_version: str | None = None,
    client: Any | None = None,
) -> int:
    """Update `superseded` and `status` metadata on all chunks of a document (or specific version)."""
    cli = client or get_client(settings)
    try:
        collection = cli.get_collection(name=settings.collection)
    except Exception:
        return 0

    where: dict[str, Any] = {"document_id": document_id}
    if doc_version is not None:
        where = {"$and": [{"document_id": document_id}, {"doc_version": doc_version}]}

    existing = collection.get(where=where, include=["metadatas"])
    ids = existing.get("ids") or []
    metas = existing.get("metadatas") or []
    if not ids:
        return 0

    new_metas = []
    for m in metas:
        updated = dict(m or {})
        updated["superseded"] = superseded
        updated["status"] = "superseded" if superseded else "active"
        new_metas.append(updated)

    collection.update(ids=ids, metadatas=new_metas)
    _flush_redis()
    return len(ids)


def count_chunks_by_document_id(settings: IndexerSettings, client: Any | None = None) -> dict[str, int]:
    """Return chunk counts grouped by `document_id` (proves zero orphan chunks after deletion)."""
    cli = client or get_client(settings)
    try:
        collection = cli.get_collection(name=settings.collection)
    except Exception:
        return {}

    counts: Counter[str] = Counter()
    offset = 0
    batch_size = 500
    while True:
        res = collection.get(include=["metadatas"], limit=batch_size, offset=offset)
        metas = res.get("metadatas") or []
        if not metas:
            break
        for m in metas:
            doc_id = str((m or {}).get("document_id") or (m or {}).get("source") or "unknown")
            counts[doc_id] += 1
        if len(metas) < batch_size:
            break
        offset += batch_size
    return dict(sorted(counts.items()))


def store(chunks: list[Chunk], vectors: list[list[float]], settings: IndexerSettings) -> int:
    """Write every chunk with its vector and metadata, and record the embedding model
    and vector dimension in the collection metadata (section 4.4). Return the count."""
    if not chunks:
        return 0

    client = get_client(settings)
    dim = len(vectors[0]) if vectors and len(vectors) > 0 else 768
    collection = get_or_create_collection(client, settings, dim=dim)

    batch_size = 100
    total_stored = 0
    for i in range(0, len(chunks), batch_size):
        c_batch = chunks[i : i + batch_size]
        v_batch = vectors[i : i + batch_size]

        ids = [c.id for c in c_batch]
        documents = [c.text for c in c_batch]
        metadatas = [c.metadata() for c in c_batch]

        collection.upsert(
            ids=ids,
            embeddings=v_batch,
            documents=documents,
            metadatas=metadatas,
        )
        total_stored += len(c_batch)

    _flush_redis()
    return total_stored
