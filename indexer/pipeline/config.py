"""Indexer configuration, from the same ConfigMap the API reads (section 4.1)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IndexerSettings:
    embed_model: str        # EMBED_MODEL: must equal the API's value (section 4.4)
    chroma_host: str
    chroma_port: int
    collection: str
    corpus_dir: str         # where the documents and _index.json sit inside the Job's pod
    chunk_size: int
    chunk_overlap: int
    ollama_url: str
    data_dir: str = "data"
    quarantine_dir: str = "data/quarantine"
    archive_dir: str = "data/archive"
    reports_dir: str = "data/reports"
    registry_path: str = "data/registry.json"
    near_dup_threshold: float = 0.95


def get_settings() -> IndexerSettings:
    data_dir = os.environ.get("DATA_DIR", "data")
    return IndexerSettings(
        embed_model=os.environ.get("EMBED_MODEL", "nomic-embed-text"),
        chroma_host=os.environ.get("CHROMA_HOST", "chroma"),
        chroma_port=int(os.environ.get("CHROMA_PORT", 8000)),
        collection=os.environ.get("CHROMA_COLLECTION", "rahbar"),
        corpus_dir=os.environ.get("CORPUS_DIR", "/corpus"),
        chunk_size=int(os.environ.get("CHUNK_SIZE", 400)),
        chunk_overlap=int(os.environ.get("CHUNK_OVERLAP", 50)),
        ollama_url=os.environ.get("OLLAMA_URL", "http://host.minikube.internal:11434"),
        data_dir=data_dir,
        quarantine_dir=os.environ.get("QUARANTINE_DIR", str(Path(data_dir) / "quarantine")),
        archive_dir=os.environ.get("ARCHIVE_DIR", str(Path(data_dir) / "archive")),
        reports_dir=os.environ.get("REPORTS_DIR", str(Path(data_dir) / "reports")),
        registry_path=os.environ.get("REGISTRY_PATH", str(Path(data_dir) / "registry.json")),
        near_dup_threshold=float(os.environ.get("NEAR_DUP_THRESHOLD", 0.95)),
    )
