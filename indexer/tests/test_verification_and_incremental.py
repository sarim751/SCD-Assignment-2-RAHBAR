from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from pipeline.config import IndexerSettings
from pipeline.models import Document, Page
from pipeline.run import discover_with_meta, run_pipeline
from pipeline.verify import (
    check_completeness,
    check_quality,
    check_recency,
    check_uniqueness,
)


def test_manifest_discovery_selects_existing_nested_documents(tmp_path: Path) -> None:
    nested = tmp_path / "policies"
    nested.mkdir()
    document = nested / "policy.md"
    document.write_text("Sample policy", encoding="utf-8")
    (tmp_path / "_index.json").write_text(
        json.dumps([{"file": "policies/missing.md"}, {"file": "policies/policy.md", "document_id": "policy"}]),
        encoding="utf-8",
    )

    discovered = discover_with_meta(str(tmp_path))
    assert [(entry["path"], entry["document_id"]) for entry in discovered] == [(document.resolve(), "policy")]


def test_quality_check_detects_empty_and_garbled(tmp_path: Path) -> None:
    empty_doc = Document(source="empty.txt", doc_version="2026", superseded=False, pages=[])
    res = check_quality(empty_doc, tmp_path / "empty.txt")
    assert not res.passed

    garbled_doc = Document(
        source="bad.txt",
        doc_version="2026",
        superseded=False,
        pages=[Page(source="bad.txt", page=1, text="\ufffd" * 30 + "abc" * 20)],
    )
    res2 = check_quality(garbled_doc, tmp_path / "bad.txt")
    assert not res2.passed


def test_completeness_check_detects_missing_meta_and_truncation() -> None:
    doc = Document(
        source="doc.md",
        doc_version="unknown",
        superseded=False,
        pages=[Page(source="doc.md", page=1, text="This is valid text of sufficient length to pass quality.")],
    )
    res = check_completeness(doc, {"title": "", "doc_version": "unknown"})
    assert not res.passed
    assert "Missing required metadata" in res.reason

    trunc_doc = Document(
        source="trunc.md",
        doc_version="2026",
        superseded=False,
        pages=[Page(source="trunc.md", page=1, text="Valid start of policy document... [TRUNCATED]")],
    )
    res2 = check_completeness(trunc_doc, {"title": "Policy", "doc_version": "2026", "page_count": 1})
    assert not res2.passed
    assert "Truncated" in res2.reason


def test_recency_and_uniqueness_checks() -> None:
    registry = {
        "documents": {
            "policy-a": {
                "document_id": "policy-a",
                "document_version": "2026-06",
                "document_hash": "hash123",
                "status": "active",
                "summary_embedding": [1.0, 0.0, 0.0],
            }
        }
    }
    newer = Document(source="a.md", document_id="policy-a", doc_version="2027-01", superseded=False)
    r_new = check_recency(newer, registry)
    assert r_new.passed
    assert r_new.details["relationship"] == "supersedes"

    older = Document(source="a.md", document_id="policy-a", doc_version="2023-01", superseded=True)
    r_old = check_recency(older, registry)
    assert not r_old.passed

    dup = Document(source="copy.md", document_id="policy-copy", doc_version="2026-06", superseded=False, document_hash="hash123")
    u_dup = check_uniqueness(dup, [0.0, 1.0, 0.0], registry, {}, [])
    assert not u_dup.passed
    assert u_dup.details["match_type"] == "exact"

    near_dup = Document(source="near.md", document_id="policy-near", doc_version="2026-06", superseded=False, document_hash="otherhash")
    u_near = check_uniqueness(near_dup, [0.999, 0.01, 0.0], registry, {}, [], threshold=0.95)
    assert not u_near.passed
    assert u_near.details["match_type"] == "near_duplicate"


def test_incremental_unchanged_embeds_zero_chunks(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    doc_file = corpus / "rules.md"
    doc_file.write_text(
        "---\ndocument_id: rules\ntitle: Academic Rules\ndoc_version: 2026\npage_count: 1\n---\n"
        "# Section 1\nStudents must maintain at least 80 percent attendance in every course.\n",
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    settings = IndexerSettings(
        embed_model="nomic-embed-text",
        chroma_host="localhost",
        chroma_port=8000,
        collection="test_coll",
        corpus_dir=str(corpus),
        chunk_size=100,
        chunk_overlap=10,
        ollama_url="http://localhost:11434",
        data_dir=str(data_dir),
        quarantine_dir=str(data_dir / "quarantine"),
        archive_dir=str(data_dir / "archive"),
        reports_dir=str(data_dir / "reports"),
        registry_path=str(data_dir / "registry.json"),
    )

    mock_coll = MagicMock()
    mock_client = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_coll

    with patch("pipeline.store.get_client", return_value=mock_client):
        c1 = run_pipeline(settings)
        assert c1 > 0
        c2 = run_pipeline(settings)
        assert c2 == 0  # Unchanged corpus must embed ZERO new chunks
