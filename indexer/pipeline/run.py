"""The indexer Job's entry point. It runs once and exits (section 4.2 & Part A RAGOps).

    python -m pipeline.run --dummy                  # three fake chunks, no model needed
    python -m pipeline.run                          # incremental ingestion + verification
    python -m pipeline.run --counts                 # show chunk counts grouped by document_id
    python -m pipeline.run --delete DOC_ID          # delete a document and prove 0 orphans
    python -m pipeline.run --rollback DOC_ID --to-version VER  # restore an archived version
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .config import IndexerSettings, get_settings
from .models import Chunk
from .paths import confined_path


def log(msg: str, **fields: object) -> None:
    print(
        json.dumps(
            {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "logger": "rahbar.indexer",
                "msg": msg,
                **fields,
            }
        ),
        flush=True,
    )


def _front_matter(path: Path) -> dict[str, str]:
    """Read `key: value` lines between leading '---' markers (used by eval/fixtures)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    meta: dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta


def discover(corpus_dir: str) -> list[tuple[Path, str, bool]]:
    """List (path, doc_version, superseded) for every document to index."""
    return [(e["path"], e["doc_version"], e["superseded"]) for e in discover_with_meta(corpus_dir)]


def discover_with_meta(corpus_dir: str) -> list[dict[str, Any]]:
    """Discover documents with full metadata from _index.json or front-matter."""
    root = Path(corpus_dir)
    index = root / "_index.json"
    if index.exists():
        entries = json.loads(index.read_text(encoding="utf-8"))
        corpus_files = {path.relative_to(root): path for path in root.rglob("*") if path.is_file()}
        out: list[dict[str, Any]] = []
        for e in entries:
            # Use the manifest to select an existing corpus entry, never to open a path.
            candidate = corpus_files.get(Path(e["file"]))
            if candidate is None:
                log("missing file skipped", document_id=e.get("document_id") or e["file"])
                continue
            p = confined_path(root, candidate)
            out.append(
                {
                    "path": p,
                    "document_id": str(e.get("document_id") or e["file"]),
                    "title": str(e.get("title") or e.get("name") or e["file"]),
                    "doc_version": str(e.get("doc_version", "unknown")),
                    "superseded": bool(e.get("superseded", False)),
                    "page_count": e.get("page_count"),
                    "expected_min_chars": e.get("expected_min_chars"),
                    "source": str(e.get("source") or e["file"]),
                }
            )
        return out

    found: list[dict[str, Any]] = []
    for path in sorted(root.glob("*")):
        if path.suffix.lower() not in {".pdf", ".md", ".html", ".txt"}:
            continue
        if path.name.lower().startswith("readme") or path.name.startswith("_"):
            continue
        path = confined_path(root, path)
        meta = _front_matter(path) if path.suffix.lower() in {".md", ".txt"} else {}
        found.append(
            {
                "path": path,
                "document_id": meta.get("document_id", path.name),
                "title": meta.get("title", path.name),
                "doc_version": meta.get("doc_version", "unknown"),
                "superseded": meta.get("superseded", "false").lower() == "true",
                "page_count": int(meta["page_count"]) if meta.get("page_count", "").isdigit() else None,
                "source": meta.get("source", path.name),
            }
        )
    return found


def run_pipeline(settings: IndexerSettings, prune: bool = False) -> int:
    from .chunk import chunk
    from .clean import clean
    from .embed import embed
    from .extract import extract
    from .registry import archive_document, load_registry, save_registry
    from .store import delete_document_chunks, set_document_superseded, store
    from .verify import (
        compute_file_hash,
        quarantine_file,
        verify_document,
        write_verification_report,
    )

    entries = discover_with_meta(settings.corpus_dir)
    if not entries:
        raise SystemExit(f"no documents found in {settings.corpus_dir}")

    registry_path = Path(settings.registry_path)
    registry = load_registry(registry_path)
    quarantine_dir = Path(settings.quarantine_dir)
    archive_dir = Path(settings.archive_dir)
    reports_dir = Path(settings.reports_dir)

    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    verification_records = []
    batch_hashes: dict[str, str] = {}
    batch_vecs: list[tuple[str, list[float]]] = []

    all_chunks: list[Chunk] = []
    skipped_unchanged = 0
    updated_docs = 0
    quarantined_docs = 0

    for entry in entries:
        path: Path = entry["path"]
        doc_id: str = entry["document_id"]
        doc_version: str = entry["doc_version"]
        superseded: bool = entry["superseded"]
        title: str = entry["title"]

        if not path.exists():
            log("missing file skipped", document_id=doc_id, path=str(path))
            continue

        file_hash = compute_file_hash(path)
        existing = registry.get("documents", {}).get(doc_id)

        # Incremental check: unchanged active/superseded document -> skip embedding completely!
        if (
            existing
            and existing.get("document_hash") == file_hash
            and existing.get("document_version") == doc_version
            and existing.get("status") in ("active", "superseded")
            and bool(existing.get("superseded", False)) == superseded
        ):
            skipped_unchanged += 1
            batch_hashes[file_hash] = doc_id
            if existing.get("summary_embedding"):
                batch_vecs.append((doc_id, existing["summary_embedding"]))
            log("unchanged document skipped", document_id=doc_id, version=doc_version, embedded_chunks=0)
            continue

        # 1. Extract & Clean
        doc = clean(extract(str(path), doc_version, superseded))
        doc.document_id = doc_id
        doc.title = title
        doc.document_hash = file_hash
        doc.ingestion_timestamp = now_iso
        if entry.get("page_count"):
            doc.page_count = int(entry["page_count"])
        else:
            doc.page_count = len(doc.pages)

        # Compute summary embedding for near-duplicate detection
        summary_text = " ".join(p.text for p in doc.pages)[:1500].strip()
        doc_vec = embed([summary_text], settings)[0] if summary_text else []

        # 2. Verify (Part A1) BEFORE chunking
        record = verify_document(
            doc=doc,
            raw_path=path,
            meta=entry,
            doc_vec=doc_vec,
            registry=registry,
            batch_hashes=batch_hashes,
            batch_vecs=batch_vecs,
            near_dup_threshold=settings.near_dup_threshold,
        )
        verification_records.append(record)

        if record.decision == "QUARANTINED":
            quarantined_docs += 1
            quarantine_file(path, quarantine_dir, record)
            registry["documents"][doc_id] = {
                "document_id": doc_id,
                "source": doc.source,
                "title": title,
                "document_version": doc_version,
                "document_hash": file_hash,
                "status": "quarantined",
                "ingestion_timestamp": now_iso,
            }
            log(
                "document quarantined",
                document_id=doc_id,
                quality=record.quality.passed,
                completeness=record.completeness.passed,
                recency=record.recency.passed,
                uniqueness=record.uniqueness.passed,
            )
            continue

        # Accepted! Track in batch for intra-batch duplicate detection
        batch_hashes[file_hash] = doc_id
        if doc_vec:
            batch_vecs.append((doc_id, doc_vec))

        # 3. Handle lifecycle updates (modified or newer version)
        if existing and existing.get("status") == "active":
            rel = record.recency.details.get("relationship")
            old_ver = str(existing.get("document_version", ""))
            if rel == "supersedes" and old_ver:
                # Archive old version and mark its chunks superseded in Chroma
                old_src = Path(existing.get("source_path", str(path))).resolve()
                roots = (Path(settings.corpus_dir), Path(settings.data_dir), archive_dir)
                if not any(old_src.is_relative_to(root.resolve()) for root in roots):
                    raise ValueError("Previous source is outside the configured corpus, data, and archive directories")
                archive_document(old_src, archive_dir, doc_id, old_ver, existing)
                set_document_superseded(settings, doc_id, superseded=True, doc_version=old_ver)
                log("archived superseded version", document_id=doc_id, old_version=old_ver, new_version=doc_version)
            else:
                # Same version modified -> replace only this document's chunks
                deleted = delete_document_chunks(settings, doc_id)
                log("replaced modified document chunks", document_id=doc_id, deleted_chunks=deleted)

        # 4. Chunk
        pieces = chunk(doc, settings.chunk_size, settings.chunk_overlap)
        # Ensure chunk IDs include version so superseded & new versions never collide
        for c in pieces:
            c.id = f"{doc_id}--v{doc_version}--{c.id}"
        log("chunked", document_id=doc_id, source=path.name, chunks=len(pieces))
        all_chunks.extend(pieces)
        updated_docs += 1

        # Update registry entry
        registry["documents"][doc_id] = {
            "document_id": doc_id,
            "source": doc.source,
            "source_path": str(path),
            "title": title,
            "document_version": doc_version,
            "document_hash": file_hash,
            "page_count": doc.page_count,
            "superseded": superseded,
            "status": "superseded" if superseded else "active",
            "ingestion_timestamp": now_iso,
            "chunk_ids": [c.id for c in pieces],
            "summary_embedding": doc_vec,
        }

    # Optional pruning of documents removed from corpus_dir
    if prune:
        seen_ids = {e["document_id"] for e in entries}
        for reg_id, reg_info in list(registry.get("documents", {}).items()):
            if reg_info.get("status") == "active" and reg_id not in seen_ids:
                deleted = delete_document_chunks(settings, reg_id)
                reg_info["status"] = "deleted"
                log("pruned deleted document", document_id=reg_id, deleted_chunks=deleted)

    # 5. Embed & Store only new/updated chunks
    embedded_count = 0
    if all_chunks:
        vectors = embed([c.text for c in all_chunks], settings)
        embedded_count = store(all_chunks, vectors, settings)
    else:
        log("no new chunks to embed", skipped_unchanged=skipped_unchanged, embedded_chunks=0)

    report_path = write_verification_report(verification_records, reports_dir, run_id)
    save_registry(registry_path, registry)
    log(
        "ingestion summary",
        run_id=run_id,
        skipped_unchanged=skipped_unchanged,
        updated_docs=updated_docs,
        quarantined_docs=quarantined_docs,
        embedded_chunks=embedded_count,
        verification_report=str(report_path),
    )
    return embedded_count


def run_rollback(settings: IndexerSettings, document_id: str, to_version: str) -> int:
    from .chunk import chunk
    from .clean import clean
    from .embed import embed
    from .extract import extract
    from .registry import find_archived_version, load_registry, save_registry
    from .store import set_document_superseded, store

    archive_dir = Path(settings.archive_dir)
    registry_path = Path(settings.registry_path)
    registry = load_registry(registry_path)

    found = find_archived_version(archive_dir, document_id, to_version)
    if not found:
        log("rollback target not found in archive", document_id=document_id, to_version=to_version)
        return 1

    archived_file, old_meta = found
    # Mark current active chunks of this document as superseded
    set_document_superseded(settings, document_id, superseded=True)
    # Try un-superseding existing archived chunks in Chroma first
    restored = set_document_superseded(settings, document_id, superseded=False, doc_version=to_version)
    if restored == 0:
        # Re-index from archived file if chunks were not present
        doc = clean(extract(str(archived_file), to_version, False))
        doc.document_id = document_id
        doc.title = old_meta.get("title", document_id)
        doc.document_hash = old_meta.get("document_hash", "")
        doc.ingestion_timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        pieces = chunk(doc, settings.chunk_size, settings.chunk_overlap)
        for c in pieces:
            c.id = f"{document_id}--v{to_version}--{c.id}"
        vectors = embed([c.text for c in pieces], settings)
        restored = store(pieces, vectors, settings)

    old_meta["status"] = "active"
    old_meta["superseded"] = False
    registry["documents"][document_id] = old_meta
    save_registry(registry_path, registry)
    log("rollback completed", document_id=document_id, restored_version=to_version, restored_chunks=restored)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the RAHBAR index, then exit.")
    parser.add_argument("--dummy", action="store_true", help="write three fake chunks")
    parser.add_argument("--prune", action="store_true", help="delete chunks for documents removed from corpus")
    parser.add_argument("--counts", action="store_true", help="print chunk counts grouped by document_id")
    parser.add_argument("--delete", metavar="DOC_ID", help="delete all chunks for DOC_ID")
    parser.add_argument("--rollback", metavar="DOC_ID", help="rollback DOC_ID to an archived version")
    parser.add_argument("--to-version", metavar="VER", help="target archived version for --rollback")
    args = parser.parse_args()
    settings = get_settings()

    if args.counts:
        from .store import count_chunks_by_document_id

        counts = count_chunks_by_document_id(settings)
        print(json.dumps({"chunk_counts_by_document_id": counts, "total_chunks": sum(counts.values())}, indent=2))
        return 0

    if args.delete:
        from .registry import load_registry, save_registry
        from .store import count_chunks_by_document_id, delete_document_chunks

        deleted = delete_document_chunks(settings, args.delete)
        reg_path = Path(settings.registry_path)
        reg = load_registry(reg_path)
        if args.delete in reg.get("documents", {}):
            reg["documents"][args.delete]["status"] = "deleted"
            save_registry(reg_path, reg)
        counts = count_chunks_by_document_id(settings)
        print(
            json.dumps(
                {
                    "deleted_document_id": args.delete,
                    "deleted_chunks": deleted,
                    "orphan_chunks_remaining": counts.get(args.delete, 0),
                    "chunk_counts_by_document_id": counts,
                },
                indent=2,
            )
        )
        return 0

    if args.rollback:
        if not args.to_version:
            parser.error("--rollback requires --to-version")
        return run_rollback(settings, args.rollback, args.to_version)

    log(
        "indexer starting",
        dummy=args.dummy,
        embed_model=settings.embed_model,
        collection=settings.collection,
        chroma=f"{settings.chroma_host}:{settings.chroma_port}",
        pod=os.environ.get("HOSTNAME", "-"),
    )
    started = time.perf_counter()
    try:
        if args.dummy:
            from .dummy import write_dummy_index
            from .store import get_client

            count = write_dummy_index(settings, get_client(settings))
        else:
            count = run_pipeline(settings, prune=args.prune)
    except NotImplementedError as exc:
        log("indexer stage not implemented yet", error=str(exc))
        return 2
    log("indexer finished", chunks=count, seconds=round(time.perf_counter() - started, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
