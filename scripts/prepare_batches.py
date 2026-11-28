#!/usr/bin/env python3
"""Prepare data/batch_a/ from corpus/raw/ so Batch A and Batch B share the RAGOps data layout."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "corpus" / "raw"
BATCH_A = ROOT / "data" / "batch_a"


def main() -> None:
    BATCH_A.mkdir(parents=True, exist_ok=True)
    index_file = RAW_DIR / "_index.json"
    if not index_file.exists():
        raise SystemExit(f"Missing {index_file}; run `python corpus/fetch.py` first.")

    entries = json.loads(index_file.read_text(encoding="utf-8"))
    enriched = []
    for e in entries:
        src = RAW_DIR / e["file"]
        dst = BATCH_A / e["file"]
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
        item = dict(e)
        item.setdefault("document_id", e["file"])
        item.setdefault("title", e.get("name", e["file"]))
        enriched.append(item)

    (BATCH_A / "_index.json").write_text(json.dumps(enriched, indent=2), encoding="utf-8")
    print(f"Prepared {len(enriched)} Batch A documents in {BATCH_A}")


if __name__ == "__main__":
    main()
