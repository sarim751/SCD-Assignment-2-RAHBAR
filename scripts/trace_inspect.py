#!/usr/bin/env python3
"""Part D2: Trace reconstruction tool.

Reconstructs the exact query, retrieved chunks + metadata, prompt/context,
model details, generated response, and guardrail actions purely from stored traces.

Usage:
    python scripts/trace_inspect.py --trace-id <TRACE_ID> [--traces-file traces/traces.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def find_trace(traces_file: Path, trace_id: str) -> dict[str, Any] | None:
    if not traces_file.exists():
        return None
    for line in traces_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("trace_id") == trace_id:
            return rec
    return None


def print_trace_report(rec: dict[str, Any]) -> None:
    print("=" * 72)
    print(f"TRACE ID       : {rec.get('trace_id')}")
    print(f"TIMESTAMP      : {rec.get('timestamp')}")
    print(f"CACHE STATUS   : {rec.get('cache_status')}")
    print(f"EMBEDDING MODEL: {rec.get('embedding_model')} (version: {rec.get('embedding_version')})")
    print(f"COLLECTION     : {rec.get('collection')}")
    print(f"LLM MODEL      : {rec.get('llm_model')} | PARAMS: {json.dumps(rec.get('llm_parameters'))}")
    print(f"FILTERS APPLIED: {json.dumps(rec.get('filters_applied'))}")
    print(f"LATENCY (ms)   : {json.dumps(rec.get('latency_ms'))}")
    print("-" * 72)
    print(f"ORIGINAL QUERY : {rec.get('user_query')}")
    if rec.get("rewritten_query"):
        print(f"REWRITTEN QUERY: {rec.get('rewritten_query')}")
    print("-" * 72)
    print("RETRIEVED CHUNKS & METADATA:")
    chunks = rec.get("retrieved_chunks") or []
    if not chunks:
        print("  (none - cache hit or no retrieval)")
    for i, c in enumerate(chunks, start=1):
        print(
            f"  [{i}] chunk_id={c.get('chunk_id')} | doc_id={c.get('document_id')} | "
            f"ver={c.get('document_version')} | source={c.get('source')} | "
            f"section={c.get('section')} | page={c.get('page')} | score={c.get('score')}"
        )
    print("-" * 72)
    print(f"PROMPT HASH    : {rec.get('prompt_hash')}")
    print("EXACT PROMPT / CONTEXT USED:")
    print(rec.get("prompt") or "(not stored / cache hit)")
    print("-" * 72)
    print("GENERATED RESPONSE:")
    resp = rec.get("response") or {}
    print(f"  answered_from_context: {resp.get('answered_from_context')} | confidence: {resp.get('confidence')}")
    print(f"  answer: {resp.get('answer')}")
    print(f"  citations: {json.dumps(rec.get('citations'))}")
    print("-" * 72)
    print("GUARDRAIL ACTIONS:")
    for g in rec.get("guardrail_actions") or []:
        print(
            f"  - stage={g.get('stage')} | detected={g.get('detected')} | "
            f"action={g.get('action')} | reason={g.get('reason')}"
            + (f" | doc={g.get('document_id')} chunk={g.get('chunk_id')}" if g.get("chunk_id") else "")
        )
    print("=" * 72)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and reconstruct a RAHBAR query trace by trace_id.")
    parser.add_argument("--trace-id", required=True, help="The trace_id to inspect")
    parser.add_argument("--traces-file", default="traces/traces.jsonl", help="Path to JSONL traces file")
    args = parser.parse_args()

    rec = find_trace(Path(args.traces_file), args.trace_id)
    if not rec:
        print(f"Trace '{args.trace_id}' not found in {args.traces_file}", file=sys.stderr)
        return 1

    print_trace_report(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
