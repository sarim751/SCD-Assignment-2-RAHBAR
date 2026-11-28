"""Structured JSONL query tracing (Part D1): writes to stdout (kubectl logs) and persistent JSONL file."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("rahbar.trace")


def prompt_hash(prompt_text: str) -> str:
    return hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def build_generation_prompt(question: str, passages: list[Any]) -> str:
    """Construct the exact user prompt sent to the LLM so traces store the exact prompt."""
    evidence_lines = []
    for i, p in enumerate(passages, start=1):
        evidence_lines.append(
            f"[{i}] Source: {p.source} | Section: {p.section} | Page: {p.page or 'N/A'}\n"
            f"<passage_{i}>\n{p.text}\n</passage_{i}>"
        )
    evidence_block = "\n\n".join(evidence_lines)
    return (
        f"Here is the retrieved context from official university policy documents:\n"
        f"<context>\n{evidence_block}\n</context>\n\n"
        f"Student Question:\n<question>\n{question}\n</question>\n\n"
        f"Provide your response adhering strictly to the JSON schema."
    )


def emit_trace(record: dict[str, Any], traces_file: str) -> None:
    """Write one JSONL trace record to stdout (for kubectl logs) and append to traces_file."""
    record.setdefault("timestamp", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    line = json.dumps(record, ensure_ascii=False)
    # 1. Stdout for Kubernetes cluster observability (kubectl logs)
    print(line, flush=True)
    # 2. Persistent JSONL volume
    if traces_file:
        try:
            path = Path(traces_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception as exc:
            log.warning("failed to persist trace record", extra={"error": str(exc), "traces_file": traces_file})
