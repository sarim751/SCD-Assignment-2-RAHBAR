#!/usr/bin/env python3
"""Part D3: Trace monitoring metrics summarizer over a configurable time window.

Usage:
    python scripts/trace_metrics.py --traces-file traces/traces.jsonl [--window-minutes 60]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_vals[lo], 4)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo), 4)


def _parse_ts(ts_str: str) -> datetime | None:
    if not ts_str:
        return None
    try:
        return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    except ValueError:
        return None


def compute_metrics(traces_path: Path, window_minutes: int | None = None) -> dict[str, Any]:
    if not traces_path.exists():
        return {"error": f"Traces file not found: {traces_path}", "total_queries": 0}

    cutoff = None
    if window_minutes is not None and window_minutes > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=window_minutes)

    records: list[dict[str, Any]] = []
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if cutoff:
            ts = _parse_ts(rec.get("timestamp", ""))
            if ts and ts < cutoff:
                continue
        records.append(rec)

    total = len(records)
    if total == 0:
        return {"total_queries": 0, "window_minutes": window_minutes}

    top1_scores: list[float] = []
    abstentions = 0
    cache_hits = 0
    injections_flagged = 0
    stage_latencies: dict[str, list[float]] = {}

    for rec in records:
        chunks = rec.get("retrieved_chunks") or []
        if chunks:
            top1_scores.append(float(chunks[0].get("score", 0.0)))
        if not rec.get("response", {}).get("answered_from_context", True):
            abstentions += 1
        if rec.get("cache_status") == "hit":
            cache_hits += 1
        for g in rec.get("guardrail_actions") or []:
            if g.get("detected"):
                injections_flagged += 1
        for stage, ms in (rec.get("latency_ms") or {}).items():
            stage_latencies.setdefault(stage, []).append(float(ms))

    top1_sorted = sorted(top1_scores)
    return {
        "window_minutes": window_minutes,
        "total_queries": total,
        "top1_similarity_distribution": {
            "count": len(top1_sorted),
            "min": round(top1_sorted[0], 4) if top1_sorted else 0.0,
            "p25": _percentile(top1_sorted, 25),
            "p50": _percentile(top1_sorted, 50),
            "p75": _percentile(top1_sorted, 75),
            "p95": _percentile(top1_sorted, 95),
            "max": round(top1_sorted[-1], 4) if top1_sorted else 0.0,
            "mean": round(sum(top1_sorted) / len(top1_sorted), 4) if top1_sorted else 0.0,
        },
        "abstention_rate": round(abstentions / total, 4),
        "cache_hit_rate": round(cache_hits / total, 4),
        "p95_latency_ms_per_stage": {s: _percentile(sorted(v), 95) for s, v in sorted(stage_latencies.items())},
        "flagged_prompt_injections": injections_flagged,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize RAHBAR trace logs over a time window.")
    parser.add_argument("--traces-file", default="traces/traces.jsonl", help="Path to traces JSONL file")
    parser.add_argument("--window-minutes", type=int, default=None, help="Only include traces from the last N minutes")
    args = parser.parse_args()

    summary = compute_metrics(Path(args.traces_file), args.window_minutes)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
