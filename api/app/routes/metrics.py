"""Prometheus metrics at /metrics and JSON summary at /api/metrics/summary (Part D3)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

router = APIRouter()

REQUESTS = Counter("rahbar_requests_total", "HTTP requests", ["path", "status"])
LATENCY = Histogram(
    "rahbar_request_seconds",
    "HTTP request latency",
    ["path"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60),
)

TOP1_SIMILARITY = Histogram(
    "rahbar_top1_similarity",
    "Top-1 retrieval cosine similarity distribution",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0),
)
ABSTENTIONS = Counter("rahbar_abstentions_total", "Total abstained answers")
CACHE_EVENTS = Counter("rahbar_cache_events_total", "Semantic cache hits and misses", ["outcome"])
STAGE_LATENCY = Histogram(
    "rahbar_stage_latency_seconds",
    "Latency per RAG pipeline stage",
    ["stage"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)
INJECTIONS_FLAGGED = Counter("rahbar_guardrail_injections_total", "Flagged prompt-injection attempts", ["stage"])


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(sorted_vals[lo], 4)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo), 4)


def summarize_traces(traces_path: Path) -> dict[str, Any]:
    if not traces_path.exists():
        return {"total_queries": 0, "message": "No trace records found."}

    records: list[dict[str, Any]] = []
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except Exception:
                continue

    if not records:
        return {"total_queries": 0}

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
    p95_stages = {s: _percentile(sorted(vals), 95) for s, vals in stage_latencies.items()}
    total = len(records)

    return {
        "total_queries": total,
        "top1_similarity_distribution": {
            "count": len(top1_sorted),
            "min": round(top1_sorted[0], 4) if top1_sorted else 0.0,
            "p50": _percentile(top1_sorted, 50),
            "p95": _percentile(top1_sorted, 95),
            "max": round(top1_sorted[-1], 4) if top1_sorted else 0.0,
            "mean": round(sum(top1_sorted) / len(top1_sorted), 4) if top1_sorted else 0.0,
        },
        "abstention_rate": round(abstentions / total, 4),
        "cache_hit_rate": round(cache_hits / total, 4),
        "p95_latency_ms_per_stage": p95_stages,
        "flagged_prompt_injections": injections_flagged,
    }


@router.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/api/metrics/summary")
def metrics_summary(request: Request) -> dict[str, Any]:
    settings = getattr(request.app.state, "settings", None)
    traces_file = settings.traces_file if settings else "traces/traces.jsonl"
    return summarize_traces(Path(traces_file))
