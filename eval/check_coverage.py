#!/usr/bin/env python3
"""Part E: Live Query Coverage Evaluation and Drift Check.

Computes embedding similarity between each live user query and the closest
golden question. Exits non-zero (1) if coverage drops below `--min-coverage`.

Usage:
  python eval/check_coverage.py --golden eval/golden.jsonl --queries eval/datasets/live_queries.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx

if __package__:
    from .embeddings import cosine as _cosine
    from .embeddings import embed_texts
else:
    from embeddings import cosine as _cosine
    from embeddings import embed_texts

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"


def _infer_topic(query: str, explicit_topic: str = "") -> str:
    if explicit_topic:
        return explicit_topic
    q = query.lower()
    if any(k in q for k in ("gym", "badminton", "basketball", "cricket", "sport")):
        return "sports_facilities"
    if any(k in q for k in ("cafeteria", "canteen", "food", "lunch", "meal", "coffee")):
        return "cafeteria_dining"
    if any(k in q for k in ("alumni", "courier", "transcript", "attestation", "diploma")):
        return "alumni_career"
    if any(k in q for k in ("wifi", "eduroam", "password", "email")):
        return "campus_it_wifi"
    return "other"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate live query coverage against golden dataset.")
    parser.add_argument("--golden", default=str(EVAL_DIR / "golden.jsonl"))
    parser.add_argument("--queries", default=str(EVAL_DIR / "datasets" / "live_queries.jsonl"))
    parser.add_argument("--sim-threshold", type=float, default=0.70, help="Cosine similarity threshold for a query to be covered")
    parser.add_argument("--min-coverage", type=float, default=85.0, help="Minimum coverage percentage required (exits 1 if below)")
    parser.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://localhost:11434"))
    parser.add_argument("--embed-model", default=os.environ.get("EMBED_MODEL", "nomic-embed-text"))
    parser.add_argument("--api", default="", help="Optional API URL to also send live queries through the RAG pipeline")
    parser.add_argument("--label", default="before", help="Label for saved result file (e.g. before, after)")
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9_-]+", args.label) is None:
        parser.error("--label must contain only letters, numbers, underscores, or hyphens")

    golden = [json.loads(line) for line in Path(args.golden).read_text(encoding="utf-8").splitlines() if line.strip()]
    queries = [json.loads(line) for line in Path(args.queries).read_text(encoding="utf-8").splitlines() if line.strip()]

    if args.api:
        with httpx.Client(timeout=60.0) as client:
            for item in queries:
                try:
                    client.post(f"{args.api.rstrip('/')}/api/ask", json={"question": item["query"]})
                except Exception:
                    pass

    g_texts = [g["question"] for g in golden]
    q_texts = [q["query"] for q in queries]
    all_vecs = embed_texts(g_texts + q_texts, args.ollama_url, args.embed_model)
    g_vecs = all_vecs[: len(g_texts)]
    q_vecs = all_vecs[len(g_texts) :]

    covered = 0
    uncovered_list: list[dict[str, Any]] = []
    uncovered_by_topic: dict[str, list[str]] = defaultdict(list)
    details: list[dict[str, Any]] = []

    for q_obj, q_vec in zip(queries, q_vecs):
        best_sim = -1.0
        best_gold = ""
        for g_obj, g_vec in zip(golden, g_vecs):
            sim = _cosine(q_vec, g_vec)
            if sim > best_sim:
                best_sim = sim
                best_gold = g_obj["question"]
        is_cov = best_sim >= args.sim_threshold
        if is_cov:
            covered += 1
        else:
            topic = _infer_topic(q_obj["query"], q_obj.get("topic", ""))
            uncovered_list.append(
                {
                    "id": q_obj.get("id"),
                    "topic": topic,
                    "query": q_obj["query"],
                    "max_similarity": round(best_sim, 4),
                    "closest_golden": best_gold,
                }
            )
            uncovered_by_topic[topic].append(q_obj["query"])
        details.append(
            {
                "id": q_obj.get("id"),
                "query": q_obj["query"],
                "covered": is_cov,
                "max_similarity": round(best_sim, 4),
                "closest_golden": best_gold,
            }
        )

    total = len(queries)
    uncovered_count = total - covered
    coverage_pct = round((covered / total) * 100.0, 2) if total else 0.0

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "label": args.label,
        "golden_file": args.golden,
        "golden_count": len(golden),
        "sim_threshold": args.sim_threshold,
        "min_coverage_pct": args.min_coverage,
        "total_queries": total,
        "covered_queries": covered,
        "uncovered_queries": uncovered_count,
        "coverage_percentage": coverage_pct,
        "uncovered_by_topic": {k: v for k, v in sorted(uncovered_by_topic.items())},
        "uncovered_list": uncovered_list,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = RESULTS_DIR / f"coverage_{args.label}.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"RAHBAR QUERY COVERAGE REPORT ({args.label.upper()})")
    print("=" * 72)
    print(f"Golden Questions : {len(golden)}")
    print(f"Live Queries     : {total}")
    print(f"Sim Threshold    : {args.sim_threshold}")
    print(f"Covered          : {covered}/{total} ({coverage_pct:.2f}%)")
    print(f"Uncovered        : {uncovered_count}")
    if uncovered_by_topic:
        print("-" * 72)
        print("UNCOVERED TOPICS:")
        for topic, qs in sorted(uncovered_by_topic.items()):
            print(f"  [{topic}] ({len(qs)} queries)")
            for q in qs:
                print(f"    - {q}")
    print("-" * 72)
    print(f"Saved coverage report to {out_file}")

    if coverage_pct < args.min_coverage:
        print(f"COVERAGE CHECK: FAIL ({coverage_pct:.2f}% < {args.min_coverage:.2f}%)")
        print("=" * 72 + "\n")
        return 1

    print(f"COVERAGE CHECK: PASS ({coverage_pct:.2f}% >= {args.min_coverage:.2f}%)")
    print("=" * 72 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
