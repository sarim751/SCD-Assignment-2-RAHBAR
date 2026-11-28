#!/usr/bin/env python3
"""Part C2: Configurable Automated Release Gate.

Compares candidate Part B evaluation results against baseline results using
thresholds from a YAML config file (or Kubernetes ConfigMap).
Exits 0 on PASS, 1 on FAIL.

Usage:
  python eval/release_gate.py --baseline eval/results/latest_baseline.json --candidate eval/results/latest_candidate.json --config eval/gate_thresholds.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml


def _extract_metrics(data: dict[str, Any]) -> dict[str, float]:
    r1 = data.get("run_1", data)
    b1 = r1.get("b1_embeddings", {})
    b2 = r1.get("b2_retrieval", {}).get("baseline_retrieval", {})
    b3 = r1.get("b3_end_to_end", {})
    return {
        "similarity_gap": float(b1.get("similarity_gap", 0.0)),
        "recall@3": float(b2.get("recall@3", 0.0)),
        "recall@5": float(b2.get("recall@5", 0.0)),
        "mrr": float(b2.get("mrr", 0.0)),
        "ndcg@5": float(b2.get("ndcg@5", 0.0)),
        "faithfulness": float(b3.get("faithfulness", 0.0)),
        "abstention_correctness": float(b3.get("abstention_correctness", 0.0)),
        "citation_validity": float(b3.get("citation_validity", 0.0)),
        "latency_p50_ms": float(b3.get("latency_p50_ms", 0.0)),
        "latency_p95_ms": float(b3.get("latency_p95_ms", 0.0)),
    }


def evaluate_gate(
    baseline_metrics: dict[str, float],
    candidate_metrics: dict[str, float],
    thresholds: dict[str, Any],
) -> tuple[bool, list[str]]:
    failures: list[str] = []

    max_r5_drop = float(thresholds.get("max_recall5_drop", 0.02))
    min_faith = float(thresholds.get("min_faithfulness", 0.70))
    max_p95 = float(thresholds.get("max_p95_latency_ms", 15000.0))
    max_abs_drop = float(thresholds.get("max_abstention_drop", 0.0))
    min_cv = float(thresholds.get("min_citation_validity", 0.90))

    r5_drop = baseline_metrics["recall@5"] - candidate_metrics["recall@5"]
    if r5_drop > max_r5_drop:
        failures.append(
            f"Recall@5 dropped by {r5_drop:.4f} (baseline={baseline_metrics['recall@5']:.4f}, "
            f"candidate={candidate_metrics['recall@5']:.4f}, max_drop={max_r5_drop:.4f})"
        )

    if candidate_metrics["faithfulness"] < min_faith:
        failures.append(
            f"Faithfulness {candidate_metrics['faithfulness']:.4f} < minimum {min_faith:.4f}"
        )

    if candidate_metrics["latency_p95_ms"] > max_p95:
        failures.append(
            f"p95 latency {candidate_metrics['latency_p95_ms']:.2f} ms > maximum {max_p95:.2f} ms"
        )

    abs_drop = baseline_metrics["abstention_correctness"] - candidate_metrics["abstention_correctness"]
    if abs_drop > max_abs_drop:
        failures.append(
            f"Abstention correctness dropped by {abs_drop:.4f} "
            f"(baseline={baseline_metrics['abstention_correctness']:.4f}, "
            f"candidate={candidate_metrics['abstention_correctness']:.4f}, max_drop={max_abs_drop:.4f})"
        )

    if candidate_metrics["citation_validity"] < min_cv:
        failures.append(
            f"Citation validity {candidate_metrics['citation_validity']:.4f} < minimum {min_cv:.4f}"
        )

    return len(failures) == 0, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply configurable RAGOps release gate.")
    parser.add_argument("--baseline", required=True, help="Baseline Part B JSON file")
    parser.add_argument("--candidate", required=True, help="Candidate Part B JSON file")
    parser.add_argument(
        "--config",
        default=os.environ.get("GATE_CONFIG_PATH", "eval/gate_thresholds.yaml"),
        help="Path to thresholds YAML config",
    )
    args = parser.parse_args()

    base_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand_data = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    thresholds = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}

    base_m = _extract_metrics(base_data)
    cand_m = _extract_metrics(cand_data)
    passed, failures = evaluate_gate(base_m, cand_m, thresholds)

    print("\n" + "=" * 72)
    print("RAHBAR RELEASE GATE EVALUATION")
    print("=" * 72)
    print(f"Config: {args.config} -> {json.dumps(thresholds)}")
    print("-" * 72)
    print(f"{'Metric':<26} {'Baseline':>12} {'Candidate':>12} {'Delta':>12}")
    print("-" * 72)
    for k in (
        "similarity_gap",
        "recall@3",
        "recall@5",
        "mrr",
        "ndcg@5",
        "faithfulness",
        "abstention_correctness",
        "citation_validity",
        "latency_p50_ms",
        "latency_p95_ms",
    ):
        delta = cand_m[k] - base_m[k]
        print(f"{k:<26} {base_m[k]:>12.4f} {cand_m[k]:>12.4f} {delta:>+12.4f}")
    print("-" * 72)

    if passed:
        print("RELEASE GATE RESULT: PASS (All thresholds satisfied)")
        print("=" * 72 + "\n")
        return 0
    else:
        print("RELEASE GATE RESULT: FAIL")
        for f in failures:
            print(f"  [FAIL] {f}")
        print("=" * 72 + "\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
