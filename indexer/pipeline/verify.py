"""Stage 1.5: Verify. Runs after extraction and before chunking (Part A1).

Four independent checks per document:
1. QUALITY: empty, garbled/corrupted text, failed extraction.
2. COMPLETENESS: required metadata (source, title, date/version, page_count) and non-truncated text.
3. RECENCY: newer version detection & superseded relationship.
4. UNIQUENESS: exact duplicate by SHA-256 hash, near-duplicate by embedding similarity.

Documents that fail any check are moved/copied to quarantine and never indexed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import Document


@dataclass
class CheckResult:
    passed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationRecord:
    document_id: str
    source: str
    title: str
    document_version: str
    document_hash: str
    page_count: int
    quality: CheckResult
    completeness: CheckResult
    recency: CheckResult
    uniqueness: CheckResult
    decision: str  # "ACCEPTED" or "QUARANTINED"
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "source": self.source,
            "title": self.title,
            "document_version": self.document_version,
            "document_hash": self.document_hash,
            "page_count": self.page_count,
            "decision": self.decision,
            "timestamp": self.timestamp,
            "checks": {
                "quality": asdict(self.quality),
                "completeness": asdict(self.completeness),
                "recency": asdict(self.recency),
                "uniqueness": asdict(self.uniqueness),
            },
        }


def compute_file_hash(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _cosine_similarity(v1: list[float], v2: list[float]) -> float:
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = math.sqrt(sum(a * a for a in v1))
    n2 = math.sqrt(sum(b * b for b in v2))
    return dot / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0


def _parse_version_tuple(ver: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", ver or "")
    return tuple(int(n) for n in nums) if nums else (0,)


def check_quality(doc: Document, raw_path: Path) -> CheckResult:
    """Detect empty documents, garbled/corrupted text, or failed extraction."""
    if not doc.pages:
        return CheckResult(passed=False, reason="Failed extraction or empty document: 0 pages extracted.")

    full_text = "\n".join(p.text for p in doc.pages).strip()
    if len(full_text) < 40:
        return CheckResult(
            passed=False,
            reason=f"Empty or insufficient text extracted ({len(full_text)} chars).",
            details={"char_count": len(full_text)},
        )

    # Garbled / corrupted text detection: replacement characters or very low printable-alnum ratio
    replacement_count = full_text.count("\ufffd")
    control_count = sum(1 for c in full_text if ord(c) < 32 and c not in "\n\r\t")
    alnum_count = sum(1 for c in full_text if c.isalnum() or c.isspace())
    alnum_ratio = alnum_count / max(len(full_text), 1)

    if replacement_count > 5 or (replacement_count / max(len(full_text), 1)) > 0.02:
        return CheckResult(
            passed=False,
            reason=f"Garbled/corrupted text detected ({replacement_count} replacement characters).",
            details={"replacement_count": replacement_count, "alnum_ratio": round(alnum_ratio, 4)},
        )

    if control_count > 10 or alnum_ratio < 0.60:
        return CheckResult(
            passed=False,
            reason=f"Corrupted or non-textual content (alphanumeric ratio {alnum_ratio:.2f} < 0.60).",
            details={"control_count": control_count, "alnum_ratio": round(alnum_ratio, 4)},
        )

    return CheckResult(
        passed=True,
        reason="Text extraction succeeded with clean readable content.",
        details={"char_count": len(full_text), "alnum_ratio": round(alnum_ratio, 4)},
    )


def check_completeness(doc: Document, meta: dict[str, Any]) -> CheckResult:
    """Verify presence of source, title, date/version, page_count, and non-truncated text."""
    missing: list[str] = []
    source = meta.get("source") or meta.get("file") or doc.source
    title = meta.get("title") or meta.get("name") or doc.title
    version = meta.get("doc_version") or meta.get("date") or doc.doc_version
    page_count = meta.get("page_count", doc.page_count or len(doc.pages))

    if not source or str(source).strip().lower() in {"", "unknown"}:
        missing.append("source")
    if not title or str(title).strip().lower() in {"", "unknown"}:
        missing.append("title")
    if not version or str(version).strip().lower() in {"", "unknown", "none"}:
        missing.append("date/version")
    if not page_count or int(page_count) <= 0:
        missing.append("page_count")

    if missing:
        return CheckResult(
            passed=False,
            reason=f"Missing required metadata fields: {', '.join(missing)}.",
            details={"missing_fields": missing},
        )

    full_text = "\n".join(p.text for p in doc.pages).strip()
    truncation_markers = ["[truncated]", "...truncated", "unexpected eof", "incomplete extraction"]
    lower_tail = full_text[-300:].lower()
    for marker in truncation_markers:
        if marker in lower_tail or marker in full_text.lower():
            return CheckResult(
                passed=False,
                reason=f"Truncated document text detected (marker '{marker}').",
                details={"marker": marker},
            )

    if meta.get("expected_min_chars") and len(full_text) < int(meta["expected_min_chars"]):
        return CheckResult(
            passed=False,
            reason=f"Document appears truncated ({len(full_text)} < expected {meta['expected_min_chars']} chars).",
        )

    return CheckResult(
        passed=True,
        reason="All required metadata present and document text is complete.",
        details={"source": source, "title": title, "version": version, "page_count": int(page_count)},
    )


def check_recency(doc: Document, registry: dict[str, Any]) -> CheckResult:
    """Detect whether a newer version of the same document already exists or if this supersedes an older one."""
    docs = registry.get("documents", {})
    existing = docs.get(doc.document_id)
    if not existing or existing.get("status") == "deleted":
        return CheckResult(
            passed=True,
            reason="No prior version exists in registry; treating as current.",
            details={"relationship": "new"},
        )

    existing_ver = str(existing.get("document_version", "0"))
    incoming_ver = str(doc.doc_version)

    # If the incoming document is explicitly flagged superseded in manifest and an active newer version exists
    if doc.superseded and _parse_version_tuple(incoming_ver) < _parse_version_tuple(existing_ver):
        return CheckResult(
            passed=False,
            reason=f"Superseded version ({incoming_ver}) is older than active version ({existing_ver}).",
            details={"relationship": "older_than_active", "active_version": existing_ver, "incoming_version": incoming_ver},
        )

    if _parse_version_tuple(incoming_ver) < _parse_version_tuple(existing_ver):
        return CheckResult(
            passed=False,
            reason=f"Incoming version ({incoming_ver}) is older than existing version ({existing_ver}).",
            details={"relationship": "stale", "existing_version": existing_ver, "incoming_version": incoming_ver},
        )

    if _parse_version_tuple(incoming_ver) > _parse_version_tuple(existing_ver):
        return CheckResult(
            passed=True,
            reason=f"Newer version ({incoming_ver}) supersedes existing version ({existing_ver}).",
            details={"relationship": "supersedes", "superseded_version": existing_ver, "new_version": incoming_ver},
        )

    return CheckResult(
        passed=True,
        reason=f"Version ({incoming_ver}) matches current registered version.",
        details={"relationship": "same_version", "version": incoming_ver},
    )


def check_uniqueness(
    doc: Document,
    doc_vec: list[float],
    registry: dict[str, Any],
    batch_hashes: dict[str, str],
    batch_vecs: list[tuple[str, list[float]]],
    threshold: float = 0.95,
) -> CheckResult:
    """Detect exact duplicates via SHA-256 hash and near-duplicates via embedding similarity."""
    # 1. Exact duplicate within current batch (different document_id)
    if doc.document_hash in batch_hashes and batch_hashes[doc.document_hash] != doc.document_id:
        match_id = batch_hashes[doc.document_hash]
        return CheckResult(
            passed=False,
            reason=f"Exact duplicate of '{match_id}' in current batch (identical SHA-256 hash).",
            details={"match_type": "exact", "matching_document": match_id, "similarity": 1.0},
        )

    # 2. Exact duplicate against already-indexed active documents (different document_id)
    for reg_id, reg_info in registry.get("documents", {}).items():
        if reg_info.get("status") not in ("active", "superseded"):
            continue
        if reg_id != doc.document_id and reg_info.get("document_hash") == doc.document_hash:
            return CheckResult(
                passed=False,
                reason=f"Exact duplicate of indexed document '{reg_id}' (identical SHA-256 hash).",
                details={"match_type": "exact", "matching_document": reg_id, "similarity": 1.0},
            )

    # 3. Near-duplicate via embedding similarity (excluding same document_id updates)
    best_sim = 0.0
    best_match = ""
    if doc_vec:
        for other_id, other_vec in batch_vecs:
            if other_id == doc.document_id:
                continue
            sim = _cosine_similarity(doc_vec, other_vec)
            if sim > best_sim:
                best_sim = sim
                best_match = other_id

        for reg_id, reg_info in registry.get("documents", {}).items():
            if reg_id == doc.document_id or reg_info.get("status") != "active":
                continue
            reg_vec = reg_info.get("summary_embedding")
            if reg_vec:
                sim = _cosine_similarity(doc_vec, reg_vec)
                if sim > best_sim:
                    best_sim = sim
                    best_match = reg_id

    if best_match and best_sim >= threshold:
        return CheckResult(
            passed=False,
            reason=f"Near-duplicate of '{best_match}' (cosine similarity {best_sim:.4f} >= {threshold}).",
            details={"match_type": "near_duplicate", "matching_document": best_match, "similarity": round(best_sim, 4)},
        )

    return CheckResult(
        passed=True,
        reason="Document is unique (no exact or near-duplicate detected).",
        details={"max_similarity": round(best_sim, 4), "closest_document": best_match or None},
    )


def verify_document(
    doc: Document,
    raw_path: Path,
    meta: dict[str, Any],
    doc_vec: list[float],
    registry: dict[str, Any],
    batch_hashes: dict[str, str],
    batch_vecs: list[tuple[str, list[float]]],
    near_dup_threshold: float = 0.95,
) -> VerificationRecord:
    """Run all 4 independent verification checks and return a VerificationRecord."""
    q_res = check_quality(doc, raw_path)
    c_res = check_completeness(doc, meta)
    r_res = check_recency(doc, registry)
    u_res = check_uniqueness(doc, doc_vec, registry, batch_hashes, batch_vecs, threshold=near_dup_threshold)

    passed_all = q_res.passed and c_res.passed and r_res.passed and u_res.passed
    decision = "ACCEPTED" if passed_all else "QUARANTINED"

    return VerificationRecord(
        document_id=doc.document_id,
        source=doc.source,
        title=doc.title,
        document_version=doc.doc_version,
        document_hash=doc.document_hash,
        page_count=doc.page_count,
        quality=q_res,
        completeness=c_res,
        recency=r_res,
        uniqueness=u_res,
        decision=decision,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def quarantine_file(src_path: Path, quarantine_dir: Path, record: VerificationRecord) -> Path:
    """Move/copy a failed document into the quarantine folder alongside its failure record."""
    from .paths import confined_path

    quarantine_dir.mkdir(parents=True, exist_ok=True)
    dest = confined_path(quarantine_dir, quarantine_dir / src_path.name)
    if src_path.is_file():
        shutil.copy2(src_path, dest)
    reason_file = confined_path(quarantine_dir, quarantine_dir / f"{src_path.name}.verification.json")
    reason_file.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    return dest


def write_verification_report(
    records: list[VerificationRecord],
    reports_dir: Path,
    run_id: str,
) -> Path:
    """Persist a structured verification report JSON file for the ingestion run."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    accepted = sum(1 for r in records if r.decision == "ACCEPTED")
    quarantined = sum(1 for r in records if r.decision == "QUARANTINED")
    report = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_documents": len(records),
        "accepted": accepted,
        "quarantined": quarantined,
        "records": [r.to_dict() for r in records],
    }
    report_path = reports_dir / f"verification_{run_id}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    latest_path = reports_dir / "latest_verification.json"
    latest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path
