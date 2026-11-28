"""Persistent document registry and archive management for incremental ingestion and rollback."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .paths import archive_version_dir, confined_path


def load_registry(registry_path: Path) -> dict[str, Any]:
    if registry_path.exists():
        try:
            data = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "documents" in data:
                return data
        except Exception:
            pass
    return {"documents": {}, "history": []}


def save_registry(registry_path: Path, registry: dict[str, Any]) -> None:
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def archive_document(
    src_path: Path,
    archive_dir: Path,
    document_id: str,
    doc_version: str,
    metadata: dict[str, Any],
) -> Path:
    """Copy a superseded document and its metadata into data/archive/<document_id>/<version>/."""
    dest_dir = archive_version_dir(archive_dir, document_id, doc_version)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if src_path.exists():
        shutil.copy2(src_path, confined_path(dest_dir, dest_dir / src_path.name))
    meta_file = confined_path(dest_dir, dest_dir / "metadata.json")
    meta_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return dest_dir


def find_archived_version(
    archive_dir: Path,
    document_id: str,
    target_version: str,
) -> tuple[Path, dict[str, Any]] | None:
    """Locate an archived document file and its metadata for rollback."""
    ver_dir = archive_version_dir(archive_dir, document_id, target_version)
    if not ver_dir.exists():
        return None
    meta_file = confined_path(ver_dir, ver_dir / "metadata.json")
    if not meta_file.exists():
        return None
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    for item in ver_dir.iterdir():
        if item.is_file() and item.name != "metadata.json":
            return confined_path(ver_dir, item), meta
    return None
