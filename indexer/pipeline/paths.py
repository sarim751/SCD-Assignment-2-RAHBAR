"""Constrain paths read from corpus and lifecycle metadata."""

from pathlib import Path, PureWindowsPath


def confined_path(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Path is outside the configured directory: {path}")
    return resolved


def archive_version_dir(root: Path, document_id: str, version: str) -> Path:
    for value in (document_id, version):
        if value in {"", ".", ".."} or any(char in value for char in "/\\:\0") or PureWindowsPath(value).is_reserved():
            raise ValueError("Document ID and version must each be a valid directory name")
    return confined_path(root, root / document_id / version)
