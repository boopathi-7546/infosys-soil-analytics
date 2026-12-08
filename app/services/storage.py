"""Local file storage for soil images and private laboratory evidence reports."""
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from .. import config

logger = logging.getLogger(__name__)


def save_image(field_id: int, data: bytes) -> str:
    """Write bytes under UPLOAD_DIR/<field_id>/<uuid>.jpg and return the relative path."""
    rel = Path(str(field_id)) / f"{uuid.uuid4().hex}.jpg"
    dest = config.UPLOAD_DIR / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return rel.as_posix()


def read_image(rel_path: str) -> bytes:
    base = config.UPLOAD_DIR.resolve()
    path = (base / rel_path).resolve()
    if base not in path.parents:  # path-traversal guard
        raise FileNotFoundError(rel_path)
    return path.read_bytes()


def delete_image(rel_path: str) -> None:
    try:
        (config.UPLOAD_DIR / rel_path).unlink(missing_ok=True)
    except OSError:
        pass


def _evidence_registry_path() -> Path:
    return config.EVIDENCE_DIR / ".evidence_registry.json"


def get_legacy_evidence_metadata_by_ref(rel_path: str) -> dict[str, Any] | None:
    """Read-only backward-compatibility lookup for pre-E7.5.2.2 JSON registry entries."""
    reg_path = _evidence_registry_path()
    if not reg_path.is_file():
        return None
    try:
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
        return reg.get("by_ref", {}).get(rel_path)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read legacy evidence registry for %s: %s", rel_path, exc)
        return None


def get_evidence_metadata_by_ref(rel_path: str) -> dict[str, Any] | None:
    """Backward-compatible alias for read-only legacy evidence metadata lookup."""
    return get_legacy_evidence_metadata_by_ref(rel_path)


def save_evidence(field_id: int, ext: str, data: bytes) -> str:
    """Atomically write private lab evidence under EVIDENCE_DIR/<field_id>/<uuid>.<ext>."""
    safe_ext = ext.lstrip(".").lower()
    if safe_ext not in ("pdf", "jpg", "png"):
        raise ValueError(f"Unsupported evidence extension: {ext}")
    rel = Path(str(field_id)) / f"{uuid.uuid4().hex}.{safe_ext}"
    dest = config.EVIDENCE_DIR / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.parent / f".tmp_{uuid.uuid4().hex}.{safe_ext}"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, dest)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to clean up temporary evidence file %s: %s", tmp_path, exc)
        raise
    return rel.as_posix()


def read_evidence(rel_path: str) -> bytes:
    base = config.EVIDENCE_DIR.resolve()
    path = (base / rel_path).resolve()
    if base not in path.parents:  # path-traversal guard
        raise FileNotFoundError(rel_path)
    return path.read_bytes()


def delete_evidence(rel_path: str) -> None:
    try:
        base = config.EVIDENCE_DIR.resolve()
        path = (base / rel_path).resolve()
        if base in path.parents:
            path.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Failed to delete evidence file %s: %s", rel_path, exc)
