"""Server-side validation of laboratory evidence reports (PDF, JPEG, PNG).

Never trusts client-provided filenames or MIME Content-Type headers.
Validates actual file signatures (%PDF- for PDF; Pillow decode for JPEG/PNG)
and computes SHA-256 digests for duplicate detection.
"""
from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

from PIL import Image, UnidentifiedImageError

from .. import config

Image.MAX_IMAGE_PIXELS = config.MAX_PIXELS


class EvidenceValidationError(ValueError):
    """Raised when an uploaded laboratory report must be rejected."""


@dataclass
class ValidatedEvidence:
    data: bytes
    ext: str
    content_type: str
    sha256: str
    size_bytes: int


def validate_evidence_bytes(raw: bytes, max_mb: int | None = None) -> ValidatedEvidence:
    limit_mb = max_mb if max_mb is not None else config.MAX_EVIDENCE_MB
    if not raw:
        raise EvidenceValidationError("Empty evidence file.")
    if len(raw) > limit_mb * 1024 * 1024:
        raise EvidenceValidationError(f"Evidence file exceeds maximum size of {limit_mb} MB.")

    sha256 = hashlib.sha256(raw).hexdigest()

    # 1. PDF signature check (strip leading whitespace/BOM if any? require %PDF- at start)
    if raw.startswith(b"%PDF-"):
        if len(raw) < 32 or b"%%EOF" not in raw[-1024:]:
            raise EvidenceValidationError("Malformed or truncated PDF laboratory report.")
        return ValidatedEvidence(
            data=raw,
            ext="pdf",
            content_type="application/pdf",
            sha256=sha256,
            size_bytes=len(raw),
        )

    # 2. Image signature & integrity check (JPEG / PNG only)
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            fmt = (img.format or "").upper()
    except Image.DecompressionBombError:
        raise EvidenceValidationError("Evidence image dimensions are too large.")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        raise EvidenceValidationError("Unsupported or malformed evidence file. Upload a valid PDF, JPEG, or PNG.")

    if fmt == "JPEG":
        return ValidatedEvidence(
            data=raw,
            ext="jpg",
            content_type="image/jpeg",
            sha256=sha256,
            size_bytes=len(raw),
        )
    if fmt == "PNG":
        return ValidatedEvidence(
            data=raw,
            ext="png",
            content_type="image/png",
            sha256=sha256,
            size_bytes=len(raw),
        )

    raise EvidenceValidationError("Unsupported evidence format. Upload a valid PDF, JPEG, or PNG.")

