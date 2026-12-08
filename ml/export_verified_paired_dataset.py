"""Verified Paired Soil Dataset Exporter (Phase E7.5.4).

Exports strictly verified, reviewer-approved, raw-soil-paired laboratory records
from PostgreSQL (or any SQLAlchemy session) into a deterministic CSV and JSON
manifest without mutating source records or fabricating pairs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, joinedload

from app import config
from app.database import SessionLocal
from app.models import (
    AnalysisResult,
    EvidenceReviewEvent,
    Farmer,
    Field,
    SoilImage,
    SoilSample,
    SoilTest,
)
from app.services import storage
from ml.validate_paired_soil_dataset import (
    ALLOWED_PHOTO_CAPTURE_STAGES,
    EVIDENCE_APPROVED,
    SUPPORTED_NPK_UNITS,
    VERIFIED_STATUS,
    validate_paired_csv,
)

DATASET_VERSION = "e7.5.4-v1"

EXPORT_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "collection_linkage_id",
    "farm_group_id",
    "farmer_id",
    "field_id",
    "soil_test_id",
    "image_id",
    "image_path",
    "image_filename",
    "image_sha256",
    "photo_capture_stage",
    "lab_report_id",
    "lab_evidence_ref",
    "lab_evidence_sha256",
    "evidence_review_status",
    "verification_status",
    "evidence_reviewer",
    "evidence_review_date",
    "collection_date",
    "sample_depth_cm",
    "latitude",
    "longitude",
    "nitrogen",
    "nitrogen_unit",
    "phosphorus",
    "phosphorus_unit",
    "potassium",
    "potassium_unit",
    "ph",
    "organic_matter",
    "organic_carbon",
    "moisture",
    "soil_texture",
    "bulk_density",
    "bulk_density_unit",
    "testing_method",
    "n_method",
    "p_method",
    "k_method",
    "ph_method",
    "oc_method",
    "moisture_method",
    "laboratory_name",
    "target_label",
    "data_source",
)


@dataclass
class ExportResult:
    csv_path: Path
    manifest_path: Path
    csv_sha256: str
    eligible_count: int
    qc_duplicate_count: int
    excluded_counts: dict[str, int]
    source_db_counts: dict[str, int]
    manifest: dict[str, Any] = field(default_factory=dict)


def _is_finite_non_negative(val: float | None) -> bool:
    return val is not None and math.isfinite(val) and val >= 0.0


def _derive_npk_target_label(st: SoilTest) -> str:
    """Derive deterministic Indian SHC fertility class (Low/Medium/High) from verified N/P/K."""
    n_unit = (st.nitrogen_unit or "kg/ha").strip().lower()
    factor = 2.24 if n_unit in ("mg/kg", "ppm") else 1.0
    n_kg = st.nitrogen * factor
    p_kg = st.phosphorus * (2.24 if (st.phosphorus_unit or "kg/ha").strip().lower() in ("mg/kg", "ppm") else 1.0)
    k_kg = st.potassium * (2.24 if (st.potassium_unit or "kg/ha").strip().lower() in ("mg/kg", "ppm") else 1.0)
    if n_kg < 280.0 or p_kg < 10.0 or k_kg < 108.0:
        return "Low"
    if n_kg <= 560.0 and p_kg <= 25.0 and k_kg <= 280.0:
        return "Medium"
    return "High"


def _validate_lab_values_and_units(st: SoilTest) -> str | None:
    if not (
        _is_finite_non_negative(st.nitrogen)
        and _is_finite_non_negative(st.phosphorus)
        and _is_finite_non_negative(st.potassium)
        and st.ph is not None
        and math.isfinite(st.ph)
        and 0.0 <= st.ph <= 14.0
        and st.moisture is not None
        and math.isfinite(st.moisture)
        and 0.0 <= st.moisture <= 100.0
    ):
        return "invalid_or_missing_lab_values"

    for unit in (
        (st.nitrogen_unit or "kg/ha").strip(),
        (st.phosphorus_unit or "kg/ha").strip(),
        (st.potassium_unit or "kg/ha").strip(),
    ):
        if unit not in SUPPORTED_NPK_UNITS:
            return "invalid_npk_unit"
    return None


def _collect_source_db_counts(db: Session) -> dict[str, int]:
    return {
        "farmers": db.scalar(select(func.count(Farmer.id))) or 0,
        "fields": db.scalar(select(func.count(Field.id))) or 0,
        "soil_samples": db.scalar(select(func.count(SoilSample.id))) or 0,
        "soil_images": db.scalar(select(func.count(SoilImage.id))) or 0,
        "soil_tests": db.scalar(select(func.count(SoilTest.id))) or 0,
        "analysis_results": db.scalar(select(func.count(AnalysisResult.id))) or 0,
        "evidence_review_events": db.scalar(select(func.count(EvidenceReviewEvent.id))) or 0,
    }


def _select_valid_raw_image(
    sample: SoilSample,
    expected_field_id: int,
    seen_image_sha256: set[str],
) -> tuple[SoilImage | None, str | None, str | None]:
    """Select the canonical valid raw-soil image for a SoilSample."""
    candidates = sorted(sample.images or [], key=lambda im: im.id)
    if not candidates:
        return None, None, "missing_raw_soil_image"

    saw_cross_field = False
    saw_bad_stage = False
    saw_missing_file = False
    saw_sha_mismatch = False
    saw_dup_sha = False

    for img in candidates:
        if img.field_id != expected_field_id:
            saw_cross_field = True
            continue
        stage = (img.photo_capture_stage or "").strip()
        if stage not in ALLOWED_PHOTO_CAPTURE_STAGES:
            saw_bad_stage = True
            continue
        try:
            raw_img = storage.read_image(img.file_path)
        except (FileNotFoundError, OSError):
            saw_missing_file = True
            continue
        live_img_sha = hashlib.sha256(raw_img).hexdigest()
        if img.image_sha256 and img.image_sha256 != live_img_sha:
            saw_sha_mismatch = True
            continue
        if live_img_sha in seen_image_sha256:
            saw_dup_sha = True
            continue
        return img, live_img_sha, None

    if saw_cross_field:
        return None, None, "cross_farm_or_field_image_mismatch"
    if saw_sha_mismatch:
        return None, None, "image_sha256_mismatch"
    if saw_dup_sha:
        return None, None, "duplicate_image_sha256"
    if saw_missing_file:
        return None, None, "missing_image_file_on_disk"
    if saw_bad_stage:
        return None, None, "invalid_or_liquid_extract_photo_stage"
    return None, None, "missing_raw_soil_image"


def export_verified_paired_dataset(
    db: Session,
    output_csv: Path,
    manifest_path: Path | None = None,
    *,
    overwrite: bool = False,
    exported_at: datetime | None = None,
) -> ExportResult:
    """Export strictly verified, reviewer-approved paired samples to CSV + manifest."""
    if output_csv.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing dataset file: {output_csv}")

    target_manifest = manifest_path or output_csv.with_name(f"{output_csv.stem}_manifest.json")
    if target_manifest.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing manifest file: {target_manifest}")

    source_counts = _collect_source_db_counts(db)
    tests = db.scalars(
        select(SoilTest)
        .options(
            joinedload(SoilTest.field),
            joinedload(SoilTest.soil_sample).joinedload(SoilSample.images),
        )
        .order_by(SoilTest.id.asc())
    ).unique().all()

    excluded: Counter[str] = Counter()
    seen_sample_ids: set[str] = set()
    seen_linkage_ids: set[str] = set()
    seen_evidence_sha256: set[str] = set()
    seen_image_sha256: set[str] = set()
    qc_duplicate_count = 0
    eligible_rows: list[dict[str, Any]] = []
    included_evidence_refs: list[dict[str, Any]] = []

    for st in tests:
        if st.is_qc_duplicate:
            qc_duplicate_count += 1
            excluded["qc_duplicate_excluded"] += 1
            continue
        if (st.verification_status or "").strip() != VERIFIED_STATUS:
            excluded["not_laboratory_verified"] += 1
            continue
        if (st.evidence_review_status or "").strip().upper() != EVIDENCE_APPROVED:
            excluded["not_evidence_approved"] += 1
            continue
        if st.evidence_reviewer_id is None:
            excluded["missing_evidence_reviewer"] += 1
            continue
        if st.evidence_review_date is None:
            excluded["missing_evidence_review_date"] += 1
            continue
        if (
            not st.lab_report_id
            or not st.laboratory_name
            or not st.lab_evidence_ref
            or not st.evidence_sha256
        ):
            excluded["missing_evidence_metadata"] += 1
            continue

        try:
            raw_ev = storage.read_evidence(st.lab_evidence_ref)
        except (FileNotFoundError, OSError):
            excluded["missing_evidence_file_on_disk"] += 1
            continue
        live_ev_sha = hashlib.sha256(raw_ev).hexdigest()
        if live_ev_sha != st.evidence_sha256:
            excluded["evidence_sha256_mismatch"] += 1
            continue
        if live_ev_sha in seen_evidence_sha256:
            excluded["duplicate_evidence_sha256"] += 1
            continue

        if st.field is None or st.field.farmer_id is None:
            excluded["missing_field_or_farmer"] += 1
            continue
        if st.soil_sample is None:
            excluded["missing_soil_sample_linkage"] += 1
            continue
        sample = st.soil_sample
        if sample.field_id != st.field_id:
            excluded["cross_farm_or_field_sample_mismatch"] += 1
            continue
        if not sample.sample_id or not sample.collection_linkage_id:
            excluded["missing_sample_or_linkage_id"] += 1
            continue
        if sample.sample_id in seen_sample_ids or sample.collection_linkage_id in seen_linkage_ids:
            excluded["duplicate_sample_linkage"] += 1
            continue

        lab_err = _validate_lab_values_and_units(st)
        if lab_err is not None:
            excluded[lab_err] += 1
            continue

        img, img_sha, img_err = _select_valid_raw_image(sample, st.field_id, seen_image_sha256)
        if img is None or img_sha is None:
            excluded[img_err or "missing_raw_soil_image"] += 1
            continue

        seen_sample_ids.add(sample.sample_id)
        seen_linkage_ids.add(sample.collection_linkage_id)
        seen_evidence_sha256.add(live_ev_sha)
        seen_image_sha256.add(img_sha)

        farm_group_id = st.field.farm_id or f"farmer_{st.field.farmer_id}"
        collection_dt = st.sample_collected_at or sample.sample_collected_at
        collection_date_str = collection_dt.date().isoformat() if collection_dt else ""
        review_date_str = st.evidence_review_date.date().isoformat()

        row = {
            "sample_id": sample.sample_id,
            "collection_linkage_id": sample.collection_linkage_id,
            "farm_group_id": farm_group_id,
            "farmer_id": st.field.farmer_id,
            "field_id": st.field_id,
            "soil_test_id": st.id,
            "image_id": img.id,
            "image_path": img.file_path,
            "image_filename": img.file_path,
            "image_sha256": img_sha,
            "photo_capture_stage": img.photo_capture_stage,
            "lab_report_id": st.lab_report_id,
            "lab_evidence_ref": st.lab_evidence_ref,
            "lab_evidence_sha256": live_ev_sha,
            "evidence_review_status": EVIDENCE_APPROVED,
            "verification_status": VERIFIED_STATUS,
            "evidence_reviewer": f"reviewer_{st.evidence_reviewer_id}",
            "evidence_review_date": review_date_str,
            "collection_date": collection_date_str,
            "sample_depth_cm": st.sample_depth_cm if st.sample_depth_cm is not None else sample.sample_depth_cm,
            "latitude": st.field.latitude if st.field.latitude is not None else "",
            "longitude": st.field.longitude if st.field.longitude is not None else "",
            "nitrogen": st.nitrogen,
            "nitrogen_unit": (st.nitrogen_unit or "kg/ha").strip(),
            "phosphorus": st.phosphorus,
            "phosphorus_unit": (st.phosphorus_unit or "kg/ha").strip(),
            "potassium": st.potassium,
            "potassium_unit": (st.potassium_unit or "kg/ha").strip(),
            "ph": st.ph,
            "organic_matter": st.organic_matter,
            "organic_carbon": st.organic_carbon if st.organic_carbon is not None else "",
            "moisture": st.moisture,
            "soil_texture": "",
            "bulk_density": st.bulk_density if st.bulk_density is not None else "",
            "bulk_density_unit": st.bulk_density_unit or "",
            "testing_method": st.testing_method or "",
            "n_method": st.n_method or "",
            "p_method": st.p_method or "",
            "k_method": st.k_method or "",
            "ph_method": st.ph_method or "",
            "oc_method": st.oc_method or "",
            "moisture_method": st.moisture_method or "",
            "laboratory_name": st.laboratory_name,
            "target_label": _derive_npk_target_label(st),
            "data_source": "postgresql_verified_export",
        }
        eligible_rows.append(row)
        included_evidence_refs.append(
            {
                "sample_id": sample.sample_id,
                "soil_test_id": st.id,
                "lab_evidence_ref": st.lab_evidence_ref,
                "lab_evidence_sha256": live_ev_sha,
            }
        )

    # Deterministic ordering
    eligible_rows.sort(key=lambda r: (str(r["sample_id"]), int(r["soil_test_id"])))
    included_evidence_refs.sort(key=lambda r: (str(r["sample_id"]), int(r["soil_test_id"])))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(EXPORT_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for r in eligible_rows:
            writer.writerow(r)

    csv_sha256 = hashlib.sha256(output_csv.read_bytes()).hexdigest()
    if eligible_rows:
        val_report = validate_paired_csv(output_csv, config.UPLOAD_DIR, min_required=1, verify_image_readable=True)
        validator_summary = {
            "evidence_approved_pairs": val_report.evidence_approved_pairs,
            "evidence_pending_pairs": val_report.evidence_pending_pairs,
            "evidence_rejected_pairs": val_report.evidence_rejected_pairs,
            "distinct_fields": val_report.distinct_fields,
            "blocked": val_report.blocked,
        }
    else:
        validator_summary = {
            "evidence_approved_pairs": 0,
            "evidence_pending_pairs": 0,
            "evidence_rejected_pairs": 0,
            "distinct_fields": 0,
            "blocked": True,
        }

    export_ts = (exported_at or datetime.now(timezone.utc)).isoformat()
    manifest = {
        "dataset_version": DATASET_VERSION,
        "exported_at_utc": export_ts,
        "csv_path": str(output_csv),
        "csv_sha256": csv_sha256,
        "source_db_counts": source_counts,
        "eligible_pair_count": len(eligible_rows),
        "qc_duplicate_count": qc_duplicate_count,
        "excluded_counts": dict(sorted(excluded.items())),
        "included_evidence_refs": included_evidence_refs,
        "validator_summary": validator_summary,
    }
    target_manifest.parent.mkdir(parents=True, exist_ok=True)
    target_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return ExportResult(
        csv_path=output_csv,
        manifest_path=target_manifest,
        csv_sha256=csv_sha256,
        eligible_count=len(eligible_rows),
        qc_duplicate_count=qc_duplicate_count,
        excluded_counts=dict(sorted(excluded.items())),
        source_db_counts=source_counts,
        manifest=manifest,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified paired soil dataset from PostgreSQL.")
    parser.add_argument("--output-csv", required=True, type=Path, help="Destination CSV path.")
    parser.add_argument("--manifest", type=Path, default=None, help="Optional destination manifest JSON path.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing export files.")
    args = parser.parse_args()

    with SessionLocal() as db:
        res = export_verified_paired_dataset(
            db,
            args.output_csv,
            manifest_path=args.manifest,
            overwrite=args.overwrite,
        )
    print(
        json.dumps(
            {
                "csv_path": str(res.csv_path),
                "manifest_path": str(res.manifest_path),
                "csv_sha256": res.csv_sha256,
                "eligible_count": res.eligible_count,
                "excluded_counts": res.excluded_counts,
                "source_db_counts": res.source_db_counts,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
