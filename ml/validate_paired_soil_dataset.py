"""Independent CSV validation pipeline for paired soil-image and laboratory datasets.

Validates co-located Indian soil collection CSVs against strict scientific,
provenance, traceable verification-evidence, explicit human evidence-review,
unit/method compatibility, and physical sample-to-image linkage rules before any
sample can be considered eligible for HybridSoilFusionNet training.

Never modifies PostgreSQL, never auto-approves evidence, never auto-upgrades
verification_status, never silently converts incompatible units or analytical
methods, and never fabricates missing laboratory values or images.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

from PIL import Image, UnidentifiedImageError

REQUIRED_COLUMNS: tuple[str, ...] = (
    "sample_id",
    "field_id",
    "image_filename",
    "collection_linkage_id",
    "photo_capture_stage",
    "collection_date",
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
    "moisture",
    "soil_texture",
    "sample_depth_cm",
    "bulk_density",
    "bulk_density_unit",
    "testing_method",
    "verification_status",
    "lab_report_id",
    "lab_evidence_ref",
    "evidence_review_status",
    "evidence_reviewer",
    "evidence_review_date",
    "target_label",
    "laboratory_name",
    "data_source",
)

SUPPORTED_NPK_UNITS: frozenset[str] = frozenset({"kg/ha", "mg/kg", "ppm"})
SUPPORTED_BULK_DENSITY_UNITS: frozenset[str] = frozenset({"g/cm3", "kg/m3"})
ALLOWED_PHOTO_CAPTURE_STAGES: frozenset[str] = frozenset(
    {"pre_bagging_in_situ", "composite_tray_pre_quartering", "core_exposed_face"}
)
VERIFIED_STATUS: str = "laboratory_verified"
KNOWN_UNVERIFIED_STATUSES: frozenset[str] = frozenset(
    {"user_entered_unverified", "pending_lab_verification", "unverified"}
)

EVIDENCE_PENDING: str = "PENDING_EVIDENCE_REVIEW"
EVIDENCE_APPROVED: str = "EVIDENCE_APPROVED"
EVIDENCE_REJECTED: str = "EVIDENCE_REJECTED"
ALLOWED_EVIDENCE_REVIEW_STATUSES: frozenset[str] = frozenset(
    {EVIDENCE_PENDING, EVIDENCE_APPROVED, EVIDENCE_REJECTED}
)

VALID_CLASSIFICATIONS: tuple[str, ...] = (
    "VALID_VERIFIED",
    "VALID_UNVERIFIED",
    "INCOMPLETE",
    "INVALID",
    "DUPLICATE",
)

_SAMPLE_ID_STEM_RE = re.compile(r"(sample[_-]?\d+)", re.IGNORECASE)


class CSVStructureError(ValueError):
    """Raised when the input CSV file is missing, empty, or lacks required columns."""


@dataclass
class RowValidationResult:
    row_number: int
    sample_id: str
    field_id: str
    image_filename: str
    collection_linkage_id: str
    nitrogen: str
    phosphorus: str
    potassium: str
    nitrogen_unit: str
    phosphorus_unit: str
    potassium_unit: str
    laboratory_name: str
    testing_method: str
    lab_report_id: str
    lab_evidence_ref: str
    evidence_review_status: str
    classification: str
    structurally_valid: bool
    laboratory_verified: bool
    evidence_approved: bool
    eligible_for_training: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class DatasetValidationReport:
    csv_path: str
    images_dir: str
    total_records: int
    structurally_valid_records: int
    verified_pairs: int
    unverified_pairs: int
    incomplete_records: int
    invalid_records: int
    duplicate_records: int
    evidence_approved_pairs: int
    evidence_pending_pairs: int
    evidence_rejected_pairs: int
    missing_images: int
    duplicate_ids: int
    invalid_measurements: int
    missing_laboratory_metadata: int
    missing_verification_evidence: int
    unsupported_units: int
    incompatible_protocols: bool
    observed_npk_units: list[str]
    observed_testing_methods: list[str]
    image_lab_mismatches: int
    eligible_training_pairs: int
    min_required_for_training: int
    blocked: bool
    distinct_fields: int
    rejection_reasons: dict[str, int]
    rows: list[RowValidationResult]


def _normalize_unit(unit: str) -> str:
    return unit.strip().lower()


def _normalize_method(method: str) -> str:
    return " ".join(method.strip().lower().split())


def _parse_float(raw: str) -> float | None:
    text = raw.strip()
    if not text:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return val


def _is_valid_date(raw: str) -> bool:
    text = raw.strip()
    if not text:
        return False
    for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            datetime.strptime(text, fmt)
            return True
        except ValueError:
            continue
    return False


def _detect_image_sample_mismatch(sample_id: str, image_filename: str) -> str | None:
    """Detect explicit ID mismatch when image filename encodes a different sample ID.

    Note: A matching filename alone is never treated as proof of physical
    correspondence; collection_linkage_id and photo_capture_stage are also required.
    """
    sid_norm = re.sub(r"[^a-z0-9]", "", sample_id.lower())
    stem = Path(image_filename).stem
    match = _SAMPLE_ID_STEM_RE.search(stem)
    if not match or not sid_norm:
        return None
    img_id_norm = re.sub(r"[^a-z0-9]", "", match.group(1).lower())
    if img_id_norm and img_id_norm != sid_norm:
        return f"image_sample_id_mismatch:{image_filename}!={sample_id}"
    return None


def _check_image_readable(image_path: Path) -> bool:
    try:
        with Image.open(image_path) as img:
            img.verify()
        return True
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def validate_paired_csv(
    csv_path: Path,
    images_dir: Path,
    min_required: int = 50,
    verify_image_readable: bool = True,
) -> DatasetValidationReport:
    """Validate a paired soil-image and laboratory CSV without modifying DB or files."""
    if not csv_path.exists() or not csv_path.is_file():
        raise CSVStructureError(f"CSV file not found: {csv_path}")

    raw_text = csv_path.read_text(encoding="utf-8-sig")
    if not raw_text.strip():
        raise CSVStructureError(f"CSV file is empty: {csv_path}")

    lines = raw_text.splitlines()
    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        raise CSVStructureError(f"CSV file has no header row: {csv_path}")

    header = [col.strip() for col in reader.fieldnames if col is not None]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in header]
    if missing_cols:
        raise CSVStructureError(f"CSV missing required columns: {', '.join(missing_cols)}")

    raw_rows = list(reader)
    if not raw_rows:
        raise CSVStructureError(f"CSV contains header only and zero data rows: {csv_path}")

    seen_sample_ids: set[str] = set()
    seen_images: dict[str, str] = {}
    seen_linkages: dict[str, str] = {}
    verified_fields: set[str] = set()
    reason_counter: Counter[str] = Counter()
    results: list[RowValidationResult] = []

    missing_images = 0
    duplicate_ids = 0
    invalid_measurements = 0
    missing_lab_metadata = 0
    missing_verification_evidence = 0
    unsupported_units = 0
    image_lab_mismatches = 0

    for idx, raw_row in enumerate(raw_rows, start=2):
        row = {k.strip(): (v.strip() if v is not None else "") for k, v in raw_row.items() if k is not None}
        sample_id = row.get("sample_id", "")
        field_id = row.get("field_id", "")
        image_filename = row.get("image_filename", "")
        collection_linkage_id = row.get("collection_linkage_id", "")
        photo_capture_stage = row.get("photo_capture_stage", "").lower()

        dup_reasons: list[str] = []
        invalid_reasons: list[str] = []
        incomplete_reasons: list[str] = []

        # 1. Sample ID & Duplicate checks
        if not sample_id:
            incomplete_reasons.append("missing_sample_id")
        elif sample_id in seen_sample_ids:
            dup_reasons.append("duplicate_sample_id")
            duplicate_ids += 1
        else:
            seen_sample_ids.add(sample_id)

        if image_filename:
            if image_filename in seen_images:
                prev_sid = seen_images[image_filename]
                dup_reasons.append(f"duplicate_image_reference:{image_filename}")
                if prev_sid != sample_id:
                    invalid_reasons.append(f"image_shared_across_samples:{prev_sid},{sample_id}")
                    image_lab_mismatches += 1
            else:
                seen_images[image_filename] = sample_id

        # 2. Explicit collection linkage & photo capture stage (physical correspondence)
        if not collection_linkage_id:
            incomplete_reasons.append("missing_collection_linkage_id")
            image_lab_mismatches += 1
        elif collection_linkage_id in seen_linkages:
            prev_sid = seen_linkages[collection_linkage_id]
            dup_reasons.append(f"duplicate_collection_linkage_id:{collection_linkage_id}")
            if prev_sid != sample_id:
                invalid_reasons.append(f"linkage_shared_across_samples:{prev_sid},{sample_id}")
                image_lab_mismatches += 1
        else:
            seen_linkages[collection_linkage_id] = sample_id

        if not photo_capture_stage:
            incomplete_reasons.append("missing_photo_capture_stage")
            image_lab_mismatches += 1
        elif photo_capture_stage not in ALLOWED_PHOTO_CAPTURE_STAGES:
            invalid_reasons.append(f"invalid_photo_capture_stage:{photo_capture_stage}")
            image_lab_mismatches += 1

        # 3. Field/farm & collection date & provenance metadata
        if not field_id:
            incomplete_reasons.append("missing_field_id")

        collection_date = row.get("collection_date", "")
        if not collection_date:
            incomplete_reasons.append("missing_collection_date")
        elif not _is_valid_date(collection_date):
            invalid_reasons.append("invalid_collection_date")

        for meta_col in ("laboratory_name", "testing_method", "data_source", "target_label"):
            if not row.get(meta_col, ""):
                incomplete_reasons.append(f"missing_{meta_col}")

        if not row.get("laboratory_name", "") or not row.get("testing_method", ""):
            missing_lab_metadata += 1

        # 4. Image existence, readability, and sample ID matching
        if not image_filename:
            incomplete_reasons.append("missing_image_filename")
            missing_images += 1
        else:
            mismatch = _detect_image_sample_mismatch(sample_id, image_filename)
            if mismatch:
                invalid_reasons.append(mismatch)
                image_lab_mismatches += 1

            img_path = (images_dir / image_filename).resolve()
            if not img_path.exists() or not img_path.is_file():
                incomplete_reasons.append("missing_image_file")
                missing_images += 1
            elif verify_image_readable and not _check_image_readable(img_path):
                invalid_reasons.append("unreadable_or_corrupted_image")

        # 5. Numeric laboratory measurements & range checks
        numeric_specs: list[tuple[str, float, float]] = [
            ("nitrogen", 0.0, 10000.0),
            ("phosphorus", 0.0, 5000.0),
            ("potassium", 0.0, 20000.0),
            ("ph", 0.0, 14.0),
            ("organic_matter", 0.0, 100.0),
            ("moisture", 0.0, 100.0),
            ("sample_depth_cm", 0.5, 200.0),
        ]
        row_had_invalid_num = False
        for col, low, high in numeric_specs:
            raw_val = row.get(col, "")
            if not raw_val:
                incomplete_reasons.append(f"missing_{col}")
                continue
            parsed = _parse_float(raw_val)
            if parsed is None or parsed < low or parsed > high:
                invalid_reasons.append(f"invalid_numeric_{col}")
                row_had_invalid_num = True

        for opt_col, low, high in (("latitude", -90.0, 90.0), ("longitude", -180.0, 180.0), ("bulk_density", 0.1, 3.0)):
            raw_opt = row.get(opt_col, "")
            if raw_opt:
                parsed_opt = _parse_float(raw_opt)
                if parsed_opt is None or parsed_opt < low or parsed_opt > high:
                    invalid_reasons.append(f"invalid_numeric_{opt_col}")
                    row_had_invalid_num = True

        if row_had_invalid_num:
            invalid_measurements += 1

        # 6. Unit validation & within-row consistency (never silently converted)
        n_unit = _normalize_unit(row.get("nitrogen_unit", ""))
        p_unit = _normalize_unit(row.get("phosphorus_unit", ""))
        k_unit = _normalize_unit(row.get("potassium_unit", ""))
        row_unit_issue = False
        for u_name, u_val in (("nitrogen_unit", n_unit), ("phosphorus_unit", p_unit), ("potassium_unit", k_unit)):
            if not u_val:
                incomplete_reasons.append(f"missing_{u_name}")
            elif u_val not in SUPPORTED_NPK_UNITS:
                invalid_reasons.append(f"unsupported_unit:{u_name}={u_val}")
                row_unit_issue = True

        if n_unit and p_unit and k_unit and len({n_unit, p_unit, k_unit}) > 1:
            invalid_reasons.append(f"mixed_npk_units:{n_unit}/{p_unit}/{k_unit}")
            row_unit_issue = True

        bd_unit = _normalize_unit(row.get("bulk_density_unit", ""))
        if row.get("bulk_density", "") and bd_unit and bd_unit not in SUPPORTED_BULK_DENSITY_UNITS:
            invalid_reasons.append(f"unsupported_unit:bulk_density_unit={bd_unit}")
            row_unit_issue = True

        if row_unit_issue:
            unsupported_units += 1

        # 7. Verification status + traceable evidence requirement (never auto-upgraded)
        ver_status = row.get("verification_status", "").strip().lower()
        lab_report_id = row.get("lab_report_id", "").strip()
        lab_evidence_ref = row.get("lab_evidence_ref", "").strip()

        if not ver_status:
            incomplete_reasons.append("missing_verification_status")
        elif ver_status == VERIFIED_STATUS:
            missing_ev = False
            if not lab_report_id:
                incomplete_reasons.append("missing_lab_report_id")
                missing_ev = True
            if not lab_evidence_ref:
                incomplete_reasons.append("missing_lab_evidence_ref")
                missing_ev = True
            if missing_ev:
                missing_verification_evidence += 1
        elif ver_status not in KNOWN_UNVERIFIED_STATUSES:
            invalid_reasons.append(f"misleading_or_invalid_verification_status:{ver_status}")

        # 8. Separate explicit human evidence-review status (never auto-approved)
        raw_review_status = row.get("evidence_review_status", "").strip().upper()
        evidence_reviewer = row.get("evidence_reviewer", "").strip()
        evidence_review_date = row.get("evidence_review_date", "").strip()
        review_reasons: list[str] = []

        if not raw_review_status:
            effective_review_status = EVIDENCE_PENDING
            review_reasons.append("missing_evidence_review_status_treated_as_pending")
        elif raw_review_status not in ALLOWED_EVIDENCE_REVIEW_STATUSES:
            effective_review_status = raw_review_status
            invalid_reasons.append(f"invalid_evidence_review_status:{raw_review_status}")
        else:
            effective_review_status = raw_review_status
            if effective_review_status == EVIDENCE_APPROVED:
                if not evidence_reviewer:
                    review_reasons.append("missing_evidence_reviewer_for_approval")
                if not evidence_review_date or not _is_valid_date(evidence_review_date):
                    review_reasons.append("missing_or_invalid_evidence_review_date_for_approval")
            elif effective_review_status == EVIDENCE_PENDING:
                review_reasons.append("evidence_review_pending")
            elif effective_review_status == EVIDENCE_REJECTED:
                review_reasons.append("evidence_review_rejected")

        # 9. Final row classification by strict precedence
        all_reasons = dup_reasons + invalid_reasons + incomplete_reasons + review_reasons
        if dup_reasons:
            classification = "DUPLICATE"
            structurally_valid = False
            laboratory_verified = False
        elif invalid_reasons:
            classification = "INVALID"
            structurally_valid = False
            laboratory_verified = False
        elif incomplete_reasons:
            classification = "INCOMPLETE"
            structurally_valid = False
            laboratory_verified = False
        elif ver_status != VERIFIED_STATUS:
            classification = "VALID_UNVERIFIED"
            structurally_valid = True
            laboratory_verified = False
            all_reasons.append(f"not_laboratory_verified:{ver_status}")
        else:
            classification = "VALID_VERIFIED"
            structurally_valid = True
            laboratory_verified = True

        evidence_approved = (
            laboratory_verified
            and effective_review_status == EVIDENCE_APPROVED
            and bool(evidence_reviewer)
            and bool(evidence_review_date)
            and _is_valid_date(evidence_review_date)
        )
        if evidence_approved and field_id:
            verified_fields.add(field_id)

        for r in all_reasons:
            reason_counter[r] += 1

        results.append(
            RowValidationResult(
                row_number=idx,
                sample_id=sample_id,
                field_id=field_id,
                image_filename=image_filename,
                collection_linkage_id=collection_linkage_id,
                nitrogen=row.get("nitrogen", ""),
                phosphorus=row.get("phosphorus", ""),
                potassium=row.get("potassium", ""),
                nitrogen_unit=n_unit,
                phosphorus_unit=p_unit,
                potassium_unit=k_unit,
                laboratory_name=row.get("laboratory_name", ""),
                testing_method=row.get("testing_method", ""),
                lab_report_id=lab_report_id,
                lab_evidence_ref=lab_evidence_ref,
                evidence_review_status=effective_review_status,
                classification=classification,
                structurally_valid=structurally_valid,
                laboratory_verified=laboratory_verified,
                evidence_approved=evidence_approved,
                eligible_for_training=False,  # Determined after dataset-level protocol check
                reasons=all_reasons,
            )
        )

    # 10. Dataset-level protocol & unit compatibility check across evidence-approved rows
    approved_rows = [r for r in results if r.evidence_approved]
    verified_rows = [r for r in results if r.laboratory_verified]
    protocol_scope = approved_rows if approved_rows else verified_rows
    observed_units = sorted({r.nitrogen_unit for r in protocol_scope if r.nitrogen_unit})
    observed_methods = sorted({_normalize_method(r.testing_method) for r in protocol_scope if r.testing_method})

    incompatible_protocols = len(observed_units) > 1 or len(observed_methods) > 1
    if incompatible_protocols:
        if len(observed_units) > 1:
            reason_counter[f"incompatible_dataset_npk_units:{','.join(observed_units)}"] += len(approved_rows)
        if len(observed_methods) > 1:
            reason_counter["incompatible_dataset_testing_methods"] += len(approved_rows)
        for r in approved_rows:
            r.eligible_for_training = False
            r.reasons.append("incompatible_measurement_protocol_across_dataset")
    else:
        for r in approved_rows:
            r.eligible_for_training = True

    counts = Counter(r.classification for r in results)
    structurally_valid_count = sum(1 for r in results if r.structurally_valid)
    approved_count = len(approved_rows)
    pending_count = sum(1 for r in verified_rows if r.evidence_review_status == EVIDENCE_PENDING)
    rejected_count = sum(1 for r in results if r.evidence_review_status == EVIDENCE_REJECTED)
    eligible = sum(1 for r in results if r.eligible_for_training)

    return DatasetValidationReport(
        csv_path=str(csv_path),
        images_dir=str(images_dir),
        total_records=len(results),
        structurally_valid_records=structurally_valid_count,
        verified_pairs=counts["VALID_VERIFIED"],
        unverified_pairs=counts["VALID_UNVERIFIED"],
        incomplete_records=counts["INCOMPLETE"],
        invalid_records=counts["INVALID"],
        duplicate_records=counts["DUPLICATE"],
        evidence_approved_pairs=approved_count,
        evidence_pending_pairs=pending_count,
        evidence_rejected_pairs=rejected_count,
        missing_images=missing_images,
        duplicate_ids=duplicate_ids,
        invalid_measurements=invalid_measurements,
        missing_laboratory_metadata=missing_lab_metadata,
        missing_verification_evidence=missing_verification_evidence,
        unsupported_units=unsupported_units,
        incompatible_protocols=incompatible_protocols,
        observed_npk_units=observed_units,
        observed_testing_methods=observed_methods,
        image_lab_mismatches=image_lab_mismatches,
        eligible_training_pairs=eligible,
        min_required_for_training=min_required,
        blocked=(eligible < min_required or incompatible_protocols),
        distinct_fields=len(verified_fields),
        rejection_reasons=dict(reason_counter),
        rows=results,
    )


def write_validation_outputs(report: DatasetValidationReport, output_dir: Path) -> tuple[Path, Path]:
    """Write CSV row-level validation results and a Markdown summary report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_out = output_dir / "validation_results.csv"
    md_out = output_dir / "VALIDATION_REPORT.md"

    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "row_number",
            "sample_id",
            "field_id",
            "image_filename",
            "collection_linkage_id",
            "nitrogen",
            "phosphorus",
            "potassium",
            "nitrogen_unit",
            "phosphorus_unit",
            "potassium_unit",
            "laboratory_name",
            "testing_method",
            "lab_report_id",
            "lab_evidence_ref",
            "evidence_review_status",
            "classification",
            "structurally_valid",
            "laboratory_verified",
            "evidence_approved",
            "eligible_for_training",
            "reasons",
        ])
        for row in report.rows:
            writer.writerow([
                row.row_number,
                row.sample_id,
                row.field_id,
                row.image_filename,
                row.collection_linkage_id,
                row.nitrogen,
                row.phosphorus,
                row.potassium,
                row.nitrogen_unit,
                row.phosphorus_unit,
                row.potassium_unit,
                row.laboratory_name,
                row.testing_method,
                row.lab_report_id,
                row.lab_evidence_ref,
                row.evidence_review_status,
                row.classification,
                str(row.structurally_valid).lower(),
                str(row.laboratory_verified).lower(),
                str(row.evidence_approved).lower(),
                str(row.eligible_for_training).lower(),
                "; ".join(row.reasons),
            ])

    status_text = (
        "BLOCKED (incompatible measurement protocols)"
        if report.incompatible_protocols
        else ("BLOCKED (insufficient evidence-approved pairs)" if report.blocked else "READY FOR HYBRID TRAINING")
    )
    reasons_lines = "\n".join(
        f"- `{reason}`: {count}" for reason, count in sorted(report.rejection_reasons.items())
    ) or "- None"

    md_content = (
        "# Paired Soil Dataset Validation Report\n\n"
        f"- **Source CSV:** `{report.csv_path}`\n"
        f"- **Images Directory:** `{report.images_dir}`\n"
        f"- **Training Gate Status:** **{status_text}** (`{report.eligible_training_pairs} / {report.min_required_for_training}` required)\n"
        f"- **Observed Verified NPK Units:** `{', '.join(report.observed_npk_units) or 'None'}`\n"
        f"- **Observed Verified Testing Methods:** `{', '.join(report.observed_testing_methods) or 'None'}`\n\n"
        "## Summary Counts\n\n"
        "| Metric | Count |\n"
        "|---|---:|\n"
        f"| Total records | {report.total_records} |\n"
        f"| Structurally valid records (`VALID_VERIFIED + VALID_UNVERIFIED`) | {report.structurally_valid_records} |\n"
        f"| Laboratory-verified records (`VALID_VERIFIED`) | {report.verified_pairs} |\n"
        f"| Evidence-approved (`EVIDENCE_APPROVED` + reviewer) | {report.evidence_approved_pairs} |\n"
        f"| Evidence pending (`PENDING_EVIDENCE_REVIEW`) | {report.evidence_pending_pairs} |\n"
        f"| Evidence rejected (`EVIDENCE_REJECTED`) | {report.evidence_rejected_pairs} |\n"
        f"| Unverified records (`VALID_UNVERIFIED`) | {report.unverified_pairs} |\n"
        f"| Incomplete records (`INCOMPLETE`) | {report.incomplete_records} |\n"
        f"| Invalid records (`INVALID`) | {report.invalid_records} |\n"
        f"| Duplicate records (`DUPLICATE`) | {report.duplicate_records} |\n"
        f"| Missing images | {report.missing_images} |\n"
        f"| Duplicate sample IDs | {report.duplicate_ids} |\n"
        f"| Invalid measurements | {report.invalid_measurements} |\n"
        f"| Missing laboratory metadata | {report.missing_laboratory_metadata} |\n"
        f"| Missing verification evidence (`lab_report_id` / `lab_evidence_ref`) | {report.missing_verification_evidence} |\n"
        f"| Unsupported / within-row mixed units | {report.unsupported_units} |\n"
        f"| Image-to-lab / linkage mismatches | {report.image_lab_mismatches} |\n"
        f"| Distinct approved fields | {report.distinct_fields} |\n"
        f"| **Eligible training pairs** | **{report.eligible_training_pairs}** |\n\n"
        "## Rejection & Audit Reasons\n\n"
        f"{reasons_lines}\n"
    )
    md_out.write_text(md_content, encoding="utf-8")
    return csv_out, md_out


def format_console_summary(report: DatasetValidationReport) -> str:
    return (
        f"Paired Soil Dataset Validation Summary\n"
        f"  CSV: {report.csv_path}\n"
        f"  Total records: {report.total_records}\n"
        f"  Structurally valid: {report.structurally_valid_records} "
        f"(Lab-verified: {report.verified_pairs}, Unverified: {report.unverified_pairs})\n"
        f"  Evidence review -> Approved: {report.evidence_approved_pairs} | "
        f"Pending: {report.evidence_pending_pairs} | Rejected: {report.evidence_rejected_pairs}\n"
        f"  Genuinely eligible for training: {report.eligible_training_pairs}\n"
        f"  INCOMPLETE: {report.incomplete_records} | INVALID: {report.invalid_records} | DUPLICATE: {report.duplicate_records}\n"
        f"  Missing images: {report.missing_images} | Missing verification evidence: {report.missing_verification_evidence} | "
        f"Incompatible protocols: {report.incompatible_protocols}\n"
        f"  Training Gate ({report.min_required_for_training} min): "
        f"{'BLOCKED' if report.blocked else 'READY'}\n"
    )


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate paired soil-image and laboratory CSV dataset.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("data/templates/paired_soil_collection_template.csv"),
        help="Path to the paired soil collection CSV.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("data/paired_images"),
        help="Directory containing soil photographs referenced by image_filename.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/paired_dataset_validation"),
        help="Directory where CSV and Markdown validation reports will be written.",
    )
    parser.add_argument("--min-required", type=int, default=50, help="Minimum verified pairs required for hybrid training.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = validate_paired_csv(args.csv, args.images_dir, min_required=args.min_required)
    csv_out, md_out = write_validation_outputs(report, args.output_dir)
    print(format_console_summary(report))
    print(f"Reports written to:\n  - {csv_out}\n  - {md_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
