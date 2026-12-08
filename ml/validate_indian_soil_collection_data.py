"""Multi-table Data Quality Validator for Phase F1 Indian Soil Collection.

Validates:
- farms.csv
- samples.csv
- images.csv
- labs.csv

Never modifies PostgreSQL and never auto-converts unverified records into verified records.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

ALLOWED_PHOTO_CAPTURE_STAGES: frozenset[str] = frozenset(
    {"pre_bagging_in_situ", "composite_tray_pre_quartering", "core_exposed_face"}
)
SUPPORTED_NPK_UNITS: frozenset[str] = frozenset({"kg/ha", "mg/kg", "ppm"})
SUPPORTED_BD_UNITS: frozenset[str] = frozenset({"g/cm3", "kg/m3"})
SUPPORTED_EC_UNITS: frozenset[str] = frozenset({"dS/m", "mS/cm"})

REQUIRED_FARM_COLS = ("farm_id", "field_id", "district", "state")
REQUIRED_SAMPLE_COLS = ("sample_id", "collection_linkage_id", "farm_id", "field_id", "collection_date", "sample_depth_cm")
REQUIRED_IMAGE_COLS = ("sample_id", "farm_id", "field_id", "image_filename", "photo_capture_stage", "image_sha256")
REQUIRED_LAB_COLS = (
    "sample_id", "farm_id", "field_id", "lab_report_id", "laboratory_name", "test_date",
    "nitrogen", "nitrogen_unit", "phosphorus", "phosphorus_unit", "potassium", "potassium_unit",
    "ph", "moisture", "lab_evidence_ref", "lab_evidence_sha256",
    "verification_status", "evidence_review_status", "evidence_reviewer", "evidence_review_date",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)


@dataclass
class ValidationIssue:
    table: str
    row_number: int
    sample_id: str
    code: str
    message: str


@dataclass
class CollectionValidationReport:
    passed: bool
    farm_count: int
    sample_count: int
    image_count: int
    lab_count: int
    eligible_verified_pairs: int
    unverified_or_unapproved_count: int
    issue_counts: dict[str, int]
    issues: list[ValidationIssue] = field(default_factory=list)
    leakage_detected: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "farm_count": self.farm_count,
            "sample_count": self.sample_count,
            "image_count": self.image_count,
            "lab_count": self.lab_count,
            "eligible_verified_pairs": self.eligible_verified_pairs,
            "unverified_or_unapproved_count": self.unverified_or_unapproved_count,
            "leakage_detected": self.leakage_detected,
            "issue_counts": self.issue_counts,
            "issues": [asdict(i) for i in self.issues],
        }


def _read_csv(path: Path, required_cols: tuple[str, ...], table: str, issues: list[ValidationIssue]) -> list[dict[str, str]]:
    if not path.is_file():
        issues.append(ValidationIssue(table, 0, "", "missing_file", f"Missing CSV file: {path}"))
        return []
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        issues.append(ValidationIssue(table, 0, "", "empty_file", f"Empty CSV file: {path}"))
        return []
    reader = csv.DictReader(text.splitlines())
    cols = set(reader.fieldnames or ())
    missing = [c for c in required_cols if c not in cols]
    if missing:
        issues.append(ValidationIssue(table, 1, "", "missing_columns", f"Missing required columns: {missing}"))
    return list(reader)


def _parse_float(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        v = float(str(raw).strip())
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _is_valid_date(raw: str | None) -> bool:
    if raw is None or not str(raw).strip():
        return False
    txt = str(raw).strip()[:10]
    try:
        datetime.strptime(txt, "%Y-%m-%d")
        return True
    except ValueError:
        return False


def validate_collection_csvs(
    farms_csv: Path,
    samples_csv: Path,
    images_csv: Path,
    labs_csv: Path,
    *,
    split_assignments: dict[str, str] | None = None,
) -> CollectionValidationReport:
    """Validate Indian soil collection CSVs strictly without altering any data."""
    issues: list[ValidationIssue] = []

    farms = _read_csv(farms_csv, REQUIRED_FARM_COLS, "farms", issues)
    samples = _read_csv(samples_csv, REQUIRED_SAMPLE_COLS, "samples", issues)
    images = _read_csv(images_csv, REQUIRED_IMAGE_COLS, "images", issues)
    labs = _read_csv(labs_csv, REQUIRED_LAB_COLS, "labs", issues)

    # 1. Farms & fields registry
    valid_farm_fields: set[tuple[str, str]] = set()
    for idx, row in enumerate(farms, start=2):
        fid = (row.get("farm_id") or "").strip()
        fld = (row.get("field_id") or "").strip()
        if not fid or not fld or not (row.get("district") or "").strip() or not (row.get("state") or "").strip():
            issues.append(ValidationIssue("farms", idx, "", "missing_farm_metadata", "Blank required farm/field metadata."))
            continue
        valid_farm_fields.add((fid, fld))

    # 2. Samples registry & uniqueness
    sample_map: dict[str, tuple[str, str]] = {}
    seen_linkages: set[str] = set()
    sample_splits: dict[str, set[str]] = defaultdict(set)
    farm_splits: dict[str, set[str]] = defaultdict(set)

    for idx, row in enumerate(samples, start=2):
        sid = (row.get("sample_id") or "").strip()
        lid = (row.get("collection_linkage_id") or "").strip()
        fid = (row.get("farm_id") or "").strip()
        fld = (row.get("field_id") or "").strip()
        depth = _parse_float(row.get("sample_depth_cm"))
        if not sid or not lid or not fid or not fld or not _is_valid_date(row.get("collection_date")):
            issues.append(ValidationIssue("samples", idx, sid, "missing_sample_metadata", "Blank or invalid sample metadata."))
            continue
        if depth is None or depth <= 0 or depth > 300:
            issues.append(ValidationIssue("samples", idx, sid, "invalid_sample_depth", "sample_depth_cm must be in (0, 300]."))
        if (fid, fld) not in valid_farm_fields:
            issues.append(ValidationIssue("samples", idx, sid, "unknown_farm_or_field", f"({fid}, {fld}) not found in farms."))
        if sid in sample_map:
            issues.append(ValidationIssue("samples", idx, sid, "duplicate_sample_id", f"Duplicate sample_id: {sid}"))
        else:
            sample_map[sid] = (fid, fld)
        if lid in seen_linkages:
            issues.append(ValidationIssue("samples", idx, sid, "duplicate_collection_linkage_id", f"Duplicate linkage ID: {lid}"))
        seen_linkages.add(lid)

        sp = (split_assignments or {}).get(sid) or (row.get("split") or "").strip()
        if sp:
            sample_splits[sid].add(sp)
            farm_splits[fid].add(sp)

    # 3. Images linkage, capture stage & SHA-256 deduplication
    seen_img_sha: set[str] = set()
    valid_image_samples: set[str] = set()
    img_sha_splits: dict[str, set[str]] = defaultdict(set)

    for idx, row in enumerate(images, start=2):
        sid = (row.get("sample_id") or "").strip()
        fid = (row.get("farm_id") or "").strip()
        fld = (row.get("field_id") or "").strip()
        stage = (row.get("photo_capture_stage") or "").strip()
        sha = (row.get("image_sha256") or "").strip().lower()
        fname = (row.get("image_filename") or "").strip()

        if not sid or not fid or not fld or not fname:
            issues.append(ValidationIssue("images", idx, sid, "missing_image_metadata", "Blank image linkage/filename metadata."))
            continue
        if sid not in sample_map:
            issues.append(ValidationIssue("images", idx, sid, "invalid_image_sample_linkage", f"sample_id '{sid}' not found in samples."))
        elif sample_map[sid] != (fid, fld):
            issues.append(ValidationIssue("images", idx, sid, "inconsistent_farm_field_image", f"Image ({fid},{fld}) mismatches sample {sample_map[sid]}."))

        if stage not in ALLOWED_PHOTO_CAPTURE_STAGES:
            code = "liquid_extract_image_rejected" if stage == "liquid_extract" else "invalid_photo_capture_stage"
            issues.append(ValidationIssue("images", idx, sid, code, f"Unsupported photo_capture_stage: '{stage}'."))

        if not _SHA256_RE.match(sha):
            issues.append(ValidationIssue("images", idx, sid, "invalid_image_sha256", "Missing or malformed 64-hex image_sha256."))
        elif sha in seen_img_sha:
            issues.append(ValidationIssue("images", idx, sid, "duplicate_image_sha256", f"Duplicate image_sha256: {sha}"))
        else:
            seen_img_sha.add(sha)

        sp = (split_assignments or {}).get(sid) or (row.get("split") or "").strip()
        if sp and _SHA256_RE.match(sha):
            img_sha_splits[sha].add(sp)

        if sid in sample_map and sample_map[sid] == (fid, fld) and stage in ALLOWED_PHOTO_CAPTURE_STAGES and _SHA256_RE.match(sha):
            valid_image_samples.add(sid)

    # 4. Laboratory measurements, evidence SHA-256 & verification gate
    seen_ev_sha: set[str] = set()
    eligible_pairs = 0
    unverified_count = 0

    for idx, row in enumerate(labs, start=2):
        sid = (row.get("sample_id") or "").strip()
        fid = (row.get("farm_id") or "").strip()
        fld = (row.get("field_id") or "").strip()
        is_qc = (row.get("is_qc_duplicate") or "").strip().lower() in ("true", "1", "yes")
        row_ok = True

        if sid not in sample_map:
            issues.append(ValidationIssue("labs", idx, sid, "invalid_lab_sample_linkage", f"sample_id '{sid}' not found in samples."))
            row_ok = False
        elif sample_map[sid] != (fid, fld):
            issues.append(ValidationIssue("labs", idx, sid, "inconsistent_farm_field_lab", f"Lab ({fid},{fld}) mismatches sample {sample_map[sid]}."))
            row_ok = False

        n_v = _parse_float(row.get("nitrogen"))
        p_v = _parse_float(row.get("phosphorus"))
        k_v = _parse_float(row.get("potassium"))
        ph_v = _parse_float(row.get("ph"))
        m_v = _parse_float(row.get("moisture"))
        oc_v = _parse_float(row.get("organic_carbon"))
        om_v = _parse_float(row.get("organic_matter"))
        if any(v is None or v < 0 for v in (n_v, p_v, k_v)) or ph_v is None or not (0.0 <= ph_v <= 14.0) or m_v is None or not (0.0 <= m_v <= 100.0):
            issues.append(ValidationIssue("labs", idx, sid, "missing_or_invalid_lab_values", "Missing or out-of-range N, P, K, pH, or moisture."))
            row_ok = False
        if oc_v is None and om_v is None:
            issues.append(ValidationIssue("labs", idx, sid, "missing_organic_carbon_or_matter", "Provide organic_carbon or organic_matter."))
            row_ok = False

        for ucol in ("nitrogen_unit", "phosphorus_unit", "potassium_unit"):
            uval = (row.get(ucol) or "").strip()
            if uval not in SUPPORTED_NPK_UNITS:
                issues.append(ValidationIssue("labs", idx, sid, "invalid_npk_unit", f"Unsupported {ucol}: '{uval}'."))
                row_ok = False

        bd_u = (row.get("bulk_density_unit") or "").strip()
        if bd_u and bd_u not in SUPPORTED_BD_UNITS:
            issues.append(ValidationIssue("labs", idx, sid, "invalid_bulk_density_unit", f"Unsupported bulk_density_unit: '{bd_u}'."))
            row_ok = False

        ec_u = (row.get("ec_unit") or "").strip()
        if ec_u and ec_u not in SUPPORTED_EC_UNITS:
            issues.append(ValidationIssue("labs", idx, sid, "invalid_ec_unit", f"Unsupported ec_unit: '{ec_u}'."))
            row_ok = False

        ev_ref = (row.get("lab_evidence_ref") or "").strip()
        ev_sha = (row.get("lab_evidence_sha256") or "").strip().lower()
        rep_id = (row.get("lab_report_id") or "").strip()
        lab_name = (row.get("laboratory_name") or "").strip()
        if not ev_ref or not rep_id or not lab_name or not _is_valid_date(row.get("test_date")) or not _SHA256_RE.match(ev_sha):
            issues.append(ValidationIssue("labs", idx, sid, "missing_verification_evidence", "Missing lab report ID, name, test_date, evidence ref, or SHA-256."))
            row_ok = False
        elif not is_qc:
            if ev_sha in seen_ev_sha:
                issues.append(ValidationIssue("labs", idx, sid, "duplicate_evidence_sha256", f"Duplicate lab_evidence_sha256: {ev_sha}"))
                row_ok = False
            else:
                seen_ev_sha.add(ev_sha)

        ver = (row.get("verification_status") or "").strip()
        rev = (row.get("evidence_review_status") or "").strip().upper()
        rev_by = (row.get("evidence_reviewer") or "").strip()
        rev_dt = (row.get("evidence_review_date") or "").strip()

        if ver != "laboratory_verified" or rev != "EVIDENCE_APPROVED" or not rev_by or not _is_valid_date(rev_dt):
            issues.append(ValidationIssue("labs", idx, sid, "unapproved_or_unverified_record", "Record is not laboratory_verified + EVIDENCE_APPROVED."))
            unverified_count += 1
            row_ok = False

        if row_ok and not is_qc and sid in valid_image_samples:
            eligible_pairs += 1

    # 5. Farm-level, sample-level & image-hash split leakage check
    leakage = False
    for fid, sps in farm_splits.items():
        if len(sps) > 1:
            leakage = True
            issues.append(ValidationIssue("splits", 0, "", "farm_split_leakage", f"Farm '{fid}' spans multiple splits: {sorted(sps)}"))
    for sid, sps in sample_splits.items():
        if len(sps) > 1:
            leakage = True
            issues.append(ValidationIssue("splits", 0, sid, "sample_split_leakage", f"Sample '{sid}' spans multiple splits: {sorted(sps)}"))
    for sha, sps in img_sha_splits.items():
        if len(sps) > 1:
            leakage = True
            issues.append(ValidationIssue("splits", 0, "", "image_hash_split_leakage", f"Image SHA-256 '{sha}' spans multiple splits: {sorted(sps)}"))

    counts = dict(sorted(Counter(i.code for i in issues).items()))
    return CollectionValidationReport(
        passed=len(issues) == 0,
        farm_count=len(farms),
        sample_count=len(samples),
        image_count=len(images),
        lab_count=len(labs),
        eligible_verified_pairs=eligible_pairs,
        unverified_or_unapproved_count=unverified_count,
        issue_counts=counts,
        issues=issues,
        leakage_detected=leakage,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Phase F1 Indian soil collection CSVs.")
    parser.add_argument("--farms", type=Path, default=Path("templates/indian_soil_farm_metadata_template.csv"))
    parser.add_argument("--samples", type=Path, default=Path("templates/indian_soil_sample_collection_template.csv"))
    parser.add_argument("--images", type=Path, default=Path("templates/indian_soil_image_metadata_template.csv"))
    parser.add_argument("--labs", type=Path, default=Path("templates/indian_soil_lab_measurement_template.csv"))
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    rep = validate_collection_csvs(args.farms, args.samples, args.images, args.labs)
    out = json.dumps(rep.to_dict(), indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(out, encoding="utf-8")
    print(out)
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

