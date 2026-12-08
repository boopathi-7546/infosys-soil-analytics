"""Isolated unit tests for Phase F1 Indian Soil Collection Data Quality Validator."""
import csv
from pathlib import Path

from ml.validate_indian_soil_collection_data import validate_collection_csvs


def _write_csv(path: Path, cols: list[str], rows: list[dict]) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def _make_valid_bundle(tmp_path: Path):
    farms_cols = ["farm_id", "field_id", "district", "state"]
    samples_cols = ["sample_id", "collection_linkage_id", "farm_id", "field_id", "collection_date", "sample_depth_cm"]
    images_cols = ["sample_id", "farm_id", "field_id", "image_filename", "photo_capture_stage", "image_sha256"]
    labs_cols = [
        "sample_id", "farm_id", "field_id", "lab_report_id", "laboratory_name", "test_date",
        "nitrogen", "nitrogen_unit", "phosphorus", "phosphorus_unit", "potassium", "potassium_unit",
        "ph", "organic_carbon", "organic_matter", "moisture", "bulk_density_unit", "ec_unit",
        "lab_evidence_ref", "lab_evidence_sha256", "verification_status", "evidence_review_status",
        "evidence_reviewer", "evidence_review_date", "is_qc_duplicate",
    ]

    farms = _write_csv(
        tmp_path / "farms.csv",
        farms_cols,
        [
            {"farm_id": "IN-TN-FARM001", "field_id": "F1", "district": "Coimbatore", "state": "Tamil Nadu"},
            {"farm_id": "IN-TN-FARM002", "field_id": "F2", "district": "Erode", "state": "Tamil Nadu"},
        ],
    )
    samples = _write_csv(
        tmp_path / "samples.csv",
        samples_cols,
        [
            {"sample_id": "IN-TN-FARM001-SAMPLE001", "collection_linkage_id": "BAG-001", "farm_id": "IN-TN-FARM001", "field_id": "F1", "collection_date": "2026-12-01", "sample_depth_cm": "15.0"},
            {"sample_id": "IN-TN-FARM002-SAMPLE001", "collection_linkage_id": "BAG-002", "farm_id": "IN-TN-FARM002", "field_id": "F2", "collection_date": "2026-12-02", "sample_depth_cm": "15.0"},
        ],
    )
    images = _write_csv(
        tmp_path / "images.csv",
        images_cols,
        [
            {"sample_id": "IN-TN-FARM001-SAMPLE001", "farm_id": "IN-TN-FARM001", "field_id": "F1", "image_filename": "s1.jpg", "photo_capture_stage": "pre_bagging_in_situ", "image_sha256": "1" * 64},
            {"sample_id": "IN-TN-FARM002-SAMPLE001", "farm_id": "IN-TN-FARM002", "field_id": "F2", "image_filename": "s2.jpg", "photo_capture_stage": "composite_tray_pre_quartering", "image_sha256": "2" * 64},
        ],
    )
    labs = _write_csv(
        tmp_path / "labs.csv",
        labs_cols,
        [
            {
                "sample_id": "IN-TN-FARM001-SAMPLE001", "farm_id": "IN-TN-FARM001", "field_id": "F1",
                "lab_report_id": "R-001", "laboratory_name": "TNAU", "test_date": "2026-12-03",
                "nitrogen": "240", "nitrogen_unit": "kg/ha", "phosphorus": "18.5", "phosphorus_unit": "kg/ha",
                "potassium": "195", "potassium_unit": "kg/ha", "ph": "6.6", "organic_carbon": "1.2",
                "organic_matter": "2.1", "moisture": "25", "bulk_density_unit": "g/cm3", "ec_unit": "dS/m",
                "lab_evidence_ref": "ev/r1.pdf", "lab_evidence_sha256": "a" * 64,
                "verification_status": "laboratory_verified", "evidence_review_status": "EVIDENCE_APPROVED",
                "evidence_reviewer": "rev_1", "evidence_review_date": "2026-12-04", "is_qc_duplicate": "false",
            },
            {
                "sample_id": "IN-TN-FARM002-SAMPLE001", "farm_id": "IN-TN-FARM002", "field_id": "F2",
                "lab_report_id": "R-002", "laboratory_name": "TNAU", "test_date": "2026-12-03",
                "nitrogen": "210", "nitrogen_unit": "kg/ha", "phosphorus": "15.0", "phosphorus_unit": "kg/ha",
                "potassium": "180", "potassium_unit": "kg/ha", "ph": "6.8", "organic_carbon": "1.0",
                "organic_matter": "1.7", "moisture": "22", "bulk_density_unit": "g/cm3", "ec_unit": "dS/m",
                "lab_evidence_ref": "ev/r2.pdf", "lab_evidence_sha256": "b" * 64,
                "verification_status": "laboratory_verified", "evidence_review_status": "EVIDENCE_APPROVED",
                "evidence_reviewer": "rev_1", "evidence_review_date": "2026-12-04", "is_qc_duplicate": "false",
            },
        ],
    )
    return farms, samples, images, labs, (farms_cols, samples_cols, images_cols, labs_cols)


def test_valid_collection_bundle_passes(tmp_path):
    farms, samples, images, labs, _ = _make_valid_bundle(tmp_path)
    rep = validate_collection_csvs(
        farms,
        samples,
        images,
        labs,
        split_assignments={"IN-TN-FARM001-SAMPLE001": "train", "IN-TN-FARM002-SAMPLE001": "test"},
    )
    assert rep.passed is True
    assert rep.eligible_verified_pairs == 2
    assert rep.leakage_detected is False
    assert rep.issue_counts == {}


def test_duplicate_sample_image_and_evidence_hashes_detected(tmp_path):
    farms, samples, images, labs, (_, samples_cols, images_cols, labs_cols) = _make_valid_bundle(tmp_path)
    # Duplicate sample_id and collection_linkage_id
    s_rows = list(csv.DictReader(samples.read_text(encoding="utf-8").splitlines()))
    s_rows.append(dict(s_rows[0]))
    _write_csv(samples, samples_cols, s_rows)

    # Duplicate image_sha256
    i_rows = list(csv.DictReader(images.read_text(encoding="utf-8").splitlines()))
    i_rows[1]["image_sha256"] = i_rows[0]["image_sha256"]
    _write_csv(images, images_cols, i_rows)

    # Duplicate lab_evidence_sha256
    l_rows = list(csv.DictReader(labs.read_text(encoding="utf-8").splitlines()))
    l_rows[1]["lab_evidence_sha256"] = l_rows[0]["lab_evidence_sha256"]
    _write_csv(labs, labs_cols, l_rows)

    rep = validate_collection_csvs(farms, samples, images, labs)
    assert rep.passed is False
    assert "duplicate_sample_id" in rep.issue_counts
    assert "duplicate_collection_linkage_id" in rep.issue_counts
    assert "duplicate_image_sha256" in rep.issue_counts
    assert "duplicate_evidence_sha256" in rep.issue_counts


def test_missing_values_invalid_units_and_broken_linkages(tmp_path):
    farms, samples, images, labs, (_, _, images_cols, labs_cols) = _make_valid_bundle(tmp_path)

    i_rows = list(csv.DictReader(images.read_text(encoding="utf-8").splitlines()))
    i_rows[0]["photo_capture_stage"] = "liquid_extract"
    i_rows[1]["sample_id"] = "UNKNOWN_SAMPLE"
    _write_csv(images, images_cols, i_rows)

    l_rows = list(csv.DictReader(labs.read_text(encoding="utf-8").splitlines()))
    l_rows[0]["nitrogen"] = ""
    l_rows[0]["nitrogen_unit"] = "lbs/acre"
    l_rows[0]["bulk_density_unit"] = "lb/ft3"
    l_rows[0]["ec_unit"] = "ohms"
    l_rows[1]["farm_id"] = "IN-TN-FARM001"  # inconsistent with SAMPLE002's FARM002
    _write_csv(labs, labs_cols, l_rows)

    rep = validate_collection_csvs(farms, samples, images, labs)
    assert rep.passed is False
    assert rep.eligible_verified_pairs == 0
    assert "liquid_extract_image_rejected" in rep.issue_counts
    assert "invalid_image_sample_linkage" in rep.issue_counts
    assert "missing_or_invalid_lab_values" in rep.issue_counts
    assert "invalid_npk_unit" in rep.issue_counts
    assert "invalid_bulk_density_unit" in rep.issue_counts
    assert "invalid_ec_unit" in rep.issue_counts
    assert "inconsistent_farm_field_lab" in rep.issue_counts


def test_templates_unverified_never_auto_upgraded_and_farm_leakage_detected(tmp_path):
    # 1. Existing illustrative templates use user_entered_unverified + PENDING_EVIDENCE_REVIEW
    rep_tpl = validate_collection_csvs(
        Path("templates/indian_soil_farm_metadata_template.csv"),
        Path("templates/indian_soil_sample_collection_template.csv"),
        Path("templates/indian_soil_image_metadata_template.csv"),
        Path("templates/indian_soil_lab_measurement_template.csv"),
    )
    assert rep_tpl.passed is False
    assert rep_tpl.eligible_verified_pairs == 0
    assert rep_tpl.unverified_or_unapproved_count == 1
    assert "unapproved_or_unverified_record" in rep_tpl.issue_counts

    # 2. Farm-level leakage across splits
    farms, samples, images, labs, (_, samples_cols, _, _) = _make_valid_bundle(tmp_path)
    s_rows = list(csv.DictReader(samples.read_text(encoding="utf-8").splitlines()))
    s_rows[1]["farm_id"] = "IN-TN-FARM001"  # same farm in both train and test
    s_rows[1]["field_id"] = "F1"
    _write_csv(samples, samples_cols, s_rows)

    rep_leak = validate_collection_csvs(
        farms,
        samples,
        images,
        labs,
        split_assignments={"IN-TN-FARM001-SAMPLE001": "train", "IN-TN-FARM002-SAMPLE001": "test"},
    )
    assert rep_leak.leakage_detected is True
    assert "farm_split_leakage" in rep_leak.issue_counts

