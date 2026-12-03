"""Automated tests for ml/validate_paired_soil_dataset.py (Phase B + Evidence-Review Gate)."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.validate_paired_soil_dataset import (
    REQUIRED_COLUMNS,
    CSVStructureError,
    validate_paired_csv,
    write_validation_outputs,
)


def _make_img(path: Path, rgb: tuple[int, int, int] = (100, 75, 50)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((64, 64, 3), rgb, dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")
    return path


def _base_row(**overrides: str) -> dict[str, str]:
    row = {
        "sample_id": "SAMPLE_0001",
        "field_id": "1",
        "image_filename": "sample_0001.jpg",
        "collection_linkage_id": "BAG_TN_CBE_0001",
        "photo_capture_stage": "pre_bagging_in_situ",
        "collection_date": "2026-12-01",
        "latitude": "11.0168",
        "longitude": "76.9558",
        "nitrogen": "240.0",
        "nitrogen_unit": "kg/ha",
        "phosphorus": "18.5",
        "phosphorus_unit": "kg/ha",
        "potassium": "195.0",
        "potassium_unit": "kg/ha",
        "ph": "6.6",
        "organic_matter": "2.1",
        "moisture": "28.0",
        "soil_texture": "clay_loam",
        "sample_depth_cm": "15.0",
        "bulk_density": "1.32",
        "bulk_density_unit": "g/cm3",
        "testing_method": "Alkaline KMnO4 / Olsen P / NH4OAc K",
        "verification_status": "laboratory_verified",
        "lab_report_id": "TNAU-SHC-2026-0001",
        "lab_evidence_ref": "evidence/lab_reports/TNAU-SHC-2026-0001.pdf",
        "evidence_review_status": "EVIDENCE_APPROVED",
        "evidence_reviewer": "Dr. A. Reviewer",
        "evidence_review_date": "2026-12-03",
        "target_label": "Medium",
        "laboratory_name": "TNAU Soil Testing Laboratory Coimbatore",
        "data_source": "Tamil Nadu Field Collection",
    }
    row.update(overrides)
    return row


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: tuple[str, ...] = REQUIRED_COLUMNS) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path


class TestPairedDatasetCSVValidator:
    def test_explicitly_approved_evidence_passes_gate_and_preserves_fields(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        csv_path = _write_csv(tmp_path / "data.csv", [_base_row()])

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.total_records == 1
        assert report.structurally_valid_records == 1
        assert report.verified_pairs == 1
        assert report.evidence_approved_pairs == 1
        assert report.eligible_training_pairs == 1
        assert report.blocked is False

        row = report.rows[0]
        assert row.classification == "VALID_VERIFIED"
        assert row.evidence_approved is True
        assert row.eligible_for_training is True
        assert row.lab_report_id == "TNAU-SHC-2026-0001"
        assert row.nitrogen == "240.0"
        assert row.nitrogen_unit == "kg/ha"
        assert row.laboratory_name == "TNAU Soil Testing Laboratory Coimbatore"
        assert row.testing_method == "Alkaline KMnO4 / Olsen P / NH4OAc K"

        csv_out, md_out = write_validation_outputs(report, tmp_path / "out")
        assert csv_out.exists()
        assert md_out.exists()
        csv_text = csv_out.read_text(encoding="utf-8")
        assert "TNAU-SHC-2026-0001" in csv_text
        assert "EVIDENCE_APPROVED" in csv_text

    def test_report_reference_alone_cannot_approve_sample(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        _make_img(images_dir / "sample_0002.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [
                # Has lab_report_id + lab_evidence_ref, but review status is empty
                _base_row(
                    sample_id="SAMPLE_0001",
                    image_filename="sample_0001.jpg",
                    collection_linkage_id="BAG_1",
                    evidence_review_status="",
                    evidence_reviewer="",
                    evidence_review_date="",
                ),
                # Claims EVIDENCE_APPROVED without reviewer or review date
                _base_row(
                    sample_id="SAMPLE_0002",
                    image_filename="sample_0002.jpg",
                    collection_linkage_id="BAG_2",
                    evidence_review_status="EVIDENCE_APPROVED",
                    evidence_reviewer="",
                    evidence_review_date="",
                ),
            ],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.verified_pairs == 2
        assert report.evidence_approved_pairs == 0
        assert report.eligible_training_pairs == 0
        assert report.blocked is True
        assert all(not r.evidence_approved and not r.eligible_for_training for r in report.rows)

    def test_pending_evidence_not_training_eligible(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [_base_row(evidence_review_status="PENDING_EVIDENCE_REVIEW", evidence_reviewer="", evidence_review_date="")],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.verified_pairs == 1
        assert report.evidence_pending_pairs == 1
        assert report.evidence_approved_pairs == 0
        assert report.eligible_training_pairs == 0
        assert report.blocked is True
        assert "evidence_review_pending" in report.rows[0].reasons

    def test_rejected_evidence_not_training_eligible(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [_base_row(evidence_review_status="EVIDENCE_REJECTED", evidence_reviewer="Dr. A. Reviewer", evidence_review_date="2026-12-03")],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.evidence_rejected_pairs == 1
        assert report.evidence_approved_pairs == 0
        assert report.eligible_training_pairs == 0
        assert report.blocked is True
        assert "evidence_review_rejected" in report.rows[0].reasons

    def test_valid_unverified_sample_distinction(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [_base_row(verification_status="user_entered_unverified", lab_report_id="", lab_evidence_ref="", evidence_review_status="PENDING_EVIDENCE_REVIEW", evidence_reviewer="", evidence_review_date="")],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.structurally_valid_records == 1
        assert report.unverified_pairs == 1
        assert report.verified_pairs == 0
        assert report.eligible_training_pairs == 0
        assert report.blocked is True
        assert report.rows[0].classification == "VALID_UNVERIFIED"

    def test_missing_verification_evidence_blocks_verified_status(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [_base_row(verification_status="laboratory_verified", lab_report_id="", lab_evidence_ref="")],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.verified_pairs == 0
        assert report.eligible_training_pairs == 0
        assert report.missing_verification_evidence == 1
        assert report.incomplete_records == 1
        assert report.rows[0].classification == "INCOMPLETE"

    def test_misleading_verification_status_rejected_as_invalid(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [_base_row(verification_status="verified")],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.invalid_records == 1
        assert report.eligible_training_pairs == 0
        assert report.rows[0].classification == "INVALID"

    def test_inconsistent_units_across_dataset_blocks_training_without_conversion(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        _make_img(images_dir / "sample_0002.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [
                _base_row(sample_id="SAMPLE_0001", image_filename="sample_0001.jpg", collection_linkage_id="BAG_1", nitrogen_unit="kg/ha", phosphorus_unit="kg/ha", potassium_unit="kg/ha"),
                _base_row(sample_id="SAMPLE_0002", image_filename="sample_0002.jpg", collection_linkage_id="BAG_2", nitrogen_unit="mg/kg", phosphorus_unit="mg/kg", potassium_unit="mg/kg"),
            ],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.evidence_approved_pairs == 2
        assert report.incompatible_protocols is True
        assert report.observed_npk_units == ["kg/ha", "mg/kg"]
        assert report.eligible_training_pairs == 0
        assert report.blocked is True

    def test_inconsistent_testing_methods_across_dataset_blocks_training(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        _make_img(images_dir / "sample_0002.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [
                _base_row(sample_id="SAMPLE_0001", image_filename="sample_0001.jpg", collection_linkage_id="BAG_1", testing_method="Alkaline KMnO4 / Olsen P / NH4OAc K"),
                _base_row(sample_id="SAMPLE_0002", image_filename="sample_0002.jpg", collection_linkage_id="BAG_2", testing_method="Kjeldahl N / Bray No. 1 P / Mehlich-3 K"),
            ],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.incompatible_protocols is True
        assert report.eligible_training_pairs == 0
        assert report.blocked is True

    def test_missing_or_shared_collection_linkage_rejected(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        _make_img(images_dir / "sample_0002.jpg")
        _make_img(images_dir / "sample_0003.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [
                _base_row(sample_id="SAMPLE_0001", image_filename="sample_0001.jpg", collection_linkage_id="BAG_1"),
                _base_row(sample_id="SAMPLE_0002", image_filename="sample_0002.jpg", collection_linkage_id="BAG_1"),
                _base_row(sample_id="SAMPLE_0003", image_filename="sample_0003.jpg", collection_linkage_id="", photo_capture_stage=""),
            ],
        )

        report = validate_paired_csv(csv_path, images_dir, min_required=1)
        assert report.rows[1].classification == "DUPLICATE"
        assert report.rows[2].classification == "INCOMPLETE"
        assert report.image_lab_mismatches >= 2

    def test_missing_image_file(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        csv_path = _write_csv(tmp_path / "data.csv", [_base_row()])

        report = validate_paired_csv(csv_path, images_dir)
        assert report.incomplete_records == 1
        assert report.missing_images == 1
        assert report.rows[0].classification == "INCOMPLETE"

    def test_duplicate_sample_ids(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        _make_img(images_dir / "sample_0002.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [
                _base_row(sample_id="SAMPLE_0001", image_filename="sample_0001.jpg", collection_linkage_id="BAG_1"),
                _base_row(sample_id="SAMPLE_0001", image_filename="sample_0002.jpg", collection_linkage_id="BAG_2"),
            ],
        )

        report = validate_paired_csv(csv_path, images_dir)
        assert report.duplicate_records == 1
        assert report.duplicate_ids == 1
        assert report.rows[1].classification == "DUPLICATE"

    def test_missing_npk_values(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        csv_path = _write_csv(tmp_path / "data.csv", [_base_row(nitrogen="", phosphorus="")])

        report = validate_paired_csv(csv_path, images_dir)
        assert report.incomplete_records == 1
        assert report.rows[0].classification == "INCOMPLETE"

    def test_invalid_numerical_values(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        csv_path = _write_csv(tmp_path / "data.csv", [_base_row(nitrogen="-12.0", ph="16.5", potassium="abc")])

        report = validate_paired_csv(csv_path, images_dir)
        assert report.invalid_records == 1
        assert report.invalid_measurements == 1
        assert report.rows[0].classification == "INVALID"

    def test_unsupported_and_within_row_mixed_units(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0001.jpg")
        _make_img(images_dir / "sample_0002.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [
                _base_row(sample_id="SAMPLE_0001", image_filename="sample_0001.jpg", collection_linkage_id="BAG_1", nitrogen_unit="lbs/acre"),
                _base_row(sample_id="SAMPLE_0002", image_filename="sample_0002.jpg", collection_linkage_id="BAG_2", phosphorus_unit="mg/kg"),
            ],
        )

        report = validate_paired_csv(csv_path, images_dir)
        assert report.invalid_records == 2
        assert report.unsupported_units == 2
        assert all(r.classification == "INVALID" for r in report.rows)

    def test_image_sample_id_mismatch(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        _make_img(images_dir / "sample_0099.jpg")
        csv_path = _write_csv(
            tmp_path / "data.csv",
            [_base_row(sample_id="SAMPLE_0001", image_filename="sample_0099.jpg")],
        )

        report = validate_paired_csv(csv_path, images_dir)
        assert report.invalid_records == 1
        assert report.image_lab_mismatches == 1
        assert report.rows[0].classification == "INVALID"

    def test_empty_csv_raises(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")

        with pytest.raises(CSVStructureError):
            validate_paired_csv(empty_csv, images_dir)

    def test_invalid_csv_structure_missing_columns_raises(self, tmp_path: Path):
        images_dir = tmp_path / "images"
        images_dir.mkdir()
        bad_csv = tmp_path / "bad.csv"
        bad_csv.write_text("sample_id,nitrogen\nSAMPLE_0001,100\n", encoding="utf-8")

        with pytest.raises(CSVStructureError):
            validate_paired_csv(bad_csv, images_dir)
