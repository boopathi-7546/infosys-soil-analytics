"""Tests for ml/run_hybrid_when_ready.py readiness gate & leakage guards.

All fixture data is clearly labelled SYNTHETIC_TEST_FIXTURE and written strictly
inside pytest's tmp_path (never under data/ or reports/).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from ml.run_hybrid_when_ready import evaluate_and_run_when_ready
from ml.validate_paired_soil_dataset import REQUIRED_COLUMNS


def _write_synthetic_fixture(
    tmp_path: Path,
    rows: list[dict[str, str]],
) -> tuple[Path, Path]:
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tmp_path / "synthetic_fixture.csv"

    all_cols = list(REQUIRED_COLUMNS) + ["farm_group_id", "image_path"]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=all_cols)
        writer.writeheader()
        for r in rows:
            img_name = r["image_filename"]
            img_file = img_dir / img_name
            if not img_file.exists():
                Image.new("RGB", (64, 64), color=(120, 85, 60)).save(img_file, format="JPEG")
            r["image_path"] = str(img_file)
            writer.writerow(r)
    return csv_path, img_dir


def _base_row(idx: int, *, farm: str, unit: str = "kg/ha", verif: str = "laboratory_verified", sid: str | None = None) -> dict[str, str]:
    sample_id = sid or f"SYNTH-SAMPLE-{idx:03d}"
    return {
        "sample_id": sample_id,
        "field_id": farm,
        "farm_group_id": farm,
        "image_filename": f"synth_{idx:03d}.jpg",
        "collection_linkage_id": f"SYNTH-LINK-{idx:03d}",
        "photo_capture_stage": "pre_bagging_in_situ",
        "collection_date": "2026-12-01",
        "latitude": "11.0168",
        "longitude": "76.9558",
        "nitrogen": "240",
        "nitrogen_unit": unit,
        "phosphorus": "18",
        "phosphorus_unit": unit,
        "potassium": "180",
        "potassium_unit": unit,
        "ph": "6.5",
        "organic_matter": "1.2",
        "moisture": "25.0",
        "soil_texture": "loam",
        "sample_depth_cm": "15",
        "bulk_density": "1.35",
        "bulk_density_unit": "g/cm3",
        "testing_method": "KMnO4 / Olsen / NH4OAc",
        "verification_status": verif,
        "lab_report_id": f"SYNTH-LAB-{idx:03d}",
        "lab_evidence_ref": f"evidence/synth_{idx:03d}.pdf",
        "evidence_review_status": "EVIDENCE_APPROVED",
        "evidence_reviewer": "reviewer@example.com",
        "evidence_review_date": "2026-12-02",
        "target_label": "Medium",
        "laboratory_name": "SYNTHETIC_TEST_FIXTURE_LAB",
        "data_source": "SYNTHETIC_TEST_FIXTURE",
    }


def test_readiness_gate_blocks_insufficient_pairs_and_trains_nothing(tmp_path):
    rows = [_base_row(i, farm=f"FARM-{i % 5}") for i in range(10)]
    csv_path, img_dir = _write_synthetic_fixture(tmp_path, rows)
    status_out = tmp_path / "status.json"
    exp_dir = tmp_path / "experiments"

    res = evaluate_and_run_when_ready(
        csv_path=csv_path,
        images_dir=img_dir,
        status_path=status_out,
        experiments_dir=exp_dir,
    )
    assert res.ready is False
    assert res.exit_code == 2
    assert res.eligible_pairs == 10
    assert res.pair_shortfall == 40
    assert not exp_dir.exists()
    payload = json.loads(status_out.read_text(encoding="utf-8"))
    assert payload["status"] == "BLOCKED_INSUFFICIENT_VERIFIED_DATA"


def test_readiness_gate_blocks_insufficient_farms_even_with_50_pairs(tmp_path):
    rows = [_base_row(i, farm=f"FARM-{i % 3}") for i in range(52)]
    csv_path, img_dir = _write_synthetic_fixture(tmp_path, rows)
    status_out = tmp_path / "status_farms.json"
    exp_dir = tmp_path / "experiments"

    res = evaluate_and_run_when_ready(
        csv_path=csv_path,
        images_dir=img_dir,
        status_path=status_out,
        experiments_dir=exp_dir,
    )
    assert res.ready is False
    assert res.exit_code == 2
    assert res.distinct_farms == 3
    assert res.farm_shortfall == 2
    assert not exp_dir.exists()


def test_leakage_guards_reject_mixed_units_unverified_and_duplicates(tmp_path):
    rows = [
        _base_row(0, farm="FARM-1", unit="kg/ha", verif="user_entered_unverified"),
        _base_row(1, farm="FARM-2", unit="kg/ha", verif="laboratory_verified", sid="DUP-SAMPLE"),
        _base_row(2, farm="FARM-3", unit="kg/ha", verif="laboratory_verified", sid="DUP-SAMPLE"),
    ]
    mixed = _base_row(3, farm="FARM-4", unit="kg/ha", verif="laboratory_verified")
    mixed["phosphorus_unit"] = "mg/kg"  # mixed NPK units
    rows.append(mixed)

    csv_path, img_dir = _write_synthetic_fixture(tmp_path, rows)
    status_out = tmp_path / "status_leak.json"

    res = evaluate_and_run_when_ready(
        csv_path=csv_path,
        images_dir=img_dir,
        status_path=status_out,
        min_required_pairs=2,
        min_required_farms=2,
    )
    assert res.ready is False
    assert res.exit_code == 2
    assert res.eligible_pairs == 1
    assert res.status_payload["validation_summary"]["unverified_pairs"] == 1
    assert res.status_payload["validation_summary"]["invalid_records"] == 1
    assert res.status_payload["validation_summary"]["duplicate_records"] == 1
