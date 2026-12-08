"""One-command readiness gate and leakage-safe runner for Hybrid NPK Fusion.

Usage:
    python -m ml.run_hybrid_when_ready

Checks verified paired records exported from the database (or a provided CSV).
Requires at least 50 laboratory_verified, evidence-approved, unit-consistent,
same-sample pairs across at least 5 distinct farms.

- If not satisfied: writes `reports/hybrid_readiness/status.json` with real counts,
  shortfall, and exits with code 2 (trains nothing).
- If satisfied: runs leakage-safe farm-grouped 3-way evaluation (image_only,
  tabular_only, hybrid_fusion) with paired-difference confidence intervals across
  seeds, writes reports, and saves checkpoints ONLY under
  `models/hybrid_fusion/experiments/` (never promoting to production).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ml.evaluate_hybrid_fusion import audit_paired_records_in_db
from ml.export_verified_paired_dataset import export_verified_paired_dataset
from ml.hybrid_npk_fusion import (
    CLASSES_3,
    EXPERIMENTS_DIR,
    NUTRIENTS,
    MultiTaskPairedSample,
    NON_LEAKING_CAT_FEATURES,
    NON_LEAKING_NUMERIC_FEATURES,
)
from ml.run_hybrid_npk_experiments import run_three_way_npk_comparison
from ml.validate_paired_soil_dataset import CSVStructureError, validate_paired_csv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STATUS_PATH = PROJECT_ROOT / "reports" / "hybrid_readiness" / "status.json"
MIN_REQUIRED_PAIRS = 50
MIN_REQUIRED_FARMS = 5
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES_3)}


@dataclass
class ReadinessResult:
    ready: bool
    eligible_pairs: int
    distinct_farms: int
    pair_shortfall: int
    farm_shortfall: int
    exit_code: int
    status_payload: dict[str, Any]


def _classify_npk_label(nutrient: str, value: float, unit: str) -> int:
    """Deterministic NPK class mapping (0=Low, 1=Medium, 2=High) for unit-consistent rows."""
    u = unit.strip().lower()
    if u == "kg/ha":
        if nutrient == "N":
            return 0 if value < 280 else (1 if value <= 560 else 2)
        if nutrient == "P":
            return 0 if value < 10 else (1 if value <= 25 else 2)
        return 0 if value < 110 else (1 if value <= 280 else 2)
    # mg/kg or ppm
    if nutrient == "N":
        return 0 if value < 125 else (1 if value <= 250 else 2)
    if nutrient == "P":
        return 0 if value < 10 else (1 if value <= 25 else 2)
    return 0 if value < 50 else (1 if value <= 125 else 2)


def _load_eligible_samples_from_csv(
    csv_path: Path,
    images_dir: Path,
    *,
    min_required: int = MIN_REQUIRED_PAIRS,
) -> tuple[list[MultiTaskPairedSample], int, dict[str, Any]]:
    try:
        report = validate_paired_csv(csv_path, images_dir, min_required=min_required)
    except CSVStructureError as exc:
        msg = str(exc).lower()
        if "zero data rows" in msg or "no data rows" in msg:
            return [], 0, {
                "total_rows": 0,
                "eligible_training_pairs": 0,
                "verified_pairs": 0,
                "unverified_pairs": 0,
                "evidence_approved_pairs": 0,
                "incomplete_records": 0,
                "invalid_records": 0,
                "duplicate_records": 0,
            }
        raise
    eligible_rows = [r for r in report.rows if r.eligible_for_training]

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        raw_by_sample = {str(row.get("sample_id", "")).strip(): row for row in csv.DictReader(fh)}

    samples: list[MultiTaskPairedSample] = []
    farms: set[str] = set()
    for res in eligible_rows:
        row = raw_by_sample.get(res.sample_id, {})
        farm_id = str(row.get("farm_group_id") or res.field_id).strip()
        farms.add(farm_id)
        img_raw = str(row.get("image_path") or "").strip()
        img_path = Path(img_raw) if img_raw else (images_dir / res.image_filename)
        if not img_path.is_file():
            img_path = images_dir / res.image_filename

        num_feats: dict[str, float | None] = {}
        for k in NON_LEAKING_NUMERIC_FEATURES:
            raw_v = row.get(k)
            try:
                num_feats[k] = float(raw_v) if raw_v not in (None, "") else None
            except (TypeError, ValueError):
                num_feats[k] = None
        cat_feats = {k: (str(row.get(k)).strip() or None) for k in NON_LEAKING_CAT_FEATURES}

        n_val = float(row["nitrogen"])
        p_val = float(row["phosphorus"])
        k_val = float(row["potassium"])
        labels = {
            "N": _classify_npk_label("N", n_val, res.nitrogen_unit),
            "P": _classify_npk_label("P", p_val, res.phosphorus_unit),
            "K": _classify_npk_label("K", k_val, res.potassium_unit),
        }
        samples.append(
            MultiTaskPairedSample(
                sample_id=res.sample_id,
                farm_group_id=farm_id,
                image_path=img_path,
                numeric_features=num_feats,
                categorical_features=cat_feats,
                labels=labels,
            )
        )

    validation_summary = {
        "total_rows": report.total_records,
        "eligible_training_pairs": report.eligible_training_pairs,
        "verified_pairs": report.verified_pairs,
        "unverified_pairs": report.unverified_pairs,
        "evidence_approved_pairs": report.evidence_approved_pairs,
        "incomplete_records": report.incomplete_records,
        "invalid_records": report.invalid_records,
        "duplicate_records": report.duplicate_records,
    }
    return samples, len(farms), validation_summary


def _paired_diff_ci(vals_a: list[float], vals_b: list[float]) -> dict[str, float]:
    diffs = np.asarray(vals_b, dtype=float) - np.asarray(vals_a, dtype=float)
    mean_diff = float(np.mean(diffs))
    if len(diffs) < 2:
        return {"mean_diff": round(mean_diff, 4), "ci95_low": round(mean_diff, 4), "ci95_high": round(mean_diff, 4)}
    se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs)))
    half = 1.96 * se
    return {
        "mean_diff": round(mean_diff, 4),
        "ci95_low": round(mean_diff - half, 4),
        "ci95_high": round(mean_diff + half, 4),
    }


def evaluate_and_run_when_ready(
    *,
    csv_path: Path | None = None,
    images_dir: Path | None = None,
    status_path: Path = DEFAULT_STATUS_PATH,
    min_required_pairs: int = MIN_REQUIRED_PAIRS,
    min_required_farms: int = MIN_REQUIRED_FARMS,
    seeds: tuple[int, ...] = (42, 43, 44),
    epochs: int = 8,
    experiments_dir: Path | None = None,
) -> ReadinessResult:
    db_audit_dict: dict[str, Any] | None = None

    if csv_path is None:
        from app import config
        from app.database import SessionLocal

        with SessionLocal() as db:
            _, audit = audit_paired_records_in_db(db, config.UPLOAD_DIR, min_required=min_required_pairs)
            db_audit_dict = {
                "total_images_in_db": audit.total_images_in_db,
                "total_soil_tests_in_db": audit.total_soil_tests_in_db,
                "fk_paired_count": audit.fk_paired_count,
                "same_field_count": audit.same_field_count,
                "existing_file_count": audit.existing_file_count,
                "unit_consistent_count": audit.unit_consistent_count,
                "lab_verified_count": audit.lab_verified_count,
                "eligible_for_fusion_count": audit.eligible_for_fusion_count,
                "rejection_reasons": audit.rejection_reasons,
            }
            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_root = Path(tmp_dir)
                exp_csv = tmp_root / "exported_verified.csv"
                exp_manifest = tmp_root / "exported_manifest.json"
                export_verified_paired_dataset(
                    db=db,
                    output_csv=exp_csv,
                    manifest_path=exp_manifest,
                    overwrite=True,
                )
                samples, distinct_farms, val_summary = _load_eligible_samples_from_csv(
                    exp_csv, config.UPLOAD_DIR, min_required=min_required_pairs
                )
    else:
        img_root = images_dir if images_dir is not None else csv_path.parent
        samples, distinct_farms, val_summary = _load_eligible_samples_from_csv(
            csv_path, img_root, min_required=min_required_pairs
        )

    eligible_pairs = len(samples)
    pair_shortfall = max(0, min_required_pairs - eligible_pairs)
    farm_shortfall = max(0, min_required_farms - distinct_farms)
    ready = (eligible_pairs >= min_required_pairs) and (distinct_farms >= min_required_farms)

    status_payload: dict[str, Any] = {
        "status": "READY_FOR_TRAINING" if ready else "BLOCKED_INSUFFICIENT_VERIFIED_DATA",
        "eligible_pairs": eligible_pairs,
        "distinct_farms": distinct_farms,
        "min_required_pairs": min_required_pairs,
        "min_required_farms": min_required_farms,
        "pair_shortfall": pair_shortfall,
        "farm_shortfall": farm_shortfall,
        "validation_summary": val_summary,
        "db_audit": db_audit_dict,
        "exit_code": 0 if ready else 2,
    }

    if not ready:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
        return ReadinessResult(
            ready=False,
            eligible_pairs=eligible_pairs,
            distinct_farms=distinct_farms,
            pair_shortfall=pair_shortfall,
            farm_shortfall=farm_shortfall,
            exit_code=2,
            status_payload=status_payload,
        )

    # Gate passed: run leakage-safe 3-way experiments across seeds (never promotes to production)
    seed_runs: list[dict[str, Any]] = []
    out_root = experiments_dir if experiments_dir is not None else EXPERIMENTS_DIR
    for seed in seeds:
        res = run_three_way_npk_comparison(
            samples=samples,
            experiment_id=f"hybrid_ready_seed{seed}",
            min_required=min_required_pairs,
            seed=seed,
            output_root=out_root,
        )
        seed_runs.append(res)

    paired_ci: dict[str, dict[str, Any]] = {}
    for nutrient in NUTRIENTS:
        img_f1 = [r["variants"]["A_image_only"]["test_metrics"][nutrient]["macro_f1"] for r in seed_runs]
        tab_f1 = [r["variants"]["B_tabular_only"]["test_metrics"][nutrient]["macro_f1"] for r in seed_runs]
        hyb_f1 = [r["variants"]["C_hybrid_fusion"]["test_metrics"][nutrient]["macro_f1"] for r in seed_runs]
        paired_ci[nutrient] = {
            "hybrid_minus_image_macro_f1": _paired_diff_ci(img_f1, hyb_f1),
            "hybrid_minus_tabular_macro_f1": _paired_diff_ci(tab_f1, hyb_f1),
        }

    status_payload["experiment_results"] = {
        "seeds": list(seeds),
        "paired_difference_95ci": paired_ci,
        "promoted_to_production": False,
        "runs": seed_runs,
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")
    return ReadinessResult(
        ready=True,
        eligible_pairs=eligible_pairs,
        distinct_farms=distinct_farms,
        pair_shortfall=0,
        farm_shortfall=0,
        exit_code=0,
        status_payload=status_payload,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Readiness gate & leakage-safe runner for Hybrid NPK Fusion.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional verified CSV path (defaults to DB export).")
    parser.add_argument("--images-dir", type=Path, default=None, help="Optional images root when --csv is supplied.")
    parser.add_argument("--status-out", type=Path, default=DEFAULT_STATUS_PATH, help="Output status JSON path.")
    parser.add_argument("--min-pairs", type=int, default=MIN_REQUIRED_PAIRS)
    parser.add_argument("--min-farms", type=int, default=MIN_REQUIRED_FARMS)
    args = parser.parse_args(argv)

    result = evaluate_and_run_when_ready(
        csv_path=args.csv,
        images_dir=args.images_dir,
        status_path=args.status_out,
        min_required_pairs=args.min_pairs,
        min_required_farms=args.min_farms,
    )
    print(json.dumps(result.status_payload, indent=2))
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
