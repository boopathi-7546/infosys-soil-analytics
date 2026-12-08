"""Validation tests for Phase E3 controlled NPK hybrid pilot."""
import json
from pathlib import Path

import pytest

from ml.run_phase_e3_controlled_npk import OUT_DIR, TARGET_CONFIG, ZIP_PATH, load_controlled_npk_dataset


@pytest.mark.skipif(
    not ZIP_PATH.is_file(),
    reason="Gitignored external benchmark archive data/external_benchmarks/controlled_npk_50/PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results.zip not present",
)
def test_phase_e3_feature_exclusion_and_fold_isolation():
    df, folds, color_cols, emb_cols = load_controlled_npk_dataset()
    assert len(df) == 50
    assert df["SampleID"].nunique() == 50
    assert len(color_cols) == 18
    assert len(emb_cols) == 1280

    # Verify zero target-defining leakage and zero RGB leakage in lab_cols
    forbidden = {"N": "lab_NITROGEN", "P": "lab_PHOSPHORUS", "K": "lab_POTASSIUM"}
    for nut, cfg in TARGET_CONFIG.items():
        assert forbidden[nut] not in cfg["lab_cols"]
        assert not any(c in cfg["lab_cols"] for c in ("RED", "GREEN", "BLUE"))

    # Verify 0 sample overlap in every outer fold and 50 pooled test samples
    pooled_test = set()
    for fold_id in range(1, 6):
        fsub = folds[folds["Outer Fold"] == fold_id]
        tr = set(fsub[fsub["Role"] == "Training"]["SampleID"])
        te = set(fsub[fsub["Role"] == "Testing"]["SampleID"])
        assert not (tr & te)
        assert len(tr | te) == 50
        pooled_test |= te
    assert len(pooled_test) == 50


def test_phase_e3_outputs_exist_and_complete():
    metrics_path = OUT_DIR / "phase_e3_metrics.json"
    assert metrics_path.is_file()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert data["random_seed"] == 42
    assert set(data["targets"].keys()) == {"N", "P", "K"}

    for nut in ("N", "P", "K"):
        assert (OUT_DIR / f"cm_{nut.lower()}_comparison.png").is_file()
        assert (OUT_DIR / f"feature_contributions_{nut.lower()}.png").is_file()
        models = data["targets"][nut]["models"]
        for m in ("Majority", "A_Image_Linear", "B_Tabular_Linear", "C_Hybrid_Linear"):
            assert m in models
            assert len(models[m]["folds"]) == 5
            assert sum(sum(row) for row in models[m]["confusion_matrix"]) == 50

    for csv_name in ("phase_e3_summary.csv", "phase_e3_fold_results.csv", "phase_e3_oof_predictions.csv"):
        assert (OUT_DIR / csv_name).is_file()
    assert (OUT_DIR / "PHASE_E3_EXPERIMENT_REPORT.md").is_file()

