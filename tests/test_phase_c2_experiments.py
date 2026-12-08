"""Automated tests for Phase C2 leakage-safe baseline experiments."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GroupKFold

from ml.experiments.phase_c2.run_baselines import (
    AGRINET_EXCLUDED,
    AGRINET_NUMERIC_FEATURES,
    PUNE_CATEGORICAL_FEATURES,
    PUNE_EXCLUDED,
    PUNE_NUMERIC_FEATURES,
    _classification_metrics,
    _regression_metrics,
    assert_no_target_leakage,
    build_numeric_preprocessor,
    run_all_phase_c2_experiments,
)


class TestPhaseC2LeakageAndIsolation:
    def test_feature_exclusion_blocks_target_leakage(self):
        with pytest.raises(ValueError, match="Target"):
            assert_no_target_leakage(["pH", "N"], "N", AGRINET_EXCLUDED)
        with pytest.raises(ValueError, match="Forbidden/leakage"):
            assert_no_target_leakage(["pH", "N_status_SHC"], "N", AGRINET_EXCLUDED)
        with pytest.raises(ValueError, match="Forbidden/leakage"):
            assert_no_target_leakage(["pH", "region"], "N_status", PUNE_EXCLUDED)
        with pytest.raises(ValueError, match="Forbidden/leakage"):
            assert_no_target_leakage(["pH", "N_kg_ha"], "N_status", PUNE_EXCLUDED)

        # Valid feature sets pass
        assert_no_target_leakage(list(AGRINET_NUMERIC_FEATURES), "N", AGRINET_EXCLUDED)
        assert_no_target_leakage(
            list(PUNE_NUMERIC_FEATURES) + list(PUNE_CATEGORICAL_FEATURES),
            "N_status",
            PUNE_EXCLUDED,
        )

    @pytest.mark.skipif(
        not Path("data/external/npk_verified/pune_shc_prepared.csv").is_file(),
        reason="Gitignored external dataset data/external/npk_verified/pune_shc_prepared.csv not present",
    )
    def test_pune_group_kfold_separates_regions(self):
        df_pune = pd.read_csv("data/external/npk_verified/pune_shc_prepared.csv")
        gkf = GroupKFold(n_splits=5)
        for tr_idx, te_idx in gkf.split(df_pune, df_pune["N_status"], groups=df_pune["region"]):
            tr_regions = set(df_pune.iloc[tr_idx]["region"])
            te_regions = set(df_pune.iloc[te_idx]["region"])
            assert tr_regions.isdisjoint(te_regions)

    def test_training_fold_only_preprocessing_has_zero_test_leakage(self):
        # Train mean=0, std=1 approx; test has extreme outlier=1000
        X_train = pd.DataFrame({"a": [0.0, 2.0, 4.0, 6.0]})
        X_test = pd.DataFrame({"a": [1000.0]})
        prep = build_numeric_preprocessor()
        prep.fit(X_train)
        scaler = prep.named_steps["scaler"]
        # Mean must be train mean (3.0), unaffected by X_test outlier 1000.0
        assert pytest.approx(scaler.mean_[0], abs=1e-6) == 3.0
        assert prep.transform(X_test)[0, 0] > 100.0

    @pytest.mark.skipif(
        not (
            Path("data/external/npk_verified/agrinet_prepared.csv").is_file()
            and Path("data/external/npk_verified/pune_shc_prepared.csv").is_file()
        ),
        reason="Gitignored external datasets data/external/npk_verified/{agrinet,pune_shc}_prepared.csv not present",
    )
    def test_reproducibility_and_oof_completeness_and_isolation(self, tmp_path: Path):
        models_dir_1 = tmp_path / "m1"
        reports_dir_1 = tmp_path / "r1"
        models_dir_2 = tmp_path / "m2"
        reports_dir_2 = tmp_path / "r2"

        res1 = run_all_phase_c2_experiments(models_dir=models_dir_1, reports_dir=reports_dir_1)
        res2 = run_all_phase_c2_experiments(models_dir=models_dir_2, reports_dir=reports_dir_2)

        assert len(res1["experiments"]) == 9  # 3 AgriNet reg + 2 AgriNet clf + 3 Pune clf + 1 Pune N reg
        for e1, e2 in zip(res1["experiments"], res2["experiments"]):
            assert e1["target"] == e2["target"]
            for m_name in e1["models"]:
                assert e1["models"][m_name]["pooled_oof"] == e2["models"][m_name]["pooled_oof"]

            oof_df = pd.read_csv(e1["oof_csv"])
            assert len(oof_df) == e1["n_samples"]
            pred_and_target = [c for c in oof_df.columns if c.startswith("pred_")] + [e1["target"]]
            assert not oof_df[pred_and_target].isna().any().any()

        # Verify isolated artifacts created in tmp_path only
        assert (reports_dir_1 / "phase_c2_results.json").exists()
        assert len(list(models_dir_1.glob("*.joblib"))) == 9
        # Production summary in reports/phase_c2/ also exists and is separate from models/npk_deficiency_xgboost
        prod_summary = Path("reports/phase_c2/phase_c2_results.json")
        assert prod_summary.exists()
        parsed = json.loads(prod_summary.read_text(encoding="utf-8"))
        assert len(parsed["experiments"]) == 9

    def test_metric_calculations_match_reference(self):
        reg = _regression_metrics(np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 30.0]))
        assert reg["mae"] == pytest.approx(4.0 / 3.0, abs=1e-4)
        assert reg["rmse"] == pytest.approx(np.sqrt(8.0 / 3.0), abs=1e-4)
        assert reg["r2"] > 0.9

        clf = _classification_metrics(
            np.array(["Low", "Medium", "High", "Low"]),
            np.array(["Low", "Medium", "Medium", "Low"]),
            labels=["Low", "Medium", "High"],
        )
        assert clf["accuracy"] == 0.75
        assert clf["confusion_matrix"] == [[2, 0, 0], [0, 1, 0], [0, 1, 0]]

