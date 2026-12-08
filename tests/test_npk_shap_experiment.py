"""Validation tests for the OTSP XGBoost NPK SHAP explainability experiment."""
import json
from pathlib import Path

from ml.run_npk_shap_experiment import OUT_DIR, run_experiment


def test_shap_experiment_artifacts_and_additivity():
    summary_path = OUT_DIR / "shap_experiment_summary.json"
    if not summary_path.is_file():
        summary = run_experiment()
    else:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["random_seed"] == 42
    assert "log_odds_margin" in summary["shap_output_scale"]
    assert set(summary["nutrients"].keys()) == {"N", "P", "K"}

    for nut, info in summary["nutrients"].items():
        assert info["train_samples"] in (1206, 1209)
        assert info["test_samples"] == 302
        assert info["test_farms"] == 101
        assert info["feature_count"] == 56
        assert info["max_reconstruction_error"] < 1e-5

        assert Path(info["low_summary_bar_plot"]).is_file()
        assert Path(info["low_beeswarm_plot"]).is_file()
        assert len(info["representative_cases"]) == 2
        for case in info["representative_cases"]:
            assert Path(case["waterfall_plot"]).is_file()
            assert abs(case["model_margin"] - case["reconstructed_margin"]) < 1e-3

