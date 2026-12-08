"""Reproducible SHAP Explainability Experiment for OTSP XGBoost NPK Models.

Loads the three frozen model bundles from models/npk_deficiency_xgboost/ without
retraining, evaluates exact GroupShuffleSplit(random_state=42) held-out OTSP test
samples (n=302 across 101 farms), validates TreeExplainer margin reconstruction,
and writes plots + structured JSON summaries to reports/npk_shap/.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "external" / "npk_verified" / "otsp_prepared.csv"
MODEL_DIR = BASE_DIR / "models" / "npk_deficiency_xgboost"
OUT_DIR = BASE_DIR / "reports" / "npk_shap"

CLASSES_3 = ["Low", "Medium", "High"]
LOW_CLASS_IDX = 0
SEED = 42


def _extract_class_shap(shap_vals: Any, class_idx: int) -> np.ndarray:
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[class_idx], dtype=float)
    arr = np.asarray(shap_vals, dtype=float)
    if arr.ndim == 3:
        return arr[:, :, class_idx]
    raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")


def _select_representative_indices(
    probs: np.ndarray, y_true: np.ndarray
) -> list[tuple[str, int]]:
    """Pick 2 deterministic held-out test indices per nutrient:
    1) High-confidence true 'Low' (deficiency) prediction
    2) Borderline / non-Low (Medium or High) sample near decision boundary
    """
    preds = np.argmax(probs, axis=1)
    low_candidates = np.where((y_true == LOW_CLASS_IDX) & (preds == LOW_CLASS_IDX))[0]
    if len(low_candidates) > 0:
        idx_low = int(low_candidates[np.argmax(probs[low_candidates, LOW_CLASS_IDX])])
    else:
        idx_low = int(np.argmax(probs[:, LOW_CLASS_IDX]))

    # Borderline / non-Low sample: smallest margin between top-2 probabilities
    sorted_p = np.sort(probs, axis=1)
    margins = sorted_p[:, -1] - sorted_p[:, -2]
    non_low = np.where(np.arange(len(probs)) != idx_low)[0]
    idx_border = int(non_low[np.argmin(margins[non_low])])
    return [("high_conf_low_deficiency", idx_low), ("borderline_case", idx_border)]


def run_experiment() -> dict[str, Any]:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Missing prepared OTSP dataset: {DATA_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    summary: dict[str, Any] = {
        "experiment": "OTSP XGBoost NPK SHAP Explainability",
        "random_seed": SEED,
        "dataset_path": str(DATA_PATH.relative_to(BASE_DIR).as_posix()),
        "dataset_provenance": "Ontario Topsoil Sampling Project (OMAFA, Zenodo 22681515, CC BY 4.0, n=1,511 across 504 farms)",
        "shap_output_scale": "log_odds_margin (additive TreeExplainer contributions relative to expected_value; not probability %)",
        "limitations": [
            "Trained on Ontario (OTSP) topsoil only; cross-state Indian external validation yields Macro-F1 0.2639-0.4179 (LORO 0.18-0.45 for P/K).",
            "Experimental ML only; do not use for prescriptive fertilizer dosing.",
            "Omitted optional chemistry features (e.g., CEC, BD, Sand, Silt, Clay) are median-imputed and receive non-zero SHAP attributions.",
        ],
        "versions": {
            "shap": shap.__version__,
            "xgboost": xgboost.__version__,
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "nutrients": {},
    }

    for nutrient, target_col in [("N", "N_status"), ("P", "P_status"), ("K", "K_status")]:
        bundle_path = MODEL_DIR / f"{nutrient.lower()}_model.joblib"
        bundle = joblib.load(bundle_path)

        sub = df.dropna(subset=[target_col]).copy()
        sub["crop_clean"] = sub["Current field crop"].fillna("Unknown").astype(str)
        sub["texture_clean"] = sub["Texture"].fillna("Unknown").astype(str)

        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
        train_idx, test_idx = next(gss.split(sub, sub[target_col], sub["SURVEY_ID"]))

        train_farms = set(sub.iloc[train_idx]["SURVEY_ID"].tolist())
        test_farms = set(sub.iloc[test_idx]["SURVEY_ID"].tolist())
        assert not (train_farms & test_farms), f"Farm leakage detected for {nutrient}!"
        assert len(test_idx) == 302, f"Expected 302 test samples, got {len(test_idx)}"
        assert len(test_farms) == 101, f"Expected 101 test farms, got {len(test_farms)}"

        num_cols: list[str] = bundle["num_cols"]
        cat_cols: list[str] = bundle["cat_cols"]
        raw_feat_names: list[str] = bundle["feature_names"]
        clean_feat_names = [f.replace("num__", "").replace("cat__", "") for f in raw_feat_names]
        assert len(clean_feat_names) == 56, f"Expected 56 features, got {len(clean_feat_names)}"

        test_df = sub.iloc[test_idx].reset_index()
        X_test = test_df[num_cols + cat_cols]
        y_test = test_df[target_col].map({"Low": 0, "Medium": 1, "High": 2}).values.astype(int)

        X_t = np.asarray(bundle["preprocessor"].transform(X_test), dtype=float)
        assert X_t.shape == (302, 56), f"Unexpected X_t shape: {X_t.shape}"
        X_t_df = pd.DataFrame(X_t, columns=clean_feat_names)

        model = bundle["model"]
        probs = model.predict_proba(X_t)
        margins = model.predict(X_t, output_margin=True)

        explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        shap_vals = explainer.shap_values(X_t)
        ev = explainer.expected_value

        # Validate dimensions and exact additivity across all 302 samples and all 3 classes
        max_recon_err = 0.0
        global_abs_all = np.zeros(len(clean_feat_names), dtype=float)
        per_class_top: dict[str, list[dict[str, Any]]] = {}

        for c_idx, cls_name in enumerate(CLASSES_3):
            sv_c = _extract_class_shap(shap_vals, c_idx)
            assert sv_c.shape == (302, 56), f"Unexpected sv_c shape: {sv_c.shape}"
            recon = float(ev[c_idx]) + sv_c.sum(axis=1)
            err = float(np.max(np.abs(margins[:, c_idx] - recon)))
            max_recon_err = max(max_recon_err, err)

            mean_abs_c = np.abs(sv_c).mean(axis=0)
            global_abs_all += mean_abs_c / len(CLASSES_3)
            top_c_idx = np.argsort(mean_abs_c)[::-1][:10]
            per_class_top[cls_name] = [
                {"feature": clean_feat_names[i], "mean_abs_shap": round(float(mean_abs_c[i]), 4)}
                for i in top_c_idx
            ]

        assert max_recon_err < 1e-4, f"Reconstruction error too high for {nutrient}: {max_recon_err}"

        top_global_idx = np.argsort(global_abs_all)[::-1][:12]
        global_importance = [
            {"feature": clean_feat_names[i], "mean_abs_shap": round(float(global_abs_all[i]), 4)}
            for i in top_global_idx
        ]

        # Low-class (deficiency risk, class_idx=0) summary plots
        sv_low = _extract_class_shap(shap_vals, LOW_CLASS_IDX)

        bar_path = OUT_DIR / f"{nutrient.lower()}_low_summary_bar.png"
        plt.figure(figsize=(9, 6))
        shap.summary_plot(sv_low, X_t_df, plot_type="bar", max_display=12, show=False)
        plt.title(f"{nutrient} Deficiency ('Low' Class) — Global Mean |SHAP| (OTSP Test n=302)")
        plt.tight_layout()
        plt.savefig(bar_path, dpi=150, bbox_inches="tight")
        plt.close()

        beeswarm_path = OUT_DIR / f"{nutrient.lower()}_low_beeswarm.png"
        plt.figure(figsize=(9, 6))
        shap.summary_plot(sv_low, X_t_df, max_display=12, show=False)
        plt.title(f"{nutrient} Deficiency ('Low' Class) — SHAP Beeswarm (OTSP Test n=302)")
        plt.tight_layout()
        plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
        plt.close()

        # Two representative individual waterfall explanations per nutrient (on Low-class deficiency risk)
        rep_cases = []
        for case_idx, (case_label, row_i) in enumerate(_select_representative_indices(probs, y_test), start=1):
            pred_idx = int(np.argmax(probs[row_i]))
            sv_case = _extract_class_shap(shap_vals, pred_idx)[row_i]
            expl_obj = shap.Explanation(
                values=sv_case,
                base_values=float(ev[pred_idx]),
                data=X_t_df.iloc[row_i].values,
                feature_names=clean_feat_names,
            )
            wf_path = OUT_DIR / f"{nutrient.lower()}_waterfall_case_{case_idx}.png"
            plt.figure(figsize=(9, 6))
            shap.plots.waterfall(expl_obj, max_display=10, show=False)
            plt.title(
                f"{nutrient} Waterfall ({case_label}) | SURVEY_ID={test_df.iloc[row_i]['SURVEY_ID']} | "
                f"True={CLASSES_3[y_test[row_i]]}, Pred={CLASSES_3[pred_idx]} ({probs[row_i, pred_idx]:.2f})"
            )
            plt.tight_layout()
            plt.savefig(wf_path, dpi=150, bbox_inches="tight")
            plt.close()

            top_case_idx = np.argsort(np.abs(sv_case))[::-1][:6]
            rep_cases.append(
                {
                    "case_id": case_idx,
                    "case_type": case_label,
                    "test_row_position": row_i,
                    "original_csv_index": int(test_df.iloc[row_i]["index"]),
                    "survey_id": str(test_df.iloc[row_i]["SURVEY_ID"]),
                    "true_label": CLASSES_3[y_test[row_i]],
                    "predicted_label": CLASSES_3[pred_idx],
                    "predicted_probabilities": {
                        cls: round(float(probs[row_i, j]), 4) for j, cls in enumerate(CLASSES_3)
                    },
                    "base_value_margin": round(float(ev[pred_idx]), 4),
                    "model_margin": round(float(margins[row_i, pred_idx]), 4),
                    "reconstructed_margin": round(float(ev[pred_idx] + sv_case.sum()), 4),
                    "waterfall_plot": str(wf_path.relative_to(BASE_DIR).as_posix()),
                    "top_factors": [
                        {
                            "feature": clean_feat_names[i],
                            "transformed_value": round(float(X_t[row_i, i]), 4),
                            "shap_value": round(float(sv_case[i]), 4),
                        }
                        for i in top_case_idx
                    ],
                }
            )

        summary["nutrients"][nutrient] = {
            "bundle_path": str(bundle_path.relative_to(BASE_DIR).as_posix()),
            "train_samples": int(len(train_idx)),
            "test_samples": int(len(test_idx)),
            "train_farms": int(len(train_farms)),
            "test_farms": int(len(test_farms)),
            "feature_count": len(clean_feat_names),
            "expected_values": {cls: round(float(ev[i]), 4) for i, cls in enumerate(CLASSES_3)},
            "max_reconstruction_error": float(max_recon_err),
            "global_importance": global_importance,
            "per_class_top": per_class_top,
            "low_summary_bar_plot": str(bar_path.relative_to(BASE_DIR).as_posix()),
            "low_beeswarm_plot": str(beeswarm_path.relative_to(BASE_DIR).as_posix()),
            "representative_cases": rep_cases,
        }

    out_json = OUT_DIR / "shap_experiment_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[SHAP_EXPERIMENT] Completed successfully. Summary written to {out_json}")
    return summary


if __name__ == "__main__":
    run_experiment()
