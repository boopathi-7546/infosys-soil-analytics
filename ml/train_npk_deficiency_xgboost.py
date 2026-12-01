"""Train and evaluate XGBoost NPK nutrient deficiency classifiers (N, P, K).

Primary training dataset:
  Ontario Topsoil Sampling Project (OTSP, Zenodo 22681515, CC BY 4.0, n=1,511 across 504 farms).
  Group-aware 80/20 split by SURVEY_ID prevents farm-level leakage.

Secondary dataset evaluated separately:
  AgriNet (ICAR/KVK Bareilly, Mendeley 10.17632/c7tr9j78td.1, CC BY 4.0, n=257) for P and K.

Outputs:
  models/npk_deficiency_xgboost/{n,p,k}_model.joblib
  models/npk_deficiency_xgboost/metadata.json
  docs/NPK_XGBOOST_MODEL_VALIDATION_REPORT.md
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
NPK_DIR = BASE_DIR / "data" / "external" / "npk_verified"
MODEL_DIR = BASE_DIR / "models" / "npk_deficiency_xgboost"
DOCS_DIR = BASE_DIR / "docs"

CLASSES_3 = ["Low", "Medium", "High"]
LABEL_TO_IDX = {"Low": 0, "Medium": 1, "High": 2}


def build_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=labels, zero_division=0, output_dict=True
        ),
    }


def train_otsp_nutrient(df: pd.DataFrame, nutrient: str, target_col: str, num_cols: list[str], cat_cols: list[str]) -> dict[str, Any]:
    sub = df.dropna(subset=[target_col]).copy()
    sub["crop_clean"] = sub["Current field crop"].fillna("Unknown").astype(str)
    sub["texture_clean"] = sub["Texture"].fillna("Unknown").astype(str)

    y = sub[target_col].map(LABEL_TO_IDX).values.astype(int)
    groups = sub["SURVEY_ID"].values
    X = sub[num_cols + cat_cols]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    prep = build_preprocessor(num_cols, cat_cols)
    X_train_t = prep.fit_transform(X_train)
    X_test_t = prep.transform(X_test)
    feature_names = list(prep.get_feature_names_out())

    # 1. DummyClassifier baseline
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train_t, y_train)
    dummy_metrics = evaluate_model(y_test, dummy.predict(X_test_t), CLASSES_3)

    # 2. Random Forest baseline
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1
    )
    rf.fit(X_train_t, y_train)
    rf_metrics = evaluate_model(y_test, rf.predict(X_test_t), CLASSES_3)

    # 3. XGBoost classifier
    sw_train = compute_sample_weight("balanced", y_train)
    xgb = XGBClassifier(
        n_estimators=220,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    xgb.fit(X_train_t, y_train, sample_weight=sw_train)

    y_train_pred = xgb.predict(X_train_t)
    y_test_pred = xgb.predict(X_test_t)
    xgb_train_f1 = round(float(f1_score(y_train, y_train_pred, average="macro", zero_division=0)), 4)
    xgb_metrics = evaluate_model(y_test, y_test_pred, CLASSES_3)

    # 4. SHAP explanations (TreeExplainer)
    explainer = shap.TreeExplainer(xgb)
    shap_vals = explainer.shap_values(X_test_t)
    if isinstance(shap_vals, list):
        mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
    elif shap_vals.ndim == 3:
        mean_abs_shap = np.abs(shap_vals).mean(axis=(0, 2))
    else:
        mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    top_idx = np.argsort(mean_abs_shap)[::-1][:10]
    shap_top = [
        {"feature": feature_names[i].replace("num__", "").replace("cat__", ""), "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
        for i in top_idx
    ]

    # Save artifact bundle
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "nutrient": nutrient,
        "target_col": target_col,
        "classes": CLASSES_3,
        "label_to_idx": LABEL_TO_IDX,
        "preprocessor": prep,
        "model": xgb,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "feature_names": feature_names,
    }
    joblib.dump(bundle, MODEL_DIR / f"{nutrient.lower()}_model.joblib")

    return {
        "nutrient": nutrient,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_farms": int(len(np.unique(groups[train_idx]))),
        "test_farms": int(len(np.unique(groups[test_idx]))),
        "dummy": dummy_metrics,
        "random_forest": rf_metrics,
        "xgboost": xgb_metrics,
        "xgboost_train_macro_f1": xgb_train_f1,
        "overfitting_gap_macro_f1": round(xgb_train_f1 - xgb_metrics["macro_f1"], 4),
        "beats_dummy_accuracy": xgb_metrics["accuracy"] > dummy_metrics["accuracy"],
        "beats_dummy_macro_f1": xgb_metrics["macro_f1"] > dummy_metrics["macro_f1"],
        "shap_top_features": shap_top,
    }


def evaluate_agrinet_pk(df_agri: pd.DataFrame) -> list[dict[str, Any]]:
    """Separate evaluation on AgriNet (n=257) for P and K (Low vs Medium)."""
    results = []
    for nutrient, target_col, drop_col in [
        ("P_AgriNet", "P_status_SHC", "P"),
        ("K_AgriNet", "K_status_SHC", "K"),
    ]:
        labels = ["Low", "Medium"]
        le = LabelEncoder()
        le.fit(labels)
        y = le.transform(df_agri[target_col].values)
        feat_cols = [c for c in ["pH", "EC", "OC", "N", "P", "K", "S", "Zn", "B", "Fe", "Mn", "Cu"] if c != drop_col]
        X = df_agri[feat_cols].values

        # Stratified 80/20 split
        from sklearn.model_selection import train_test_split
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

        dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
        rf = RandomForestClassifier(n_estimators=150, max_depth=6, class_weight="balanced", random_state=42).fit(X_tr, y_tr)
        xgb = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42, eval_metric="logloss").fit(X_tr, y_tr)

        results.append({
            "nutrient": nutrient,
            "train_samples": len(X_tr),
            "test_samples": len(X_te),
            "dummy": evaluate_model(y_te, dummy.predict(X_te), labels),
            "random_forest": evaluate_model(y_te, rf.predict(X_te), labels),
            "xgboost": evaluate_model(y_te, xgb.predict(X_te), labels),
        })
    return results


def main() -> None:
    df_otsp = pd.read_csv(NPK_DIR / "otsp_prepared.csv")
    df_agri = pd.read_csv(NPK_DIR / "agrinet_prepared.csv")

    cat_cols = ["texture_clean", "crop_clean"]

    # Strict zero-leakage feature sets per nutrient
    configs = [
        (
            "N",
            "N_status",
            ["pH_water", "TOC", "OlsenP", "Potassium", "CEC", "BD", "Sand", "Silt", "Clay"],
        ),
        (
            "P",
            "P_status",
            ["pH_water", "TOC", "Nitrogen", "Potassium", "CEC", "BD", "Sand", "Silt", "Clay"],
        ),
        (
            "K",
            "K_status",
            ["pH_water", "TOC", "Nitrogen", "OlsenP", "CEC", "BD", "Sand", "Silt", "Clay"],
        ),
    ]

    otsp_results = []
    for nutrient, target_col, num_cols in configs:
        res = train_otsp_nutrient(df_otsp, nutrient, target_col, num_cols, cat_cols)
        otsp_results.append(res)
        print(
            f"[OTSP {nutrient}] Dummy Acc={res['dummy']['accuracy']:.3f} F1={res['dummy']['macro_f1']:.3f} | "
            f"RF Acc={res['random_forest']['accuracy']:.3f} F1={res['random_forest']['macro_f1']:.3f} | "
            f"XGB Acc={res['xgboost']['accuracy']:.3f} F1={res['xgboost']['macro_f1']:.3f} "
            f"(Train F1={res['xgboost_train_macro_f1']:.3f})"
        )

    agrinet_results = evaluate_agrinet_pk(df_agri)
    for res in agrinet_results:
        print(
            f"[{res['nutrient']}] Dummy Acc={res['dummy']['accuracy']:.3f} F1={res['dummy']['macro_f1']:.3f} | "
            f"XGB Acc={res['xgboost']['accuracy']:.3f} F1={res['xgboost']['macro_f1']:.3f}"
        )

    metadata = {
        "primary_dataset": "Ontario Topsoil Sampling Project (Zenodo 22681515, CC BY 4.0)",
        "secondary_dataset": "AgriNet IVRI Bareilly (Mendeley 10.17632/c7tr9j78td.1, CC BY 4.0)",
        "classes": CLASSES_3,
        "otsp_models": otsp_results,
        "agrinet_evaluation": agrinet_results,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Generate validation report markdown
    lines = [
        "# NPK XGBoost Deficiency Model Validation & Explainability Report",
        "",
        "## 1. Methodology & Leakage Prevention",
        "- **Primary Dataset:** Ontario Topsoil Sampling Project (`n = 1,511` across `504` farms, CC BY 4.0).",
        "- **Group-Aware Splitting:** `GroupShuffleSplit` (80% train / 20% independent test) grouped by `SURVEY_ID` so samples from the same farm never span train and test sets.",
        "- **Zero Target Leakage:** When predicting `N_status`, both `Nitrogen` and `PMN` are excluded from inputs; when predicting `P_status`, `OlsenP` is excluded; when predicting `K_status`, `Potassium` is excluded.",
        "- **Class Imbalance Handling:** Balanced sample weights (`compute_sample_weight('balanced')`) applied to XGBoost and `class_weight='balanced'` to Random Forest.",
        "",
        "## 2. Primary OTSP Results (Held-Out Farm Test Set)",
        "",
        "| Nutrient | Train / Test (Farms) | Dummy Acc / Macro-F1 | RF Acc / Macro-F1 | XGBoost Acc / Macro-F1 | Weighted-F1 | Train Macro-F1 (Overfit Gap) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in otsp_results:
        d, rf, x = r["dummy"], r["random_forest"], r["xgboost"]
        lines.append(
            f"| **{r['nutrient']}** | {r['train_samples']} / {r['test_samples']} ({r['train_farms']} / {r['test_farms']}) | "
            f"{d['accuracy']:.4f} / {d['macro_f1']:.4f} | "
            f"{rf['accuracy']:.4f} / {rf['macro_f1']:.4f} | "
            f"**{x['accuracy']:.4f} / {x['macro_f1']:.4f}** | "
            f"{x['weighted_f1']:.4f} | "
            f"{r['xgboost_train_macro_f1']:.4f} (+{r['overfitting_gap_macro_f1']:.4f}) |"
        )

    for r in otsp_results:
        x = r["xgboost"]
        lines.extend([
            "",
            f"### {r['nutrient']} Deficiency Classifier — Detailed Metrics & SHAP",
            f"- **Accuracy:** `{x['accuracy']:.4f}` | **Macro Precision:** `{x['macro_precision']:.4f}` | **Macro Recall:** `{x['macro_recall']:.4f}` | **Macro F1:** `{x['macro_f1']:.4f}` | **Weighted F1:** `{x['weighted_f1']:.4f}`",
            f"- **Confusion Matrix (rows=true, cols=pred; order=`{CLASSES_3}`):** `{x['confusion_matrix']}`",
            "- **Per-Class F1:** " + ", ".join(
                f"{cls}: {x['classification_report'][cls]['f1-score']:.3f} (support={int(x['classification_report'][cls]['support'])})"
                for cls in CLASSES_3
            ),
            "- **Top SHAP Features (mean |SHAP|):** " + ", ".join(
                f"`{f['feature']}` ({f['mean_abs_shap']:.4f})" for f in r["shap_top_features"][:6]
            ),
        ])

    lines.extend([
        "",
        "## 3. Secondary Dataset Evaluation: AgriNet (ICAR / KVK Bareilly, n=257)",
        "Evaluated separately due to incompatible units (`kg/ha`) and single-class Nitrogen (`100% Low`):",
        "",
        "| Target | Train / Test | Dummy Acc / Macro-F1 | RF Acc / Macro-F1 | XGBoost Acc / Macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in agrinet_results:
        d, rf, x = r["dummy"], r["random_forest"], r["xgboost"]
        lines.append(
            f"| **{r['nutrient']}** | {r['train_samples']} / {r['test_samples']} | "
            f"{d['accuracy']:.4f} / {d['macro_f1']:.4f} | "
            f"{rf['accuracy']:.4f} / {rf['macro_f1']:.4f} | "
            f"{x['accuracy']:.4f} / {x['macro_f1']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Scientific Limitations & Deployment Guidance",
        "- These XGBoost models predict nutrient deficiency risk (`Low / Medium / High`) from **co-measured soil properties** (e.g., pH, TOC, CEC, texture, crop, other nutrients) without peeking at the target nutrient itself.",
        "- They are **decision-support / experimental ML models** trained on Ontario topsoil (`OTSP`) and should **not** be used for prescriptive fertilizer dosage calculations without local agronomic validation.",
        "- The deterministic **rule-based USDA/FAO/ICAR classifier** remains preserved when direct N, P, K laboratory values are evaluated against official thresholds.",
    ])

    (DOCS_DIR / "NPK_XGBOOST_MODEL_VALIDATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("Saved models and docs/NPK_XGBOOST_MODEL_VALIDATION_REPORT.md")


if __name__ == "__main__":
    main()
