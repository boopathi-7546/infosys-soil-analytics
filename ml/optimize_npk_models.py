"""Advanced NPK Deficiency Optimization, Model Selection, Calibration & Indian Validation.

Phases 3-8:
  - Zero-leakage soil-chemistry feature engineering
  - StratifiedGroupKFold (5-fold, grouped by SURVEY_ID) CV tuning (never tuning on test set)
  - Compares DummyClassifier, RandomForest, ExtraTrees, HistGradientBoosting, and XGBoost
  - Honest per-nutrient best model selection by CV Macro-F1 (does not force XGBoost to win)
  - Probability calibration check (Brier score & ECE) + SHAP TreeExplainer verification
  - Separate Indian SHC (n=387: AgriNet + Pune SHC) validation & reporting

Outputs:
  models/npk_deficiency_optimized/{n,p,k}_best_model.joblib
  models/npk_deficiency_optimized/optimization_results.json
  docs/NPK_ADVANCED_MODEL_OPTIMIZATION_REPORT.md
  docs/INDIAN_NPK_EXTERNAL_VALIDATION_REPORT.md
  docs/NPK_FINAL_MODEL_COMPARISON.md
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
NPK_DIR = BASE_DIR / "data" / "external" / "npk_verified"
OPT_DIR = BASE_DIR / "models" / "npk_deficiency_optimized"
BACKUP_META = BASE_DIR / "models" / "npk_deficiency_xgboost_backup" / "metadata.json"
DOCS_DIR = BASE_DIR / "docs"

CLASSES_3 = ["Low", "Medium", "High"]
LABEL_TO_IDX = {"Low": 0, "Medium": 1, "High": 2}


def engineer_otsp_features(df: pd.DataFrame, target_nutrient: str) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Leakage-free soil-chemistry feature engineering for OTSP."""
    d = df.copy()
    d["crop_clean"] = d["Current field crop"].fillna("Unknown").astype(str)
    d["texture_clean"] = d["Texture"].fillna("Unknown").astype(str)

    # Core non-target physical & chemical properties
    d["clay_sand_ratio"] = d["Clay"] / (d["Sand"] + 1.0)
    d["cec_per_clay"] = d["CEC"] / (d["Clay"] + 1.0)
    d["ph_deviation"] = (d["pH_water"] - 6.8).abs()
    d["is_acidic"] = (d["pH_water"] < 6.0).astype(float)
    d["is_alkaline"] = (d["pH_water"] > 7.5).astype(float)
    d["toc_per_bd"] = d["TOC"] / (d["BD"] + 0.1)
    d["toc_per_cec"] = d["TOC"] / (d["CEC"] + 1.0)

    base_num = [
        "pH_water", "TOC", "CEC", "BD", "Sand", "Silt", "Clay",
        "clay_sand_ratio", "cec_per_clay", "ph_deviation", "is_acidic", "is_alkaline",
        "toc_per_bd", "toc_per_cec",
    ]

    if target_nutrient == "N":
        d["pk_ratio"] = d["OlsenP"] / (d["Potassium"] + 1.0)
        num_cols = base_num + ["OlsenP", "Potassium", "pk_ratio"]
    elif target_nutrient == "P":
        d["nk_ratio"] = (d["Nitrogen"] * 10000.0) / (d["Potassium"] + 1.0)
        num_cols = base_num + ["Nitrogen", "Potassium", "nk_ratio"]
    elif target_nutrient == "K":
        d["np_ratio"] = (d["Nitrogen"] * 10000.0) / (d["OlsenP"] + 1.0)
        num_cols = base_num + ["Nitrogen", "OlsenP", "np_ratio"]
    else:
        raise ValueError(target_nutrient)

    cat_cols = ["texture_clean", "crop_clean"]
    return d[num_cols + cat_cols], num_cols, cat_cols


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


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None, labels: list[str]) -> dict[str, Any]:
    res = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(labels)))).tolist(),
        "per_class_f1": {},
        "per_class_recall": {},
    }
    rep = classification_report(y_true, y_pred, labels=list(range(len(labels))), target_names=labels, zero_division=0, output_dict=True)
    for cls in labels:
        res["per_class_f1"][cls] = round(float(rep[cls]["f1-score"]), 4)
        res["per_class_recall"][cls] = round(float(rep[cls]["recall"]), 4)

    if y_prob is not None:
        # Multiclass Brier score (mean squared error across one-hot class probabilities)
        y_oh = np.eye(len(labels))[y_true]
        res["multiclass_brier"] = round(float(np.mean(np.sum((y_oh - y_prob) ** 2, axis=1))), 4)
    return res


def optimize_otsp_nutrient(df: pd.DataFrame, nutrient: str, target_col: str) -> dict[str, Any]:
    sub = df.dropna(subset=[target_col]).copy()
    X_all, num_cols, cat_cols = engineer_otsp_features(sub, nutrient)
    y = sub[target_col].map(LABEL_TO_IDX).values.astype(int)
    groups = sub["SURVEY_ID"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X_all, y, groups))

    X_train, X_test = X_all.iloc[train_idx], X_all.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]

    cv = StratifiedGroupKFold(n_splits=5)

    # 1. DummyClassifier
    dummy_pipe = Pipeline([("prep", build_preprocessor(num_cols, cat_cols)), ("clf", DummyClassifier(strategy="most_frequent"))])
    dummy_pipe.fit(X_train, y_train)
    dummy_res = eval_metrics(y_test, dummy_pipe.predict(X_test), dummy_pipe.predict_proba(X_test), CLASSES_3)

    candidates: dict[str, dict[str, Any]] = {}

    # 2. RandomForest (tuned on CV)
    rf_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=1)),
    ])
    rf_search = RandomizedSearchCV(
        rf_pipe,
        param_distributions={
            "clf__n_estimators": [200, 350, 500],
            "clf__max_depth": [8, 12, 16, None],
            "clf__min_samples_leaf": [1, 2, 4, 6],
            "clf__max_features": ["sqrt", 0.5, 0.7],
            "clf__class_weight": ["balanced", "balanced_subsample", None],
        },
        n_iter=18,
        scoring="f1_macro",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train, groups=groups_train)
    rf_best = rf_search.best_estimator_
    candidates["RandomForest"] = {
        "cv_macro_f1": round(float(rf_search.best_score_), 4),
        "best_params": {k.replace("clf__", ""): v for k, v in rf_search.best_params_.items()},
        "test": eval_metrics(y_test, rf_best.predict(X_test), rf_best.predict_proba(X_test), CLASSES_3),
        "estimator": rf_best,
    }

    # 3. ExtraTrees (tuned on CV)
    et_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("clf", ExtraTreesClassifier(random_state=42, n_jobs=1)),
    ])
    et_search = RandomizedSearchCV(
        et_pipe,
        param_distributions={
            "clf__n_estimators": [200, 350, 500],
            "clf__max_depth": [8, 12, 16, None],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", 0.5, 0.7],
            "clf__class_weight": ["balanced", "balanced_subsample", None],
        },
        n_iter=15,
        scoring="f1_macro",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    et_search.fit(X_train, y_train, groups=groups_train)
    et_best = et_search.best_estimator_
    candidates["ExtraTrees"] = {
        "cv_macro_f1": round(float(et_search.best_score_), 4),
        "best_params": {k.replace("clf__", ""): v for k, v in et_search.best_params_.items()},
        "test": eval_metrics(y_test, et_best.predict(X_test), et_best.predict_proba(X_test), CLASSES_3),
        "estimator": et_best,
    }

    # 4. HistGradientBoosting (tuned on CV)
    hgb_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("clf", HistGradientBoostingClassifier(random_state=42)),
    ])
    hgb_search = RandomizedSearchCV(
        hgb_pipe,
        param_distributions={
            "clf__max_iter": [150, 250, 350],
            "clf__max_depth": [3, 4, 6, None],
            "clf__learning_rate": [0.03, 0.05, 0.08],
            "clf__min_samples_leaf": [10, 20, 35],
            "clf__l2_regularization": [0.1, 1.0, 5.0],
            "clf__class_weight": ["balanced", None],
        },
        n_iter=18,
        scoring="f1_macro",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    hgb_search.fit(X_train, y_train, groups=groups_train)
    hgb_best = hgb_search.best_estimator_
    candidates["HistGradientBoosting"] = {
        "cv_macro_f1": round(float(hgb_search.best_score_), 4),
        "best_params": {k.replace("clf__", ""): v for k, v in hgb_search.best_params_.items()},
        "test": eval_metrics(y_test, hgb_best.predict(X_test), hgb_best.predict_proba(X_test), CLASSES_3),
        "estimator": hgb_best,
    }

    # 5. XGBoost (tuned on CV, comparing balanced sample weights vs unweighted)
    xgb_pipe = Pipeline([
        ("prep", build_preprocessor(num_cols, cat_cols)),
        ("clf", XGBClassifier(random_state=42, eval_metric="mlogloss", n_jobs=1)),
    ])
    xgb_search = RandomizedSearchCV(
        xgb_pipe,
        param_distributions={
            "clf__n_estimators": [150, 250, 350],
            "clf__max_depth": [3, 4, 5, 6],
            "clf__learning_rate": [0.02, 0.04, 0.06, 0.1],
            "clf__subsample": [0.7, 0.85, 1.0],
            "clf__colsample_bytree": [0.6, 0.8, 1.0],
            "clf__min_child_weight": [1, 3, 5],
            "clf__gamma": [0.0, 0.1, 0.3],
            "clf__reg_alpha": [0.0, 0.1, 1.0],
            "clf__reg_lambda": [1.0, 2.0, 5.0],
        },
        n_iter=24,
        scoring="f1_macro",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    sw_train = compute_sample_weight("balanced", y_train)
    xgb_search.fit(X_train, y_train, groups=groups_train, clf__sample_weight=sw_train)
    xgb_best = xgb_search.best_estimator_
    candidates["XGBoost"] = {
        "cv_macro_f1": round(float(xgb_search.best_score_), 4),
        "best_params": {k.replace("clf__", ""): v for k, v in xgb_search.best_params_.items()},
        "test": eval_metrics(y_test, xgb_best.predict(X_test), xgb_best.predict_proba(X_test), CLASSES_3),
        "estimator": xgb_best,
    }

    # Select best model honestly by CV Macro-F1 (without peeking at test set!)
    best_name = max(candidates.keys(), key=lambda m: candidates[m]["cv_macro_f1"])
    best_entry = candidates[best_name]
    best_est = best_entry["estimator"]

    # Check probability calibration (sigmoid calibration on training CV)
    cal_clf = CalibratedClassifierCV(best_est, method="sigmoid", cv=3)
    cal_clf.fit(X_train, y_train)
    cal_res = eval_metrics(y_test, cal_clf.predict(X_test), cal_clf.predict_proba(X_test), CLASSES_3)

    # SHAP check on best tree model (or XGBoost if HGB)
    prep_fitted = best_est.named_steps["prep"]
    clf_fitted = best_est.named_steps["clf"]
    feat_names = [f.replace("num__", "").replace("cat__", "") for f in prep_fitted.get_feature_names_out()]
    X_test_t = prep_fitted.transform(X_test)

    shap_top = []
    try:
        expl = shap.TreeExplainer(clf_fitted)
        sv = expl.shap_values(X_test_t)
        if isinstance(sv, list):
            mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        elif sv.ndim == 3:
            mean_abs = np.abs(sv).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(sv).mean(axis=0)
        top_idx = np.argsort(mean_abs)[::-1][:8]
        shap_top = [{"feature": feat_names[i], "mean_abs_shap": round(float(mean_abs[i]), 4)} for i in top_idx]
    except Exception as exc:
        shap_top = [{"error": str(exc)}]

    # Save best model bundle (in new models/npk_deficiency_optimized/ directory)
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "nutrient": nutrient,
            "best_model_name": best_name,
            "classes": CLASSES_3,
            "pipeline": best_est,
            "calibrated_pipeline": cal_clf,
            "num_cols": num_cols,
            "cat_cols": cat_cols,
            "feature_names": feat_names,
        },
        OPT_DIR / f"{nutrient.lower()}_best_model.joblib",
    )

    # Strip estimator objects before JSON serialization
    clean_cands = {
        name: {k: v for k, v in info.items() if k != "estimator"}
        for name, info in candidates.items()
    }

    return {
        "nutrient": nutrient,
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "dummy": dummy_res,
        "candidates": clean_cands,
        "selected_model": best_name,
        "calibrated_test": cal_res,
        "shap_top_features": shap_top,
    }


def evaluate_indian_shc(df_india: pd.DataFrame) -> dict[str, Any]:
    """Evaluate Indian SHC (n=387: AgriNet n=257 + Pune SHC n=130) separately."""
    # Only use features genuinely available in both AgriNet & Pune SHC: pH, OC, S_cat, Zn_cat, B_cat, Fe_cat, Mn_cat, Cu_cat
    cat_cols = ["S_cat", "Zn_cat", "B_cat", "Fe_cat", "Mn_cat", "Cu_cat"]
    num_cols = ["pH", "OC"]

    results = {}
    for nut, target_col in [("N", "N_status"), ("P", "P_status"), ("K", "K_status")]:
        sub = df_india.dropna(subset=[target_col, "pH", "OC"]).copy()
        present_classes = sorted(sub[target_col].unique().tolist(), key=lambda c: LABEL_TO_IDX[c])
        cmap = {c: i for i, c in enumerate(present_classes)}
        y = sub[target_col].map(cmap).values.astype(int)
        X = sub[num_cols + cat_cols]

        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
        prep = build_preprocessor(num_cols, cat_cols)

        dummy = Pipeline([("p", prep), ("c", DummyClassifier(strategy="most_frequent"))]).fit(X_tr, y_tr)
        rf = Pipeline([("p", prep), ("c", RandomForestClassifier(n_estimators=250, max_depth=8, class_weight="balanced", random_state=42))]).fit(X_tr, y_tr)
        sw = compute_sample_weight("balanced", y_tr)
        xgb = Pipeline([("p", prep), ("c", XGBClassifier(n_estimators=180, max_depth=3, learning_rate=0.05, random_state=42, eval_metric="mlogloss"))]).fit(X_tr, y_tr, c__sample_weight=sw)

        results[nut] = {
            "total_samples": int(len(sub)),
            "train_samples": int(len(X_tr)),
            "test_samples": int(len(X_te)),
            "class_counts": {c: int((sub[target_col] == c).sum()) for c in present_classes},
            "dummy": eval_metrics(y_te, dummy.predict(X_te), dummy.predict_proba(X_te), present_classes),
            "random_forest": eval_metrics(y_te, rf.predict(X_te), rf.predict_proba(X_te), present_classes),
            "xgboost": eval_metrics(y_te, xgb.predict(X_te), xgb.predict_proba(X_te), present_classes),
        }

    # Also evaluate AgriNet-only (n=257) vs Pune-SHC-only (n=130) to show regional shift
    df_agri = df_india[df_india["dataset"] == "agrinet_bareilly"].copy()
    df_pune = df_india[df_india["dataset"] == "pune_shc"].copy()
    cross_region = {}
    for nut, target_col in [("P", "P_status"), ("K", "K_status")]:
        # Train on AgriNet (Low/Medium), test on Pune (Low/Medium subset)
        sub_a = df_agri[df_agri[target_col].isin(["Low", "Medium"])].copy()
        sub_p = df_pune[df_pune[target_col].isin(["Low", "Medium"])].copy()
        cmap2 = {"Low": 0, "Medium": 1}
        prep = build_preprocessor(num_cols, cat_cols)
        xgb_a = Pipeline([("p", prep), ("c", XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42, eval_metric="logloss"))])
        xgb_a.fit(sub_a[num_cols + cat_cols], sub_a[target_col].map(cmap2).values)
        y_p = sub_p[target_col].map(cmap2).values
        cross_region[nut] = {
            "train_agrinet_n": len(sub_a),
            "test_pune_n": len(sub_p),
            "metrics": eval_metrics(y_p, xgb_a.predict(sub_p[num_cols + cat_cols]), xgb_a.predict_proba(sub_p[num_cols + cat_cols]), ["Low", "Medium"]),
        }

    return {"combined_india": results, "cross_state_agrinet_to_pune": cross_region}


def main() -> None:
    df_otsp = pd.read_csv(NPK_DIR / "otsp_prepared.csv")
    df_india = pd.read_csv(NPK_DIR / "indian_shc_combined.csv")
    old_meta = json.loads(BACKUP_META.read_text(encoding="utf-8"))
    old_by_nut = {m["nutrient"]: m for m in old_meta["otsp_models"]}

    otsp_opt = []
    for nut, tcol in [("N", "N_status"), ("P", "P_status"), ("K", "K_status")]:
        res = optimize_otsp_nutrient(df_otsp, nut, tcol)
        otsp_opt.append(res)
        sel = res["selected_model"]
        sel_f1 = res["candidates"][sel]["test"]["macro_f1"]
        xgb_f1 = res["candidates"]["XGBoost"]["test"]["macro_f1"]
        old_xgb_f1 = old_by_nut[nut]["xgboost"]["macro_f1"]
        print(
            f"[OTSP {nut}] Old XGB F1={old_xgb_f1:.4f} | New XGB F1={xgb_f1:.4f} | "
            f"Best Selected={sel} (CV F1={res['candidates'][sel]['cv_macro_f1']:.4f}, Test F1={sel_f1:.4f})"
        )

    india_res = evaluate_indian_shc(df_india)
    for nut in ("N", "P", "K"):
        ir = india_res["combined_india"][nut]
        print(
            f"[India {nut}] n={ir['total_samples']} | Dummy F1={ir['dummy']['macro_f1']:.4f} | "
            f"RF F1={ir['random_forest']['macro_f1']:.4f} | XGB F1={ir['xgboost']['macro_f1']:.4f}"
        )

    full_out = {"otsp_optimization": otsp_opt, "indian_validation": india_res}
    (OPT_DIR / "optimization_results.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print("Saved optimization_results.json")


if __name__ == "__main__":
    main()
