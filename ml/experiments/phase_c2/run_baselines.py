"""Phase C2 — Leakage-Safe Baseline Experiments (AgriNet & Pune SHC).

Executes the four approved Phase C1.2 experiments strictly in isolation:
  1. AgriNet NPK regression (N, P, K)
  2. AgriNet P/K fertility classification (P_status_SHC, K_status_SHC)
  3. Pune SHC N/P/K classification (N_status, P_status, K_status)
  4. Pune nitrogen regression (N_kg_ha)

All outputs are written exclusively to:
  - models/experiments/phase_c2/
  - reports/phase_c2/
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

RANDOM_SEED = 42

AGRINET_NUMERIC_FEATURES: tuple[str, ...] = ("pH", "EC", "OC", "S", "Zn", "B", "Fe", "Mn", "Cu")
AGRINET_EXCLUDED: frozenset[str] = frozenset({
    "Sample", "Area in Acre", "Bigha",
    "N", "P", "K",
    "N_status_SHC", "P_status_SHC", "K_status_SHC",
})

PUNE_NUMERIC_FEATURES: tuple[str, ...] = ("pH", "OC")
PUNE_CATEGORICAL_FEATURES: tuple[str, ...] = ("S_cat", "Zn_cat", "B_cat", "Fe_cat", "Mn_cat", "Cu_cat")
PUNE_TIER_ORDER: list[str] = ["Low", "Medium", "High"]
PUNE_EXCLUDED: frozenset[str] = frozenset({
    "dataset", "state", "region", "year",
    "N_kg_ha", "N_status", "P_status", "K_status",
})


def assert_no_target_leakage(features: list[str] | tuple[str, ...], target: str, excluded: frozenset[str]) -> None:
    """Fail fast if target or any forbidden/leakage column appears in predictor features."""
    feat_set = set(features)
    if target in feat_set:
        raise ValueError(f"Target {target!r} found in predictor features!")
    overlap = feat_set & excluded
    if overlap:
        raise ValueError(f"Forbidden/leakage columns found in predictors for {target!r}: {sorted(overlap)}")


def build_numeric_preprocessor() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def build_pune_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[PUNE_TIER_ORDER] * len(PUNE_CATEGORICAL_FEATURES),
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    return ColumnTransformer([
        ("num", num_pipe, list(PUNE_NUMERIC_FEATURES)),
        ("cat", cat_pipe, list(PUNE_CATEGORICAL_FEATURES)),
    ])


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict[str, Any]:
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": cm,
        "labels": labels,
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
    }


def _compute_xgb_shap(
    fitted_pipe: Pipeline,
    X_sample: pd.DataFrame,
    feature_names: list[str],
    is_classifier: bool,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute SHAP mean(|value|) from a fitted Pipeline containing 'prep' and 'model'."""
    X_trans = fitted_pipe.named_steps["prep"].transform(X_sample)
    model = fitted_pipe.named_steps["model"]
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_trans)

    if is_classifier:
        # Handle binary (2D) or multiclass (3D array or list of 2D arrays)
        if isinstance(shap_vals, list):
            mean_abs = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
        elif np.asarray(shap_vals).ndim == 3:
            mean_abs = np.abs(shap_vals).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(shap_vals).mean(axis=0)
        output_scale = "log_odds_margin"
    else:
        mean_abs = np.abs(shap_vals).mean(axis=0)
        output_scale = "raw_predicted_value_kg_ha"

    importance = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 5)} for f, v in zip(feature_names, mean_abs)],
        key=lambda d: d["mean_abs_shap"],
        reverse=True,
    )
    return {
        "output_scale": output_scale,
        "classes": class_names or [],
        "n_samples_explained": int(len(X_sample)),
        "top_features": importance,
    }


def run_regression_cv(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    excluded: frozenset[str],
    preprocessor: Any,
    splitter: Any,
    groups: pd.Series | None,
    id_cols: list[str],
    exp_name: str,
    models_dir: Path,
    oof_dir: Path,
) -> dict[str, Any]:
    assert_no_target_leakage(features, target, excluded)
    X = df[features].copy()
    y = df[target].to_numpy(dtype=float)

    estimators = {
        "dummy_median": DummyRegressor(strategy="median"),
        "ridge": Ridge(random_state=RANDOM_SEED),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_SEED),
        "xgboost": XGBRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=RANDOM_SEED,
        ),
    }

    splits = list(splitter.split(X, y, groups=groups))
    model_results: dict[str, Any] = {}
    oof_df = df[id_cols + [target]].copy()

    for m_name, est in estimators.items():
        oof_pred = np.full(len(df), np.nan, dtype=float)
        fold_metrics: list[dict[str, Any]] = []
        captured_warnings: list[str] = []
        failed_reason: str | None = None
        last_pipe: Pipeline | None = None

        for fold_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
            pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(est))])
            try:
                with warnings.catch_warnings(record=True) as w_rec:
                    warnings.simplefilter("always")
                    pipe.fit(X.iloc[tr_idx], y[tr_idx])
                    preds = pipe.predict(X.iloc[te_idx])
                for w in w_rec:
                    captured_warnings.append(f"fold_{fold_idx}:{w.category.__name__}:{w.message}")
                oof_pred[te_idx] = preds
                m = _regression_metrics(y[te_idx], preds)
                m["fold"] = fold_idx
                m["n_train"] = int(len(tr_idx))
                m["n_test"] = int(len(te_idx))
                if groups is not None:
                    m["test_regions"] = sorted(groups.iloc[te_idx].unique().tolist())
                fold_metrics.append(m)
                last_pipe = pipe
            except Exception as exc:
                failed_reason = f"fold_{fold_idx}:{type(exc).__name__}:{exc}"
                break

        if failed_reason is None and not np.isnan(oof_pred).any():
            pooled = _regression_metrics(y, oof_pred)
            oof_df[f"pred_{m_name}"] = np.round(oof_pred, 4)
        else:
            pooled = None

        shap_summary = None
        if m_name == "xgboost" and last_pipe is not None and failed_reason is None:
            full_pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(est))])
            full_pipe.fit(X, y)
            models_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(full_pipe, models_dir / f"{exp_name}_{target}_xgboost.joblib")
            shap_summary = _compute_xgb_shap(full_pipe, X, features, is_classifier=False)

        model_results[m_name] = {
            "pooled_oof": pooled,
            "per_fold": fold_metrics,
            "failed": failed_reason,
            "warnings_count": len(captured_warnings),
            "warnings_sample": captured_warnings[:5],
            "shap": shap_summary,
        }

    oof_dir.mkdir(parents=True, exist_ok=True)
    oof_path = oof_dir / f"{exp_name}_{target}_oof.csv"
    oof_df.to_csv(oof_path, index=False)

    return {
        "experiment": exp_name,
        "task": "regression",
        "target": target,
        "n_samples": int(len(df)),
        "features": features,
        "oof_csv": str(oof_path),
        "models": model_results,
    }


def run_classification_cv(
    df: pd.DataFrame,
    features: list[str],
    target: str,
    excluded: frozenset[str],
    preprocessor: Any,
    splitter: Any,
    groups: pd.Series | None,
    id_cols: list[str],
    labels: list[str],
    exp_name: str,
    models_dir: Path,
    oof_dir: Path,
) -> dict[str, Any]:
    assert_no_target_leakage(features, target, excluded)
    X = df[features].copy()
    y_str = df[target].astype(str).to_numpy()
    label_to_int = {lbl: idx for idx, lbl in enumerate(labels)}
    int_to_label = {idx: lbl for idx, lbl in enumerate(labels)}
    y_int = np.array([label_to_int[v] for v in y_str], dtype=int)

    estimators = {
        "dummy_most_frequent": (DummyClassifier(strategy="most_frequent"), False),
        "logistic_regression": (LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED), False),
        "random_forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=RANDOM_SEED), False),
        "xgboost": (
            XGBClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="mlogloss" if len(labels) > 2 else "logloss",
                random_state=RANDOM_SEED,
            ),
            True,
        ),
    }

    splits = list(splitter.split(X, y_str, groups=groups))
    model_results: dict[str, Any] = {}
    oof_df = df[id_cols + [target]].copy()

    for m_name, (est, needs_int) in estimators.items():
        oof_pred = np.empty(len(df), dtype=object)
        oof_pred[:] = None
        fold_metrics: list[dict[str, Any]] = []
        captured_warnings: list[str] = []
        failed_reason: str | None = None
        last_pipe: Pipeline | None = None

        for fold_idx, (tr_idx, te_idx) in enumerate(splits, start=1):
            pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(est))])
            y_tr = y_int[tr_idx] if needs_int else y_str[tr_idx]
            try:
                with warnings.catch_warnings(record=True) as w_rec:
                    warnings.simplefilter("always")
                    pipe.fit(X.iloc[tr_idx], y_tr)
                    raw_preds = pipe.predict(X.iloc[te_idx])
                for w in w_rec:
                    captured_warnings.append(f"fold_{fold_idx}:{w.category.__name__}:{w.message}")
                preds_str = np.array([int_to_label[int(p)] for p in raw_preds]) if needs_int else raw_preds.astype(str)
                oof_pred[te_idx] = preds_str
                m = _classification_metrics(y_str[te_idx], preds_str, labels)
                m["fold"] = fold_idx
                m["n_train"] = int(len(tr_idx))
                m["n_test"] = int(len(te_idx))
                missing_in_test = [lbl for lbl in labels if lbl not in set(y_str[te_idx])]
                m["missing_classes_in_test_fold"] = missing_in_test
                if groups is not None:
                    m["test_regions"] = sorted(groups.iloc[te_idx].unique().tolist())
                fold_metrics.append(m)
                last_pipe = pipe
            except Exception as exc:
                failed_reason = f"fold_{fold_idx}:{type(exc).__name__}:{exc}"
                break

        if failed_reason is None and not pd.isna(oof_pred).any():
            pooled = _classification_metrics(y_str, oof_pred.astype(str), labels)
            oof_df[f"pred_{m_name}"] = oof_pred
        else:
            pooled = None

        shap_summary = None
        if m_name == "xgboost" and last_pipe is not None and failed_reason is None:
            full_pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(est))])
            full_pipe.fit(X, y_int)
            models_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(full_pipe, models_dir / f"{exp_name}_{target}_xgboost.joblib")
            shap_summary = _compute_xgb_shap(full_pipe, X, features, is_classifier=True, class_names=labels)

        model_results[m_name] = {
            "pooled_oof": pooled,
            "per_fold": fold_metrics,
            "failed": failed_reason,
            "warnings_count": len(captured_warnings),
            "warnings_sample": captured_warnings[:5],
            "shap": shap_summary,
        }

    oof_dir.mkdir(parents=True, exist_ok=True)
    oof_path = oof_dir / f"{exp_name}_{target}_oof.csv"
    oof_df.to_csv(oof_path, index=False)

    return {
        "experiment": exp_name,
        "task": "classification",
        "target": target,
        "n_samples": int(len(df)),
        "class_distribution": {k: int(v) for k, v in df[target].value_counts().to_dict().items()},
        "features": features,
        "oof_csv": str(oof_path),
        "models": model_results,
    }


def run_all_phase_c2_experiments(
    agrinet_csv: Path = Path("data/external/npk_verified/agrinet_prepared.csv"),
    pune_csv: Path = Path("data/external/npk_verified/pune_shc_prepared.csv"),
    models_dir: Path = Path("models/experiments/phase_c2"),
    reports_dir: Path = Path("reports/phase_c2"),
) -> dict[str, Any]:
    df_agri = pd.read_csv(agrinet_csv)
    df_pune = pd.read_csv(pune_csv).copy()
    df_pune["pune_sample_idx"] = [f"PUNE_{i+1:03d}" for i in range(len(df_pune))]

    oof_dir = reports_dir / "oof_predictions"
    results: list[dict[str, Any]] = []

    # 1. AgriNet NPK Regression
    agri_kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    for target in ("N", "P", "K"):
        results.append(run_regression_cv(
            df=df_agri,
            features=list(AGRINET_NUMERIC_FEATURES),
            target=target,
            excluded=AGRINET_EXCLUDED,
            preprocessor=build_numeric_preprocessor(),
            splitter=agri_kf,
            groups=None,
            id_cols=["Sample"],
            exp_name="exp1_agrinet_regression",
            models_dir=models_dir,
            oof_dir=oof_dir,
        ))

    # 2. AgriNet P/K Fertility Classification (skip N_status_SHC: 100% Low)
    agri_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    for target in ("P_status_SHC", "K_status_SHC"):
        results.append(run_classification_cv(
            df=df_agri,
            features=list(AGRINET_NUMERIC_FEATURES),
            target=target,
            excluded=AGRINET_EXCLUDED,
            preprocessor=build_numeric_preprocessor(),
            splitter=agri_skf,
            groups=None,
            id_cols=["Sample"],
            labels=["Low", "Medium"],
            exp_name="exp2_agrinet_classification",
            models_dir=models_dir,
            oof_dir=oof_dir,
        ))

    # 3. Pune SHC N/P/K Classification (GroupKFold by region)
    pune_gkf = GroupKFold(n_splits=5)
    pune_features = list(PUNE_NUMERIC_FEATURES) + list(PUNE_CATEGORICAL_FEATURES)
    for target in ("N_status", "P_status", "K_status"):
        results.append(run_classification_cv(
            df=df_pune,
            features=pune_features,
            target=target,
            excluded=PUNE_EXCLUDED,
            preprocessor=build_pune_preprocessor(),
            splitter=pune_gkf,
            groups=df_pune["region"],
            id_cols=["pune_sample_idx", "region", "year"],
            labels=PUNE_TIER_ORDER,
            exp_name="exp3_pune_classification",
            models_dir=models_dir,
            oof_dir=oof_dir,
        ))

    # 4. Pune Nitrogen Regression (GroupKFold by region)
    results.append(run_regression_cv(
        df=df_pune,
        features=pune_features,
        target="N_kg_ha",
        excluded=PUNE_EXCLUDED,
        preprocessor=build_pune_preprocessor(),
        splitter=pune_gkf,
        groups=df_pune["region"],
        id_cols=["pune_sample_idx", "region", "year"],
        exp_name="exp4_pune_nitrogen_regression",
        models_dir=models_dir,
        oof_dir=oof_dir,
    ))

    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_path = reports_dir / "phase_c2_results.json"
    summary_path.write_text(json.dumps({"experiments": results}, indent=2), encoding="utf-8")
    return {"experiments": results, "summary_json": str(summary_path)}


if __name__ == "__main__":
    out = run_all_phase_c2_experiments()
    print(f"Completed {len(out['experiments'])} Phase C2 sub-experiments -> {out['summary_json']}")
    for exp in out["experiments"]:
        print(f"\n[{exp['experiment']} | {exp['target']} | n={exp['n_samples']}]")
        for m_name, m_data in exp["models"].items():
            print(f"  {m_name}: pooled={m_data['pooled_oof']} | failed={m_data['failed']} | warnings={m_data['warnings_count']}")

