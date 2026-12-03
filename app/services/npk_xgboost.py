"""XGBoost NPK nutrient deficiency classification service with SHAP explanations.

Loads the validated OTSP-trained XGBoost models from:
  models/npk_deficiency_xgboost/{n,p,k}_model.joblib

Preserves the existing rule-based classifier in app/services/npk_deficiency.py.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import shap

MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "npk_deficiency_xgboost"

_CROP_MAP = {
    "maize": "Corn",
    "corn": "Corn",
    "soybean": "Soybeans",
    "soybeans": "Soybeans",
    "wheat": "Winter Wheat",
    "winter wheat": "Winter Wheat",
    "peas": "Peas",
    "beans": "Beans",
    "pasture": "Pasture",
    "forage": "Forage",
    "orchard": "Orchard",
}

_SOIL_TYPE_MAP = {
    "clay": "Clay",
    "clay_soil": "Clay",
    "sandy": "Sandy loam",
    "sandy_soil": "Sandy loam",
    "loam": "Loam",
    "loamy": "Loam",
    "alluvial": "Silt loam",
    "alluvial_soil": "Silt loam",
    "black": "Clay loam",
    "black_soil": "Clay loam",
    "red": "Sandy loam",
    "red_soil": "Sandy loam",
    "laterite": "Clay loam",
    "laterite_soil": "Clay loam",
}


@lru_cache(maxsize=1)
def _load_bundles() -> dict[str, dict[str, Any]]:
    bundles: dict[str, dict[str, Any]] = {}
    for nut in ("N", "P", "K"):
        path = MODEL_DIR / f"{nut.lower()}_model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Missing XGBoost model artifact: {path}")
        bundle = joblib.load(path)
        bundle["explainer"] = shap.TreeExplainer(bundle["model"])
        bundles[nut] = bundle
    return bundles


def is_xgb_npk_available() -> bool:
    return all((MODEL_DIR / f"{n}_model.joblib").exists() for n in ("n", "p", "k"))


def _map_crop(crop_type: Optional[str]) -> str:
    if not crop_type:
        return "Unknown"
    return _CROP_MAP.get(crop_type.strip().lower(), crop_type.strip().title())


def _map_texture(soil_type: Optional[str]) -> str:
    if not soil_type:
        return "Unknown"
    return _SOIL_TYPE_MAP.get(soil_type.strip().lower(), soil_type.strip().title())


def _predict_single(
    bundle: dict[str, Any],
    row_dict: dict[str, Any],
) -> dict[str, Any]:
    num_cols: list[str] = bundle["num_cols"]
    cat_cols: list[str] = bundle["cat_cols"]
    classes: list[str] = bundle["classes"]
    prep = bundle["preprocessor"]
    model = bundle["model"]
    explainer = bundle["explainer"]
    feat_names: list[str] = bundle["feature_names"]

    df_in = pd.DataFrame([{c: row_dict.get(c, np.nan) for c in (num_cols + cat_cols)}])
    X_t = prep.transform(df_in)
    probs = model.predict_proba(X_t)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = classes[pred_idx]
    confidence = round(float(probs[pred_idx]), 4)

    # SHAP explanation for the predicted class
    shap_vals = explainer.shap_values(X_t)
    ev = explainer.expected_value
    base_value = float(ev[pred_idx]) if isinstance(ev, (list, np.ndarray)) else float(ev)
    if isinstance(shap_vals, list):
        sv = np.asarray(shap_vals[pred_idx])[0]
    elif shap_vals.ndim == 3:
        sv = shap_vals[0, :, pred_idx]
    else:
        sv = shap_vals[0]

    raw_margins = model.predict(X_t, output_margin=True)[0]
    model_margin = float(raw_margins[pred_idx]) if isinstance(raw_margins, (list, np.ndarray)) else float(raw_margins)
    reconstructed_margin = float(base_value + np.sum(sv))
    reconstruction_error = abs(model_margin - reconstructed_margin)

    def _raw_input_for_feature(clean_name: str) -> Any:
        if clean_name in row_dict:
            v = row_dict[clean_name]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                return "median_imputed"
            return round(float(v), 4) if isinstance(v, (int, float, np.floating)) else str(v)
        if clean_name.startswith("texture_clean_"):
            return f"1.0 (if {row_dict.get('texture_clean', 'Unknown')})" if row_dict.get("texture_clean") == clean_name.replace("texture_clean_", "") else 0.0
        if clean_name.startswith("crop_clean_"):
            return f"1.0 (if {row_dict.get('crop_clean', 'Unknown')})" if row_dict.get("crop_clean") == clean_name.replace("crop_clean_", "") else 0.0
        return None

    top_idx = np.argsort(np.abs(sv))[::-1][:8]
    top_factors = [
        {
            "feature": (fname := feat_names[i].replace("num__", "").replace("cat__", "")),
            "input_value": _raw_input_for_feature(fname),
            "shap_value": round(float(sv[i]), 4),
            "impact": "increases_probability" if sv[i] >= 0 else "decreases_probability",
        }
        for i in top_idx
        if abs(float(sv[i])) > 1e-6
    ]

    return {
        "nutrient": bundle["nutrient"],
        "predicted_category": pred_class,
        "confidence": confidence,
        "uncertain": confidence < 0.55,
        "probabilities": {cls: round(float(probs[i]), 4) for i, cls in enumerate(classes)},
        "is_deficient": pred_class == "Low",
        "shap_output_scale": "log_odds_margin (additive TreeExplainer contributions relative to base_value; not probability %)",
        "base_value": round(base_value, 4),
        "model_margin": round(model_margin, 4),
        "reconstructed_margin": round(reconstructed_margin, 4),
        "reconstruction_error": round(reconstruction_error, 8),
        "top_shap_factors": top_factors,
    }


def _is_ontario_region(region: Optional[str]) -> bool:
    if not region or not region.strip():
        return False
    r = region.strip().lower()
    return any(tok in r for tok in ("ontario", "canada", "otsp"))


# Observed min/max bounds from Ontario Topsoil Sampling Project (OTSP, n=1,511)
_OTSP_BOUNDS: dict[str, tuple[float, float]] = {
    "pH_water": (4.45, 8.22),
    "TOC": (0.258, 43.40),
    "Nitrogen": (0.01, 3.08),
    "OlsenP": (0.89, 209.0),
    "Potassium": (12.0, 1830.0),
    "CEC": (1.79, 116.0),
    "Clay": (2.5, 77.9),
    "Sand": (1.1, 93.5),
    "Silt": (1.6, 92.7),
}


def predict_npk_deficiency_xgboost(
    *,
    ph: Optional[float] = None,
    organic_carbon: Optional[float] = None,
    organic_matter: Optional[float] = None,
    nitrogen_pct: Optional[float] = None,
    phosphorus_ppm: Optional[float] = None,
    potassium_ppm: Optional[float] = None,
    cec: Optional[float] = None,
    bulk_density: Optional[float] = None,
    sand: Optional[float] = None,
    silt: Optional[float] = None,
    clay: Optional[float] = None,
    soil_type: Optional[str] = None,
    crop_type: Optional[str] = None,
    region: Optional[str] = None,
) -> dict[str, Any]:
    """Predict N, P, and K deficiency categories using trained XGBoost models + SHAP."""
    bundles = _load_bundles()

    # Convert organic matter (%) -> TOC (%) using standard Van Bemmelen factor (1 / 1.724 ≈ 0.58)
    toc = organic_carbon
    if toc is None and organic_matter is not None:
        toc = round(float(organic_matter) * 0.58, 4)

    base_row = {
        "pH_water": ph if ph is not None else np.nan,
        "TOC": toc if toc is not None else np.nan,
        "Nitrogen": nitrogen_pct if nitrogen_pct is not None else np.nan,
        "OlsenP": phosphorus_ppm if phosphorus_ppm is not None else np.nan,
        "Potassium": potassium_ppm if potassium_ppm is not None else np.nan,
        "CEC": cec if cec is not None else np.nan,
        "BD": bulk_density if bulk_density is not None else np.nan,
        "Sand": sand if sand is not None else np.nan,
        "Silt": silt if silt is not None else np.nan,
        "Clay": clay if clay is not None else np.nan,
        "texture_clean": _map_texture(soil_type),
        "crop_clean": _map_crop(crop_type),
    }

    preds = {
        nut: _predict_single(bundles[nut], base_row)
        for nut in ("N", "P", "K")
    }

    deficiencies: list[str] = []
    warnings: list[str] = []
    force_uncertain = False

    # Region applicability check: missing region must NOT be treated as Ontario
    if not region or not region.strip():
        force_uncertain = True
        warnings.append(
            "Sample region not provided; cannot verify applicability to the Ontario (OTSP) training domain."
        )
    elif not _is_ontario_region(region):
        force_uncertain = True
        warnings.append(
            f"Unfamiliar region '{region.strip()}': models were trained on Ontario (OTSP) soils only; "
            "cross-regional generalisation (e.g., to Indian soils) is unvalidated."
        )

    # OTSP training-domain range checks
    for col, (lo, hi) in _OTSP_BOUNDS.items():
        val = base_row.get(col)
        if val is not None and not np.isnan(val):
            if val < lo or val > hi:
                force_uncertain = True
                warnings.append(
                    f"Out-of-domain input: {col}={val} is outside observed OTSP training range [{lo}, {hi}]."
                )

    if toc is None:
        warnings.append("Organic carbon / organic matter not provided; median imputation used (reduces N accuracy).")
    if ph is None:
        warnings.append("Soil pH not provided; median imputation used.")

    for nut in ("N", "P", "K"):
        if force_uncertain:
            preds[nut]["uncertain"] = True
        cat = preds[nut]["predicted_category"]
        if cat == "Low":
            deficiencies.append(f"{nut}_DEFICIENT")
        elif cat == "Medium":
            deficiencies.append(f"{nut}_MODERATE")
        if preds[nut]["uncertain"] and not force_uncertain:
            warnings.append(f"{nut} prediction confidence ({preds[nut]['confidence']:.2f}) is below 0.55; treat as uncertain.")

    return {
        "predictions": preds,
        "deficiencies": deficiencies,
        "warnings": warnings,
        "model_maturity": "experimental_ml",
        "model_version": "npk_deficiency_xgb_v1.0_otsp",
        "model_type": "XGBClassifier (separate N, P, K models with SHAP TreeExplainer)",
        "dataset_provenance": "Ontario Topsoil Sampling Project (OMAFA, Zenodo 22681515, CC BY 4.0, n=1,511)",
        "disclaimer": (
            "Experimental XGBoost deficiency-risk predictions trained on Ontario topsoil (OTSP) "
            "using co-measured soil properties without target leakage. For decision support only; "
            "do NOT use for prescriptive fertilizer dosage recommendations without certified lab testing "
            "and local agronomic validation."
        ),
    }

