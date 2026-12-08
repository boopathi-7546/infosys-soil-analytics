"""Central Model Registry for SoilSense AI.

Tracks all ML models, versions, architectures, datasets, training dates,
measured evaluation metrics, checkpoint paths, input schemas, and limitations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def get_model_registry() -> dict[str, dict[str, Any]]:
    """Return live metadata and readiness status for all SoilSense AI models."""
    soil_metrics = _read_json(MODELS_DIR / "soil_classifier" / "metrics.json")
    soil_classes = _read_json(MODELS_DIR / "soil_classifier" / "class_names.json")
    texture_meta = _read_json(MODELS_DIR / "soil_texture_classifier" / "metadata.json")
    deficiency_meta = _read_json(MODELS_DIR / "nutrient_deficiency_detector" / "metadata.json")
    nutrient_meta = _read_json(MODELS_DIR / "nutrient_classifier" / "metadata.json")
    fusion_meta = _read_json(MODELS_DIR / "hybrid_fusion" / "metadata.json")
    degradation_meta = _read_json(MODELS_DIR / "degradation_forecaster" / "metadata.json")
    npk_xgb_meta = _read_json(MODELS_DIR / "npk_deficiency_xgboost" / "metadata.json")

    soil_ckpt = MODELS_DIR / "soil_classifier" / "best_model.pth"
    texture_ckpt = MODELS_DIR / "soil_texture_classifier" / "best_model.pth"
    deficiency_ckpt = MODELS_DIR / "nutrient_deficiency_detector" / "best_model.pth"
    nutrient_ckpt = MODELS_DIR / "nutrient_classifier" / "model.joblib"
    fusion_ckpt = MODELS_DIR / "hybrid_fusion" / "best_model.pth"
    degradation_ckpt = MODELS_DIR / "degradation_forecaster" / "model.joblib"
    npk_n_ckpt = MODELS_DIR / "npk_deficiency_xgboost" / "n_model.joblib"

    return {
        "soil_type_classifier": {
            "model_name": "soil_type_classifier",
            "version": "efficientnet_b0_clean_v2.0",
            "architecture": "EfficientNet-B0 (PyTorch)",
            "dataset": "SoilSense Clean 6-Class Soil Type Dataset (data/processed/phase_d2_clean)",
            "dataset_version": "phase_d2_clean",
            "training_date": "2026-12-05",
            "status": "trained_and_validated" if soil_ckpt.is_file() else "missing_checkpoint",
            "checkpoint_path": "models/soil_classifier/best_model.pth",
            "classes": soil_classes.get("classes", [
                "alluvial_soil", "black_soil", "clay_soil",
                "laterite_soil", "red_soil", "sandy_soil",
            ]),
            "metrics": {
                "accuracy": soil_metrics.get("accuracy"),
                "balanced_accuracy": soil_metrics.get("balanced_accuracy"),
                "macro_f1": soil_metrics.get("macro_avg", {}).get("f1_score"),
                "weighted_f1": soil_metrics.get("weighted_avg", {}).get("f1_score"),
                "val_accuracy": soil_metrics.get("val_accuracy"),
                "val_macro_f1": soil_metrics.get("val_macro_f1"),
                "total_test_samples": soil_metrics.get("total_test_samples"),
                "multiseed_5seed_summary": soil_metrics.get("multiseed_5seed_summary"),
            },
            "limitations": "Classifies surface soil type only; does not measure chemical NPK or particle-size texture. sandy_soil test support is n=8 (single-sample shifts change recall by +/-12.5 percentage points).",
        },
        "soil_texture_classifier": {
            "model_name": "soil_texture_classifier",
            "version": texture_meta.get("model_version", "soil_texture_efficientnet_b0_v1.0"),
            "architecture": texture_meta.get("architecture", "EfficientNet-B0 (PyTorch)"),
            "dataset": texture_meta.get("dataset", "92k Soil Texture Image Patch Dataset (Zenodo 10.5281/zenodo.20404766)"),
            "dataset_version": texture_meta.get("dataset_version", "v3"),
            "training_date": texture_meta.get("training_date"),
            "status": "trained_and_validated" if texture_ckpt.is_file() else "not_trained",
            "checkpoint_path": "models/soil_texture_classifier/best_model.pth",
            "classes": texture_meta.get("classes", []),
            "metrics": texture_meta.get("metrics", {}),
            "limitations": texture_meta.get("limitations", "Visual surface texture estimation; not a laboratory hydrometer/sieve test."),
        },
        "nutrient_deficiency_detector": {
            "model_name": "nutrient_deficiency_detector",
            "version": deficiency_meta.get("model_version", "plant_deficiency_efficientnet_b0_v1.0"),
            "architecture": deficiency_meta.get("architecture", "EfficientNet-B0 (PyTorch)"),
            "dataset": deficiency_meta.get("dataset", "Maize Phosphorus Leaf Deficiency (MPLD) (Zenodo 10.5281/zenodo.10041514)"),
            "dataset_version": deficiency_meta.get("dataset_version", "v1.0"),
            "training_date": deficiency_meta.get("training_date"),
            "status": "trained_and_validated" if deficiency_ckpt.is_file() else "not_trained",
            "checkpoint_path": "models/nutrient_deficiency_detector/best_model.pth",
            "classes": deficiency_meta.get("classes", []),
            "metrics": deficiency_meta.get("metrics", {}),
            "limitations": deficiency_meta.get("limitations", "Visual nutrient deficiency indication from plant leaf image only; not a laboratory soil NPK measurement."),
        },
        "nutrient_classifier": {
            "model_name": "nutrient_classifier",
            "version": nutrient_meta.get("model_version", "xgboost_nutrient_v1.0"),
            "architecture": nutrient_meta.get("architecture", "XGBoost Classifier"),
            "dataset": nutrient_meta.get("dataset", "Training Data of Soil NPK Fertility for Rice Cultivation (Zenodo 10.5281/zenodo.15307297)"),
            "dataset_version": nutrient_meta.get("dataset_version", "1.0"),
            "training_date": nutrient_meta.get("training_date"),
            "status": "trained_and_validated" if nutrient_ckpt.is_file() else "not_trained",
            "checkpoint_path": "models/nutrient_classifier/model.joblib",
            "features": nutrient_meta.get("features", []),
            "classes": nutrient_meta.get("classes", []),
            "metrics": nutrient_meta.get("metrics", {}),
            "limitations": nutrient_meta.get("limitations", "Trained on crop/soil fertility dataset; predictions are model estimates, not certified lab assays."),
        },
        "hybrid_fusion": {
            "model_name": "hybrid_fusion",
            "version": fusion_meta.get("model_version", "hybrid_fusion_v1.0"),
            "architecture": fusion_meta.get(
                "architecture",
                "HybridSoilFusionNet (ml/train_fusion_model.py, 6 lab features) & HybridNPKFusionNet (ml/hybrid_npk_fusion.py, separate N/P/K heads, pilot/infra only)",
            ),
            "dataset": fusion_meta.get("dataset", "None (blocked: 0 laboratory_verified paired image + soil_test records)"),
            "dataset_version": fusion_meta.get("dataset_version", "N/A"),
            "training_date": fusion_meta.get("training_date"),
            "status": "trained_and_validated" if fusion_ckpt.is_file() else "architecture_ready_untrained",
            "checkpoint_path": "models/hybrid_fusion/best_model.pth",
            "metrics": fusion_meta.get("metrics", {}),
            "limitations": fusion_meta.get(
                "limitations",
                "HybridSoilFusionNet is registered but untrained (pending genuine paired image+lab records; 0 laboratory_verified pairs); HybridNPKFusionNet is used only for the controlled NPK-50 pilot and explainability infrastructure tests, not in production; live /api/analyze uses rule-based decision-level (late) fusion.",
            ),
        },
        "degradation_forecaster": {
            "model_name": "degradation_forecaster",
            "version": degradation_meta.get("model_version", "degradation_forecaster_v1.0"),
            "architecture": degradation_meta.get("architecture", "Time-Aware Gradient Boosted Regressor/Classifier"),
            "dataset": degradation_meta.get("dataset", "SoilHealthDB V2 (Zenodo 10.5281/zenodo.17565204)"),
            "dataset_version": degradation_meta.get("dataset_version", "V2"),
            "training_date": degradation_meta.get("training_date"),
            "status": "trained_and_validated" if degradation_ckpt.is_file() else "not_trained",
            "checkpoint_path": "models/degradation_forecaster/model.joblib",
            "features": degradation_meta.get("features", []),
            "metrics": degradation_meta.get("metrics", {}),
            "limitations": degradation_meta.get("limitations", "ML Soil Degradation Forecast; distinct from descriptive Historical Soil Trend Analysis."),
        },
        "npk_deficiency_xgboost": {
            "model_name": "npk_deficiency_xgboost",
            "version": "otsp_xgboost_shap_v1.0",
            "architecture": "3x XGBoost Classifiers (N, P, K) + TreeExplainer SHAP",
            "dataset": npk_xgb_meta.get("primary_dataset", "Ontario Topsoil Sampling Project (Zenodo 22681515, CC BY 4.0)"),
            "dataset_version": "OTSP-v1",
            "training_date": "2026-11-28",
            "status": "trained_and_validated" if npk_n_ckpt.is_file() else "not_trained",
            "checkpoint_path": "models/npk_deficiency_xgboost/",
            "classes": npk_xgb_meta.get("classes", ["Low", "Medium", "High"]),
            "metrics": {
                "otsp_models": [
                    {k: v for k, v in m.items() if k in ("nutrient", "train_samples", "test_samples", "xgboost")}
                    for m in npk_xgb_meta.get("otsp_models", [])
                ],
                "indian_external_validation": {
                    "cross_state_macro_f1": "0.2639-0.4179 (AgriNet <-> Pune)",
                    "loro_p_k_macro_f1": "0.18-0.45",
                },
            },
            "limitations": "Trained on Canadian Ontario Topsoil (OTSP) distribution; cross-state Indian external validation yields Macro-F1 0.2639-0.4179 (LORO 0.18-0.45 for P/K). Use with regional calibration disclaimer.",
        },
        "late_fusion": {
            "model_name": "late_fusion",
            "version": "deterministic_late_fusion_v1.0",
            "architecture": "Deterministic Rule-Based Late Fusion (Visual EfficientNet-B0 + Soil-Test Health & Advisory + Optional OTSP XGBoost NPK)",
            "dataset": "No joint neural training required (combines validated single-modal branches)",
            "dataset_version": "N/A",
            "training_date": "2026-12-05",
            "status": "active_rule_based",
            "checkpoint_path": None,
            "metrics": {},
            "limitations": "Combines optical soil classification and recorded soil-test metrics deterministically; never fabricates unmeasured NPK/pH. Distinct from untrained HybridSoilFusionNet.",
        },
    }

