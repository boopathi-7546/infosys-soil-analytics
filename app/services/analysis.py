"""Unified multi-modal soil analysis & deterministic late-fusion service.

Combines:
1. Visual EfficientNet-B0 6-class soil type classification (when image_id is given)
2. Structured soil test health scoring + rule-based agronomic advisory
   (+ optional OTSP XGBoost NPK + SHAP explainability when tabular chemistry is present)
3. Deterministic rule-based late fusion (never fabricating missing chemical NPK/pH
   and keeping HybridSoilFusionNet neural weights explicitly untrained).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from sqlalchemy.orm import Session

from .. import config
from ..models import Farmer
from ..routers.images import _get_farmer_image_or_404
from ..routers.soil_tests import (
    _compute_health_score,
    _get_farmer_soil_test_or_404,
    _make_advisory,
)
from . import storage
from .npk_xgboost import predict_npk_deficiency_xgboost
from .soil_classifier import SoilModelError, get_soil_classifier


class AnalysisInputError(ValueError):
    """Raised when neither image_id nor soil test inputs are supplied."""


def classify_usda_texture(sand_pct: float, silt_pct: float, clay_pct: float) -> str:
    """Classify soil texture into one of the 12 standard USDA texture triangle classes."""
    total = sand_pct + silt_pct + clay_pct
    if any(v < 0.0 or v > 100.0 for v in (sand_pct, silt_pct, clay_pct)) or abs(total - 100.0) > 1.0:
        raise AnalysisInputError(
            f"sand_pct + silt_pct + clay_pct must sum to 100% (+/-1%), got {total:.2f}%."
        )
    # Normalize slight rounding drift to 100.0
    scale = 100.0 / total
    sand = sand_pct * scale
    silt = silt_pct * scale
    clay = clay_pct * scale

    if (silt + 1.5 * clay) < 15.0:
        return "sand"
    if (silt + 1.5 * clay) >= 15.0 and (silt + 2.0 * clay) < 30.0:
        return "loamy_sand"
    if (clay >= 7.0 and clay < 20.0 and sand > 52.0 and (silt + 2.0 * clay) >= 30.0) or (
        clay < 7.0 and silt < 50.0 and (silt + 2.0 * clay) >= 30.0
    ):
        return "sandy_loam"
    if clay >= 7.0 and clay < 27.0 and silt >= 28.0 and silt < 50.0 and sand <= 52.0:
        return "loam"
    if (silt >= 50.0 and clay >= 12.0 and clay < 27.0) or (silt >= 50.0 and silt < 80.0 and clay < 12.0):
        return "silt_loam"
    if silt >= 80.0 and clay < 12.0:
        return "silt"
    if clay >= 20.0 and clay < 35.0 and silt < 28.0 and sand > 45.0:
        return "sandy_clay_loam"
    if clay >= 27.0 and clay < 40.0 and sand > 20.0 and sand <= 45.0:
        return "clay_loam"
    if clay >= 27.0 and clay < 40.0 and sand <= 20.0:
        return "silty_clay_loam"
    if clay >= 35.0 and sand > 45.0:
        return "sandy_clay"
    if clay >= 40.0 and silt >= 40.0:
        return "silty_clay"
    if clay >= 40.0 and sand <= 45.0 and silt < 40.0:
        return "clay"
    return "loam"


def _build_consistency_checks(
    cnn_pred: dict[str, Any] | None,
    tabular_obj: Any | None,
    sand_pct: float | None,
    silt_pct: float | None,
    clay_pct: float | None,
) -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}

    # 1. USDA Texture Triangle vs CNN soil type
    has_texture_pct = all(v is not None for v in (sand_pct, silt_pct, clay_pct))
    if has_texture_pct:
        usda_cls = classify_usda_texture(float(sand_pct), float(silt_pct), float(clay_pct))
        if cnn_pred is None:
            checks["texture_triangle"] = {
                "status": "not_checked",
                "usda_texture": usda_cls,
                "reason": f"Computed USDA texture '{usda_cls}', but no visual CNN prediction was supplied.",
            }
        else:
            soil_type = cnn_pred.get("predicted_soil_type")
            clay_classes = {"clay", "sandy_clay", "silty_clay", "clay_loam", "silty_clay_loam"}
            sandy_classes = {"sand", "loamy_sand"}
            if soil_type == "sandy_soil" and (float(clay_pct) >= 27.0 or usda_cls in clay_classes):
                checks["texture_triangle"] = {
                    "status": "inconsistent",
                    "usda_texture": usda_cls,
                    "reason": (
                        f"CNN predicted sandy_soil, whereas supplied particle sizes ({clay_pct:.1f}% clay) "
                        f"classify as USDA '{usda_cls}'."
                    ),
                }
            elif soil_type == "clay_soil" and usda_cls in sandy_classes:
                checks["texture_triangle"] = {
                    "status": "inconsistent",
                    "usda_texture": usda_cls,
                    "reason": (
                        f"CNN predicted clay_soil, whereas supplied particle sizes ({sand_pct:.1f}% sand) "
                        f"classify as USDA '{usda_cls}'."
                    ),
                }
            else:
                checks["texture_triangle"] = {
                    "status": "consistent",
                    "usda_texture": usda_cls,
                    "reason": f"Visual soil type ({soil_type}) is compatible with USDA texture '{usda_cls}'.",
                }
    else:
        checks["texture_triangle"] = {
            "status": "not_checked",
            "usda_texture": None,
            "reason": "Sand, silt, and clay percentages were not all provided.",
        }

    # 2. Citable repo pH/moisture plausibility rules
    ph = getattr(tabular_obj, "ph", None) if tabular_obj is not None else None
    moisture = getattr(tabular_obj, "moisture", None) if tabular_obj is not None else None
    if cnn_pred is not None and (ph is not None or moisture is not None):
        soil_type = cnn_pred.get("predicted_soil_type")
        if soil_type == "laterite_soil" and ph is not None and ph > 7.5:
            checks["soil_type_ph_moisture"] = {
                "status": "inconsistent",
                "reason": f"Visual class is laterite_soil (typically acidic pH 4.5-6.5), whereas recorded pH is {ph:.2f}.",
            }
        elif soil_type == "black_soil" and ph is not None and ph < 5.5:
            checks["soil_type_ph_moisture"] = {
                "status": "inconsistent",
                "reason": f"Visual class is black_soil (typically neutral-alkaline pH 6.8-8.5), whereas recorded pH is {ph:.2f}.",
            }
        elif soil_type == "sandy_soil" and moisture is not None and moisture > 65.0:
            checks["soil_type_ph_moisture"] = {
                "status": "inconsistent",
                "reason": f"Visual class is sandy_soil (typically fast-draining), whereas recorded moisture is {moisture:.1f}%.",
            }
        else:
            checks["soil_type_ph_moisture"] = {
                "status": "consistent",
                "reason": f"Visual soil class ({soil_type}) is consistent with recorded pH/moisture.",
            }
    else:
        checks["soil_type_ph_moisture"] = {
            "status": "not_checked",
            "reason": "Requires both soil image CNN prediction and pH or moisture measurement.",
        }

    return checks


def _build_cross_modal_notes(
    cnn_pred: dict[str, Any] | None,
    tabular_obj: Any | None,
) -> list[str]:
    notes: list[str] = []
    if cnn_pred and not tabular_obj:
        notes.append(
            "No laboratory NPK or pH values provided; optical EfficientNet-B0 predicts "
            "surface soil morphology only and never fabricates chemical nutrients."
        )
        return notes

    if tabular_obj and not cnn_pred:
        notes.append(
            "No soil image provided; analysis is based solely on structured soil-test parameters."
        )
        return notes

    if cnn_pred and tabular_obj:
        soil_type = cnn_pred.get("predicted_soil_type")
        ph = getattr(tabular_obj, "ph", None)
        moisture = getattr(tabular_obj, "moisture", None)
        if soil_type == "laterite_soil" and ph is not None and ph > 7.5:
            notes.append(
                f"Cross-modal note: visual class is laterite_soil (typically acidic pH 4.5-6.5), "
                f"whereas recorded pH is {ph:.2f}; verify field sampling or pH calibration."
            )
        elif soil_type == "black_soil" and ph is not None and ph < 5.5:
            notes.append(
                f"Cross-modal note: visual class is black_soil (typically neutral-alkaline pH 6.8-8.5), "
                f"whereas recorded pH is {ph:.2f}; verify field sampling or acidity management."
            )
        elif soil_type == "sandy_soil" and moisture is not None and moisture > 65:
            notes.append(
                f"Cross-modal note: visual class is sandy_soil (typically fast-draining), "
                f"whereas recorded moisture is {moisture:.1f}%; check drainage or sensor reading."
            )
        else:
            notes.append(
                f"Visual soil class ({soil_type}) and structured soil-test metrics are consistent "
                "under deterministic late-fusion checks."
            )
    return notes


def run_unified_analysis(
    *,
    db: Session,
    current_farmer: Farmer,
    image_id: int | None = None,
    soil_test_id: int | None = None,
    nitrogen: float | None = None,
    phosphorus: float | None = None,
    potassium: float | None = None,
    ph: float | None = None,
    organic_matter: float | None = None,
    moisture: float | None = None,
    electrical_conductivity: float | None = None,
    sand_pct: float | None = None,
    silt_pct: float | None = None,
    clay_pct: float | None = None,
    crop_type: str | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    """Execute unified soil analysis across image CNN and/or structured soil-test inputs."""
    has_inline_tabular = any(
        v is not None
        for v in (nitrogen, phosphorus, potassium, ph, organic_matter, moisture, electrical_conductivity)
    )
    has_texture_pct = any(v is not None for v in (sand_pct, silt_pct, clay_pct))
    if image_id is None and soil_test_id is None and not has_inline_tabular and not has_texture_pct:
        raise AnalysisInputError(
            "Provide at least one of image_id, soil_test_id, or inline soil-test parameters."
        )

    cnn_result: dict[str, Any] | None = None
    field_id: int | None = None

    if image_id is not None:
        img = _get_farmer_image_or_404(image_id, current_farmer, db)
        field_id = img.field_id
        raw_bytes = storage.read_image(img.file_path)
        classifier = get_soil_classifier()
        cnn_result = classifier.predict(raw_bytes)

    tabular_obj: Any | None = None
    if soil_test_id is not None:
        st = _get_farmer_soil_test_or_404(soil_test_id, current_farmer, db)
        if field_id is None:
            field_id = st.field_id
        tabular_obj = st
    elif has_inline_tabular:
        tabular_obj = SimpleNamespace(
            id=0,
            nitrogen=nitrogen,
            phosphorus=phosphorus,
            potassium=potassium,
            ph=ph,
            organic_matter=organic_matter,
            moisture=moisture,
            electrical_conductivity=electrical_conductivity,
            soil_type=cnn_result["predicted_soil_type"] if cnn_result else None,
            crop_type=crop_type,
        )

    soil_health: dict[str, Any] | None = None
    npk_xgboost_result: dict[str, Any] | None = None
    recommendations: list[str] = []

    if tabular_obj is not None:
        has_full_health_fields = all(
            getattr(tabular_obj, attr, None) is not None
            for attr in ("ph", "nitrogen", "phosphorus", "potassium", "organic_matter", "moisture")
        )
        if has_full_health_fields:
            score = _compute_health_score(tabular_obj)
            advisory = _make_advisory(tabular_obj, score)
            rating = "Good" if score >= 75 else ("Moderate" if score >= 50 else "Poor")
            soil_health = {
                "health_score": score,
                "rating": rating,
                "warnings": advisory.warnings,
                "recommendations": advisory.recommendations,
                "suitable_crops": advisory.suitable_crops,
            }
            recommendations.extend(advisory.recommendations)

        if any(
            getattr(tabular_obj, attr, None) is not None
            for attr in ("ph", "nitrogen", "phosphorus", "potassium", "organic_matter")
        ):
            try:
                npk_xgboost_result = predict_npk_deficiency_xgboost(
                    ph=getattr(tabular_obj, "ph", None),
                    organic_matter=getattr(tabular_obj, "organic_matter", None),
                    phosphorus_ppm=getattr(tabular_obj, "phosphorus", None),
                    potassium_ppm=getattr(tabular_obj, "potassium", None),
                    soil_type=cnn_result["predicted_soil_type"] if cnn_result else getattr(tabular_obj, "soil_type", None),
                    crop_type=crop_type or getattr(tabular_obj, "crop_type", None),
                    region=region,
                )
            except (FileNotFoundError, RuntimeError, ValueError):
                npk_xgboost_result = None

    if cnn_result and tabular_obj:
        fusion_mode = "late_fusion_rule_based"
    elif cnn_result:
        fusion_mode = "cnn_only"
        recommendations.append(
            f"Visual soil type detected: {cnn_result['predicted_soil_type']} "
            f"({cnn_result['confidence_percentage']:.1f}% confidence). "
            "Submit laboratory NPK and pH values for quantitative fertilizer dosing."
        )
    else:
        fusion_mode = "tabular_only"

    cross_modal_notes = _build_cross_modal_notes(cnn_result, tabular_obj)
    consistency = _build_consistency_checks(cnn_result, tabular_obj, sand_pct, silt_pct, clay_pct)

    cnn_low_conf = bool(cnn_result is not None and cnn_result["confidence"] < config.ANALYSIS_CNN_CONFIDENCE_THRESHOLD)
    has_inconsistency = any(c.get("status") == "inconsistent" for c in consistency.values())
    npk_uncertain = bool(npk_xgboost_result and npk_xgboost_result.get("uncertain"))
    overall_uncertain = cnn_low_conf or has_inconsistency or npk_uncertain

    return {
        "field_id": field_id,
        "image_id": image_id,
        "soil_test_id": soil_test_id,
        "fusion_mode": fusion_mode,
        "hybrid_neural_fusion_status": "architecture_ready_untrained",
        "uncertain": overall_uncertain,
        "consistency": consistency,
        "cnn_prediction": cnn_result,
        "soil_health": soil_health,
        "npk_xgboost": npk_xgboost_result,
        "late_fusion": {
            "mode": fusion_mode,
            "uncertain": overall_uncertain,
            "visual_soil_type": cnn_result["predicted_soil_type"] if cnn_result else None,
            "visual_confidence": cnn_result["confidence"] if cnn_result else None,
            "tabular_health_score": soil_health["health_score"] if soil_health else None,
            "tabular_rating": soil_health["rating"] if soil_health else None,
            "consistency": consistency,
            "cross_modal_notes": cross_modal_notes,
            "recommendations": recommendations,
        },
        "limitations": (
            "Deterministic rule-based late fusion combines visual surface soil type with "
            "recorded soil-test metrics without fabricating unmeasured NPK/pH. "
            "End-to-end HybridSoilFusionNet remains architecture_ready_untrained."
        ),
    }
