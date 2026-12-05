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
    crop_type: str | None = None,
    region: str | None = None,
) -> dict[str, Any]:
    """Execute unified soil analysis across image CNN and/or structured soil-test inputs."""
    has_inline_tabular = any(
        v is not None
        for v in (nitrogen, phosphorus, potassium, ph, organic_matter, moisture, electrical_conductivity)
    )
    if image_id is None and soil_test_id is None and not has_inline_tabular:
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

    return {
        "field_id": field_id,
        "image_id": image_id,
        "soil_test_id": soil_test_id,
        "fusion_mode": fusion_mode,
        "hybrid_neural_fusion_status": "architecture_ready_untrained",
        "cnn_prediction": cnn_result,
        "soil_health": soil_health,
        "npk_xgboost": npk_xgboost_result,
        "late_fusion": {
            "mode": fusion_mode,
            "visual_soil_type": cnn_result["predicted_soil_type"] if cnn_result else None,
            "visual_confidence": cnn_result["confidence"] if cnn_result else None,
            "tabular_health_score": soil_health["health_score"] if soil_health else None,
            "tabular_rating": soil_health["rating"] if soil_health else None,
            "cross_modal_notes": cross_modal_notes,
            "recommendations": recommendations,
        },
        "limitations": (
            "Deterministic rule-based late fusion combines visual surface soil type with "
            "recorded soil-test metrics without fabricating unmeasured NPK/pH. "
            "End-to-end HybridSoilFusionNet remains architecture_ready_untrained."
        ),
    }
