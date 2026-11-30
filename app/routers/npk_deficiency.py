"""FastAPI router: rule-based NPK nutrient deficiency classification.

Endpoint: POST /api/ml/predict-nutrient-deficiency

This uses a purely rule-based classifier (no ML model).
See docs/NPK_DEFICIENCY_MODEL_REPORT.md for the full dataset audit and rationale.
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field, field_validator

from ..services.auth import get_current_farmer
from ..services.npk_deficiency import (
    DeficiencyResult,
    NPKDeficiencyResponse,
    classify_npk_deficiency,
)

router = APIRouter(tags=["ml-nutrient-deficiency"])


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------


class NutrientDeficiencyIn(BaseModel):
    """Input schema for the nutrient deficiency endpoint.

    All nutrient values must be in mg/kg (milligrams per kilogram of dry soil).
    Use Olsen-P method equivalent for phosphorus and exchangeable K for potassium.
    Pass null/omit a nutrient if it was not measured.
    """

    nitrogen: Optional[float] = Field(
        None,
        ge=0,
        le=10000,
        description="Available/mineral nitrogen in mg/kg. Null if not measured.",
    )
    phosphorus: Optional[float] = Field(
        None,
        ge=0,
        le=10000,
        description="Available phosphorus in mg/kg (Olsen-P equivalent). Null if not measured.",
    )
    potassium: Optional[float] = Field(
        None,
        ge=0,
        le=10000,
        description="Exchangeable potassium in mg/kg. Null if not measured.",
    )
    ph: Optional[float] = Field(
        None,
        ge=0,
        le=14,
        description="Soil pH. Null if not measured.",
    )
    organic_matter: Optional[float] = Field(
        None,
        ge=0,
        le=100,
        description="Soil organic matter content in % by weight. Null if not measured.",
    )
    crop_type: Optional[str] = Field(
        None,
        max_length=64,
        description=(
            "Optional crop name. Supported: rice, wheat, maize, cotton, sugarcane, soybean. "
            "General thresholds are used for unrecognised values."
        ),
    )

    @field_validator("nitrogen", "phosphorus", "potassium", mode="before")
    @classmethod
    def coerce_none_strings(cls, v):
        if isinstance(v, str) and v.strip().lower() in ("", "null", "none"):
            return None
        return v


class DeficiencyResultOut(BaseModel):
    nutrient: str
    status: str
    value: Optional[float]
    threshold_low: float
    threshold_medium: float
    unit: str
    explanation: str
    citation: str

    model_config = {"from_attributes": True}


class NutrientDeficiencyOut(BaseModel):
    deficiencies: List[str]
    nutrient_details: List[DeficiencyResultOut]
    ph_note: Optional[str]
    overall_assessment: str
    model_maturity: str
    disclaimer: str
    feature_importance: List[str]

    model_config = {"from_attributes": True}


# ---------------------------------------------------------------------------
# Helper: convert service dataclass → Pydantic output
# ---------------------------------------------------------------------------


def _result_to_out(r: DeficiencyResult) -> DeficiencyResultOut:
    return DeficiencyResultOut(
        nutrient=r.nutrient,
        status=r.status,
        value=r.value,
        threshold_low=r.threshold_low,
        threshold_medium=r.threshold_medium,
        unit=r.unit,
        explanation=r.explanation,
        citation=r.citation,
    )


def _response_to_out(resp: NPKDeficiencyResponse) -> NutrientDeficiencyOut:
    return NutrientDeficiencyOut(
        deficiencies=resp.deficiencies,
        nutrient_details=[_result_to_out(r) for r in resp.nutrient_details],
        ph_note=resp.ph_note,
        overall_assessment=resp.overall_assessment,
        model_maturity=resp.model_maturity,
        disclaimer=resp.disclaimer,
        feature_importance=resp.feature_importance,
    )


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------


@router.post(
    "/ml/predict-nutrient-deficiency",
    response_model=NutrientDeficiencyOut,
    summary="Classify NPK nutrient deficiency from soil test values",
    description=(
        "Uses a transparent rule-based classifier with USDA/FAO/ICAR-documented thresholds. "
        "No ML model is used because the available datasets contain no genuine NPK deficiency labels. "
        "See docs/NPK_DEFICIENCY_MODEL_REPORT.md for details. "
        "Results are for guidance only and are NOT a substitute for a certified lab report."
    ),
)
def predict_nutrient_deficiency(
    body: NutrientDeficiencyIn,
    farmer=Depends(get_current_farmer),
):
    """Rule-based NPK deficiency classification.

    Requires authentication. The result is computed on-the-fly from the
    provided values using documented scientific thresholds. No database writes occur.
    """
    result = classify_npk_deficiency(
        nitrogen=body.nitrogen,
        phosphorus=body.phosphorus,
        potassium=body.potassium,
        ph=body.ph,
        organic_matter=body.organic_matter,
        crop_type=body.crop_type,
    )
    return _response_to_out(result)
