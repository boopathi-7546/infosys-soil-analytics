"""FastAPI router: rule-based NPK nutrient deficiency classification.

Endpoint: POST /api/ml/predict-nutrient-deficiency

This uses a purely rule-based classifier (no ML model).
See docs/NPK_DEFICIENCY_MODEL_REPORT.md for the full dataset audit and rationale.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import AnalysisResult, SoilTest
from ..services.auth import get_current_farmer
from ..services.npk_deficiency import (
    DeficiencyResult,
    NPKDeficiencyResponse,
    classify_npk_deficiency,
)
from ..services.npk_xgboost import is_xgb_npk_available, predict_npk_deficiency_xgboost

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
    unit: str = Field(
        "mg/kg",
        description="Measurement unit for N, P, K. Supported: 'mg/kg' or 'ppm'.",
    )
    soil_test_id: Optional[int] = Field(
        None,
        ge=1,
        description="Optional SoilTest ID to persist this diagnosis in PostgreSQL.",
    )

    @field_validator("unit")
    @classmethod
    def validate_supported_unit(cls, v: str) -> str:
        norm = v.strip().lower()
        if norm not in ("mg/kg", "ppm"):
            raise ValueError(
                f"Unsupported nutrient unit '{v}'. This endpoint requires 'mg/kg' or 'ppm' "
                "and does not silently convert other units (e.g., kg/ha)."
            )
        return norm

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
    db: Session = Depends(get_db),
):
    """Rule-based NPK deficiency classification.

    Requires authentication. When soil_test_id is provided and owned by the
    authenticated farmer, persists the diagnosis in AnalysisResult if not yet saved.
    """
    soil_test: Optional[SoilTest] = None
    if body.soil_test_id is not None:
        soil_test = db.get(SoilTest, body.soil_test_id)
        if not soil_test or not soil_test.field or soil_test.field.farmer_id != farmer.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil test not found")

    result = classify_npk_deficiency(
        nitrogen=body.nitrogen,
        phosphorus=body.phosphorus,
        potassium=body.potassium,
        ph=body.ph,
        organic_matter=body.organic_matter,
        crop_type=body.crop_type,
    )
    out = _response_to_out(result)

    if soil_test is not None:
        existing = db.scalars(
            select(AnalysisResult).where(AnalysisResult.soil_test_id == soil_test.id)
        ).all()
        already_saved = any(
            isinstance(ar.result, dict) and ar.result.get("analysis_type") == "npk_deficiency_rule_based"
            for ar in existing
        )
        if not already_saved:
            diag_dict = out.model_dump()
            diag_dict["soil_test_id"] = soil_test.id
            diag_dict["unit"] = body.unit
            db.add(
                AnalysisResult(
                    field_id=soil_test.field_id,
                    soil_test_id=soil_test.id,
                    result={
                        "analysis_type": "npk_deficiency_rule_based",
                        "unit": body.unit,
                        "diagnosis": diag_dict,
                    },
                )
            )
            db.commit()

    return out


# ---------------------------------------------------------------------------
# XGBoost NPK Deficiency Endpoint (OTSP-trained, SHAP-explained)
# ---------------------------------------------------------------------------


class NutrientDeficiencyXGBIn(BaseModel):
    """Input schema for the OTSP-trained XGBoost NPK deficiency models."""

    ph: Optional[float] = Field(None, ge=0.0, le=14.0, description="Soil pH (0–14).")
    organic_carbon: Optional[float] = Field(None, ge=0.0, le=100.0, description="Total organic carbon (%).")
    organic_matter: Optional[float] = Field(None, ge=0.0, le=100.0, description="Organic matter (%).")
    nitrogen_pct: Optional[float] = Field(
        None, ge=0.0, le=20.0, description="Total Nitrogen (%) — used only as co-feature for P and K models."
    )
    phosphorus_ppm: Optional[float] = Field(
        None, ge=0.0, le=2000.0, description="Olsen-P (ppm) — used only as co-feature for N and K models."
    )
    potassium_ppm: Optional[float] = Field(
        None, ge=0.0, le=5000.0, description="NH4OAc Potassium (ppm) — used only as co-feature for N and P models."
    )
    cec: Optional[float] = Field(None, ge=0.0, le=200.0, description="Cation exchange capacity (cmol+/kg).")
    bulk_density: Optional[float] = Field(None, ge=0.1, le=3.0, description="Bulk density (g/cm3).")
    sand: Optional[float] = Field(None, ge=0.0, le=100.0, description="Sand (%).")
    silt: Optional[float] = Field(None, ge=0.0, le=100.0, description="Silt (%).")
    clay: Optional[float] = Field(None, ge=0.0, le=100.0, description="Clay (%).")
    soil_type: Optional[str] = Field(None, max_length=64, description="Soil texture/type.")
    crop_type: Optional[str] = Field(None, max_length=64, description="Crop type.")
    region: Optional[str] = Field(None, max_length=64, description="Geographic region/country (e.g., 'Ontario, Canada', 'India').")
    unit_system: str = Field(
        "otsp_standard",
        description="Expected unit system: 'otsp_standard' (Total N %, Olsen-P ppm, NH4OAc-K ppm).",
    )

    @field_validator("unit_system")
    @classmethod
    def validate_unit_system(cls, v: str) -> str:
        norm = v.strip().lower()
        if norm not in ("otsp_standard", "ppm_pct"):
            raise ValueError(
                f"Unsupported unit_system '{v}'. Expected 'otsp_standard' (Total N %, Olsen-P ppm, NH4OAc-K ppm); "
                "incompatible units such as kg/ha are not silently converted."
            )
        return norm

    @model_validator(mode="after")
    def validate_physical_consistency(self) -> "NutrientDeficiencyXGBIn":
        if self.sand is not None and self.silt is not None and self.clay is not None:
            total = self.sand + self.silt + self.clay
            if not (95.0 <= total <= 105.0):
                raise ValueError(
                    f"Sand + Silt + Clay must sum to ~100% (95%–105%), got {total:.1f}%."
                )
        if self.organic_carbon is not None and self.organic_matter is not None:
            if self.organic_carbon > self.organic_matter:
                raise ValueError(
                    f"organic_carbon ({self.organic_carbon}%) cannot exceed organic_matter ({self.organic_matter}%)."
                )
        return self


class ShapFactorOut(BaseModel):
    feature: str
    input_value: Any = None
    shap_value: float
    impact: str


class SingleNutrientXGBOut(BaseModel):
    nutrient: str
    predicted_category: str
    confidence: float
    uncertain: bool = False
    probabilities: Dict[str, float]
    is_deficient: bool
    shap_output_scale: str = "log_odds_margin"
    base_value: Optional[float] = None
    model_margin: Optional[float] = None
    reconstructed_margin: Optional[float] = None
    reconstruction_error: Optional[float] = None
    top_shap_factors: List[ShapFactorOut]


class NutrientDeficiencyXGBOut(BaseModel):
    predictions: Dict[str, SingleNutrientXGBOut]
    deficiencies: List[str]
    warnings: List[str] = []
    model_maturity: str
    model_version: str = "npk_deficiency_xgb_v1.0_otsp"
    model_type: str
    dataset_provenance: str
    disclaimer: str


@router.post(
    "/ml/predict-nutrient-deficiency-xgb",
    response_model=NutrientDeficiencyXGBOut,
    summary="Predict N, P, K deficiency categories using trained XGBoost + SHAP",
    description=(
        "Uses three separate XGBClassifier models (N, P, K) trained on the Ontario Topsoil Sampling "
        "Project (CC BY 4.0, n=1,511) without target leakage, returning per-nutrient Low/Medium/High "
        "categories, confidence scores, and SHAP TreeExplainer explanations."
    ),
)
def predict_nutrient_deficiency_xgb(
    body: NutrientDeficiencyXGBIn,
    farmer=Depends(get_current_farmer),
):
    if not is_xgb_npk_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="XGBoost NPK deficiency models are not trained or missing on disk.",
        )
    return predict_npk_deficiency_xgboost(
        ph=body.ph,
        organic_carbon=body.organic_carbon,
        organic_matter=body.organic_matter,
        nitrogen_pct=body.nitrogen_pct,
        phosphorus_ppm=body.phosphorus_ppm,
        potassium_ppm=body.potassium_ppm,
        cec=body.cec,
        bulk_density=body.bulk_density,
        sand=body.sand,
        silt=body.silt,
        clay=body.clay,
        soil_type=body.soil_type,
        crop_type=body.crop_type,
        region=body.region,
    )
