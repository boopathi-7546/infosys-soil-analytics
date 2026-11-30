"""Rule-based NPK nutrient deficiency classifier.

No machine-learning model is used here because no existing dataset in this project
contains genuine, scientifically validated NPK deficiency labels (see
docs/NPK_DEFICIENCY_MODEL_REPORT.md for the full dataset audit).

Thresholds are derived from:
  - USDA NRCS Soil Test Interpretation: https://www.nrcs.usda.gov/wps/portal/nrcs/detail/soils/survey/?cid=nrcs142p2_054028
  - FAO Plant Nutrition for Food Security (FAO Fertilizer and Plant Nutrition Bulletin 16, 2006)
  - ICAR All India Soil & Land Use Survey Soil Fertility Handbook (3rd Ed., 2011)
  - Havlin et al. "Soil Fertility and Fertilizers" 8th Ed. (2014)

All threshold values refer to milligrams per kilogram (mg/kg) unless otherwise noted.
pH thresholds are dimensionless.
Organic matter thresholds are in % by weight.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class NutrientThreshold:
    """Single nutrient threshold definition with citation."""

    nutrient: str
    low_threshold: float  # below this → deficient
    medium_threshold: float  # below this → low / marginal
    unit: str
    citation: str


@dataclass
class DeficiencyResult:
    nutrient: str
    status: str  # "DEFICIENT" | "LOW" | "ADEQUATE" | "UNKNOWN"
    value: Optional[float]
    threshold_low: float
    threshold_medium: float
    unit: str
    explanation: str
    citation: str


@dataclass
class NPKDeficiencyResponse:
    deficiencies: List[str]  # e.g. ["N_DEFICIENT", "P_LOW"]
    nutrient_details: List[DeficiencyResult]
    ph_note: Optional[str]
    overall_assessment: str
    model_maturity: str
    disclaimer: str
    feature_importance: List[str]  # nutrients in descending severity order


# ---------------------------------------------------------------------------
# Threshold tables
# ---------------------------------------------------------------------------

# General crop thresholds (mg/kg soil) – used when crop_type is None or unrecognised.
GENERAL_THRESHOLDS: dict[str, NutrientThreshold] = {
    "nitrogen": NutrientThreshold(
        nutrient="Nitrogen (N)",
        low_threshold=20.0,   # < 20 mg/kg → deficient (most cereal crops)
        medium_threshold=40.0,  # < 40 mg/kg → low
        unit="mg/kg",
        citation=(
            "USDA NRCS Soil Test Interpretation Guide (2011); "
            "FAO Plant Nutrition for Food Security Bulletin 16, Table 5.2"
        ),
    ),
    "phosphorus": NutrientThreshold(
        nutrient="Phosphorus (P)",
        low_threshold=10.0,   # < 10 mg/kg Olsen-P → deficient
        medium_threshold=20.0,
        unit="mg/kg (Olsen-P equivalent)",
        citation=(
            "Havlin et al. Soil Fertility and Fertilizers 8th Ed. (2014) Table 7-1; "
            "FAO Bulletin 16 Table 5.4"
        ),
    ),
    "potassium": NutrientThreshold(
        nutrient="Potassium (K)",
        low_threshold=100.0,  # < 100 mg/kg → deficient (exchangeable K)
        medium_threshold=150.0,
        unit="mg/kg (exchangeable K)",
        citation=(
            "ICAR Soil Fertility Handbook 3rd Ed. (2011) Table 3; "
            "Havlin et al. 8th Ed. Table 8-1"
        ),
    ),
}

# Crop-specific overrides (mg/kg) – only nutrients that differ meaningfully from general.
CROP_THRESHOLDS: dict[str, dict[str, dict]] = {
    "rice": {
        "nitrogen": {"low_threshold": 20.0, "medium_threshold": 40.0},
        "phosphorus": {"low_threshold": 7.5, "medium_threshold": 15.0},
        "potassium": {"low_threshold": 80.0, "medium_threshold": 120.0},
    },
    "wheat": {
        "nitrogen": {"low_threshold": 25.0, "medium_threshold": 50.0},
        "phosphorus": {"low_threshold": 10.0, "medium_threshold": 20.0},
        "potassium": {"low_threshold": 100.0, "medium_threshold": 150.0},
    },
    "maize": {
        "nitrogen": {"low_threshold": 30.0, "medium_threshold": 60.0},
        "phosphorus": {"low_threshold": 12.0, "medium_threshold": 25.0},
        "potassium": {"low_threshold": 110.0, "medium_threshold": 165.0},
    },
    "cotton": {
        "nitrogen": {"low_threshold": 20.0, "medium_threshold": 40.0},
        "phosphorus": {"low_threshold": 10.0, "medium_threshold": 20.0},
        "potassium": {"low_threshold": 120.0, "medium_threshold": 180.0},
    },
    "sugarcane": {
        "nitrogen": {"low_threshold": 30.0, "medium_threshold": 60.0},
        "phosphorus": {"low_threshold": 10.0, "medium_threshold": 20.0},
        "potassium": {"low_threshold": 150.0, "medium_threshold": 220.0},
    },
    "soybean": {
        "nitrogen": {"low_threshold": 15.0, "medium_threshold": 30.0},  # fixes N via rhizobia
        "phosphorus": {"low_threshold": 10.0, "medium_threshold": 20.0},
        "potassium": {"low_threshold": 100.0, "medium_threshold": 150.0},
    },
}

# pH notes – reduced nutrient availability outside optimal range.
PH_NOTES = {
    "very_acidic": (None, 5.5, "Very acidic soil (pH < 5.5): P, K, Ca, and Mg availability sharply reduced; Al and Mn toxicity likely. Lime application recommended. (FAO Bulletin 16, Ch. 4)"),
    "acidic": (5.5, 6.0, "Mildly acidic soil (pH 5.5–6.0): P availability slightly reduced; most nutrients adequate for acid-tolerant crops."),
    "optimal": (6.0, 7.5, "Optimal pH range (6.0–7.5): all major nutrients generally available."),
    "alkaline": (7.5, 8.5, "Alkaline soil (pH 7.5–8.5): P, Fe, Mn, Zn and B availability reduced; carbonate precipitation possible. (USDA NRCS, 2011)"),
    "very_alkaline": (8.5, None, "Strongly alkaline soil (pH > 8.5): severe P and micronutrient lock-up; specialist amendment required."),
}


# ---------------------------------------------------------------------------
# Core classifier
# ---------------------------------------------------------------------------


def _get_thresholds(nutrient_key: str, crop_type: Optional[str]) -> NutrientThreshold:
    base = GENERAL_THRESHOLDS[nutrient_key]
    if crop_type:
        crop = crop_type.lower().strip()
        overrides = CROP_THRESHOLDS.get(crop, {}).get(nutrient_key, {})
        if overrides:
            return NutrientThreshold(
                nutrient=base.nutrient,
                low_threshold=overrides["low_threshold"],
                medium_threshold=overrides["medium_threshold"],
                unit=base.unit,
                citation=base.citation + f" (adjusted for {crop})",
            )
    return base


def _classify_nutrient(
    key: str,
    value: Optional[float],
    crop_type: Optional[str],
) -> DeficiencyResult:
    thresh = _get_thresholds(key, crop_type)

    if value is None:
        return DeficiencyResult(
            nutrient=thresh.nutrient,
            status="UNKNOWN",
            value=None,
            threshold_low=thresh.low_threshold,
            threshold_medium=thresh.medium_threshold,
            unit=thresh.unit,
            explanation=f"{thresh.nutrient} not provided; cannot assess.",
            citation=thresh.citation,
        )

    if value < thresh.low_threshold:
        status = "DEFICIENT"
        explanation = (
            f"{thresh.nutrient} = {value:.1f} {thresh.unit} is below the deficiency threshold "
            f"of {thresh.low_threshold:.1f} {thresh.unit}. Fertiliser application is likely required."
        )
    elif value < thresh.medium_threshold:
        status = "LOW"
        explanation = (
            f"{thresh.nutrient} = {value:.1f} {thresh.unit} is in the low range "
            f"({thresh.low_threshold:.1f}–{thresh.medium_threshold:.1f} {thresh.unit}). "
            "Consider supplemental fertilisation."
        )
    else:
        status = "ADEQUATE"
        explanation = (
            f"{thresh.nutrient} = {value:.1f} {thresh.unit} is within adequate range "
            f"(≥ {thresh.medium_threshold:.1f} {thresh.unit})."
        )

    return DeficiencyResult(
        nutrient=thresh.nutrient,
        status=status,
        value=value,
        threshold_low=thresh.low_threshold,
        threshold_medium=thresh.medium_threshold,
        unit=thresh.unit,
        explanation=explanation,
        citation=thresh.citation,
    )


def _get_ph_note(ph: Optional[float]) -> Optional[str]:
    if ph is None:
        return None
    for _key, (lo, hi, note) in PH_NOTES.items():
        if lo is None and ph < hi:
            return note
        elif hi is None and ph >= lo:
            return note
        elif lo is not None and hi is not None and lo <= ph < hi:
            return note
    return None


def _severity_rank(result: DeficiencyResult) -> int:
    return {"DEFICIENT": 0, "LOW": 1, "ADEQUATE": 2, "UNKNOWN": 3}.get(result.status, 3)


def classify_npk_deficiency(
    nitrogen: Optional[float],
    phosphorus: Optional[float],
    potassium: Optional[float],
    ph: Optional[float] = None,
    organic_matter: Optional[float] = None,
    crop_type: Optional[str] = None,
) -> NPKDeficiencyResponse:
    """Main classifier entry point.

    Parameters
    ----------
    nitrogen, phosphorus, potassium
        Soil nutrient concentrations in mg/kg (Olsen-P equivalent for P,
        exchangeable K for K, available/mineral N for N).
        Pass None if not measured.
    ph
        Soil pH (dimensionless). Used to generate a pH availability note.
    organic_matter
        Soil organic matter content in % by weight.
    crop_type
        Optional crop name. If recognised, crop-specific thresholds are used.
        Supported: rice, wheat, maize, cotton, sugarcane, soybean.

    Returns
    -------
    NPKDeficiencyResponse
        Rule-based classification result with per-nutrient details, pH note,
        feature importance ranking, and mandatory disclaimer.
    """
    n_result = _classify_nutrient("nitrogen", nitrogen, crop_type)
    p_result = _classify_nutrient("phosphorus", phosphorus, crop_type)
    k_result = _classify_nutrient("potassium", potassium, crop_type)

    all_results = [n_result, p_result, k_result]

    # Collect deficiency labels
    deficiencies: List[str] = []
    for result in all_results:
        short = result.nutrient.split()[-1].strip("()").upper()
        if result.status == "DEFICIENT":
            deficiencies.append(f"{short}_DEFICIENT")
        elif result.status == "LOW":
            deficiencies.append(f"{short}_LOW")

    # Overall assessment
    deficient_count = sum(1 for r in all_results if r.status == "DEFICIENT")
    low_count = sum(1 for r in all_results if r.status == "LOW")

    if deficient_count == 0 and low_count == 0:
        overall_assessment = "No major NPK deficiency detected based on provided values and documented thresholds."
    elif deficient_count >= 2:
        overall_assessment = (
            f"Multiple nutrient deficiencies detected ({deficient_count} nutrients below critical threshold). "
            "Comprehensive soil amendment is recommended."
        )
    elif deficient_count == 1:
        deficient_names = [r.nutrient for r in all_results if r.status == "DEFICIENT"]
        overall_assessment = (
            f"Single nutrient deficiency detected: {deficient_names[0]}. "
            "Targeted fertilisation is recommended."
        )
    else:
        overall_assessment = (
            f"{low_count} nutrient(s) in the low range. Monitor closely and consider supplemental application."
        )

    # Add organic matter note if provided
    if organic_matter is not None:
        if organic_matter < 1.0:
            overall_assessment += (
                f" Organic matter ({organic_matter:.2f}%) is very low (<1%). "
                "Adding compost or green manure will improve nutrient retention and microbial activity."
            )
        elif organic_matter < 2.0:
            overall_assessment += (
                f" Organic matter ({organic_matter:.2f}%) is low (1–2%). "
                "Consider organic amendments to improve soil health."
            )

    ph_note = _get_ph_note(ph)

    # Feature importance: rank nutrients by severity
    ranked = sorted(all_results, key=_severity_rank)
    feature_importance = [
        r.nutrient for r in ranked if r.status != "UNKNOWN"
    ]

    return NPKDeficiencyResponse(
        deficiencies=deficiencies,
        nutrient_details=all_results,
        ph_note=ph_note,
        overall_assessment=overall_assessment,
        model_maturity="rule_based",
        disclaimer=(
            "This assessment uses rule-based thresholds from USDA, FAO, and ICAR references. "
            "It is NOT a substitute for a certified laboratory soil test or agronomist consultation. "
            "Threshold values are general guidelines; actual nutrient requirements vary by soil type, "
            "crop variety, season, and local conditions. Units must match the laboratory method used "
            "(Olsen-P for phosphorus; exchangeable K for potassium; mineral/available N for nitrogen)."
        ),
        feature_importance=feature_importance,
    )
