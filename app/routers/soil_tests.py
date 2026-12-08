"""Soil test CRUD + advisory engine with farmer-specific authentication and data isolation.

Health score formula (0–100):
  Scores each parameter on how close it is to the ideal range, then takes a
  weighted average:

    ph_score        = 1.0 - min(|ph - 6.5|, 3.5) / 3.5          (ideal ~6.5)
    nitrogen_score  = min(nitrogen / 280, 1.0)                    (ideal ≥280 kg/ha)
    phosphorus_score= min(phosphorus / 55, 1.0)                   (ideal ≥55 kg/ha)
    potassium_score = min(potassium / 280, 1.0)                   (ideal ≥280 kg/ha)
    om_score        = min(organic_matter / 3.0, 1.0)              (ideal ≥3 %)
    moisture_score  = 1.0 - |moisture - 50| / 50                  (ideal ~50 %)

  health_score = round(
      (ph_score * 25 + nitrogen_score * 20 + phosphorus_score * 15
       + potassium_score * 15 + om_score * 15 + moisture_score * 10)
      , 2)
"""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile, status
from sqlalchemy import func as sa_func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import config
from ..database import get_db
from ..models import AnalysisResult, EvidenceReviewEvent, Farmer, Field, SoilImage, SoilSample, SoilTest
from ..schemas import (
    CLIENT_CREATABLE_VERIFICATION_STATUSES,
    AdvisoryOut,
    EvidenceMetadataOut,
    EvidenceRejectIn,
    EvidenceReviewEventOut,
    EvidenceReviewOut,
    PendingEvidenceItemOut,
    SoilTestIn,
    SoilTestOut,
    SoilTrendResponseOut,
)
from ..services import storage
from ..services.auth import get_current_farmer, get_current_reviewer
from ..services.evidence_validation import EvidenceValidationError, validate_evidence_bytes
from ..services.npk_deficiency import classify_npk_deficiency
from ..services.soil_trends import compute_historical_soil_trends
from .fields import get_farmer_field_or_404

router = APIRouter(tags=["soil-tests"])

CANONICAL_EVIDENCE_STATUSES = (
    "PENDING_EVIDENCE_REVIEW",
    "EVIDENCE_APPROVED",
    "EVIDENCE_REJECTED",
)
LEGACY_EVIDENCE_STATUS_ALIASES = {
    "APPROVED": "EVIDENCE_APPROVED",
    "REJECTED": "EVIDENCE_REJECTED",
}


def normalize_evidence_review_status(value: str | None) -> str | None:
    if value is None:
        return None
    upper = value.strip().upper()
    return LEGACY_EVIDENCE_STATUS_ALIASES.get(upper, upper)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_farmer_test_number_map(farmer_id: int, db: Session) -> dict[int, int]:
    """Return a mapping of {soil_test_id: sequential_test_number} for all tests belonging to this farmer.
    Numbering starts at 1 in chronological order (oldest is #1, newest is #N).
    """
    stmt = (
        select(SoilTest.id)
        .join(Field, SoilTest.field_id == Field.id)
        .where(Field.farmer_id == farmer_id)
        .order_by(SoilTest.id.asc())
    )
    test_ids = db.scalars(stmt).all()
    return {test_id: idx + 1 for idx, test_id in enumerate(test_ids)}


def _serialize_npk_diagnosis(resp, unit: str, soil_test_id: int) -> dict:
    return {
        "soil_test_id": soil_test_id,
        "unit": unit,
        "deficiencies": list(resp.deficiencies),
        "nutrient_details": [
            {
                "nutrient": r.nutrient,
                "status": r.status,
                "value": r.value,
                "threshold_low": r.threshold_low,
                "threshold_medium": r.threshold_medium,
                "unit": r.unit,
                "explanation": r.explanation,
                "citation": r.citation,
            }
            for r in resp.nutrient_details
        ],
        "ph_note": resp.ph_note,
        "overall_assessment": resp.overall_assessment,
        "model_maturity": resp.model_maturity,
        "disclaimer": resp.disclaimer,
        "feature_importance": list(resp.feature_importance),
    }


def _get_saved_npk_diagnosis(soil_test_id: int, db: Session) -> dict | None:
    rows = db.scalars(
        select(AnalysisResult)
        .where(AnalysisResult.soil_test_id == soil_test_id)
        .order_by(AnalysisResult.id.desc())
    ).all()
    for ar in rows:
        if isinstance(ar.result, dict) and ar.result.get("analysis_type") == "npk_deficiency_rule_based":
            return ar.result.get("diagnosis")
    return None


def _enrich(obj: SoilTest, test_number: int | None = None, db: Session | None = None) -> SoilTestOut:
    out = SoilTestOut.model_validate(obj)
    out.health_score = _compute_health_score(obj)
    if test_number is not None:
        out.test_number = test_number
        out.display_id = test_number
    elif db is not None and obj.field and obj.field.farmer_id is not None:
        seq = db.scalar(
            select(sa_func.count(SoilTest.id))
            .join(Field, SoilTest.field_id == Field.id)
            .where(Field.farmer_id == obj.field.farmer_id, SoilTest.id <= obj.id)
        ) or 1
        out.test_number = seq
        out.display_id = seq
    else:
        out.test_number = obj.id
        out.display_id = obj.id
    if getattr(obj, "field", None) is not None:
        out.field_name = obj.field.name
    out.nitrogen_unit = getattr(obj, "nitrogen_unit", None) or "kg/ha"
    out.phosphorus_unit = getattr(obj, "phosphorus_unit", None) or "kg/ha"
    out.potassium_unit = getattr(obj, "potassium_unit", None) or "kg/ha"
    out.testing_method = getattr(obj, "testing_method", None)
    out.sample_depth_cm = getattr(obj, "sample_depth_cm", None)
    out.bulk_density = getattr(obj, "bulk_density", None)
    out.bulk_density_unit = getattr(obj, "bulk_density_unit", None)
    out.sample_collected_at = getattr(obj, "sample_collected_at", None)
    out.verification_status = getattr(obj, "verification_status", None)
    out.paired_image_ids = [img.id for img in (getattr(obj, "images", None) or [])]
    out.electrical_conductivity = getattr(obj, "electrical_conductivity", None)
    out.organic_carbon = getattr(obj, "organic_carbon", None)
    out.ph_method = getattr(obj, "ph_method", None) or out.testing_method
    if out.verification_status == "laboratory_verified":
        out.data_provenance = "Laboratory Verified"
    elif out.verification_status == "field_sensor_estimate":
        out.data_provenance = "Field Sensor Estimate (Unverified)"
    elif out.verification_status == "user_entered_unverified":
        out.data_provenance = "User-Entered Record (Unverified)"
    else:
        out.data_provenance = getattr(obj, "data_provenance", None)
    if db is not None:
        out.npk_deficiency_diagnosis = _get_saved_npk_diagnosis(obj.id, db)
    return out

def _compute_health_score(t: SoilTest) -> float:
    """Return a 0–100 soil health score (see module docstring for formula)."""
    ph_score = 1.0 - min(abs(t.ph - 6.5), 3.5) / 3.5
    n_score  = min(t.nitrogen   / 280.0, 1.0)
    p_score  = min(t.phosphorus / 55.0,  1.0)
    k_score  = min(t.potassium  / 280.0, 1.0)
    om_score = min(t.organic_matter / 3.0, 1.0)
    m_score  = max(0.0, 1.0 - abs(t.moisture - 50.0) / 50.0)

    score = (
        ph_score  * 25
        + n_score * 20
        + p_score * 15
        + k_score * 15
        + om_score * 15
        + m_score * 10
    )
    return round(score, 2)


def _make_advisory(test: SoilTest, score: float) -> AdvisoryOut:
    """Rule-based crop advisory from soil parameters."""
    recs: list[str] = []
    crops: list[str] = []
    warnings: list[str] = []

    # --- pH guidance ---
    if test.ph < 5.5:
        recs.append("Apply agricultural lime to raise pH; soil is too acidic.")
        warnings.append(f"pH {test.ph:.1f} is severely acidic — most crops will struggle.")
    elif test.ph < 6.0:
        recs.append("Consider light liming to bring pH into the 6.0–7.0 range.")
    elif test.ph > 8.0:
        recs.append("Apply sulfur or gypsum to lower pH; soil is alkaline.")
        warnings.append(f"pH {test.ph:.1f} is alkaline — micronutrient lock-up is likely.")

    # --- Nitrogen ---
    if test.nitrogen < 100:
        recs.append("Apply nitrogen fertiliser (urea or ammonium nitrate) before planting.")
        warnings.append("Nitrogen is very low — expect stunted growth.")
    elif test.nitrogen < 200:
        recs.append("Supplement with moderate nitrogen; include a legume cover crop to fix N naturally.")

    # --- Phosphorus ---
    if test.phosphorus < 20:
        recs.append("Apply superphosphate or DAP to boost phosphorus for root development.")
        warnings.append("Critical phosphorus deficiency — seedling establishment will be poor.")
    elif test.phosphorus < 40:
        recs.append("Moderate phosphorus application recommended.")

    # --- Potassium ---
    if test.potassium < 100:
        recs.append("Apply muriate of potash (MOP) to build potassium reserves.")
        warnings.append("Low potassium increases susceptibility to disease and drought stress.")
    elif test.potassium < 200:
        recs.append("Light potassium top-dressing is beneficial.")

    # --- Organic matter ---
    if test.organic_matter < 1.0:
        recs.append("Incorporate compost or farmyard manure to build organic matter.")
        warnings.append("Very low organic matter — soil structure and water retention are poor.")
    elif test.organic_matter < 2.0:
        recs.append("Add compost/manure annually to improve soil health long-term.")

    # --- Moisture ---
    if test.moisture < 20:
        recs.append("Irrigate before planting; soil is very dry.")
        warnings.append("Low soil moisture — seed germination will be unreliable.")
    elif test.moisture > 80:
        recs.append("Improve drainage (raised beds or tile drains) to avoid waterlogging.")
        warnings.append("Excess moisture — risk of root rot and anaerobic conditions.")

    # --- Crop suitability (simple rule set) ---
    ph = test.ph
    n  = test.nitrogen
    p  = test.phosphorus

    if 5.5 <= ph <= 6.5 and n >= 150 and p >= 30:
        crops.extend(["Rice", "Maize", "Sugarcane"])
    if 6.0 <= ph <= 7.5 and n >= 100:
        crops.extend(["Wheat", "Barley", "Oats"])
    if 5.8 <= ph <= 6.8 and test.organic_matter >= 1.5:
        crops.extend(["Potato", "Tomato", "Pepper"])
    if 6.0 <= ph <= 7.0:
        crops.extend(["Soybean", "Groundnut", "Chickpea"])
    if ph < 6.0:
        crops.extend(["Blueberry", "Tea", "Pineapple"])
    if ph > 7.0:
        crops.extend(["Barley", "Alfalfa", "Asparagus"])
    if not crops:
        crops.append("Consult a local agronomist — conditions are outside standard thresholds.")

    seen: set[str] = set()
    unique_crops = [c for c in crops if not (c in seen or seen.add(c))]

    return AdvisoryOut(
        soil_test_id=test.id,
        health_score=score,
        recommendations=recs,
        suitable_crops=unique_crops,
        warnings=warnings,
    )


def _get_farmer_soil_test_or_404(test_id: int, current_farmer: Farmer, db: Session) -> SoilTest:
    """Retrieve soil test verifying that the associated field belongs to the current farmer."""
    obj = db.get(SoilTest, test_id)
    if not obj:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil test not found")
    # Strictly require positive ownership match — treat unclaimed (farmer_id IS NULL) as inaccessible
    if not obj.field or obj.field.farmer_id != current_farmer.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil test not found")
    return obj


def _get_soil_test_for_owner_or_reviewer_or_404(test_id: int, current_farmer: Farmer, db: Session) -> SoilTest:
    """Allow field owner OR authorized reviewer to inspect evidence; return 404 for all other farmers."""
    obj = db.get(SoilTest, test_id)
    if not obj or not obj.field:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil test not found")
    if obj.field.farmer_id == current_farmer.id or bool(current_farmer.is_reviewer):
        return obj
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil test not found")


def _can_attach_or_replace_evidence(obj: SoilTest) -> bool:
    if not obj.lab_evidence_ref:
        return True
    return normalize_evidence_review_status(obj.evidence_review_status) == "EVIDENCE_REJECTED"


# ---------------------------------------------------------------------------
# Routes (Authenticated)
# ---------------------------------------------------------------------------

@router.post("/fields/{field_id}/soil-tests", response_model=SoilTestOut, status_code=status.HTTP_201_CREATED)
def create_soil_test(
    field_id: int,
    body: SoilTestIn,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Stores soil parameters for a field owned by the authenticated farmer, with optional image pairing."""
    field = get_farmer_field_or_404(field_id, current_farmer, db)
    data = body.model_dump()
    image_id = data.pop("image_id", None)
    raw_status = data.get("verification_status")
    if raw_status is None:
        data["verification_status"] = "user_entered_unverified"
    else:
        normalized_status = raw_status.strip().lower()
        if normalized_status == "laboratory_verified":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only an authorized laboratory verification workflow may assign 'laboratory_verified'.",
            )
        if normalized_status not in CLIENT_CREATABLE_VERIFICATION_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=f"Unsupported verification_status '{raw_status}'. Allowed client values: {CLIENT_CREATABLE_VERIFICATION_STATUSES}.",
            )
        data["verification_status"] = normalized_status

    paired_image: SoilImage | None = None
    if image_id is not None:
        paired_image = db.get(SoilImage, image_id)
        if not paired_image or not paired_image.field or paired_image.field.farmer_id != current_farmer.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil image not found")
        if paired_image.field_id != field.id:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Soil image must belong to the same field as the soil test",
            )
        if paired_image.soil_test_id is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Soil image is already paired with another soil test",
            )

    obj = SoilTest(field_id=field.id, **data)
    db.add(obj)
    db.flush()

    if paired_image is not None:
        paired_image.soil_test_id = obj.id
        analyses = db.scalars(
            select(AnalysisResult).where(
                AnalysisResult.image_id == paired_image.id,
                AnalysisResult.soil_test_id.is_(None),
            )
        ).all()
        for ar in analyses:
            ar.soil_test_id = obj.id

    # Persist rule-based NPK deficiency diagnosis when all 3 macronutrients use supported mg/kg or ppm units
    n_unit = (obj.nitrogen_unit or "kg/ha").strip().lower()
    p_unit = (obj.phosphorus_unit or "kg/ha").strip().lower()
    k_unit = (obj.potassium_unit or "kg/ha").strip().lower()
    if n_unit == p_unit == k_unit and n_unit in ("mg/kg", "ppm"):
        resp = classify_npk_deficiency(
            nitrogen=obj.nitrogen,
            phosphorus=obj.phosphorus,
            potassium=obj.potassium,
            ph=obj.ph,
            organic_matter=obj.organic_matter,
        )
        diag_dict = _serialize_npk_diagnosis(resp, unit=n_unit, soil_test_id=obj.id)
        db.add(
            AnalysisResult(
                field_id=field.id,
                soil_test_id=obj.id,
                result={
                    "analysis_type": "npk_deficiency_rule_based",
                    "unit": n_unit,
                    "diagnosis": diag_dict,
                },
            )
        )

    db.commit()
    db.refresh(obj)
    return _enrich(obj, db=db)


@router.get("/fields/{field_id}/soil-tests", response_model=list[SoilTestOut])
def list_soil_tests_for_field(
    field_id: int,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """History for one field (strictly owned by authenticated farmer), newest first."""
    field = get_farmer_field_or_404(field_id, current_farmer, db)
    num_map = _get_farmer_test_number_map(current_farmer.id, db)
    rows = db.scalars(
        select(SoilTest)
        .where(SoilTest.field_id == field.id)
        .order_by(SoilTest.tested_at.desc(), SoilTest.id.desc())
    ).all()
    return [_enrich(r, test_number=num_map.get(r.id), db=db) for r in rows]


@router.get("/soil-tests", response_model=list[SoilTestOut])
def list_soil_tests(
    field_id: int | None = Query(default=None, description="Optional field ID filter. If omitted, returns all soil tests for the authenticated farmer across all fields."),
    limit: int | None = Query(default=None, ge=1, description="Optional maximum number of records to return"),
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """GET /api/soil-tests — flat query returning all soil tests for the authenticated farmer, newest first."""
    num_map = _get_farmer_test_number_map(current_farmer.id, db)
    stmt = (
        select(SoilTest)
        .join(Field, SoilTest.field_id == Field.id)
        .where(Field.farmer_id == current_farmer.id)
    )
    if field_id is not None:
        get_farmer_field_or_404(field_id, current_farmer, db)
        stmt = stmt.where(SoilTest.field_id == field_id)

    stmt = stmt.order_by(SoilTest.tested_at.desc(), SoilTest.id.desc())
    if limit is not None:
        stmt = stmt.limit(limit)

    rows = db.scalars(stmt).all()
    return [_enrich(r, test_number=num_map.get(r.id), db=db) for r in rows]


@router.get("/soil-tests/trends", response_model=SoilTrendResponseOut)
def get_soil_test_trends(
    field_id: int | None = Query(default=None, description="Optional field ID filter for historical trend analysis"),
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Historical Soil Trend Analysis – Not an ML Forecast (strictly owned by authenticated farmer)."""
    field_name: str | None = None
    stmt = (
        select(SoilTest)
        .join(Field, SoilTest.field_id == Field.id)
        .where(Field.farmer_id == current_farmer.id)
    )
    if field_id is not None:
        field = get_farmer_field_or_404(field_id, current_farmer, db)
        field_name = field.name
        stmt = stmt.where(SoilTest.field_id == field.id)

    stmt = stmt.order_by(SoilTest.tested_at.asc(), SoilTest.id.asc())
    rows = db.scalars(stmt).all()
    return compute_historical_soil_trends(
        rows,
        field_id=field_id,
        field_name=field_name,
        health_score_fn=_compute_health_score,
    )


@router.get("/soil-tests/{test_id}", response_model=SoilTestOut)
def get_soil_test(
    test_id: int,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Retrieve single soil test (strictly owned by authenticated farmer)."""
    obj = _get_farmer_soil_test_or_404(test_id, current_farmer, db)
    num_map = _get_farmer_test_number_map(current_farmer.id, db)
    return _enrich(obj, test_number=num_map.get(obj.id), db=db)


@router.get("/soil-tests/{test_id}/advisory", response_model=AdvisoryOut)
def get_advisory(
    test_id: int,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Rule-based crop recommendations derived from recorded soil parameters (strictly owned)."""
    obj = _get_farmer_soil_test_or_404(test_id, current_farmer, db)
    score = _compute_health_score(obj)
    return _make_advisory(obj, score)


@router.post("/soil-tests/{test_id}/evidence", response_model=EvidenceMetadataOut, status_code=status.HTTP_201_CREATED)
async def upload_lab_evidence(
    test_id: int,
    file: UploadFile = File(...),
    lab_report_id: str = Form(..., min_length=1, max_length=120),
    laboratory_name: str = Form(..., min_length=1, max_length=160),
    soil_sample_id: int | None = Form(default=None),
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Upload private laboratory evidence (PDF/JPEG/PNG) without auto-verifying measurements."""
    # 1-2. Authenticate & verify soil-test ownership (non-locking pre-check)
    obj = _get_farmer_soil_test_or_404(test_id, current_farmer, db)
    if not _can_attach_or_replace_evidence(obj):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Laboratory evidence is already attached to this soil test and cannot be overwritten.",
        )

    clean_report_id = lab_report_id.strip()
    clean_lab_name = laboratory_name.strip()
    if not clean_report_id or not clean_lab_name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="lab_report_id and laboratory_name must not be blank.",
        )

    if soil_sample_id is not None:
        sample = db.get(SoilSample, soil_sample_id)
        if not sample or sample.field_id != obj.field_id:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="SoilSample not found on this field.",
            )
        if obj.soil_sample_id is not None and obj.soil_sample_id != soil_sample_id:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Soil test is already linked to a different SoilSample.",
            )

    # 3-4. Read & validate upload + compute SHA-256 BEFORE acquiring DB row lock
    max_bytes = config.MAX_EVIDENCE_MB * 1024 * 1024
    raw = await file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Evidence file exceeds maximum size of {config.MAX_EVIDENCE_MB} MB.",
        )

    try:
        ev = validate_evidence_bytes(raw)
    except EvidenceValidationError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(e))

    existing_dup_id = db.scalar(
        select(SoilTest.id).where(SoilTest.evidence_sha256 == ev.sha256)
    )
    if existing_dup_id is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Duplicate laboratory evidence file detected (SHA-256 already registered).",
        )

    # 5. Save file atomically using unique request-scoped path
    rel_path = storage.save_evidence(obj.field_id, ev.ext, ev.data)
    submitted_at = datetime.now(timezone.utc)

    # 6-11. Short DB critical section with row lock on PostgreSQL
    try:
        stmt = (
            select(SoilTest)
            .where(SoilTest.id == test_id)
            .execution_options(populate_existing=True)
        )
        bind = db.get_bind()
        if bind is not None and bind.dialect.name != "sqlite":
            stmt = stmt.with_for_update()
        locked_obj = db.scalar(stmt)
        if not locked_obj or not locked_obj.field or locked_obj.field.farmer_id != current_farmer.id:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil test not found")
        if not _can_attach_or_replace_evidence(locked_obj):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Laboratory evidence is already attached to this soil test and cannot be overwritten.",
            )
        if soil_sample_id is not None:
            if locked_obj.soil_sample_id is not None and locked_obj.soil_sample_id != soil_sample_id:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Soil test is already linked to a different SoilSample.",
                )
            locked_obj.soil_sample_id = soil_sample_id

        locked_obj.lab_report_id = clean_report_id
        locked_obj.laboratory_name = clean_lab_name
        locked_obj.lab_evidence_ref = rel_path
        locked_obj.evidence_review_status = "PENDING_EVIDENCE_REVIEW"
        locked_obj.verification_status = "user_entered_unverified"
        locked_obj.evidence_reviewer_id = None
        locked_obj.evidence_review_date = None
        locked_obj.rejection_reason = None
        locked_obj.evidence_sha256 = ev.sha256
        locked_obj.evidence_content_type = ev.content_type
        locked_obj.evidence_size_bytes = ev.size_bytes
        locked_obj.evidence_submitted_by_farmer_id = current_farmer.id
        locked_obj.evidence_submitted_at = submitted_at

        db.commit()
        db.refresh(locked_obj)
    except IntegrityError:
        db.rollback()
        storage.delete_evidence(rel_path)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Duplicate laboratory evidence file detected (SHA-256 already registered).",
        )
    except Exception:
        db.rollback()
        storage.delete_evidence(rel_path)
        raise

    return EvidenceMetadataOut(
        soil_test_id=locked_obj.id,
        field_id=locked_obj.field_id,
        soil_sample_id=locked_obj.soil_sample_id,
        lab_report_id=locked_obj.lab_report_id,
        laboratory_name=locked_obj.laboratory_name,
        lab_evidence_ref=locked_obj.lab_evidence_ref,
        evidence_review_status=normalize_evidence_review_status(locked_obj.evidence_review_status) or "PENDING_EVIDENCE_REVIEW",
        verification_status=locked_obj.verification_status,
        evidence_sha256=locked_obj.evidence_sha256,
        submitted_by_farmer_id=locked_obj.evidence_submitted_by_farmer_id,
        submitted_at=locked_obj.evidence_submitted_at.isoformat() if locked_obj.evidence_submitted_at else submitted_at.isoformat(),
        content_type=locked_obj.evidence_content_type,
        size_bytes=locked_obj.evidence_size_bytes,
    )


@router.get("/soil-tests/{test_id}/evidence", response_model=EvidenceMetadataOut)
def get_lab_evidence_metadata(
    test_id: int,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Retrieve private laboratory evidence metadata (owner or authorized reviewer)."""
    obj = _get_soil_test_for_owner_or_reviewer_or_404(test_id, current_farmer, db)
    if not obj.lab_evidence_ref:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No laboratory evidence attached.")
    legacy_meta = storage.get_legacy_evidence_metadata_by_ref(obj.lab_evidence_ref) or {}
    submitted_at_str = (
        obj.evidence_submitted_at.isoformat()
        if obj.evidence_submitted_at is not None
        else legacy_meta.get("submitted_at")
    )
    return EvidenceMetadataOut(
        soil_test_id=obj.id,
        field_id=obj.field_id,
        soil_sample_id=obj.soil_sample_id,
        lab_report_id=obj.lab_report_id or "",
        laboratory_name=obj.laboratory_name or "",
        lab_evidence_ref=obj.lab_evidence_ref,
        evidence_review_status=normalize_evidence_review_status(obj.evidence_review_status) or "PENDING_EVIDENCE_REVIEW",
        verification_status=obj.verification_status,
        evidence_sha256=obj.evidence_sha256 or legacy_meta.get("sha256"),
        submitted_by_farmer_id=obj.evidence_submitted_by_farmer_id or legacy_meta.get("submitted_by_farmer_id"),
        submitted_at=submitted_at_str,
        content_type=obj.evidence_content_type or legacy_meta.get("content_type"),
        size_bytes=obj.evidence_size_bytes if obj.evidence_size_bytes is not None else legacy_meta.get("size_bytes"),
    )


@router.get("/soil-tests/{test_id}/evidence/file")
def download_lab_evidence_file(
    test_id: int,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Download private laboratory evidence file (owner or authorized reviewer, path-traversal guarded)."""
    obj = _get_soil_test_for_owner_or_reviewer_or_404(test_id, current_farmer, db)
    if not obj.lab_evidence_ref:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No laboratory evidence attached.")
    try:
        raw = storage.read_evidence(obj.lab_evidence_ref)
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evidence file missing on disk.")
    legacy_meta = {}
    if not obj.evidence_content_type:
        legacy_meta = storage.get_legacy_evidence_metadata_by_ref(obj.lab_evidence_ref) or {}
    media_type = obj.evidence_content_type or legacy_meta.get("content_type") or "application/octet-stream"
    safe_filename = Path(obj.lab_evidence_ref).name
    return Response(
        content=raw,
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Content-Disposition": f'attachment; filename="{safe_filename}"',
        },
    )


def _lock_soil_test_for_review(test_id: int, reviewer: Farmer, db: Session) -> SoilTest:
    """Lock SoilTest row (with_for_update + populate_existing) and enforce review preconditions."""
    stmt = (
        select(SoilTest)
        .where(SoilTest.id == test_id)
        .execution_options(populate_existing=True)
    )
    bind = db.get_bind()
    if bind is not None and bind.dialect.name != "sqlite":
        stmt = stmt.with_for_update()
    locked_obj = db.scalar(stmt)
    if not locked_obj or not locked_obj.field:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil test not found.")
    if not locked_obj.lab_evidence_ref:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No laboratory evidence attached.")
    if (
        not locked_obj.evidence_sha256
        or not locked_obj.lab_report_id
        or not locked_obj.laboratory_name
        or locked_obj.evidence_submitted_by_farmer_id is None
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Evidence metadata is incomplete and cannot be reviewed.",
        )
    if (
        locked_obj.evidence_submitted_by_farmer_id == reviewer.id
        or locked_obj.field.farmer_id == reviewer.id
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Reviewers cannot approve or reject evidence they submitted or own.",
        )
    if normalize_evidence_review_status(locked_obj.evidence_review_status) != "PENDING_EVIDENCE_REVIEW":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only pending laboratory evidence can be reviewed.",
        )
    return locked_obj


@router.get("/reviewer/evidence/pending", response_model=list[PendingEvidenceItemOut])
def list_pending_evidence_for_reviewer(
    reviewer: Farmer = Depends(get_current_reviewer),
    db: Session = Depends(get_db),
):
    """List pending laboratory evidence items excluding tests submitted or owned by the reviewer."""
    stmt = (
        select(SoilTest)
        .join(Field, SoilTest.field_id == Field.id)
        .where(
            SoilTest.lab_evidence_ref.is_not(None),
            SoilTest.evidence_review_status == "PENDING_EVIDENCE_REVIEW",
            Field.farmer_id != reviewer.id,
            or_(
                SoilTest.evidence_submitted_by_farmer_id.is_(None),
                SoilTest.evidence_submitted_by_farmer_id != reviewer.id,
            ),
        )
        .order_by(SoilTest.id.asc())
    )
    rows = db.scalars(stmt).all()
    return [
        PendingEvidenceItemOut(
            soil_test_id=row.id,
            field_id=row.field_id,
            soil_sample_id=row.soil_sample_id,
            lab_report_id=row.lab_report_id,
            laboratory_name=row.laboratory_name,
            lab_evidence_ref=row.lab_evidence_ref,
            evidence_review_status=normalize_evidence_review_status(row.evidence_review_status) or "PENDING_EVIDENCE_REVIEW",
            evidence_sha256=row.evidence_sha256,
            submitted_by_farmer_id=row.evidence_submitted_by_farmer_id,
            submitted_at=row.evidence_submitted_at,
        )
        for row in rows
    ]


@router.post("/soil-tests/{test_id}/evidence/approve", response_model=EvidenceReviewOut)
def approve_lab_evidence(
    test_id: int,
    reviewer: Farmer = Depends(get_current_reviewer),
    db: Session = Depends(get_db),
):
    """Approve pending laboratory evidence after verifying file readability and live SHA-256."""
    locked_obj = _lock_soil_test_for_review(test_id, reviewer, db)

    try:
        raw = storage.read_evidence(locked_obj.lab_evidence_ref)
    except (FileNotFoundError, OSError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evidence file missing or unreadable on disk.",
        )

    live_sha256 = hashlib.sha256(raw).hexdigest()
    if live_sha256 != locked_obj.evidence_sha256:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Evidence file SHA-256 mismatch on disk; cannot approve.",
        )

    reviewed_at = datetime.now(timezone.utc)
    locked_obj.evidence_review_status = "EVIDENCE_APPROVED"
    locked_obj.verification_status = "laboratory_verified"
    locked_obj.evidence_reviewer_id = reviewer.id
    locked_obj.evidence_review_date = reviewed_at
    locked_obj.rejection_reason = None

    event = EvidenceReviewEvent(
        soil_test_id=locked_obj.id,
        reviewer_id=reviewer.id,
        evidence_sha256=locked_obj.evidence_sha256,
        lab_evidence_ref=locked_obj.lab_evidence_ref,
        decision="EVIDENCE_APPROVED",
        rejection_reason=None,
        reviewed_at=reviewed_at,
    )
    db.add(event)
    db.commit()
    db.refresh(locked_obj)
    db.refresh(event)

    return EvidenceReviewOut(
        soil_test_id=locked_obj.id,
        field_id=locked_obj.field_id,
        evidence_review_status=locked_obj.evidence_review_status,
        verification_status=locked_obj.verification_status,
        evidence_reviewer_id=locked_obj.evidence_reviewer_id,
        evidence_review_date=locked_obj.evidence_review_date,
        rejection_reason=locked_obj.rejection_reason,
        evidence_sha256=locked_obj.evidence_sha256,
        review_event=EvidenceReviewEventOut.model_validate(event),
    )


@router.post("/soil-tests/{test_id}/evidence/reject", response_model=EvidenceReviewOut)
def reject_lab_evidence(
    test_id: int,
    body: EvidenceRejectIn,
    reviewer: Farmer = Depends(get_current_reviewer),
    db: Session = Depends(get_db),
):
    """Reject pending laboratory evidence with a mandatory non-blank reason."""
    clean_reason = body.rejection_reason.strip()
    if not clean_reason:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="rejection_reason must not be blank.",
        )

    locked_obj = _lock_soil_test_for_review(test_id, reviewer, db)

    reviewed_at = datetime.now(timezone.utc)
    locked_obj.evidence_review_status = "EVIDENCE_REJECTED"
    if not locked_obj.verification_status or locked_obj.verification_status == "laboratory_verified":
        locked_obj.verification_status = "user_entered_unverified"
    locked_obj.evidence_reviewer_id = reviewer.id
    locked_obj.evidence_review_date = reviewed_at
    locked_obj.rejection_reason = clean_reason

    event = EvidenceReviewEvent(
        soil_test_id=locked_obj.id,
        reviewer_id=reviewer.id,
        evidence_sha256=locked_obj.evidence_sha256,
        lab_evidence_ref=locked_obj.lab_evidence_ref,
        decision="EVIDENCE_REJECTED",
        rejection_reason=clean_reason,
        reviewed_at=reviewed_at,
    )
    db.add(event)
    db.commit()
    db.refresh(locked_obj)
    db.refresh(event)

    return EvidenceReviewOut(
        soil_test_id=locked_obj.id,
        field_id=locked_obj.field_id,
        evidence_review_status=locked_obj.evidence_review_status,
        verification_status=locked_obj.verification_status,
        evidence_reviewer_id=locked_obj.evidence_reviewer_id,
        evidence_review_date=locked_obj.evidence_review_date,
        rejection_reason=locked_obj.rejection_reason,
        evidence_sha256=locked_obj.evidence_sha256,
        review_event=EvidenceReviewEventOut.model_validate(event),
    )
