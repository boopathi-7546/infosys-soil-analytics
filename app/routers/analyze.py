"""Unified multi-modal analysis router (POST /api/analyze)."""

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import Farmer
from ..schemas import UnifiedAnalyzeIn, UnifiedAnalyzeOut
from ..services.analysis import AnalysisInputError, run_unified_analysis
from ..services.auth import get_current_farmer
from ..services.soil_classifier import InvalidImagePredictionError, SoilModelError

router = APIRouter(tags=["Unified Analysis"])


@router.post("/analyze", response_model=UnifiedAnalyzeOut)
def unified_analyze(
    payload: UnifiedAnalyzeIn,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Run unified soil analysis across optional image CNN + structured soil test (deterministic late fusion)."""
    try:
        return run_unified_analysis(
            db=db,
            current_farmer=current_farmer,
            image_id=payload.image_id,
            soil_test_id=payload.soil_test_id,
            nitrogen=payload.nitrogen,
            phosphorus=payload.phosphorus,
            potassium=payload.potassium,
            ph=payload.ph,
            organic_matter=payload.organic_matter,
            moisture=payload.moisture,
            electrical_conductivity=payload.electrical_conductivity,
            sand_pct=payload.sand_pct,
            silt_pct=payload.silt_pct,
            clay_pct=payload.clay_pct,
            crop_type=payload.crop_type,
            region=payload.region,
        )
    except AnalysisInputError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except FileNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image file missing on disk")
    except InvalidImagePredictionError as e:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(e))
    except SoilModelError as e:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
