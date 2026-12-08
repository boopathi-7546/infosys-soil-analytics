"""Soil sample registration and retrieval API with farmer ownership isolation."""
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..database import get_db
from ..models import Farmer, Field, SoilSample
from ..schemas import SoilSampleIn, SoilSampleOut
from ..services.auth import get_current_farmer
from .fields import get_farmer_field_or_404

router = APIRouter(prefix="/soil-samples", tags=["soil-samples"])


def get_farmer_soil_sample_or_404(
    sample_ref: str, current_farmer: Farmer, db: Session
) -> SoilSample:
    """Retrieve a SoilSample by integer ID or canonical sample_id, enforcing field ownership."""
    if sample_ref.isdigit():
        obj = db.get(SoilSample, int(sample_ref))
    else:
        obj = db.scalar(select(SoilSample).where(SoilSample.sample_id == sample_ref))
    if not obj or not obj.field or obj.field.farmer_id != current_farmer.id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Soil sample not found")
    return obj


@router.post("", response_model=SoilSampleOut, status_code=status.HTTP_201_CREATED)
def create_soil_sample(
    body: SoilSampleIn,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Register a physical soil sample for a field owned by the authenticated farmer."""
    field = get_farmer_field_or_404(body.field_id, current_farmer, db)

    clean_sample_id = body.sample_id.strip()
    clean_linkage_id = body.collection_linkage_id.strip()
    if not clean_sample_id or not clean_linkage_id:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="sample_id and collection_linkage_id must not be blank.",
        )

    if db.scalar(select(SoilSample.id).where(SoilSample.sample_id == clean_sample_id)) is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Soil sample with sample_id '{clean_sample_id}' already exists.",
        )
    if (
        db.scalar(
            select(SoilSample.id).where(SoilSample.collection_linkage_id == clean_linkage_id)
        )
        is not None
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Soil sample with collection_linkage_id '{clean_linkage_id}' already exists.",
        )

    obj = SoilSample(
        field_id=field.id,
        sample_id=clean_sample_id,
        collection_linkage_id=clean_linkage_id,
        sample_collected_at=body.sample_collected_at or datetime.now(timezone.utc),
        sample_depth_cm=body.sample_depth_cm,
        crop_type=body.crop_type.strip() if body.crop_type else None,
        crop_stage=body.crop_stage.strip() if body.crop_stage else None,
        consent_id=body.consent_id.strip() if body.consent_id else None,
    )
    try:
        db.add(obj)
        db.commit()
        db.refresh(obj)
    except IntegrityError:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Duplicate sample_id or collection_linkage_id.",
        )
    return obj


@router.get("", response_model=list[SoilSampleOut])
def list_soil_samples(
    field_id: int | None = Query(default=None, ge=1),
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """List physical soil samples owned by the authenticated farmer."""
    stmt = (
        select(SoilSample)
        .join(Field, SoilSample.field_id == Field.id)
        .where(Field.farmer_id == current_farmer.id)
    )
    if field_id is not None:
        get_farmer_field_or_404(field_id, current_farmer, db)
        stmt = stmt.where(SoilSample.field_id == field_id)
    stmt = stmt.order_by(SoilSample.id.desc())
    return db.scalars(stmt).all()


@router.get("/{sample_ref}", response_model=SoilSampleOut)
def get_soil_sample(
    sample_ref: str,
    current_farmer: Farmer = Depends(get_current_farmer),
    db: Session = Depends(get_db),
):
    """Retrieve a single physical soil sample owned by the authenticated farmer."""
    return get_farmer_soil_sample_or_404(sample_ref, current_farmer, db)

