"""Database tables. Images are stored on disk; the DB keeps only their path + metadata."""
from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, func, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base

# JSONB on PostgreSQL, plain JSON elsewhere (e.g. SQLite in tests)
JsonType = JSON().with_variant(JSONB(), "postgresql")


class Farmer(Base):
    """Registered farmer account for authentication and data ownership."""
    __tablename__ = "farmers"

    id: Mapped[int] = mapped_column(primary_key=True)
    full_name: Mapped[str] = mapped_column(String(120))
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    hashed_password: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    google_id: Mapped[str | None] = mapped_column(String(255), nullable=True, unique=True, index=True)
    avatar_url: Mapped[str | None] = mapped_column(String(500), nullable=True)
    auth_provider: Mapped[str] = mapped_column(String(50), default="local")
    is_reviewer: Mapped[bool] = mapped_column(Boolean, default=False)

    fields: Mapped[list["Field"]] = relationship(back_populates="farmer", cascade="all, delete-orphan")


class Field(Base):
    """A farmer's field/plot. All records hang off a field so trends can be tracked per field."""
    __tablename__ = "fields"

    id: Mapped[int] = mapped_column(primary_key=True)
    farmer_id: Mapped[int | None] = mapped_column(
        ForeignKey("farmers.id", ondelete="SET NULL"), nullable=True, index=True
    )
    name: Mapped[str] = mapped_column(String(120))
    farmer_name: Mapped[str | None] = mapped_column(String(120))
    location: Mapped[str | None] = mapped_column(String(255))
    farm_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    village: Mapped[str | None] = mapped_column(String(120), nullable=True)
    district: Mapped[str | None] = mapped_column(String(120), nullable=True)
    state: Mapped[str | None] = mapped_column(String(120), nullable=True)
    latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    farmer: Mapped[Farmer | None] = relationship(back_populates="fields")
    soil_samples: Mapped[list["SoilSample"]] = relationship(back_populates="field", cascade="all, delete-orphan")
    soil_tests: Mapped[list["SoilTest"]] = relationship(back_populates="field", cascade="all, delete-orphan")
    images: Mapped[list["SoilImage"]] = relationship(back_populates="field", cascade="all, delete-orphan")
    analysis_results: Mapped[list["AnalysisResult"]] = relationship(back_populates="field", cascade="all, delete-orphan")


class SoilSample(Base):
    """Canonical physical soil sample linking 1..N raw-soil images with 0..1 primary lab assay (+ QC splits)."""
    __tablename__ = "soil_samples"

    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("fields.id", ondelete="CASCADE"), index=True)
    sample_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    collection_linkage_id: Mapped[str] = mapped_column(String(80), unique=True, index=True)
    sample_collected_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    sample_depth_cm: Mapped[float] = mapped_column(Float, default=15.0)
    crop_type: Mapped[str | None] = mapped_column(String(80), nullable=True)
    crop_stage: Mapped[str | None] = mapped_column(String(80), nullable=True)
    consent_id: Mapped[str | None] = mapped_column(String(80), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    field: Mapped[Field] = relationship(back_populates="soil_samples")
    images: Mapped[list["SoilImage"]] = relationship(back_populates="soil_sample")
    soil_tests: Mapped[list["SoilTest"]] = relationship(back_populates="soil_sample")


class SoilTest(Base):
    __tablename__ = "soil_tests"
    __table_args__ = (
        Index(
            "uq_soil_tests_evidence_sha256",
            "evidence_sha256",
            unique=True,
            sqlite_where=text("evidence_sha256 IS NOT NULL"),
            postgresql_where=text("evidence_sha256 IS NOT NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("fields.id", ondelete="CASCADE"), index=True)
    soil_sample_id: Mapped[int | None] = mapped_column(
        ForeignKey("soil_samples.id", ondelete="SET NULL"), nullable=True, index=True
    )
    is_qc_duplicate: Mapped[bool] = mapped_column(Boolean, default=False)
    nitrogen: Mapped[float] = mapped_column(Float)         # default unit: kg/ha
    phosphorus: Mapped[float] = mapped_column(Float)       # default unit: kg/ha
    potassium: Mapped[float] = mapped_column(Float)        # default unit: kg/ha
    nitrogen_unit: Mapped[str | None] = mapped_column(String(20), nullable=True)
    phosphorus_unit: Mapped[str | None] = mapped_column(String(20), nullable=True)
    potassium_unit: Mapped[str | None] = mapped_column(String(20), nullable=True)
    ph: Mapped[float] = mapped_column(Float)
    organic_matter: Mapped[float] = mapped_column(Float)   # %
    organic_carbon: Mapped[float | None] = mapped_column(Float, nullable=True)  # %
    moisture: Mapped[float] = mapped_column(Float)         # %
    testing_method: Mapped[str | None] = mapped_column(String(100), nullable=True)
    n_method: Mapped[str | None] = mapped_column(String(80), nullable=True)
    p_method: Mapped[str | None] = mapped_column(String(80), nullable=True)
    k_method: Mapped[str | None] = mapped_column(String(80), nullable=True)
    ph_method: Mapped[str | None] = mapped_column(String(80), nullable=True)
    oc_method: Mapped[str | None] = mapped_column(String(80), nullable=True)
    moisture_method: Mapped[str | None] = mapped_column(String(80), nullable=True)
    sample_depth_cm: Mapped[float | None] = mapped_column(Float, nullable=True)
    bulk_density: Mapped[float | None] = mapped_column(Float, nullable=True)
    bulk_density_unit: Mapped[str | None] = mapped_column(String(20), nullable=True)
    sample_collected_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    verification_status: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    lab_report_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    lab_evidence_ref: Mapped[str | None] = mapped_column(String(500), nullable=True)
    laboratory_name: Mapped[str | None] = mapped_column(String(160), nullable=True)
    evidence_review_status: Mapped[str | None] = mapped_column(String(40), nullable=True, index=True)
    evidence_reviewer_id: Mapped[int | None] = mapped_column(
        ForeignKey("farmers.id", ondelete="SET NULL"), nullable=True
    )
    evidence_review_date: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    rejection_reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    evidence_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    evidence_content_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    evidence_size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    evidence_submitted_by_farmer_id: Mapped[int | None] = mapped_column(
        ForeignKey("farmers.id", ondelete="SET NULL"), nullable=True
    )
    evidence_submitted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    notes: Mapped[str | None] = mapped_column(String(500))
    tested_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)

    field: Mapped[Field] = relationship(back_populates="soil_tests")
    soil_sample: Mapped[SoilSample | None] = relationship(back_populates="soil_tests")
    evidence_reviewer: Mapped[Farmer | None] = relationship(foreign_keys=[evidence_reviewer_id])
    images: Mapped[list["SoilImage"]] = relationship(back_populates="soil_test")
    review_events: Mapped[list["EvidenceReviewEvent"]] = relationship(
        back_populates="soil_test",
        cascade="all, delete-orphan",
        order_by="EvidenceReviewEvent.id.asc()",
    )


class SoilImage(Base):
    __tablename__ = "soil_images"
    __table_args__ = (
        Index(
            "uq_soil_images_sha256",
            "image_sha256",
            unique=True,
            sqlite_where=text("image_sha256 IS NOT NULL"),
            postgresql_where=text("image_sha256 IS NOT NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("fields.id", ondelete="CASCADE"), index=True)
    soil_test_id: Mapped[int | None] = mapped_column(
        ForeignKey("soil_tests.id", ondelete="SET NULL"), nullable=True, index=True
    )
    soil_sample_id: Mapped[int | None] = mapped_column(
        ForeignKey("soil_samples.id", ondelete="SET NULL"), nullable=True, index=True
    )
    photo_capture_stage: Mapped[str | None] = mapped_column(String(40), nullable=True)
    image_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    image_dhash: Mapped[str | None] = mapped_column(String(16), nullable=True, index=True)
    camera_device: Mapped[str | None] = mapped_column(String(120), nullable=True)
    lighting_condition: Mapped[str | None] = mapped_column(String(40), nullable=True)
    color_card_present: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    scale_ref_present: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    file_path: Mapped[str] = mapped_column(String(500))    # relative to UPLOAD_DIR
    original_filename: Mapped[str | None] = mapped_column(String(255))
    original_format: Mapped[str] = mapped_column(String(10))
    size_bytes: Mapped[int] = mapped_column(Integer)
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    blur_score: Mapped[float] = mapped_column(Float)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    field: Mapped[Field] = relationship(back_populates="images")
    soil_test: Mapped[SoilTest | None] = relationship(back_populates="images")
    soil_sample: Mapped[SoilSample | None] = relationship(back_populates="images")
    analysis_results: Mapped[list["AnalysisResult"]] = relationship(back_populates="image", cascade="all, delete-orphan")


class AnalysisResult(Base):
    """Filled in Milestone 2 (CNN + structured model output). Created now so the schema is stable."""
    __tablename__ = "analysis_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    field_id: Mapped[int] = mapped_column(ForeignKey("fields.id", ondelete="CASCADE"), index=True)
    image_id: Mapped[int | None] = mapped_column(ForeignKey("soil_images.id", ondelete="SET NULL"), index=True)
    soil_test_id: Mapped[int | None] = mapped_column(ForeignKey("soil_tests.id", ondelete="SET NULL"), index=True)
    result: Mapped[dict] = mapped_column(JsonType)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    field: Mapped[Field] = relationship(back_populates="analysis_results")
    image: Mapped[SoilImage | None] = relationship(back_populates="analysis_results")
    soil_test: Mapped[SoilTest | None] = relationship()


class EvidenceReviewEvent(Base):
    """Immutable append-only audit log of laboratory evidence review decisions."""
    __tablename__ = "evidence_review_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    soil_test_id: Mapped[int] = mapped_column(
        ForeignKey("soil_tests.id", ondelete="CASCADE"), index=True
    )
    reviewer_id: Mapped[int | None] = mapped_column(
        ForeignKey("farmers.id", ondelete="SET NULL"), nullable=True, index=True
    )
    evidence_sha256: Mapped[str] = mapped_column(String(64))
    lab_evidence_ref: Mapped[str] = mapped_column(String(500))
    decision: Mapped[str] = mapped_column(String(40))
    rejection_reason: Mapped[str | None] = mapped_column(String(500), nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    soil_test: Mapped[SoilTest] = relationship(back_populates="review_events")
    reviewer: Mapped[Farmer | None] = relationship(foreign_keys=[reviewer_id])
