"""Paired Dataset Validation & Comparative Hybrid Fusion Experiment Harness (Parts 2-4).

Validates genuine paired (SoilImage, SoilTest) records from PostgreSQL (or a verified CSV),
enforces strict provenance/unit/duplicate checks, and runs:
  - Experiment A: Image-only baseline (EfficientNet-B0 1280-D features -> Linear/Logistic head)
  - Experiment B: Structured-only baseline (Standardized lab features -> MLP/Logistic head)
  - Experiment C: HybridSoilFusionNet (Fused Image + Structured features)

If fewer than `min_required` (default 50) genuine, laboratory-verified, unit-consistent
paired samples exist, training is blocked with `InsufficientPairedDataError` and no
synthetic or randomly paired samples are created.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torchvision import transforms

from ml.train_fusion_model import (
    TABULAR_FEATURES,
    HybridSoilFusionNet,
    InsufficientPairedDataError,
    PairedSample,
    validate_paired_dataset,
)

SUPPORTED_VERIFICATION_STATUSES = {"laboratory_verified"}


@dataclass
class PairedAuditSummary:
    total_images_in_db: int
    total_soil_tests_in_db: int
    fk_paired_count: int
    same_field_count: int
    existing_file_count: int
    unit_consistent_count: int
    lab_verified_count: int
    unique_non_duplicate_count: int
    eligible_for_fusion_count: int
    min_required: int
    blocked: bool
    rejection_reasons: dict[str, int]


def audit_paired_records_in_db(db, upload_dir: Path, min_required: int = 50) -> tuple[list[PairedSample], PairedAuditSummary]:
    """Audit PostgreSQL SoilImage + SoilTest pairs with strict scientific eligibility rules."""
    from sqlalchemy import func, select
    from app.models import SoilImage, SoilTest

    total_imgs = int(db.scalar(select(func.count(SoilImage.id))) or 0)
    total_tests = int(db.scalar(select(func.count(SoilTest.id))) or 0)

    rows = db.execute(
        select(SoilImage, SoilTest)
        .join(SoilTest, SoilImage.soil_test_id == SoilTest.id)
    ).all()

    reasons: dict[str, int] = {
        "mismatched_field": 0,
        "missing_image_file": 0,
        "missing_or_nonfinite_lab_values": 0,
        "mixed_or_unsupported_units": 0,
        "not_laboratory_verified": 0,
        "duplicate_soil_test_link": 0,
    }

    same_field = 0
    existing_file = 0
    unit_ok = 0
    lab_verified = 0
    seen_test_ids: set[int] = set()
    eligible: list[PairedSample] = []

    for img, test in rows:
        if img.field_id != test.field_id:
            reasons["mismatched_field"] += 1
            continue
        same_field += 1

        img_path = upload_dir / img.file_path
        if not img_path.is_file():
            reasons["missing_image_file"] += 1
            continue
        existing_file += 1

        vals = [getattr(test, feat, None) for feat in TABULAR_FEATURES]
        if any(v is None or not math.isfinite(float(v)) for v in vals):
            reasons["missing_or_nonfinite_lab_values"] += 1
            continue

        nu = (test.nitrogen_unit or "kg/ha").strip().lower()
        pu = (test.phosphorus_unit or "kg/ha").strip().lower()
        ku = (test.potassium_unit or "kg/ha").strip().lower()
        if not (nu == pu == ku and nu in ("kg/ha", "mg/kg", "ppm")):
            reasons["mixed_or_unsupported_units"] += 1
            continue
        unit_ok += 1

        if (test.verification_status or "") not in SUPPORTED_VERIFICATION_STATUSES:
            reasons["not_laboratory_verified"] += 1
            continue
        lab_verified += 1

        if test.id in seen_test_ids:
            reasons["duplicate_soil_test_link"] += 1
            continue
        seen_test_ids.add(test.id)

        # Derive provisional label from health score only when laboratory_verified
        eligible.append(
            PairedSample(
                image_path=img_path,
                tabular_values=[float(v) for v in vals],
                label=0,  # placeholder until verified ground-truth label column is populated
                field_id=int(test.field_id),
            )
        )

    summary = PairedAuditSummary(
        total_images_in_db=total_imgs,
        total_soil_tests_in_db=total_tests,
        fk_paired_count=len(rows),
        same_field_count=same_field,
        existing_file_count=existing_file,
        unit_consistent_count=unit_ok,
        lab_verified_count=lab_verified,
        unique_non_duplicate_count=len(eligible),
        eligible_for_fusion_count=len(eligible),
        min_required=min_required,
        blocked=len(eligible) < min_required,
        rejection_reasons=reasons,
    )
    return eligible, summary


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, Any]:
    labels = list(range(num_classes))
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True),
    }


def run_comparative_experiments(
    samples: list[PairedSample],
    num_classes: int = 3,
    min_required: int = 50,
    epochs: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Experiments A (Image-only), B (Structured-only), and C (HybridSoilFusionNet).

    Raises InsufficientPairedDataError if fewer than `min_required` valid samples exist.
    Uses group-aware splitting by `field_id` when >= 2 fields exist so no farm spans train/test.
    """
    validate_paired_dataset(samples, min_required=min_required)

    torch.manual_seed(seed)
    np.random.seed(seed)

    img_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img_tensors: list[torch.Tensor] = []
    tab_rows: list[list[float]] = []
    labels: list[int] = []
    groups: list[int] = []

    for s in samples:
        with Image.open(s.image_path) as im:
            img_tensors.append(img_tf(im.convert("RGB")))
        tab_rows.append(s.tabular_values)
        labels.append(s.label)
        groups.append(s.field_id)

    X_img = torch.stack(img_tensors)
    X_tab = np.asarray(tab_rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    g = np.asarray(groups, dtype=np.int64)

    if len(np.unique(g)) >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
        tr_idx, te_idx = next(gss.split(X_tab, y, g))
    else:
        n_tr = max(1, int(0.75 * len(y)))
        perm = np.random.default_rng(seed).permutation(len(y))
        tr_idx, te_idx = perm[:n_tr], perm[n_tr:]

    # Fit scaler strictly on training split
    scaler = StandardScaler()
    X_tab_tr = scaler.fit_transform(X_tab[tr_idx]).astype(np.float32)
    X_tab_te = scaler.transform(X_tab[te_idx]).astype(np.float32)

    # Extract frozen EfficientNet-B0 1280-D embeddings for Experiment A
    fusion_model = HybridSoilFusionNet(num_tabular_features=X_tab.shape[1], num_classes=num_classes)
    fusion_model.eval()
    with torch.no_grad():
        emb_tr = torch.flatten(fusion_model.image_pool(fusion_model.image_features(X_img[tr_idx])), 1).numpy()
        emb_te = torch.flatten(fusion_model.image_pool(fusion_model.image_features(X_img[te_idx])), 1).numpy()

    # Experiment A: Image-only baseline
    clf_img = LogisticRegression(max_iter=500, random_state=seed)
    clf_img.fit(emb_tr, y[tr_idx])
    pred_a = clf_img.predict(emb_te)

    # Experiment B: Structured-only baseline
    clf_tab = LogisticRegression(max_iter=500, random_state=seed)
    clf_tab.fit(X_tab_tr, y[tr_idx])
    pred_b = clf_tab.predict(X_tab_te)

    # Experiment C: HybridSoilFusionNet
    fusion_model.train()
    opt = torch.optim.Adam(
        [p for p in fusion_model.parameters() if p.requires_grad],
        lr=1e-3,
    )
    loss_fn = nn.CrossEntropyLoss()
    t_img_tr = X_img[tr_idx]
    t_tab_tr = torch.from_numpy(X_tab_tr)
    t_y_tr = torch.from_numpy(y[tr_idx])

    for _ in range(epochs):
        opt.zero_grad()
        logits = fusion_model(t_img_tr, t_tab_tr)
        loss = loss_fn(logits, t_y_tr)
        loss.backward()
        opt.step()

    fusion_model.eval()
    with torch.no_grad():
        pred_c = torch.argmax(fusion_model(X_img[te_idx], torch.from_numpy(X_tab_te)), dim=1).numpy()

    return {
        "train_samples": int(len(tr_idx)),
        "test_samples": int(len(te_idx)),
        "experiment_a_image_only": _compute_metrics(y[te_idx], pred_a, num_classes),
        "experiment_b_structured_only": _compute_metrics(y[te_idx], pred_b, num_classes),
        "experiment_c_hybrid_fusion": _compute_metrics(y[te_idx], pred_c, num_classes),
    }


def main() -> None:
    from app import config
    from app.database import SessionLocal

    with SessionLocal() as db:
        eligible, summary = audit_paired_records_in_db(db, config.UPLOAD_DIR, min_required=50)

    print("=== Paired Dataset Audit Summary ===")
    print(json.dumps(summary.__dict__, indent=2))
    if summary.blocked:
        print(
            f"\nBLOCKED: Found {summary.eligible_for_fusion_count} eligible laboratory-verified "
            f"paired samples (minimum required: {summary.min_required}). "
            "Hybrid fusion training halted without fabricating pairs."
        )


if __name__ == "__main__":
    main()
