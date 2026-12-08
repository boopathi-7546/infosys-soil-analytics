"""Phase 2 Controlled 3-Way NPK Experiment Runner (Image vs Tabular vs Hybrid).

Runs:
  - Experiment A: Image-only (EfficientNet-B0 1280-D frozen features -> LogisticRegression / Linear head)
  - Experiment B: Structured-only (Non-leaking tabular features -> RandomForest / XGBoost)
  - Experiment C: HybridNPKFusionNet

Gates strictly on genuine verified paired samples (`min_required=50` by default).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit

from ml.hybrid_npk_fusion import (
    EXPERIMENTS_DIR,
    NUTRIENTS,
    HybridNPKFusionNet,
    MultiTaskPairedSample,
    StructuredFeaturePreprocessor,
    compute_classification_metrics,
    load_image_tensor,
    set_reproducible_seed,
    train_hybrid_npk_experiment,
)
from ml.train_fusion_model import InsufficientPairedDataError


def run_three_way_npk_comparison(
    samples: list[MultiTaskPairedSample],
    *,
    experiment_id: str,
    seed: int = 42,
    min_required: int = 50,
    allow_small_test_run: bool = False,
    output_root: Path = EXPERIMENTS_DIR,
) -> dict[str, Any]:
    if not allow_small_test_run and len(samples) < min_required:
        raise InsufficientPairedDataError(
            f"3-way hybrid experiment blocked: {len(samples)} genuine paired samples available, "
            f"{min_required} required."
        )

    set_reproducible_seed(seed)
    groups = np.array([s.farm_group_id for s in samples])
    idx_all = np.arange(len(samples))
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_val_idx, test_idx = next(gss1.split(idx_all, groups=groups))

    tv_groups = groups[train_val_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr_rel, val_rel = next(gss2.split(train_val_idx, groups=tv_groups))
    tr_idx = train_val_idx[tr_rel]
    val_idx = train_val_idx[val_rel]

    train_s = [samples[i] for i in tr_idx]
    val_s = [samples[i] for i in val_idx]
    test_s = [samples[i] for i in test_idx]

    # Verify zero farm-group leakage
    assert set(s.farm_group_id for s in train_s).isdisjoint(s.farm_group_id for s in test_s)
    assert set(s.farm_group_id for s in val_s).isdisjoint(s.farm_group_id for s in test_s)

    # Experiment C: HybridNPKFusionNet
    hybrid_train = train_hybrid_npk_experiment(
        train_s,
        val_s,
        experiment_id=experiment_id,
        seed=seed,
        epochs=15 if not allow_small_test_run else 3,
        min_required=min_required,
        allow_small_test_run=allow_small_test_run,
        output_root=output_root,
    )

    prep = StructuredFeaturePreprocessor()
    X_tab_tr = prep.fit_transform(train_s)
    X_tab_te = prep.transform(test_s)

    model_c = HybridNPKFusionNet(num_tabular_features=X_tab_tr.shape[1])
    ckpt = torch.load(hybrid_train["checkpoint_path"], map_location="cpu", weights_only=False)
    model_c.load_state_dict(ckpt["model_state_dict"])
    model_c.eval()

    X_img_tr = torch.stack([load_image_tensor(s.image_path) for s in train_s])
    X_img_te = torch.stack([load_image_tensor(s.image_path) for s in test_s])

    with torch.no_grad():
        emb_tr = torch.flatten(model_c.image_pool(model_c.image_features(X_img_tr)), 1).numpy()
        emb_te = torch.flatten(model_c.image_pool(model_c.image_features(X_img_te)), 1).numpy()
        c_logits = model_c(X_img_te, torch.tensor(X_tab_te, dtype=torch.float32))

    comparison: dict[str, Any] = {}
    for nut in NUTRIENTS:
        y_tr = np.array([s.labels[nut] for s in train_s], dtype=int)
        y_te = np.array([s.labels[nut] for s in test_s], dtype=int)

        # Experiment A: Image-only
        clf_a = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
        clf_a.fit(emb_tr, y_tr)
        pred_a = clf_a.predict(emb_te)

        # Experiment B: Structured-only
        clf_b = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=seed)
        clf_b.fit(X_tab_tr, y_tr)
        pred_b = clf_b.predict(X_tab_te)

        # Experiment C: Hybrid
        pred_c = c_logits[nut].argmax(dim=1).numpy()

        comparison[nut] = {
            "A_image_only": compute_classification_metrics(y_te, pred_a),
            "B_tabular_only": compute_classification_metrics(y_te, pred_b),
            "C_hybrid_fusion": compute_classification_metrics(y_te, pred_c),
        }

    out = {
        "experiment_id": experiment_id,
        "seed": seed,
        "split_counts": {"train": len(train_s), "val": len(val_s), "test": len(test_s)},
        "unique_farms": len(set(groups)),
        "comparison": comparison,
        "status": hybrid_train["status"],
    }
    (output_root / experiment_id / "three_way_comparison.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


if __name__ == "__main__":
    import csv

    csv_path = Path("data/processed/hybrid_indian_soil/structured/verified_paired_indian.csv")
    rows = list(csv.DictReader(csv_path.read_text(encoding="utf-8").splitlines())) if csv_path.is_file() else []
    status_path = Path("reports/hybrid_indian_soil_pipeline/hybrid_experiment_status.json")
    status_path.parent.mkdir(parents=True, exist_ok=True)
    if len(rows) < 50:
        payload = {
            "status": "BLOCKED_INSUFFICIENT_GENUINE_PAIRED_DATA",
            "eligible_indian_paired_samples": len(rows),
            "min_required": 50,
            "reason": "Genuine raw-soil + approved lab pairs are unavailable; no synthetic pairs fabricated.",
        }
        status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2))
    else:
        print("Ready for genuine training.")

