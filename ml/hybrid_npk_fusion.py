"""Multi-task Hybrid Image + Structured Soil NPK Fusion Architecture & Pipeline (Phase 1).

Predicts Nitrogen (N), Phosphorus (P), and Potassium (K) deficiency classes
(Low / Medium / High) using:
  - Image branch: Frozen EfficientNet-B0 (1280-D -> 128-D normalized projection)
  - Structured branch: Non-leaking soil/context features -> Tabular MLP (64-D)
  - Fusion network: Concatenated [128 + 64] -> Fusion MLP -> Separate N, P, K heads

Never overwrites existing production checkpoints. Saves experimental runs under
`models/hybrid_fusion/experiments/<experiment_id>/`.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torchvision import transforms
from torchvision.models import efficientnet_b0

from ml.train_fusion_model import InsufficientPairedDataError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "models" / "hybrid_fusion" / "experiments"
SOIL_CNN_CHECKPOINT = PROJECT_ROOT / "models" / "soil_classifier" / "best_model.pth"

CLASSES_3 = ("Low", "Medium", "High")
NUTRIENTS = ("N", "P", "K")

# Strictly prediction-time features (no target N/P/K leakage)
NON_LEAKING_NUMERIC_FEATURES: tuple[str, ...] = (
    "ph",
    "electrical_conductivity",
    "organic_carbon",
    "organic_matter",
    "moisture",
    "clay_pct",
    "sand_pct",
    "silt_pct",
    "sample_depth_cm",
    "bulk_density",
)
NON_LEAKING_CAT_FEATURES: tuple[str, ...] = ("soil_texture", "crop_type")

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@dataclass
class MultiTaskPairedSample:
    sample_id: str
    farm_group_id: str
    image_path: Path | None
    numeric_features: dict[str, float | None]
    categorical_features: dict[str, str | None]
    labels: dict[str, int]  # {"N": 0|1|2, "P": 0|1|2, "K": 0|1|2}


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_image_tensor(image_path: Path | None, *, allow_missing: bool = False) -> torch.Tensor:
    if image_path is not None and image_path.is_file():
        with Image.open(image_path) as img:
            return IMAGE_TRANSFORM(img.convert("RGB"))
    if allow_missing:
        return torch.zeros(3, 224, 224, dtype=torch.float32)
    raise FileNotFoundError(f"Missing soil image: {image_path}")


class StructuredFeaturePreprocessor:
    """Fits imputer, scaler, and one-hot encoder strictly on training samples."""

    def __init__(
        self,
        num_cols: tuple[str, ...] = NON_LEAKING_NUMERIC_FEATURES,
        cat_cols: tuple[str, ...] = NON_LEAKING_CAT_FEATURES,
    ):
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.pipeline = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline([
                        ("imp", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]),
                    self.num_cols,
                ),
                (
                    "cat",
                    Pipeline([
                        ("imp", SimpleImputer(strategy="constant", fill_value="Unknown")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]),
                    self.cat_cols,
                ),
            ],
            remainder="drop",
        )
        self.feature_names_: list[str] = []

    def _to_dataframe(self, samples: list[MultiTaskPairedSample]):
        import pandas as pd

        rows = []
        for s in samples:
            row: dict[str, Any] = {}
            for c in self.num_cols:
                v = s.numeric_features.get(c)
                row[c] = float(v) if (v is not None and math.isfinite(float(v))) else np.nan
            for c in self.cat_cols:
                v = s.categorical_features.get(c)
                row[c] = str(v).strip() if (v is not None and str(v).strip()) else "Unknown"
            rows.append(row)
        return pd.DataFrame(rows)

    def fit_transform(self, samples: list[MultiTaskPairedSample]) -> np.ndarray:
        df = self._to_dataframe(samples)
        arr = self.pipeline.fit_transform(df).astype(np.float32)
        self.feature_names_ = [
            name.replace("num__", "").replace("cat__", "")
            for name in self.pipeline.get_feature_names_out()
        ]
        return np.nan_to_num(arr, nan=0.0)

    def transform(self, samples: list[MultiTaskPairedSample]) -> np.ndarray:
        df = self._to_dataframe(samples)
        arr = self.pipeline.transform(df).astype(np.float32)
        return np.nan_to_num(arr, nan=0.0)


def _load_soil_backbone(pretrained_path: Path | None = None) -> tuple[nn.Module, nn.Module]:
    backbone = efficientnet_b0(weights=None)
    if pretrained_path is not None and pretrained_path.is_file():
        ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        if isinstance(state, dict):
            backbone.load_state_dict(state, strict=False)
    for p in backbone.features.parameters():
        p.requires_grad = False
    return backbone.features, backbone.avgpool


class HybridNPKFusionNet(nn.Module):
    """Multi-task fusion network predicting N, P, and K deficiency classes."""

    def __init__(
        self,
        num_tabular_features: int,
        pretrained_backbone_path: Path | None = None,
        num_classes: int = 3,
    ):
        super().__init__()
        self.image_features, self.image_pool = _load_soil_backbone(pretrained_backbone_path)
        self.image_proj = nn.Sequential(
            nn.Linear(1280, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.tabular_encoder = nn.Sequential(
            nn.Linear(num_tabular_features, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.fusion_net = nn.Sequential(
            nn.Linear(128 + 64, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.head_n = nn.Linear(128, num_classes)
        self.head_p = nn.Linear(128, num_classes)
        self.head_k = nn.Linear(128, num_classes)

    def forward_with_embeddings(
        self, image_tensor: torch.Tensor, tabular_tensor: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            feat_map = self.image_features(image_tensor)
            raw_img = torch.flatten(self.image_pool(feat_map), 1)
        img_emb = self.image_proj(raw_img)
        tab_emb = self.tabular_encoder(tabular_tensor)
        fused = self.fusion_net(torch.cat([img_emb, tab_emb], dim=1))
        logits = {
            "N": self.head_n(fused),
            "P": self.head_p(fused),
            "K": self.head_k(fused),
        }
        return logits, img_emb, tab_emb, fused

    def forward(self, image_tensor: torch.Tensor, tabular_tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        logits, _, _, _ = self.forward_with_embeddings(image_tensor, tabular_tensor)
        return logits


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=list(CLASSES_3), zero_division=0, output_dict=True
        ),
    }


def _class_weights_tensor(labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(labels, minlength=3).astype(np.float32)
    total = float(counts.sum())
    weights = np.where(counts > 0, total / (3.0 * np.maximum(counts, 1.0)), 1.0)
    return torch.tensor(weights, dtype=torch.float32)


def train_hybrid_npk_experiment(
    train_samples: list[MultiTaskPairedSample],
    val_samples: list[MultiTaskPairedSample],
    *,
    experiment_id: str,
    seed: int = 42,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    patience: int = 5,
    min_required: int = 50,
    allow_small_test_run: bool = False,
    output_root: Path = EXPERIMENTS_DIR,
    pretrained_backbone_path: Path | None = None,
) -> dict[str, Any]:
    """Train HybridNPKFusionNet with class-weighted loss, LR scheduling, and early stopping."""
    total_n = len(train_samples) + len(val_samples)
    if not allow_small_test_run and total_n < min_required:
        raise InsufficientPairedDataError(
            f"Hybrid NPK training blocked: {total_n} samples provided, {min_required} required."
        )
    if not train_samples or not val_samples:
        raise InsufficientPairedDataError("Both train_samples and val_samples must be non-empty.")

    set_reproducible_seed(seed)
    prep = StructuredFeaturePreprocessor()
    X_tab_train = prep.fit_transform(train_samples)
    X_tab_val = prep.transform(val_samples)

    X_img_train = torch.stack([load_image_tensor(s.image_path, allow_missing=False) for s in train_samples])
    X_img_val = torch.stack([load_image_tensor(s.image_path, allow_missing=False) for s in val_samples])

    y_train = {nut: np.array([s.labels[nut] for s in train_samples], dtype=np.int64) for nut in NUTRIENTS}
    y_val = {nut: np.array([s.labels[nut] for s in val_samples], dtype=np.int64) for nut in NUTRIENTS}

    model = HybridNPKFusionNet(
        num_tabular_features=X_tab_train.shape[1],
        pretrained_backbone_path=pretrained_backbone_path,
    )
    criteria = {nut: nn.CrossEntropyLoss(weight=_class_weights_tensor(y_train[nut])) for nut in NUTRIENTS}
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    exp_dir = output_root / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = exp_dir / "best_hybrid_npk_model.pth"

    best_val_f1 = -1.0
    no_improve = 0
    history: list[dict[str, Any]] = []

    n_train = len(train_samples)
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            img_b = X_img_train[idx]
            tab_b = torch.tensor(X_tab_train[idx.numpy()], dtype=torch.float32)
            optimizer.zero_grad()
            logits = model(img_b, tab_b)
            loss = sum(
                criteria[nut](logits[nut], torch.tensor(y_train[nut][idx.numpy()], dtype=torch.long))
                for nut in NUTRIENTS
            ) / 3.0
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(idx)
        epoch_loss /= max(n_train, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_img_val, torch.tensor(X_tab_val, dtype=torch.float32))
            val_loss = sum(
                criteria[nut](val_logits[nut], torch.tensor(y_val[nut], dtype=torch.long))
                for nut in NUTRIENTS
            ).item() / 3.0
            val_f1s = {
                nut: float(f1_score(y_val[nut], val_logits[nut].argmax(dim=1).numpy(), average="macro", zero_division=0))
                for nut in NUTRIENTS
            }
        mean_val_f1 = float(np.mean(list(val_f1s.values())))
        scheduler.step(mean_val_f1)
        history.append({
            "epoch": epoch,
            "train_loss": round(epoch_loss, 4),
            "val_loss": round(float(val_loss), 4),
            "val_macro_f1_mean": round(mean_val_f1, 4),
            "lr": float(optimizer.param_groups[0]["lr"]),
        })

        if mean_val_f1 > best_val_f1:
            best_val_f1 = mean_val_f1
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "num_tabular_features": X_tab_train.shape[1],
                    "feature_names": prep.feature_names_,
                    "seed": seed,
                    "best_val_macro_f1_mean": best_val_f1,
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    result = {
        "experiment_id": experiment_id,
        "seed": seed,
        "train_count": len(train_samples),
        "val_count": len(val_samples),
        "num_tabular_features": int(X_tab_train.shape[1]),
        "feature_names": prep.feature_names_,
        "best_val_macro_f1_mean": round(best_val_f1, 4),
        "checkpoint_path": str(ckpt_path),
        "history": history,
        "status": "test_only_small_run" if allow_small_test_run else "trained_on_verified_pairs",
    }
    (exp_dir / "config_and_history.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

