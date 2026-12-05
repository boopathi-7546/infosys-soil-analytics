"""Phase D2.4 — Multi-Seed Soil Classifier Robustness Experiment.

Compares standard Weighted CrossEntropyLoss vs. Weighted Focal Loss (gamma=2.0)
across 5 seeds (42, 123, 2024, 3407, 7777) on data/processed/phase_d2_clean/.

All outputs are saved strictly under:
  - models/experiments/phase_d2/multiseed/
  - reports/phase_d2/
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from ml.experiments.phase_d2.train_focal_loss import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    VALID_CLASSES,
    WeightedFocalLoss,
    set_seed,
    sha256_file,
)

SEEDS: tuple[int, ...] = (42, 123, 2024, 3407, 7777)
T_CRIT_DF4_95 = 2.7764451051977987  # Student's t 97.5th percentile for df=4


def _run_single(
    loss_type: str,
    seed: int,
    data_dir: Path,
    models_dir: Path,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    patience: int = 7,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_transform)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=eval_transform)
    test_ds = datasets.ImageFolder(data_dir / "test", transform=eval_transform)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    targets_np = np.array(train_ds.targets)
    class_counts = np.bincount(targets_np, minlength=len(VALID_CLASSES)).astype(np.float32)
    raw_weights = class_counts.sum() / (len(VALID_CLASSES) * class_counts)

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(VALID_CLASSES))
    model = model.to(device)

    if loss_type == "weighted_ce":
        criterion: nn.Module = nn.CrossEntropyLoss(weight=torch.tensor(raw_weights, dtype=torch.float32, device=device))
    elif loss_type == "weighted_focal":
        alpha_np = raw_weights / raw_weights.mean()
        criterion = WeightedFocalLoss(alpha=torch.tensor(alpha_np, dtype=torch.float32, device=device), gamma=2.0)
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{loss_type}_seed_{seed}.pth"

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    epochs_run = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        epochs_run = epoch
        model.train()
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), lbls)
            loss.backward()
            optimizer.step()

        model.eval()
        va_loss_sum, va_total = 0.0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                loss = criterion(model(imgs), lbls)
                va_loss_sum += float(loss.item()) * len(lbls)
                va_total += len(lbls)
        va_loss = va_loss_sum / va_total
        scheduler.step(va_loss)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": list(VALID_CLASSES),
                "epoch": best_epoch,
                "val_loss": best_val_loss,
                "seed": seed,
                "loss_type": loss_type,
            }, ckpt_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    duration_sec = round(time.time() - t_start, 2)
    best_ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    all_preds: list[int] = []
    all_targets: list[int] = []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            logits = model(imgs)
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(lbls.cpu().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    _, _, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    _, _, w_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    clf_rep = classification_report(y_true, y_pred, target_names=list(VALID_CLASSES), output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    return {
        "loss_type": loss_type,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": epochs_run,
        "training_duration_seconds": duration_sec,
        "test_accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(w_f1), 4),
        "red_to_laterite_errors": int(cm[4][3]),
        "per_class": {
            cls: {
                "precision": round(float(clf_rep[cls]["precision"]), 4),
                "recall": round(float(clf_rep[cls]["recall"]), 4),
                "f1": round(float(clf_rep[cls]["f1-score"]), 4),
                "support": int(clf_rep[cls]["support"]),
            }
            for cls in VALID_CLASSES
        },
        "confusion_matrix": cm,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
    }


def _agg_stats(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=float)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    half_ci = T_CRIT_DF4_95 * (std / math.sqrt(len(arr))) if len(arr) == 5 else 0.0
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_low": round(mean - half_ci, 4),
        "ci95_high": round(mean + half_ci, 4),
    }


def run_multiseed_experiment(
    data_dir: Path = Path("data/processed/phase_d2_clean"),
    models_dir: Path = Path("models/experiments/phase_d2/multiseed"),
    reports_dir: Path = Path("reports/phase_d2"),
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_json = reports_dir / "multiseed_metrics.json"
    runs: list[dict[str, Any]] = []

    for seed in SEEDS:
        for loss_type in ("weighted_ce", "weighted_focal"):
            res = _run_single(loss_type=loss_type, seed=seed, data_dir=data_dir, models_dir=models_dir)
            runs.append(res)
            out_json.write_text(json.dumps({"runs": runs}, indent=2), encoding="utf-8")
            print(
                f"[{loss_type} | seed={seed}] best={res['best_epoch']}/{res['epochs_run']} "
                f"acc={res['test_accuracy']} macro_f1={res['macro_f1']} "
                f"laterite_f1={res['per_class']['laterite_soil']['f1']} "
                f"sandy_f1={res['per_class']['sandy_soil']['f1']} "
                f"red->lat={res['red_to_laterite_errors']}",
                flush=True,
            )

    ce_runs = {r["seed"]: r for r in runs if r["loss_type"] == "weighted_ce"}
    fl_runs = {r["seed"]: r for r in runs if r["loss_type"] == "weighted_focal"}

    metric_extractors = {
        "test_accuracy": lambda r: r["test_accuracy"],
        "balanced_accuracy": lambda r: r["balanced_accuracy"],
        "macro_f1": lambda r: r["macro_f1"],
        "weighted_f1": lambda r: r["weighted_f1"],
        "laterite_f1": lambda r: r["per_class"]["laterite_soil"]["f1"],
        "laterite_precision": lambda r: r["per_class"]["laterite_soil"]["precision"],
        "sandy_f1": lambda r: r["per_class"]["sandy_soil"]["f1"],
        "sandy_precision": lambda r: r["per_class"]["sandy_soil"]["precision"],
        "red_to_laterite_errors": lambda r: float(r["red_to_laterite_errors"]),
    }

    summary: dict[str, Any] = {"weighted_ce": {}, "weighted_focal": {}, "paired_diff_focal_minus_ce": {}}
    for m_key, fn in metric_extractors.items():
        ce_vals = [fn(ce_runs[s]) for s in SEEDS]
        fl_vals = [fn(fl_runs[s]) for s in SEEDS]
        diffs = [fl_vals[i] - ce_vals[i] for i in range(len(SEEDS))]
        summary["weighted_ce"][m_key] = _agg_stats(ce_vals)
        summary["weighted_focal"][m_key] = _agg_stats(fl_vals)
        summary["paired_diff_focal_minus_ce"][m_key] = {
            "per_seed": {str(s): round(d, 4) for s, d in zip(SEEDS, diffs)},
            **_agg_stats(diffs),
        }

    payload = {"seeds": list(SEEDS), "runs": runs, "aggregate": summary}
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    run_multiseed_experiment()

