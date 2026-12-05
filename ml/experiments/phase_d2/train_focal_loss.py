"""Phase D2.3 — Focal Loss EfficientNet-B0 Experiment on Clean Dataset.

Identical to train_clean_baseline.py in dataset, splits, transforms, seed (42),
architecture, optimizer, scheduler, and early stopping, except Weighted
CrossEntropyLoss is replaced by Weighted Focal Loss (gamma=2.0).

All outputs are prefixed with focal_loss_ under:
  - models/experiments/phase_d2/
  - reports/phase_d2/
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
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

RANDOM_SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
VALID_CLASSES: tuple[str, ...] = (
    "alluvial_soil",
    "black_soil",
    "clay_soil",
    "laterite_soil",
    "red_soil",
    "sandy_soil",
)


class WeightedFocalLoss(nn.Module):
    """Multi-class Focal Loss with normalized inverse-frequency alpha weights."""

    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        alpha_t = self.alpha[targets]
        loss = alpha_t * ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def train_focal_loss(
    data_dir: Path = Path("data/processed/phase_d2_clean"),
    models_dir: Path = Path("models/experiments/phase_d2"),
    reports_dir: Path = Path("reports/phase_d2"),
    gamma: float = 2.0,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    patience: int = 7,
    seed: int = RANDOM_SEED,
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

    assert tuple(train_ds.classes) == VALID_CLASSES
    assert len(train_ds) == 843 and len(val_ds) == 181 and len(test_ds) == 181

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Normalized inverse-frequency alpha weights from training split only
    targets_np = np.array(train_ds.targets)
    class_counts = np.bincount(targets_np, minlength=len(VALID_CLASSES)).astype(np.float32)
    raw_weights = class_counts.sum() / (len(VALID_CLASSES) * class_counts)
    alpha_np = raw_weights / raw_weights.mean()
    alpha_tensor = torch.tensor(alpha_np, dtype=torch.float32, device=device)

    model = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(VALID_CLASSES))
    model = model.to(device)

    criterion = WeightedFocalLoss(alpha=alpha_tensor, gamma=gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "focal_loss_efficientnet_b0.pth"

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(lbls)
            tr_correct += int((logits.argmax(dim=1) == lbls).sum().item())
            tr_total += len(lbls)

        tr_loss = tr_loss_sum / tr_total
        tr_acc = tr_correct / tr_total

        model.eval()
        va_loss_sum, va_correct, va_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                logits = model(imgs)
                loss = criterion(logits, lbls)
                va_loss_sum += float(loss.item()) * len(lbls)
                va_correct += int((logits.argmax(dim=1) == lbls).sum().item())
                va_total += len(lbls)

        va_loss = va_loss_sum / va_total
        va_acc = va_correct / va_total
        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(va_loss)

        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 5),
            "train_acc": round(tr_acc, 5),
            "val_loss": round(va_loss, 5),
            "val_acc": round(va_acc, 5),
            "lr": current_lr,
        })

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
                "loss": f"WeightedFocalLoss(gamma={gamma})",
                "alpha": [round(float(x), 4) for x in alpha_np],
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
    all_probs: list[list[float]] = []
    te_loss_sum = 0.0

    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            logits = model(imgs)
            loss = criterion(logits, lbls)
            te_loss_sum += float(loss.item()) * len(lbls)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_targets.extend(lbls.cpu().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    test_loss = te_loss_sum / len(test_ds)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    clf_rep = classification_report(y_true, y_pred, target_names=list(VALID_CLASSES), output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()

    pred_csv = reports_dir / "focal_loss_test_predictions.csv"
    with pred_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["test_image", "true_label", "pred_label", "pred_confidence"])
        for (img_path, _), t_idx, p_idx, pr in zip(test_ds.samples, all_targets, all_preds, all_probs):
            writer.writerow([
                str(Path(img_path).relative_to(data_dir)).replace("\\", "/"),
                VALID_CLASSES[t_idx],
                VALID_CLASSES[p_idx],
                round(float(pr[p_idx]), 4),
            ])

    epochs_x = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs_x, [h["train_loss"] for h in history], label="Train Focal Loss")
    axes[0].plot(epochs_x, [h["val_loss"] for h in history], label="Val Focal Loss")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
    axes[0].set_title("Focal Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(epochs_x, [h["train_acc"] for h in history], label="Train Acc")
    axes[1].plot(epochs_x, [h["val_acc"] for h in history], label="Val Acc")
    axes[1].axvline(best_epoch, color="gray", linestyle="--", label=f"Best Epoch ({best_epoch})")
    axes[1].set_title("Focal Loss Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(reports_dir / "focal_loss_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    cm_arr = np.array(cm)
    im = ax.imshow(cm_arr, cmap="Blues")
    ax.set_xticks(range(len(VALID_CLASSES)))
    ax.set_yticks(range(len(VALID_CLASSES)))
    ax.set_xticklabels(VALID_CLASSES, rotation=35, ha="right")
    ax.set_yticklabels(VALID_CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Focal Loss Confusion Matrix (n=181)")
    for i in range(len(VALID_CLASSES)):
        for j in range(len(VALID_CLASSES)):
            ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="white" if cm_arr[i, j] > cm_arr.max() / 2 else "black")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(reports_dir / "focal_loss_confusion_matrix.png", dpi=150)
    plt.close(fig)

    metrics = {
        "experiment": "phase_d2_3_focal_loss",
        "dataset": str(data_dir),
        "split_sizes": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "hyperparameters": {
            "architecture": "efficientnet_b0",
            "weights": "EfficientNet_B0_Weights.IMAGENET1K_V1",
            "loss": "WeightedFocalLoss",
            "gamma": gamma,
            "alpha": {cls: round(float(a), 4) for cls, a in zip(VALID_CLASSES, alpha_np)},
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": weight_decay,
            "scheduler": "ReduceLROnPlateau(factor=0.5, patience=3)",
            "batch_size": batch_size,
            "max_epochs": epochs,
            "early_stopping_patience": patience,
            "seed": seed,
        },
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "training_duration_seconds": duration_sec,
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_avg": {"precision": round(float(macro_p), 4), "recall": round(float(macro_r), 4), "f1": round(float(macro_f1), 4)},
        "weighted_avg": {"precision": round(float(w_p), 4), "recall": round(float(w_r), 4), "f1": round(float(w_f1), 4)},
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

    (reports_dir / "focal_loss_training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (reports_dir / "focal_loss_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    m = train_focal_loss()
    print(f"Best epoch: {m['best_epoch']}/{m['epochs_run']} | Duration: {m['training_duration_seconds']}s")
    print(f"Test Acc: {m['test_accuracy']} | Macro-F1: {m['macro_avg']['f1']} | Weighted-F1: {m['weighted_avg']['f1']} | Bal Acc: {m['balanced_accuracy']}")
    print("Alpha:", m["hyperparameters"]["alpha"])
    print("Per-class:", m["per_class"])
    print("CM:", m["confusion_matrix"])
    print("Checkpoint SHA-256:", m["checkpoint_sha256"])

