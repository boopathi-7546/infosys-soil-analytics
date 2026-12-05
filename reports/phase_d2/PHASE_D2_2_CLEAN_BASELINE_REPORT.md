# Phase D2.2 — Clean EfficientNet-B0 Baseline Report

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Dataset:** `data/processed/phase_d2_clean/` (`train = 843`, `val = 181`, `test = 181`, 0 MD5/dHash leaks)  
**Isolated Checkpoint:** `models/experiments/phase_d2/clean_baseline_efficientnet_b0.pth`  
**Checkpoint SHA-256:** `9392a9fffd9a500359c323c3777582e52a304da43dc009644ceaddfb923eb605`  
**Production Checkpoint (`models/soil_classifier/best_model.pth`) SHA-256:** `1B11F7E08C386E85F863C307C8256D8C4998A8F63B39B1A62AE4E03D6E2AC1E5` *(unchanged)*

---

## 1. Training Configuration & Reproducibility

- **Architecture:** `efficientnet_b0` (`EfficientNet_B0_Weights.IMAGENET1K_V1`), 6-class linear head
- **Software & Hardware:** `torch 2.14.1+cu130`, `torchvision 0.29.1+cu130`, `scikit-learn 1.9.1`, Device: `cuda`
- **Random Seed:** `42` (deterministic PyTorch/NumPy/Python + `torch.Generator().manual_seed(42)`)
- **Augmentation (Train Split ONLY):** `RandomHorizontalFlip(0.5)`, `RandomVerticalFlip(0.3)`, `RandomRotation(20)`, `ColorJitter(0.15, 0.15, 0.10)`. Validation and test splits use deterministic `Resize((224, 224)) + Normalize` only.
- **Loss & Optimization:** `Weighted CrossEntropyLoss` (inverse-frequency training weights; **no focal loss**), `AdamW(lr=3e-4, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, `batch_size = 32`, early stopping patience `7` (max `30` epochs).
- **Best Epoch & Duration:** Best epoch **`6 / 13`**, total training duration **`155.07 s`**.

---

## 2. Clean Held-Out Test Evaluation (`n = 181`)

| Metric | Clean Baseline (`n = 181`) |
|---|---:|
| **Test Loss** | `0.3565` |
| **Test Accuracy** | **`91.71%`** (`0.9171`) |
| **Balanced Accuracy** | `0.8921` |
| **Macro-F1** | **`0.8877`** (Precision `0.8874`, Recall `0.8921`) |
| **Weighted-F1** | **`0.9191`** (Precision `0.9256`, Recall `0.9171`) |

### Per-Class Metrics

| Class | Precision | Recall | F1-Score | Test Support |
|---|---:|---:|---:|---:|
| `alluvial_soil` | `0.9429` | `0.9167` | `0.9296` | `36` |
| `black_soil` | `1.0000` | `0.9811` | `0.9905` | `53` |
| `clay_soil` | `0.8750` | `0.9333` | `0.9032` | `15` |
| `laterite_soil` | `0.7568` | `0.9032` | `0.8235` | `31` |
| `red_soil` | `1.0000` | `0.8684` | `0.9296` | `38` |
| **`sandy_soil`** | **`0.7500`** | **`0.7500`** | **`0.7500`** | **`8`** |

### Confusion Matrix (`[alluvial, black, clay, laterite, red, sandy]`)

```text
[[33,  0,  1,  1,  0,  1],
 [ 0, 52,  1,  0,  0,  0],
 [ 0,  0, 14,  1,  0,  0],
 [ 2,  0,  0, 28,  0,  1],
 [ 0,  0,  0,  5, 33,  0],
 [ 0,  0,  0,  2,  0,  6]]
```

- **Artifacts Generated:** `reports/phase_d2/clean_baseline_curves.png`, `reports/phase_d2/clean_baseline_confusion_matrix.png`, `reports/phase_d2/clean_baseline_training_history.json`, `reports/phase_d2/clean_baseline_metrics.json`, `reports/phase_d2/clean_baseline_test_predictions.csv`.
- **Small `sandy_soil` Test Sample Warning:** `sandy_soil` has only **`8` test images** (`6 / 8` correct, `2` misclassified as `laterite_soil`). A single sample changes `sandy_soil` recall/precision by `12.5` percentage points, creating high variance in `sandy_soil` F1 (`0.7500`) and pulling down overall Macro-F1 (`0.8877`).

---

## 3. Comparison with Historical `89.81%` Baseline

- The historical `models/soil_classifier/best_model.pth` result (`89.81%` accuracy, `0.8899` Macro-F1 on `n = 206` test images) **cannot** be treated as a directly comparable unbiased benchmark because:
  1. `data/processed/` had **`39` perceptual dHash near-duplicate groups leaking across `train`, `val`, and `test`** (inflating historical test metrics).
  2. `data/raw/` contained **`5` conflicting-label duplicate groups** between `alluvial_soil` and `clay_soil`, which were excluded in `phase_d2_clean` (`alluvial_soil` recall improved from `76.92%` to `91.67%` after removing those ambiguous duplicates).
- **Phase D2.2 (`91.71%` accuracy, `0.8877` Macro-F1 on `n = 181`)** now establishes the **clean, leak-free, unbiased reference baseline** for Phase D2.3+ comparisons (`Focal Loss` and `soil_texture_92k` pretraining).

