# Phase D2.2.1 — Clean Baseline Evaluation Integrity Audit

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Read-Only Integrity Audit Complete — **No training, no file/DB/checkpoint modifications.**

---

## 1. Integrity Checklist (PASS / FAIL)

| Check | Result | Verified Evidence |
|---|---|---|
| **1. Test sample count == 181** | **PASS** | `clean_baseline_test_predictions.csv` has `181` rows; `181` unique `test_image` paths; exact 1-to-1 match with `data/processed/phase_d2_clean/test/`. |
| **2. Metrics & CM match report** | **PASS** | Recalculated from CSV: Accuracy `0.9171`, Balanced Acc `0.8921`, Macro-F1 `0.8877`, Weighted-F1 `0.9191`, and 6×6 confusion matrix match `clean_baseline_metrics.json` & `PHASE_D2_2_CLEAN_BASELINE_REPORT.md` identically. |
| **3. Class labels & ordering** | **PASS** | Alphabetical `['alluvial_soil', 'black_soil', 'clay_soil', 'laterite_soil', 'red_soil', 'sandy_soil']` matches `ImageFolder` & checkpoint `class_names`. |
| **4. Zero test-set leakage in training** | **PASS** | Inspected `train_clean_baseline.py`: `test_loader` is evaluated only after training finishes; `ReduceLROnPlateau` and early stopping monitor `val_loss` only; augmentation is applied only to `train_ds`; class weights are computed on `train_ds.targets` only; `phase_d2_clean` has `0` MD5/dHash cross-split leaks. |
| **5. Checkpoint loads & SHA-256 matches** | **PASS** | `models/experiments/phase_d2/clean_baseline_efficientnet_b0.pth` loads cleanly into `efficientnet_b0`; SHA-256 `9392a9fffd9a500359c323c3777582e52a304da43dc009644ceaddfb923eb605` matches `clean_baseline_metrics.json`. |
| **6. Training history supports `best_epoch = 6`** | **PASS** | Minimum `val_loss` in `clean_baseline_training_history.json` occurs at `epoch = 6` (`train_loss = 0.21155`, `train_acc = 0.92645`, `val_loss = 0.34733`, `val_acc = 0.91713`, `lr = 0.0003`). |

---

## 2. Recorded Hyperparameters & Reproducibility Config
- **Architecture:** `efficientnet_b0` (`EfficientNet_B0_Weights.IMAGENET1K_V1`)
- **Optimizer:** `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), **Batch Size:** `32`
- **Loss:** `Weighted CrossEntropyLoss` (inverse-frequency training weights; no focal loss)
- **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode="min", factor=0.5, patience=3)` on `val_loss`; early stopping `patience = 7` (stopped at epoch `13`, `best_epoch = 6`)
- **Seed:** `42` (`random`, `numpy`, `torch`, `cuda`, `cudnn.deterministic=True`, `DataLoader` `Generator`)

---

## 3. Weakness & Error Analysis (`15 / 181` Test Misclassifications)

- **Most Frequent Confusion (`5 / 15` errors):** **`red_soil` → `laterite_soil`** (`5` of `38` `red_soil` test images predicted as `laterite_soil`, with confidence `0.6706–0.9767`). Both classes share iron-oxide reddish-brown tones, making `laterite_soil` a false-positive sink (`9` total false positives into `laterite_soil`, yielding `0.7568` precision).
- **`sandy_soil` Errors (`2 / 8` errors):** `sandy_0017_7fc68367.jpg` (`conf=0.7296`) and `sandy_006_016e9d56.jpg` (`conf=0.6628`) were both misclassified as `laterite_soil`, dropping `sandy_soil` precision/recall to `0.7500`.
- **Small Test-Class Uncertainty:** Because `sandy_soil` has only `8` test images (`clay_soil` `15`), each single image shifts `sandy_soil` recall by `12.5` percentage points.
- **Why Not Yet Production-Ready:** Small `sandy_soil` (`n=8` test) and `clay_soil` (`n=15` test) sample counts, single `70/15/15` split without multi-seed confidence intervals, and lack of external real-world smartphone validation across varying moisture/lighting conditions.

