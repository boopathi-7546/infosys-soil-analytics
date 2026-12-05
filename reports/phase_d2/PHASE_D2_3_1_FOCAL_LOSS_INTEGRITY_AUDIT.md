# Phase D2.3.1 — Focal Loss Evaluation Integrity Audit

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Read-Only Integrity Audit Complete — **No training, no file/DB/checkpoint modifications.**

---

## 1. Integrity Checklist (PASS / FAIL)

| Check | Result | Verified Evidence |
|---|---|---|
| **1. Test sample count == 181 & uniqueness** | **PASS** | `focal_loss_test_predictions.csv` has `181` rows, `181` unique `test_image` paths, exact 1-to-1 match with `data/processed/phase_d2_clean/test/`. |
| **2. Metrics & CM recalculated from CSV** | **PASS** | Accuracy `0.9227`, Balanced Acc `0.8985`, Macro-F1 `0.8814`, Weighted-F1 `0.9255`, and 6×6 confusion matrix match `focal_loss_metrics.json` & `PHASE_D2_3_FOCAL_LOSS_REPORT.md` identically. |
| **3. Laterite & Sandy-Soil metrics** | **PASS** | `laterite_soil`: P `0.8286`, R `0.9355`, F1 `0.8788`; `sandy_soil`: P `0.6000`, R `0.7500`, F1 `0.6667` — exact match. |
| **4. Class labels & ordering** | **PASS** | Alphabetical `['alluvial_soil', 'black_soil', 'clay_soil', 'laterite_soil', 'red_soil', 'sandy_soil']`. |
| **5. Focal Loss math & parameters** | **PASS** | `gamma = 2.0`; `alpha` computed strictly from `train_ds.targets` and mean-normalized (`mean(alpha) = 1.0000`); `WeightedFocalLoss` matches analytical $\alpha_t (1 - p_t)^\gamma (-\log p_t)$ to `1e-6`. |
| **6. Validation-only scheduling & stopping** | **PASS** | `val_loss` alone drives `ReduceLROnPlateau` & early stopping (`min(val_loss)` at `epoch = 8 == best_epoch`); `test_loader` evaluated once after training. |
| **7. Fair ceteris-paribus comparison** | **PASS** | `train_focal_loss.py` and `train_clean_baseline.py` share identical dataset (`phase_d2_clean`), splits (`843/181/181`), `EfficientNet_B0_Weights.IMAGENET1K_V1`, transforms, `AdamW(lr=3e-4, weight_decay=1e-4)`, `batch_size=32`, `ReduceLROnPlateau(0.5, patience=3)`, `patience=7`, `max_epochs=30`, and `seed=42`. Only the loss function differs. |
| **8. All 3 checkpoints verified** | **PASS** | `focal_loss_efficientnet_b0.pth` loads cleanly (`332df0f0ae667205a2e2b2d22978396190f7a3b1a0208bba3ccc9fd977ac58e1`); `clean_baseline_efficientnet_b0.pth` (`9392a9fffd9a500359c323c3777582e52a304da43dc009644ceaddfb923eb605`) and production `best_model.pth` (`1b11f7e08c386e85f863c307c8256d8c4998a8f63b39b1a62ae4e03d6e2ac1e5`) are unchanged. |

---

## 2. Discrepancies Found
- **None.** Every reported metric, confusion matrix cell, hyperparameter, mathematical formula, and SHA-256 hash matches the raw predictions and saved artifacts identically.

