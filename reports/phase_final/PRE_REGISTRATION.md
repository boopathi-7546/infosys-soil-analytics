# Phase 3 Pre-Registered Experimental Protocol

**Date:** 2026-12-08  
**Branch:** `weeks-1-4-final`  
**Rule:** All candidates, primary metrics, validation-only selection criteria, seeds, and adoption rules are fixed here **before** running any Phase 3 evaluation. No candidates may be added after seeing results.

---

## Experiment A — Soil-Type CNN Calibration & TTA (`data/processed/phase_d2_clean`)

- **Fixed Checkpoint:** `models/soil_classifier/best_model.pth` (`EfficientNet-B0`, `seed=42`, `843` train / `181` val / `181` test). Weights are **frozen** (not retrained).
- **Fixed Candidates:**
  1. `Baseline`: Single-view center evaluation (`T = 1.0`).
  2. `TTA_hflip`: Average probabilities/logits over original + horizontal flip (`T = 1.0`).
  3. `TTA_4view`: Average logits over original + horizontal flip + vertical flip + 180° rotation (`T = 1.0`).
  4. `TempScale_only`: Single-view logits scaled by temperature `T > 0` fitted strictly on the **validation split (`n=181`)** by minimizing NLL (`log_loss`).
  5. `TTA_hflip_TempScale`: `TTA_hflip` average logits scaled by `T > 0` fitted strictly on the **validation split**.
  6. `TTA_4view_TempScale`: `TTA_4view` average logits scaled by `T > 0` fitted strictly on the **validation split**.
- **Selection Split:** **Validation split (`n=181`) ONLY.** Test split (`n=181`) is evaluated once after selection for reporting only.
- **Primary Metrics:** Validation `log_loss` and Expected Calibration Error (`ECE`, 15 equal-width bins), subject to `val_accuracy >= baseline_val_accuracy`.
- **Adoption Rule:** Adopt a calibrated/TTA variant ONLY if **both** validation `log_loss` AND validation `ECE` improve relative to `Baseline` and validation accuracy does not drop. If adopted, keep `models/soil_classifier/best_model.pth` unchanged and store `temperature` (and `tta_mode`) in `models/soil_classifier/metrics.json` + `app/services/soil_classifier.py`, with a unit test verifying endpoint probabilities sum to `1.0`.

---

## Experiment B — Indian NPK Generalisation (`AgriNet` + `Pune SHC`, `n=387`)

- **Dataset:** `data/external/npk_verified/indian_shc_combined.csv` (`AgriNet` `n=257`, Bareilly UP; `Pune SHC` `n=130`, Pune MH), using strictly non-leaking features (`pH`, `EC`, `OC`, `dataset_source` excluded during LORO; no target N/P/K leakage).
- **Evaluation Regimes:**
  1. **Grouped Leave-One-Region-Out (LORO):** Train on `AgriNet` -> test on `Pune SHC`, and Train on `Pune SHC` -> test on `AgriNet`.
  2. **Repeated Stratified Group K-Fold CV:** `5` folds × `3` repeats (`seeds = 42, 43, 44`) grouped by `(dataset_source, location_or_row_group)`.
- **Baseline Comparator:** Current `OTSP`-trained `XGBoost` models (`models/npk_deficiency_xgboost/{n,p,k}_model.joblib`) evaluated on the exact same Indian folds, and/or majority-class baseline where feature schemas differ.
- **Fixed Candidates (at most 4):**
  1. `RegLogReg`: Standardized + median-imputed Logistic Regression (`C=0.5`, `class_weight="balanced"`, `max_iter=1000`).
  2. `ShallowRF`: Median-imputed Random Forest (`n_estimators=100`, `max_depth=4`, `min_samples_leaf=5`, `class_weight="balanced"`).
  3. `MonotoneXGB`: Shallow regularised XGBoost (`n_estimators=60`, `max_depth=2`, `learning_rate=0.05`, `reg_lambda=5.0`).
  4. `OTSP_Pretrained_Finetuned_XGB`: `OTSP`-pretrained XGBoost on shared features (`pH`, `OC`) fine-tuned on each Indian training fold (`xgb_model` warm-start, `n_estimators=30`, `max_depth=2`, `learning_rate=0.05`).
- **Adoption Rule:** A candidate replaces the current Indian-facing NPK output ONLY if its paired-difference 95% confidence interval of `macro_f1` over repeated grouped folds excludes `0` in the positive direction on **every** nutrient it is used for (and beats the existing OTSP XGBoost baseline). Otherwise keep the existing models and state plainly that no variant beat them.

---

## Experiment C — Excluded Models
- `soil_texture_classifier` and `nutrient_deficiency_detector` are **NOT** retrained in Phase 3.

