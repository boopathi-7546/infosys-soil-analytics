# Phase E4 — Hybrid Experiment Analysis & Improvement Plan

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**References:** [`PHASE_E3_EXPERIMENT_DESIGN.md`](PHASE_E3_EXPERIMENT_DESIGN.md), [`reports/phase_e3_controlled_npk/PHASE_E3_EXPERIMENT_REPORT.md`](reports/phase_e3_controlled_npk/PHASE_E3_EXPERIMENT_REPORT.md), `reports/phase_e3_controlled_npk/`  
**Mode:** Research & analysis only (no training, no code/checkpoint/dataset/DB modifications, no commits/pushes).

---

## 1. Main Findings & Fold-Wise Performance Analysis

Across `n = 50` physical soil-extract samples (`5` outer folds: `11 / 9 / 10 / 10 / 10`):
- **Nitrogen (`31 High / 18 Med / 1 Low`):** `C_Hybrid_Linear` (`Macro-F1 = 0.4127`, `Acc = 0.6200`) edges out `A_Image_Linear` (`0.4002`) and `B_Tabular_RF` (`0.3917`) on Macro-F1, **but ties `Majority` (`0.6200`) and `A_Image_Linear` (`0.6200`) on accuracy** (`5` discordant wins and `5` losses vs `A_Image_Linear`). Fold Macro-F1 swings wildly from **`0.3333`** (Fold 3) to **`0.7917`** (Fold 4), with `std = 0.1709`.
- **Phosphorus (`41 Low / 6 Med / 3 High`):** **`B_Tabular_RF` (`Macro-F1 = 0.4512`, `Bal-Acc = 0.4512`) outperforms all Image and Hybrid models** (`C_Hybrid_Linear = 0.3589`, `C_Hybrid_RF = 0.3543`, `A_Image_RF = 0.3357`). `B_Tabular_Linear` collapses on Fold 1 (`Acc = 0.0909`) and Fold 2 (`Acc = 0.1111`) due to `class_weight="balanced"` over-predicting minority `Medium`/`High` classes (`16 + 16 = 32` `Low` samples misclassified).
- **Potassium (`22 Med / 22 High / 6 Low`):** `C_Hybrid_Linear` achieves the highest pooled Macro-F1 (**`0.5110`**, `Acc = 0.6000`) vs `B_Tabular_Linear` (`0.4754`), `A_Image_Linear` (`0.4240`), and `Majority` (`0.2808`). However, fold accuracy still fluctuates (`0.4444` in Fold 2 to `0.8182` in Fold 1).

---

## 2. Image Feature Contribution Assessment (Non-Causal)

- **Observed `C_Hybrid_RF` Permutation Importance (`Macro-F1` drop, `n_repeats = 20` on the `29` post-PCA features):**
  - **N:** Image group (`0.1007`) vs. Lab group (`0.0164`)
  - **P:** Image group (`0.0630`) vs. Lab group (`0.0065`)
  - **K:** Image group (`0.2670`) vs. Lab group (`0.0336`)
- **Critical Audit of Reliability:**
  1. **Small-Sample Variance (`n = 9–11` per outer test fold):** Permuting features on `9–11` test samples produces noisy, high-variance importance estimates; a single flipped sample changes Macro-F1 by `~0.08–0.15`.
  2. **Collinearity Distortion:** The `18` color features (`RGB`, `HSV`, `LAB` means/stds) are strongly correlated with one another and with the `8` `EfficientNet-B0` PCA components. Permutation importance splits credit across correlated features or overstates a group with `26` columns vs `3` lab columns.
  3. **Signal vs. Noise:** Image features appear to carry useful correlational signal for `K` (`A_Image_Linear` `0.58` acc vs `Majority` `0.40`), whereas for `P` they dilute tree splits.

---

## 3. Phosphorus Performance Investigation (`B_Tabular_RF` > Hybrid)

Why did `B_Tabular_RF` (`Macro-F1 = 0.4512`, `76.0%` acc) outperform `C_Hybrid_RF` (`0.3543`) and `C_Hybrid_Linear` (`0.3589`) on Phosphorus?
1. **Extreme Class Imbalance (`41 Low / 6 Med / 3 High`):** With `82%` `Low`, `High` has only `3` samples (`0` in Folds 2 & 5) and `Medium` has `6` (`1–2` per fold). Every `1`-sample flip in `Medium` swings Macro-F1 dramatically.
2. **Dimensionality Dilution (`29` features on `n = 39–41` training rows):** `B_Tabular_RF` uses only `3` clean lab features (`NITROGEN`, `POTASSIUM`, `depth_0_15`) and achieves `3/6` `Medium` recall (`F1 = 0.5000`). Adding `26` correlated image features (`C_Hybrid_RF`) causes `RandomForest` (`max_depth=4`) to split on noisy extract color/embedding dimensions, dropping `Medium` recall from `3/6` to `1/6` (`F1 = 0.1818`).
3. **Weak Visual Extract Contrast for P:** As documented in the authors' own `readme_ML.txt` (`P` Random Forest Macro-F1 `0.300`, `MCC = 0.000`), filtered soil extracts show limited visual differentiation across low/medium/high Phosphorus concentrations.

---

## 4. Statistical Reliability & Sample-Size Requirements

- **Wide Overlapping Wilson 95% Confidence Intervals (`n = 50`):**
  - **N:** `Majority` `[0.4815, 0.7414]` vs `C_Hybrid_Linear` `[0.4815, 0.7414]` (identical CI).
  - **P:** `Majority` `[0.6920, 0.9023]` vs `B_Tabular_RF` `[0.6259, 0.8570]` vs `C_Hybrid_Linear` `[0.5419, 0.7924]`.
  - **K:** `Majority` `[0.2761, 0.5382]` vs `A_Image_Linear` `[0.4423, 0.7063]` vs `C_Hybrid_Linear` `[0.4618, 0.7239]`.
- **Paired Discordant Counts:**
  - **N (`C_Hybrid_Linear` vs `A_Image_Linear`):** `5` wins / `5` losses (`10` discordant -> zero net gain).
  - **P (`C_Hybrid_Linear` vs `B_Tabular_RF`):** `3` wins / `7` losses.
  - **K (`C_Hybrid_Linear` vs `B_Tabular_Linear`):** `14` wins / `8` losses (suggestive but **not** statistically conclusive at `n = 50`).
- **Absent-Class Fold Bias:** `N_class='Low'` (`U4`) sits solely in Fold 2 (`0` training support), and `P_class='High'` is absent from Folds 2 & 5.
- **Samples Needed for Stronger Evidence:** **`>= 150–300` independent physical samples** across **`>= 15–20` distinct farms/fields**, with **`>= 20–30` samples per minority class** so every outer fold has training and test support for all classes.

---

## 5. Indian Paired-Soil Collection Strategy

Using the existing schema in [`data/templates/paired_soil_collection_template.csv`](data/templates/paired_soil_collection_template.csv):
- **Required Fields per Physical Sample:**
  - `sample_id`, `field_id`, `collection_linkage_id`, `latitude`, `longitude`, `collection_date`, `sample_depth_cm`
  - **Raw-Soil Photo:** `image_filename`, `photo_capture_stage` (`pre_bagging_in_situ` / `composite_tray_pre_quartering` / `core_exposed_face`)
  - **Lab Assays (with units & method):** `nitrogen`, `nitrogen_unit`, `phosphorus`, `phosphorus_unit`, `potassium`, `potassium_unit`, `ph`, `organic_matter`, `moisture`, `soil_texture`, `bulk_density`, `testing_method` (`Alkaline KMnO4 / Olsen P / NH4OAc K`)
  - **Verification:** `verification_status = "laboratory_verified"`, `lab_report_id`, `lab_evidence_ref`, `evidence_review_status`, `laboratory_name`
- **Realistic Collection Targets:**
  - **Phase 1 Gate:** `>= 60` verified pairs across `>= 10` fields (clears `MINIMUM_PAIRED_SAMPLES = 50` in `ml/train_fusion_model.py`).
  - **Phase 2 Research Benchmark:** `150–300` verified pairs across `>= 20` fields and multiple agro-climatic districts (e.g., Tamil Nadu delta/red/black/laterite zones).
- **Leakage-Safe Validation:** `StratifiedGroupKFold(n_splits=5)` grouped strictly by **`field_id` / `farm_id`**, with MD5 + perceptual dHash deduplication before splitting.

---

## 6. Production Compatibility & Dual-Track Architecture

- **Why `controlled_npk_50` Cannot Validate Production Models:**
  1. **Modality Mismatch:** Liquid chemical extracts (`12 W` LED black-box) do not represent raw field soil photographs (`EfficientNet-B0` `models/soil_classifier/best_model.pth`).
  2. **Missing Tabular Inputs:** Lacks `pH`, `organic_matter`, and `moisture` required by `HybridSoilFusionNet` (`TABULAR_FEATURES`).
- **Recommended Architecture (Strict Modality Separation):**
  - **Track 1 (Production Raw-Soil + SHC):** `EfficientNet-B0` soil type + rule-based NPK + deterministic `late_fusion` (`POST /api/analyze`), upgrading `HybridSoilFusionNet` **only** after `>= 50–150` `laboratory_verified` Indian raw-soil pairs are collected.
  - **Track 2 (Isolated External Benchmarks):** Keep `controlled_npk_50` (extract-only) and future `LUCAS 2018` (European topsoil) in `data/external_benchmarks/` and `reports/` with separate manifests and zero cross-domain mixing.

---

## 7. Prioritized Next Steps

1. **Immediate (Data Collection):** Deploy `data/templates/paired_soil_collection_template.csv` to collect `>= 60` (target `150–300`) `laboratory_verified` Indian `(raw_soil_image, SHC_assay)` pairs across `>= 10–20` fields.
2. **Model Improvements (for Future Paired Cohort):**
   - Replace `26`-dim image concat with **low-dimensional gated/residual fusion** (`2–4` regularized image PCs or frozen `EfficientNet-B0` bottleneck + L2-regularized MLP) to prevent small-sample dimensionality dilution seen on Phosphorus.
   - Apply **ordinal-aware loss / calibration** for `Low < Medium < High` nutrient classes.
3. **Optional External Benchmark:** Submit the ESDAC Request Form if a larger (`> 50` sample) European raw-soil multimodal benchmark (`LUCAS 2018`) is desired prior to completing Indian field collection.

