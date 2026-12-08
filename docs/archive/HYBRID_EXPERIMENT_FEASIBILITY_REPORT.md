# Hybrid Image + Structured Soil-Data Experiment — Feasibility Report

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Mode:** Strictly read-only investigation (no models trained, no datasets/checkpoints/DB modified, no commits/pushes).

---

## 1. Executive Summary & Feasibility Verdict

- **Feasibility Verdict:** **NOT FEASIBLE / BLOCKED** on current project data.
- **Genuine Verified Paired Samples Available:** **`0`** (out of `11` linked `soil_images` rows in PostgreSQL, **all `11` are `user_entered_unverified`**, span only **`2` fields / `2` farms**, contain repeated/placeholder-like entries, and lack verified ground-truth labels).
- **Research Integrity Rule:** Artificially pairing unrelated image and tabular datasets (or training on `user_entered_unverified` records) is strictly prohibited. `HybridSoilFusionNet` must remain **`architecture_ready_untrained`** until genuine co-located `(image, lab_soil_test)` pairs are collected.

---

## 2. Complete Dataset Inventory

| Dataset / Source | Modality | Sample Count | Labels / Targets | Paired with Other Modality? |
|---|---|---:|---|---|
| `data/raw/` & `data/processed/phase_d2_clean/` | Soil RGB images | `1,355` raw / `1,205` clean (`843/181/181`) | 6 soil types (`alluvial`, `black`, `clay`, `laterite`, `red`, `sandy`) | **No** (0 lab NPK/pH) |
| `data/external/soil_texture_92k/` | Soil texture patches | `92,050` patches (`246` parents) | 3 texture classes (`clay`, `loam`, `sand`) | **No** (0 lab NPK/pH) |
| `data/external/mpld_nutrient_deficiency/` | Maize **leaf** images | `20,892` images | 3 leaf P classes (`-p`, `-p50`, `_c`) | **No** (not soil images) |
| `data/external/npk_verified/otsp_prepared.csv` | Tabular chemistry | `1,511` (`504` farms) | N, P, K status (`Low`/`Medium`/`High`) | **No** (0 images) |
| `data/external/npk_verified/{agrinet,pune_shc}_prepared.csv` | Tabular chemistry | `257` + `130` | P, K status / SHC attributes | **No** (0 images) |
| `data/external/rice_npk_fertility/` | Tabular NPK | `2,000` (`1,999` dedup) | 4 fertility classes (demo only) | **No** (0 images) |
| `data/external/soilhealthdb_v2/` | Longitudinal tabular | `5,907` | SOC change / decline risk | **No** (0 images) |
| `data/templates/paired_soil_collection_template.csv` | Collection schema | `0` data rows (`829` bytes) | Paired collection template | Template only |
| **PostgreSQL `soildb` (`soil_images` JOIN `soil_tests`)** | Linked image + tabular | **`11` linked rows** | **No verified ground-truth label** | **Unverified / insufficient** |

---

## 3. Genuine Paired Sample & Ground-Truth Audit (PostgreSQL `soildb`)

Read-only inspection of `soil_images` (`41` total rows) joined with `soil_tests` (`31` total rows) and `fields` (`19` total rows):

- **Linked Pairs (`soil_test_id IS NOT NULL`):** `11` rows (`image_id` `8, 29, 30, 34, 35, 36, 37, 38, 39, 40, 41`; all 11 image files exist on disk under `uploads/`).
- **Farm / Field Concentration:** All `11` rows come from only **`2` farmers / `2` fields**:
  - `farmer_id=1`, `field_id=2` (`South plot - kaveri road`, Erode, Tamil Nadu): `5` paired images.
  - `farmer_id=2`, `field_id=3` (`west plot - gothavari`, Karur, Tamil Nadu): `6` paired images.
- **Verification & Quality Issues:**
  - **All `11` rows have `verification_status = 'user_entered_unverified'`** (`10` of `11` have `testing_method = NULL` and `sample_collected_at = NULL`; only `image_id=29` records `testing_method='olsen'` and `organic_matter=0.0`).
  - **Duplicate / repeated entry patterns:** `image_id=36` & `37` (`soil_test_id=52, 53`) have identical values (`N=444, P=77, K=555, pH=6.7, OM=4.3, moisture=44.0`); `image_id=8` & `35` (`soil_test_id=50, 51`) repeat `N=300, K=444, pH=7.7, OM=3.4, moisture=44.0` with `P=55` vs `56`.
  - **Ground-Truth Label Availability:** **`0` verified ground-truth labels** exist on these `11` pairs (only unverified user inputs and prior CNN inference outputs in `analysis_results`).

---

## 4. Existing Model Compatibility Investigation

| Component | Path | Status & Compatibility |
|---|---|---|
| **Soil Type CNN** | `app/services/soil_classifier.py`, `models/soil_classifier/best_model.pth` | `EfficientNet-B0` (6 soil classes, `91.71%` clean test acc, `1280-D` penultimate features). Ready as frozen image backbone. |
| **Soil Texture CNN** | `ml/train_texture_model.py`, `models/soil_texture_classifier/best_model.pth` | `EfficientNet-B0` (3 texture classes, `90.24%` grouped test acc). Patch-level auxiliary model; not lab particle-size assay. |
| **Tabular NPK Models** | `ml/train_npk_deficiency_xgboost.py`, `models/npk_deficiency_xgboost/` | `XGBClassifier` (`N/P/K` on Ontario `OTSP`), `experimental_ml`. Uses `pH_water`, `TOC`, `OlsenP`, `Potassium`, `CEC`, `BD`, `Sand/Silt/Clay`, `texture`, `crop`. |
| **`HybridSoilFusionNet`** | `ml/train_fusion_model.py` | `EfficientNet-B0` (`1280-D` frozen backbone) + Tabular MLP (`TABULAR_FEATURES`: `nitrogen`, `phosphorus`, `potassium`, `ph`, `organic_matter`, `moisture`, `testing_method`, `sample_depth_cm`, `bulk_density`) -> Fusion Head. Enforces `MINIMUM_PAIRED_SAMPLES = 50` via `validate_paired_dataset()`. Status: **`architecture_ready_untrained`**. |
| **Deterministic Late Fusion** | `app/services/analysis.py` (`POST /api/analyze`) | Active rule-based combination (`late_fusion_rule_based`); does not train or invoke neural `HybridSoilFusionNet`. |

---

## 5. Recommended Experiment Design (Once Genuine Data Is Collected)

To fairly evaluate **A. Image-Only** (`EfficientNet-B0`) vs. **B. Tabular-Only** (`XGBoost` / Tabular MLP) vs. **C. Hybrid** (`HybridSoilFusionNet`):
1. **Identical Eligible Cohort:** Filter to records passing `audit_paired_records` (`verification_status='lab_verified'`, non-null co-located image + lab NPK/pH, valid `testing_method`, `sample_collected_at`, unit normalization, and SHA-256/dHash deduplication).
2. **Leakage-Safe Group Splits:** Use `StratifiedGroupKFold` (`n_splits=5`, grouped by `field_id` / `farm_id`, `0` cross-split image MD5/dHash duplicates). Never use test folds for hyperparameter tuning or checkpoint selection.
3. **Evaluation Metrics:** Report **Accuracy**, **Balanced Accuracy**, **Macro-F1**, **Per-Class Precision & Recall**, and **Confusion Matrices** across all 3 models on identical held-out test folds, plus paired statistical comparison (e.g., McNemar's test / bootstrap CI).

---

## 6. Minimum Additional Data Required & Risks

- **Minimum Additional Data Required:**
  - **Hard minimum (`validate_paired_dataset` gate):** `>= 50` verified co-located `(image, lab_soil_test)` pairs across **`>= 10` distinct farms/fields** (to support 5-fold farm-grouped CV without leakage).
  - **Recommended for reliable 3-way comparison:** **`>= 150–300` verified pairs** across **`>= 20` farms/fields** and balanced target classes (`>= 20–30` samples per class in held-out evaluation).
- **Risks & Limitations:**
  1. Training on the current `11` unverified rows from `2` fields would cause severe farm-level overfitting and invalid metrics.
  2. Unit heterogeneity (`kg/ha` vs `mg/kg`/`ppm`, `% OM` vs `% TOC`) and lab-method differences (`Olsen` vs `Bray` P) must be normalized before tabular fusion.
  3. No superiority of hybrid fusion over single-modal baselines can be claimed until this controlled grouped evaluation is completed.

