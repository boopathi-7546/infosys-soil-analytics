# Phase C1 — Independent Soil Data Experiment Plan (SoilSense AI)

**Date:** 2026-12-03  
**Status:** Planning & Audit Complete — **No model training started; no large downloads started; no production files modified.**

---

## 1. Strategic Objective

Because genuine paired raw-soil RGB + laboratory NPK data (`>= 50` `laboratory_verified` + `EVIDENCE_APPROVED` samples) is not yet available, Phase C1 advances **SoilSense AI** scientifically through **two strictly separated tracks**:
1. **Track 1 — Independent Indian Tabular Laboratory NPK Experiments** (continuous regression + SHAP explainability).
2. **Track 2 — Independent Raw-Soil RGB Image Classification Experiments** (6-class soil type + Grad-CAM preservation).

**Strict Separation Rule:** Track 1 (tabular lab data) and Track 2 (soil-type images) are **never** falsely paired, never mixed across domains, and image classification never claims to predict laboratory NPK.

---

## 2. Track 1: NPK Tabular Regression Experiment Plan

### 2.1 Candidate Datasets
1. **Primary Indian Regression Benchmark (Requires Download Approval):** **CIMMYT Bihar Soil Wet Chemistry (`hdl:11529/10548646`)** — `~3,183` Indian farmer-field samples with continuous wet-chemistry `N`, `P`, `K`, `pH`, `EC`, `SOC`, and micronutrients (using tabular wet-chemistry CSVs only; keeping MIR spectra optional/separate).
2. **Secondary Indian Validation Cohort:** **AgriNet IVRI Bareilly (`Mendeley 10.17632/c7tr9j78td.1`, `CC BY 4.0`, `n = 258`)** — continuous Indian `N, P, K, pH, OC, EC, S, Zn, B, Fe, Mn, Cu`.
3. **Existing Local Tabular Datasets (`data/DATASET_MANIFEST.csv`):** `Zenodo 15307297` (`2,000` rice NPK rows) and `SoilHealthDB V2` (`5,907` rows) — inspect exact continuous columns/units before modeling.

### 2.2 Splitting & Leakage-Prevention Design
- **Split Strategy:** `70%` Train / `15%` Validation / `15%` Held-out Test (or `5-fold GroupKFold`) grouped by **farm/village/district ID** (or spatial block) so samples from the same farm never appear in both train and test.
- **Pipeline Isolation:** Fit missing-value median imputers, scalers, and feature selectors **inside the training fold only**. Never impute target `N`, `P`, or `K` values.
- **Unit & Method Discipline:** Keep each dataset in its native units and extraction method (never pool `Total N` in `g/kg` with `Available N` in `kg/ha`).

### 2.3 Evaluation Metrics & Baselines
- **Regression Metrics (per nutrient N, P, K — or SOC/pH where appropriate):**
  - **MAE** (Mean Absolute Error, in native unit e.g. `kg/ha` or `mg/kg`)
  - **RMSE** (Root Mean Squared Error, in native unit)
  - **$R^2$** (Coefficient of Determination)
- **Models to Compare:** Dummy mean/median baseline vs. Ridge/ElasticNet vs. Random Forest Regressor vs. XGBoost Regressor + `TreeExplainer` SHAP summary/local explanations.
- **Existing Production Preservation:** Keep existing `models/npk_deficiency_xgboost/` (`OTSP` 3-class classifiers) and `POST /api/ml/predict-nutrient-deficiency` untouched.

---

## 3. Track 2: Soil Image Classification Experiment Plan

### 3.1 Baseline & Target Improvements
- **Current Baseline (`models/soil_classifier/best_model.pth`):** `EfficientNet-B0` (`89.81%` accuracy, `0.8899` Macro-F1 on `n = 206` test images; weakest on `alluvial_soil` recall `76.92%` and `sandy_soil` support `n = 9`).
- **Proposed Experiments (in isolated `models/experiments/`):**
  1. **Hash-Deduplicated Split Audit:** Verify zero exact/near-duplicate leakage across train/val/test in `data/raw/` and `data/processed/`.
  2. **Class-Weighted / Focal Loss + Augmentation Tuning:** Improve `alluvial_soil` vs. `laterite_soil` / `clay_soil` separation and minority `sandy_soil` recall.
  3. **Texture-Patch Pretraining (`Zenodo 20404766`, `92k` `Clay/Loam/Sand` patches):** Compare ImageNet-initialized `EfficientNet-B0` vs. `SoilTexture`-pretrained `EfficientNet-B0` fine-tuned on the 6 Indian soil classes.
- **Grad-CAM Preservation:** Verify that Grad-CAM overlay generation (`app/services/soil_classifier.py`) produces coherent, soil-focused saliency maps on all test classes without breaking API contracts.

---

## 4. Recommended Next Steps (Awaiting Approval)
1. **Inspect already-downloaded local CSVs** (`data/external/` `Zenodo 15307297` & `SoilHealthDB_V2.csv`) — **0 bytes extra download** — to check their exact columns, units, and missingness for Track 1.
2. **Optional:** Request approval of exact file sizes if you want to download **CIMMYT Bihar (`hdl:11529/10548646`)** or **AgriNet (`10.17632/c7tr9j78td.1`)** CSVs for Track 1.
3. Proceed to **Phase C2** (implementing and running the isolated Track 1 regression + Track 2 image experiments) once approved.

