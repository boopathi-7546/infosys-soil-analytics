# Hybrid Indian Soil AI — Final Research Report (Phases 1–12)

**Date:** 2026-12-07  
**Project:** AI-Powered Soil Analytics System for Nutrient Assessment and Intelligent Crop Advisory  
**Final Scientific Status:** **Infrastructure & Unimodal/Pilot Baselines Complete; Genuine Indian Paired Hybrid Training Blocked at `n = 0` Eligible Pairs (Zero Fabricated Pairs)**

---

## 1. Research Objective
Determine experimentally whether combining soil photographs with structured laboratory soil measurements improves soil classification and nutrient prediction compared with image-only and structured-only modalities on Indian agricultural soils, under strict leakage-free, provenance-verified evaluation.

## 2. Dataset Sources & Licenses
See `INDIAN_SOIL_DATASET_CATALOG.csv`, `INDIAN_SOIL_DATASET_PROVENANCE.md`, and `INDIAN_SOIL_DATASET_LICENSE_AUDIT.md`.
- **Indian Unpaired Tabular SHC:** `AgriNet` (`Mendeley DOI: 10.17632/c7tr9j78td.1`, `CC BY 4.0`, `n=257`, Bareilly UP), `Pune SHC` (`Mendeley DOI: 10.17632/6n3jjhncbp.1`, `CC BY 4.0`, `n=130`, Pune MH), `Rice NPK` (`data/external/rice_npk_fertility/`, `n=1,999`).
- **Unpaired Soil RGB Images:** `data/processed/phase_d2_clean/` (`n=1,205` across 6 soil classes), `data/external/soil_texture_92k/` (`zenodo.20404766`, `CC BY 4.0`, `92,050` patches).
- **Gated / Non-RGB Indian Sources:** ICAR-NBSS&LUP `NSSL` (`36,000+` VNIR hyperspectral curves), `BHOOMI/NSDAS` (GIS layers), IEEE DataPort Odisha (`10.21227/gtzr-t642`, UAV VNIR).
- **Isolated Non-Indian / Non-Raw-Soil Benchmarks:** `controlled_npk_50` (`zenodo.22485202`, `CC BY 4.0`, `n=50` liquid extracts), `OTSP` (`zenodo.22681515`, `CC BY 4.0`, `n=1,511` Ontario tabular), `LUCAS 2018` (`ESDAC` form-gated, `0` `F40` bare-soil rows in 2018).
- **Live PostgreSQL `soildb`:** `32` `soil_tests`, `42` `soil_images`, `0` `soil_samples`, `0` `evidence_review_events` → **`0` eligible verified pairs**.

## 3. Dataset Acquisition Methodology
Systematic searches across Zenodo API, Figshare API, DataCite API, Mendeley Data, ICAR-NBSS&LUP, and Kaggle confirmed that **no open-access Indian dataset provides 1-to-1 physical pairing between raw-soil RGB photographs and laboratory NPK/pH/OC**. No licenses or registration gates were bypassed, and no unpaired datasets were artificially joined.

## 4. Pairing Verification Methodology
Implemented end-to-end in `app/routers/soil_samples.py`, `app/routers/images.py`, `app/routers/soil_tests.py`, `ml/export_verified_paired_dataset.py`, and `ml/validate_paired_soil_dataset.py`:
- Requires physical `SoilSample` (`sample_id`, `collection_linkage_id`), raw-soil `photo_capture_stage` (`pre_bagging_in_situ` / `composite_tray_pre_quartering` / `core_exposed_face`; `liquid_extract` rejected), `verification_status == "laboratory_verified"`, `evidence_review_status == "EVIDENCE_APPROVED"`, non-self-approved `EvidenceReviewEvent`, and live SHA-256 verification on both image and evidence files.

## 5. Deduplication Methodology
`ml/build_hybrid_indian_soil_dataset.py` and `ml/export_verified_paired_dataset.py` enforce exact `image_sha256`, `evidence_sha256`, `sample_id`, and `collection_linkage_id` uniqueness and exclude `is_qc_duplicate` rows from primary training splits (`HYBRID_DATASET_QUALITY_REPORT.md`).

## 6. Final Eligible Sample Count
- **Genuine Eligible Paired Indian Samples:** **`0`** (target: `150–300`; `MINIMUM_PAIRED_SAMPLES = 50` in `ml/train_fusion_model.py`).

## 7. Geographic Distribution
- Unpaired Indian tabular SHC covers **Bareilly, Uttar Pradesh** (`AgriNet`, `n=257`) and **Pune, Maharashtra** (`Pune SHC`, `n=130`).
- Live `soildb` unverified records span Tamil Nadu (`Erode`, `Karur`) with `0` verified pairs.

## 8. Data Preprocessing
- Images: EXIF-normalized, RGB-converted, bounded (`MAX_SIDE_PX=1600`, `MODEL_INPUT_SIZE=224`).
- Tabular: Units preserved (`kg/ha`, `mg/kg`, `ppm`); never silently converted or fabricated.

## 9. Train / Validation / Test Methodology
`data/processed/hybrid_indian_soil/{train,validation,test}/` holds deterministic header-only splits (`csv_sha256 = 7994b44ef3df9e747464dc7a86663c5d9d7a4750b882858cb27bc4f3a91d8504`, `0` leakage verified in `HYBRID_DATA_SPLIT_INTEGRITY_REPORT.md`), ready for `StratifiedGroupKFold` grouped by `farm_group_id` once real paired data is collected.

## 10–13. Model Architectures & Training Configuration
- **Image-Only:** `EfficientNet-B0` (`models/soil_classifier/best_model.pth`, 6 soil classes, `91.71%` clean test acc, `1280-D` embedding).
- **Structured-Only (Experimental):** `XGBClassifier` (`models/npk_deficiency_xgboost/{n,p,k}_model.joblib`, `ColumnTransformer` -> `56` features on OTSP `n=1,511`).
- **Hybrid (`HybridSoilFusionNet`):** `ml/train_fusion_model.py` (`architecture_ready_untrained`, gated by `MINIMUM_PAIRED_SAMPLES = 50`).
- **Controlled NPK-50 Methodological Pilot (`ml/run_phase_e3_controlled_npk.py`):** 5-fold physical-sample CV on `n=50` liquid extracts (`reports/phase_e3_controlled_npk/`).

## 14–15. Multi-Seed Robustness & Model Comparison Results (Controlled NPK-50 Pilot)
From `reports/phase_e3_controlled_npk/phase_e3_summary.csv` (`n=50` liquid extracts, 5 outer folds):
- **Nitrogen (`N`):** `C_Hybrid_Linear` (`Macro-F1 = 0.4127`, `Acc = 0.6200`, `fold_macro_f1_std = 0.1709`) vs `A_Image_Linear` (`0.4002`, `0.6200`) vs `B_Tabular_RF` (`0.3917`, `0.6000`) vs `Majority` (`0.2551`, `0.6200`).
- **Phosphorus (`P`):** **`B_Tabular_RF` (`Macro-F1 = 0.4512`, `Acc = 0.7600`) outperforms Hybrid** (`C_Hybrid_Linear = 0.3589`, `C_Hybrid_RF = 0.3543`) and Image-only (`A_Image_RF = 0.3357`), due to `82%` `Low` class skew and 26-feature dilution.
- **Potassium (`K`):** `C_Hybrid_Linear` (`Macro-F1 = 0.5110`, `Acc = 0.6000`) vs `B_Tabular_Linear` (`0.4754`, `0.4800`) vs `A_Image_Linear` (`0.4240`, `0.5800`) vs `Majority` (`0.2808`, `0.4000`).
- **Hybrid Superiority Claim:** **NOT claimed.** At `n=50` liquid extracts, confidence intervals overlap widely and Hybrid degrades Phosphorus performance. On Indian raw-soil data (`n=0` paired), Hybrid training remains blocked.

## 16. Generalization Evaluation
Cross-state Indian external validation of the experimental XGBoost models (`AgriNet UP <-> Pune SHC MH`) yielded `Macro-F1` of `0.2639–0.4179` (`LORO 0.18–0.45` for P/K), confirming that regional calibration is essential and Ontario (`OTSP`) models cannot be generalized to Indian soils without local verified pairs.

## 17. SHAP Explainability Results (`reports/npk_shap/`)
Exact TreeExplainer margin reconstruction (`< 3e-6` max error across `n=302` held-out OTSP samples, `56` transformed features):
- **Nitrogen (`N`):** Top `Low`-class features: `TOC` (`1.8726`), `CEC` (`0.4398`), `Silt` (`0.2285`), `BD` (`0.1644`), `Potassium` (`0.1275`).
- **Phosphorus (`P`):** Top `Low`-class features: `Potassium` (`0.6349`), `crop_clean_Pasture` (`0.2799`), `Clay` (`0.1988`), `BD` (`0.1581`), `pH_water` (`0.1207`).
- **Potassium (`K`):** Top `Low`-class features: `Clay` (`0.8973`), `OlsenP` (`0.7193`), `Sand` (`0.1845`), `crop_clean_Forage` (`0.1520`), `Silt` (`0.1390`).
*(Note: XGBoost SHAP explains the OTSP tabular model, not `HybridSoilFusionNet`, and does not imply chemical causality.)*

## 18. Limitations
1. **`0` genuine paired Indian raw-soil + lab samples** in open repositories or `soildb`.
2. Production `POST /api/analyze` uses rule-based late fusion; `HybridSoilFusionNet` remains untrained (`architecture_ready_untrained`) until `>= 50–300` verified Indian pairs are collected.
3. All frozen production and experimental checkpoints remain untouched.

## 19. Scientific Conclusions
1. End-to-end collection, reviewer approval, verified export, deduplication, and leakage-free splitting infrastructure are **100% operational**.
2. Open-access Indian soil datasets are strictly unimodal (`AgriNet`/`Pune` tabular vs `phase_d2_clean` images); hybrid fusion superiority on Indian soils remains **unproven** until genuine co-located field collection is completed.

## 20. Future Work & Concrete Acquisition Plan
Execute field collection across `>= 15–20` Indian farms (`>= 150–300` physical `SoilSample`s) using the deployed Phase E7.1–E7.6.2 endpoints (`POST /api/soil-samples` → raw-soil `POST /api/fields/{id}/images` → `POST /api/soil-tests/{id}/evidence` → independent reviewer `approve` → `ml.export_verified_paired_dataset`), then run `ml/train_fusion_model.py` and `ml/evaluate_hybrid_fusion.py`.

---

## Visualizations Generated from Actual Data & Experiments
- [`reports/hybrid_indian_soil_pipeline/dataset_distribution.png`](reports/hybrid_indian_soil_pipeline/dataset_distribution.png)
- [`reports/hybrid_indian_soil_pipeline/indian_shc_location_distribution.png`](reports/hybrid_indian_soil_pipeline/indian_shc_location_distribution.png)
- [`reports/hybrid_indian_soil_pipeline/phase_e3_model_comparison.png`](reports/hybrid_indian_soil_pipeline/phase_e3_model_comparison.png)
- [`reports/phase_e3_controlled_npk/cm_n_comparison.png`](reports/phase_e3_controlled_npk/cm_n_comparison.png), [`cm_p_comparison.png`](reports/phase_e3_controlled_npk/cm_p_comparison.png), [`cm_k_comparison.png`](reports/phase_e3_controlled_npk/cm_k_comparison.png)
- [`reports/npk_shap/n_low_summary_bar.png`](reports/npk_shap/n_low_summary_bar.png), [`p_low_summary_bar.png`](reports/npk_shap/p_low_summary_bar.png), [`k_low_summary_bar.png`](reports/npk_shap/k_low_summary_bar.png)

