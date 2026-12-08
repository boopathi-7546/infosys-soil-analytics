# Hybrid Master Research Audit (Phase 1)

**Date:** 2026-12-07  
**Branch:** `main` (working tree includes Phases E7.1–E7.6.2, Docker, and Google OAuth updates)  
**Mode:** Read-only project audit prior to Phase 2 Indian dataset discovery & acquisition.

---

## 1. Existing Models & Checkpoints Inventory

| Component | Script / Service | Checkpoint | Status & Scope |
|---|---|---|---|
| **Soil Type CNN** | `ml/train_cnn.py`, `app/services/soil_classifier.py` | `models/soil_classifier/best_model.pth` | `EfficientNet-B0` (6 soil classes: `alluvial`, `black`, `clay`, `laterite`, `red`, `sandy`; `91.71%` clean test acc, `1280-D` embedding). Production image classifier. |
| **Soil Texture CNN** | `ml/train_texture_model.py` | `models/soil_texture_classifier/best_model.pth` | `EfficientNet-B0` (3 texture classes: `clay`, `loam`, `sand`; `90.24%` grouped test acc on 92k patches). Auxiliary patch classifier. |
| **Tabular NPK Deficiency (Experimental)** | `ml/train_npk_deficiency_xgboost.py` | `models/npk_deficiency_xgboost/{n,p,k}_model.joblib` | `XGBClassifier` trained on Ontario `OTSP` (`n=1,511`, `504` farms; `Macro-F1`: N `0.7877`, P `0.5672`, K `0.6513`). `experimental_ml`; cross-state Indian validation (`AgriNet <-> Pune`) yielded `Macro-F1 0.2639–0.4179`. |
| **Hybrid Fusion (`HybridSoilFusionNet`)** | `ml/train_fusion_model.py`, `ml/evaluate_hybrid_fusion.py` | *None* (`architecture_ready_untrained`) | Frozen `EfficientNet-B0` (`1280-D`) + Tabular MLP (`nitrogen`, `phosphorus`, `potassium`, `ph`, `organic_matter`, `moisture`, `testing_method`, `sample_depth_cm`, `bulk_density`). Enforces `MINIMUM_PAIRED_SAMPLES = 50`. |
| **Controlled NPK-50 Pilot** | `ml/run_phase_e3_controlled_npk.py` | *In-memory 5-fold CV* (`reports/phase_e3_controlled_npk/`) | Pilot on 50 liquid soil-extract images (`zenodo.22485202`). Not raw field soil photos; lacks pH/OM/moisture. |
| **SHAP Explainability** | `ml/run_npk_shap_experiment.py` | Frozen `npk_deficiency_xgboost` bundles (`reports/npk_shap/`) | Exact TreeExplainer margin reconstruction (`< 3e-6` error) on OTSP held-out test set (`n=302`, `101` farms). |

---

## 2. Existing Datasets & PostgreSQL State

- **Unpaired Local Image Datasets:**
  - `data/raw/` & `data/processed/phase_d2_clean/`: `1,355` raw / `1,205` clean RGB soil images (6 classes, `0` lab chemistry).
  - `data/external/soil_texture_92k/`: `92,050` patches (`246` parents, 3 texture classes, `0` lab chemistry).
  - `data/external/mpld_nutrient_deficiency/`: `20,892` maize **leaf** images (not soil).
- **Unpaired Local Tabular Datasets:**
  - `data/external/npk_verified/otsp_prepared.csv` (`1,511` Ontario rows, `0` images), `agrinet_prepared.csv` (`257`), `pune_shc_prepared.csv` (`130`).
  - `data/external/rice_npk_fertility/` (`2,000` rows, `0` images), `data/external/soilhealthdb_v2/` (`5,907` rows, `0` images).
- **External Benchmarks (Non-Indian / Non-Raw-Soil):**
  - `data/external_benchmarks/controlled_npk_50/`: `50` liquid soil-extract images + NPK (`CC BY 4.0`, `zenodo.22485202`).
  - `data/external_benchmarks/lucas_2018/`: `lucas_cover_attr.csv.zip` (`138 MB`); tabular lab file gated by ESDAC Request Form, `0` `F40` bare-soil rows in `2018`.
- **PostgreSQL `soildb`:**
  - `farmers: 11`, `fields: 19`, `soil_samples: 0`, `soil_images: 42`, `soil_tests: 32`, `analysis_results: 39`, `evidence_review_events: 0`.
  - **Eligible verified paired Indian samples exported by `ml/export_verified_paired_dataset.py`:** **`0`** (all `soil_tests` are unverified and `soil_samples = 0`).

---

## 3. Infrastructure & Pipeline Readiness

- **End-to-End Collection & Export Pipeline:** Stages A (`POST /api/soil-samples`), B (`SoilImage` sample linkage + capture-stage validation + SHA-256), C (`POST /soil-tests/{id}/evidence`), D (Reviewer approval + `EvidenceReviewEvent`), and E (`ml/export_verified_paired_dataset.py` + `ml/validate_paired_soil_dataset.py`) are implemented and verified.
- **Starting Gap for Hybrid Training:** **Zero (`0`) genuine, paired, Indian raw-soil image + laboratory NPK/pH/OC samples exist in the repository or `soildb`.** Phase 2 will search open Indian research repositories for any legitimately paired Indian dataset.

