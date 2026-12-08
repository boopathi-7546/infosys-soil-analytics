# SoilSense AI — Weeks 1–4 Review Summary

**Branch:** `weeks-1-4-final` | **Date:** 2026-12-08

---

## 1. Weeks 1–4 Deliverables & Evidence

| Deliverable | Evidence (File / Endpoint / Test) | Status |
|---|---|---|
| **Auth, Farmer/Field CRUD & IDOR Isolation** | `app/routers/auth.py`, `app/routers/fields.py`; `tests/test_auth.py`, `tests/test_fields.py` | **Done** |
| **5-Stage OpenCV Preprocessing & Image Upload** | `app/services/preprocessing.py`, `POST /api/fields/{id}/images`, `GET /api/images/{id}/preprocessed`; `tests/test_images.py` | **Done** |
| **Soil-Type CNN (`EfficientNet-B0`) + Grad-CAM** | `models/soil_classifier/best_model.pth`, `POST /api/images/{id}/predict`, `GET /api/images/{id}/gradcam`; `tests/test_cnn_predictions.py` | **Done with limitation** (`sandy_soil n=8`) |
| **Soil Texture CNN (Parent-Grouped)** | `models/soil_texture_classifier/best_model.pth`, `POST /api/images/{id}/predict-texture`; `tests/test_weeks_3_4_ml_suite.py` | **Done with limitation** (patch surface only) |
| **Visible Deficiency CNN (Maize Leaf)** | `models/nutrient_deficiency_detector/best_model.pth`, `POST /api/images/{id}/predict-deficiency`; `tests/test_weeks_3_4_ml_suite.py` | **Done with limitation** (maize leaf photos only) |
| **Rule-Based Soil Health, NPK & Crop Advisory** | `app/routers/soil_tests.py`, `POST /api/ml/predict-nutrient-deficiency`; `tests/test_soil_tests.py`, `tests/test_npk_deficiency.py` | **Done** (primary advisory) |
| **OTSP XGBoost NPK + TreeExplainer SHAP** | `models/npk_deficiency_xgboost/{n,p,k}_model.joblib`, `POST /api/ml/predict-nutrient-deficiency-xgb`; `tests/test_npk_shap_experiment.py` | **Done with limitation** (Ontario `OTSP` domain) |
| **Unified Deterministic Late Fusion (`POST /api/analyze`)** | `app/services/analysis.py`, `app/routers/analyze.py`, USDA texture triangle + `consistency` + `uncertain`; `tests/test_analyze.py` | **Done** (delivered substitute) |
| **Joint Hybrid Neural Fusion (`HybridSoilFusionNet` / `HybridNPKFusionNet`)** | `ml/train_fusion_model.py`, `ml/hybrid_npk_fusion.py`, `ml/run_hybrid_when_ready.py`, `GET /api/ml/hybrid-fusion/status`; `tests/test_hybrid_when_ready.py` | **Blocked by data** (`0` verified pairs) |
| **Single-File Farmer Dashboard** | `app/static/index.html` (`GET /`) | **Done** |

---

## 2. Measured Results (Copied From Verified Repo Files)

| Model / Experiment | Dataset & Split | Measured Metrics | Source File |
|---|---|---|---|
| **Soil-Type CNN (`seed=42`)** | `data/processed/phase_d2_clean` (`843/181/181`) | Test Acc `91.71%`, Balanced Acc `89.21%`, Macro-F1 `88.77%`, Weighted-F1 `91.91%`; `sandy_soil n=8` | `models/soil_classifier/metrics.json` |
| **Soil-Type CNN (5-Seed)** | `phase_d2_clean` (`seeds 42,123,2024,3407,7777`) | Test Acc `88.95% ± 2.37%` (`0.8895 ± 0.0237`), Macro-F1 `0.8549 ± 0.0307` | `models/soil_classifier/metrics.json` |
| **CNN Temperature Scaling (Phase 3A)** | `phase_d2_clean` `val (n=181)` -> `test (n=181)` | `T = 0.9910` (close to `1`, no meaningful change): Val LogLoss `0.3283 -> 0.3282`, Val ECE `0.0617 -> 0.0575`, Test Acc `0.9171` unchanged | `reports/phase_final/RESULTS.md` |
| **Soil Texture CNN (Grouped)** | `soil_texture_92k` (`1,250` test patches / `50` parents, `0` overlap) | Test Acc `90.24%` (`0.9024`), Macro-F1 `0.9093` | `models/soil_texture_classifier/metadata.json` |
| **OTSP XGBoost NPK + SHAP** | Ontario `OTSP` (`1,209` train / `302` test, `101` farms) | Test Macro-F1: **N `0.7877`**, **P `0.5672`**, **K `0.6513`** (Acc: `80.13%` / `60.60%` / `65.23%`) | `models/npk_deficiency_xgboost/metadata.json` |
| **Indian Cross-Region NPK** | `AgriNet` (`n=257`) ↔ `Pune SHC` (`n=130`) | Cross-state Macro-F1 `0.2639–0.4179` (`LORO 0.18–0.45` P/K); Phase 3 `LORO` `0.1459–0.2907` K, `0.2397` N->Pune | `docs/WEEKS_1_4_CONSOLIDATED_REPORT.md`, `reports/phase_final/RESULTS.md` |

---

## 3. Known Limitations

1. **Original Split Leakage Fixed:** Prior `data/processed` mixed offline-augmented variants and near-duplicates across splits; replaced by `data/processed/phase_d2_clean` (`1,355` raw images -> `10` quarantined -> SHA-256 + dHash deduplicated `843/181/181`, `0` cross-split overlap).
2. **Joint Hybrid Model Blocked (`0` Verified Pairs):** Live DB audit (`reports/hybrid_readiness/status.json`) shows `43` images, `33` soil tests, `13` FK-paired, `13` same-field, `11` unit-consistent (`2` mixed/unsupported units), and **`0` `laboratory_verified` pairs** (`11` rejected as `not_laboratory_verified`, `0` eligible). Decision-level late fusion (`POST /api/analyze`) is the delivered substitute.
3. **Weak Indian Cross-Region NPK Generalisation:** Ontario `OTSP` XGBoost models and 2-feature (`pH`, `OC`) Indian models do not transfer reliably across Indian regions (`Macro-F1 0.15–0.42`). Do not use ML outputs for fertilizer dosage.
4. **Maize Leaf Deficiency Model:** `nutrient_deficiency_detector` is trained on Maize Phosphorus Leaf Deficiency (`MPLD`) leaf images, **not** soil photographs.
5. **Experimental / Demo Models Below Baseline:** `nutrient_classifier` (Rice NPK) achieved `26.25%` test accuracy (below `34.75%` majority dummy); `degradation_forecaster` achieved `67.88%` vs `87.96%` dummy (`R² = -0.0008`).
6. **Non-Commercial Data Licence:** `900` of the `1,355` raw soil images (*Phantom-fs / Sheth et al. 2025*) are licensed **`CC BY-NC 4.0`** (non-commercial research/educational use only).

