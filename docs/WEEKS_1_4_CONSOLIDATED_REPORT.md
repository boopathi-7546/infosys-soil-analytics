# SoilSense AI — Weeks 1–4 Consolidated Technical Report

**Branch:** `weeks-1-4-final`  
**Date:** 2026-12-08  
**Test Suite:** `.\venv\Scripts\python.exe -m pytest -q` -> **280 passed, 43 warnings** (`0` failed, `2026-12-08`)

---

## 1. Executive Summary

Weeks 1–4 deliverables for **SoilSense AI** have been completed, audited, and verified end-to-end across FastAPI, PostgreSQL 16, PyTorch `EfficientNet-B0`, `XGBoost + SHAP`, OpenCV preprocessing, and the single-file dashboard (`app/static/index.html`):

- **API & Metric Integrity:** Deduplicated `/cnn/capabilities`, removed all hard-coded legacy metrics (`0.8981` / `0.8899`) in `app/routers/cnn.py` in favor of dynamic loading from `models/soil_classifier/metrics.json`, and standardized server documentation on port `8000`.
- **Leak-Free Soil Type Classifier:** Promoted `weighted_ce_seed_42.pth` (selected strictly on `phase_d2_clean/val` accuracy `91.71%`, `val_macro_f1 = 0.8941`) to `models/soil_classifier/best_model.pth` after backing up the prior leaky checkpoint to `models/soil_classifier/backup_20261205_leaky_split/`.
- **Parent-Grouped Soil Texture Classifier:** Retrained `models/soil_texture_classifier/best_model.pth` using `StratifiedGroupKFold` grouped by parent image ID (`0` parent overlap across `train`/`val`/`test`), achieving **`90.24%` test accuracy** and **`0.9093` Macro-F1** (replacing the prior `100.00%` patch-leaked checkpoint).
- **Unified Multi-Modal Analysis (`POST /api/analyze`):** Implemented `app/services/analysis.py` and `app/routers/analyze.py` providing deterministic rule-based `late_fusion` across visual CNN soil classification, rule-based soil health/advisory, and optional OTSP XGBoost NPK + SHAP without fabricating unmeasured NPK/pH.
- **Explicit Model Honesty:** Documented empirical limitations across `model_registry.py`, `metadata.json` files, `/api/cnn/capabilities`, and `README.md`.

---

## 2. Verified Datasets, Licences & Deduplication

### 2.1 Primary Soil Image Corpus (`data/sources.csv`)
| Source | Licence | Classes | Raw Images |
|---|---|---|---:|
| Soil Classification Research Dataset (Phantom-fs / Sheth et al. 2025) | `CC BY-NC 4.0` (**non-commercial only**) | `alluvial_soil`, `black_soil`, `laterite_soil`, `red_soil` | `900` |
| Soil Classification Dataset (Kaggle / Prasansha Satpathy) | `CC0: Public Domain` | `black_soil`, `red_soil`, `alluvial_soil`, `clay_soil` | `395` |
| Wikimedia Commons Soil Pedology Archive | `CC BY-SA 4.0` / `CC BY` / Public Domain | `sandy_soil` | `60` |
| **Total Verified Raw Soil Images** | — | **6 classes** | **`1,355`** |

- **Quarantine & Deduplication:** `data/CONFLICTING_LABEL_QUARANTINE.csv` quarantines 10 cross-class near-duplicate files (`5` groups between `alluvial_soil` and `clay_soil`). `scripts/prepare_dataset.py` enforces quarantine exclusion plus SHA-256 and perceptual dHash (`threshold=6`) deduplication before stratified splitting.
- **Clean Split (`data/processed/phase_d2_clean/`):** `843` train / `181` val / `181` test (`0` cross-split MD5 or dHash overlap).

### 2.2 External Datasets (`data/external/`, `CC BY 4.0`)
- **92k Soil Texture Image Patch Dataset** (`Zenodo 10.5281/zenodo.20404766`, `CC BY 4.0`): `92,050` patches from `246` parent images (`Clay`, `Loam`, `Sand`).
- **Maize Phosphorus Leaf Deficiency (MPLD)** (`Zenodo 10.5281/zenodo.10041514`, `CC BY 4.0`).
- **Ontario Topsoil Sampling Project (OTSP)** (`Zenodo 10.5281/zenodo.22681515`, `CC BY 4.0`, `n = 1,511` across `504` farms).
- **AgriNet IVRI Bareilly** (`Mendeley 10.17632/c7tr9j78td.1`, `CC BY 4.0`, `n = 257`) & **Pune SHC** (`Mendeley 10.17632/6n3jjhncbp.1`, `CC BY 4.0`, `130` deduplicated samples).
- **Training Data of Soil NPK Fertility for Rice Cultivation** (`Zenodo 10.5281/zenodo.15307297`, `CC BY 4.0`).
- **SoilHealthDB V2** (`Zenodo 10.5281/zenodo.17565204`, `CC BY 4.0`).

---

## 3. Model Inventory, Verified Metrics & Honesty Disclaimers

| Model | Endpoint | Status | Verified Metrics | Honest Limitations |
|---|---|---|---|---|
| `soil_type_classifier` (`EfficientNet-B0`, `seed=42`) | `POST /api/images/{id}/predict` | `trained_and_validated` | Val Acc `91.71%`; Test (`n=181`): Acc **`91.71%`**, Balanced Acc `89.21%`, Macro-F1 `88.77%`, Weighted-F1 `91.91%`; 5-seed mean `88.95% ± 2.37%` | Visual surface class only; `sandy_soil` test support is `n=8` (`±12.5 pp` per sample). |
| `soil_texture_classifier` (`EfficientNet-B0`, grouped) | `POST /api/images/{id}/predict-texture` | `trained_and_validated` | `StratifiedGroupKFold` (`0` parent overlap, `n=1,250` test patches / `50` parents): Acc **`90.24%`**, Macro-F1 **`0.9093`** | Patch-level surface texture (`clay`/`loam`/`sand`); not a lab hydrometer/sieve test. |
| `nutrient_deficiency_detector` (`EfficientNet-B0`) | `POST /api/images/{id}/predict-deficiency` | `trained_and_validated` | MPLD Test Acc `87.22%`, Macro-F1 `0.8723` | **PLANT LEAF MODEL ONLY** (maize leaves, not soil photos). |
| `nutrient_classifier` (`XGBoost`) | `POST /api/ml/predict-nutrient-fertility` | `trained_and_validated` (Demo) | Test Acc **`26.25%`**, Macro-F1 `0.2082`, ROC-AUC `0.4831` | **Below majority-class dummy (`34.75%`)** — demo only, not for agronomic use. |
| `degradation_forecaster` (`XGBoost`) | `POST /api/ml/predict-degradation-risk` | `trained_and_validated` (Exp.) | Chronological split (`2010–2016`, `n=274`): Acc **`67.88%`** vs dummy `87.96%`, ROC-AUC `0.4662`, `R² = -0.0008` | Experimental only; distinct from descriptive historical trend analysis. |
| `npk_deficiency_xgboost` (`N/P/K XGBoost + SHAP`) | `POST /api/ml/predict-nutrient-deficiency-xgb` | `trained_and_validated` (`experimental_ml`) | OTSP held-out Macro-F1: `N=0.788`, `P=0.567`, `K=0.651` | Trained on Ontario `OTSP`; cross-state Indian validation yields Macro-F1 `0.2639–0.4179` (`LORO 0.18–0.45` for P/K). |
| `late_fusion` (Deterministic) | `POST /api/analyze` | `active_rule_based` | Combines CNN + Soil-Test Health + OTSP XGBoost | Never fabricates unmeasured NPK/pH. |
| `hybrid_fusion` (`HybridSoilFusionNet`) | `GET /api/ml/hybrid-fusion/status` | `architecture_ready_untrained` | N/A | Blocked: `0` genuine paired field image + lab soil-test records. |

---

## 3.1 Fusion Architectures
- **`HybridSoilFusionNet` (`ml/train_fusion_model.py`):** Multimodal architecture over frozen EfficientNet-B0 1280-D features and six lab features (`nitrogen`, `phosphorus`, `potassium`, `ph`, `organic_matter`, `moisture`). Registered in `models/hybrid_fusion/metadata.json` and `app/services/model_registry.py` as `architecture_ready_untrained` because `0` laboratory-verified paired records exist.
- **`HybridNPKFusionNet` (`ml/hybrid_npk_fusion.py`):** Multi-task network with separate N, P, and K heads, used only for the controlled NPK-50 pilot and explainability infrastructure tests, **not in production**.
- **Live `/api/analyze` (`app/services/analysis.py`):** Uses deterministic rule-based **decision-level (late) fusion** combining visual soil CNN predictions, structured soil-test scoring/advisory, and optional OTSP XGBoost NPK without fabricating unmeasured lab values.

---

## 3.2 Hybrid Fusion Status & LUCAS 2018 Rejection

- **Hybrid fusion status:** **decision-level late fusion; joint model pending verified data.** A read-only audit of the live database (`python -m ml.evaluate_hybrid_fusion`) confirmed `43` images and `33` soil tests (`13` FK-paired, `13` same-field, `11` unit-consistent, **`0` `laboratory_verified`** pairs, `0` eligible for fusion; `2` rejected for `mixed_or_unsupported_units` and `11` for `not_laboratory_verified`). Decision-level late fusion (`POST /api/analyze`) is the delivered substitute, and the one-command readiness gate (`python -m ml.run_hybrid_when_ready`) is built to unlock leakage-safe joint training once at least **`50` `laboratory_verified`, unit-consistent, same-sample pairs from at least `5` distinct farms** are collected via the E7 workflow. No accuracy claim is made for joint hybrid fusion.
- **Why LUCAS 2018 was rejected:** LUCAS 2018 (`LUCAS_COVER` + `LUCAS 2018 TOPSOIL`) was rejected because `lucas_cover_attr.csv` contains **`0` `F40` bare-soil rows in `2018`** and the laboratory table is ESDAC request-form gated, with European soil units/domain. Cover photos from a different survey year must never be paired with 2018 laboratory rows.

---

## 4. Reproduction Steps

```powershell
# 1. Activate environment
.\venv\Scripts\Activate.ps1

# 2. (Optional) Prepare clean deduplicated soil dataset
.\venv\Scripts\python.exe scripts\prepare_dataset.py --raw data\raw --out data\processed

# 3. (Optional) Retrain parent-grouped soil texture classifier
.\venv\Scripts\python.exe ml\train_texture_model.py

# 4. Run full automated test suite
.\venv\Scripts\python.exe -m pytest -q

# 5. Start API server on port 8000
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

---

## 5. Archived & Supporting Documentation

- [Android Testing Checklist](android_testing_checklist.md)
- Historical Weeks 1–4 phase audits and intermediate reports have been archived under `docs/archive/`.
- Phase E7 / lab-evidence workflow, Docker, and PostgreSQL collection-infrastructure reports are grouped under `docs/archive/week5_plus_infrastructure/` and are **beyond the Weeks 1–4 scope**.

