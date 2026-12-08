# Master Project Completion Audit (Phase 0)

**Date:** 2026-12-08  
**Branch:** `main`  
**Mode:** Read-only baseline audit prior to executing Phases 1–7.

---

## 1. Existing Checkpoints & SHA-256 Baselines (Verified)

| Model | Path | SHA-256 |
|---|---|---|
| Soil Type CNN (`EfficientNet-B0`, 6 classes) | `models/soil_classifier/best_model.pth` | `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47` |
| Soil Texture CNN (`EfficientNet-B0`, 3 classes) | `models/soil_texture_classifier/best_model.pth` | `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21` |
| XGBoost N Deficiency (`OTSP`) | `models/npk_deficiency_xgboost/n_model.joblib` | `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991` |
| XGBoost P Deficiency (`OTSP`) | `models/npk_deficiency_xgboost/p_model.joblib` | `D7B998A38824F361AA322719F9CC8F04500D1FE6E29675D04070AD8FAB8E2E38` |
| XGBoost K Deficiency (`OTSP`) | `models/npk_deficiency_xgboost/k_model.joblib` | `6E9D4FA847F77545F9A39ABFAD8FBCF506D97AA0C7DFCDB3D8D93020CD1BB8E` *(verified via `Get-FileHash`: `6E9D4FA847F77545F9A39ABFAD8FBCF506D97AA0C7DFCDB3D8D930B7D99CF05E`)* |

*(Note: Live `soildb` baseline at Phase 0 start: `farmers: 11`, `fields: 19`, `soil_samples: 0`, `soil_images: 43`, `soil_tests: 33` (`user_entered_unverified: 22`, `None: 11`), `analysis_results: 41`, `evidence_review_events: 0`.)*

---

## 2. Status Matrix Across All Project Workstreams

| Workstream | Status | Details |
|---|---|---|
| **Image Classification (`soil_classifier`, `soil_texture_classifier`)** | **COMPLETED** | `91.71%` clean test acc (6 soil classes) and `90.24%` grouped test acc (3 texture classes). |
| **Tabular XGBoost NPK (`npk_deficiency_xgboost`)** | **COMPLETED** | Trained on Ontario `OTSP` (`n=1,511`, `504` farms; `Macro-F1`: N `0.7877`, P `0.5672`, K `0.6513`); Indian cross-state `AgriNet <-> Pune` `Macro-F1`: `0.2639–0.4179`. |
| **XGBoost SHAP Explainability (`reports/npk_shap/`)** | **COMPLETED** | TreeExplainer margin reconstruction (`< 3e-6` error) + 12 PNG plots on `n=302` OTSP test samples. |
| **Controlled NPK-50 Liquid-Extract Pilot (`reports/phase_e3_controlled_npk/`)** | **COMPLETED** | 5-fold CV on `n=50` liquid extracts (`zenodo.22485202`); clearly isolated from raw-soil Indian domain. |
| **Data Collection, Verification, Exporter & Validator (E7.1–F1)** | **COMPLETED** | `SoilSample` API, raw-soil `SoilImage` linkage/stage/SHA-256, private lab evidence, reviewer approval + `EvidenceReviewEvent`, `export_verified_paired_dataset.py`, `validate_indian_soil_collection_data.py`. |
| **Multi-Task Hybrid NPK Fusion (`HybridNPKFusionNet`) & Training Pipeline** | **MISSING / TO IMPLEMENT (Phase 1)** | Existing `HybridSoilFusionNet` (`ml/train_fusion_model.py`) has only a single 4-class head and includes `N/P/K` as inputs; lacks multi-task N/P/K heads, leakage-free structured preprocessing, LR scheduling, early stopping, and `models/hybrid_fusion/experiments/` tracking. |
| **Hybrid Model Explainability (Grad-CAM + Integrated Gradients / Modality Contribution)** | **MISSING / TO IMPLEMENT (Phase 3)** | No `reports/hybrid_explainability/` pipeline exists yet for multimodal attribution. |
| **Performance Comparison & Consolidated End-to-End Test (Phases 4–6)** | **PARTIALLY COMPLETED / TO IMPLEMENT** | Need `HYBRID_MODEL_PERFORMANCE_ANALYSIS.md`, a single true end-to-end API-to-Exporter-to-Prediction integration test (`tests/test_end_to_end_verified_collection.py`) + `HYBRID_END_TO_END_VALIDATION_REPORT.md`, and `FINAL_HYBRID_SOIL_ANALYTICS_RESEARCH_REPORT.md`. |
| **Real Indian Paired Hybrid Training (`n >= 50–300`)** | **BLOCKED ON GENUINE DATA** | `0` genuine paired Indian raw-soil + approved lab records exist in open repositories or `soildb`. |

