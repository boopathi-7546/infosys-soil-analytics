# Final Hybrid Soil Analytics Research Report (Phase 6)

**Date:** 2026-12-08  
**Project:** AI-Powered Soil Analytics System for Nutrient Assessment and Intelligent Crop Advisory

---

## 1–4. Introduction, Problem Statement, Objectives & Existing Limitations
Predicting soil nutrient deficiency (N, P, K) and soil type for Indian agriculture requires linking raw field soil photographs with laboratory-verified Soil Health Card (SHC) measurements. Existing public datasets are unimodal (`phase_d2_clean` RGB images vs `AgriNet`/`Pune SHC` tabular chemistry), and live `soildb` currently holds `0` verified paired Indian samples.

## 5–6. Dataset Sources, Provenance & Preprocessing
- **Indian Unpaired Tabular:** `AgriNet` (`10.17632/c7tr9j78td.1`, `CC BY 4.0`, `n=257`, Bareilly UP), `Pune SHC` (`10.17632/6n3jjhncbp.1`, `CC BY 4.0`, `n=130`, Pune MH), `Rice NPK` (`n=1,999`).
- **Unpaired Soil RGB:** `data/processed/phase_d2_clean/` (`n=1,205`, 6 classes), `soil_texture_92k` (`zenodo.20404766`, `92,050` patches).
- **Primary XGBoost Training Source:** Ontario Topsoil Sampling Project (`OTSP`, `zenodo.22681515`, `CC BY 4.0`, `n=1,511` across `504` farms, Ontario, Canada).
- **Isolated Pilot Benchmark:** `controlled_npk_50` (`zenodo.22485202`, `CC BY 4.0`, `n=50` liquid extracts).
- **Preprocessing:** Images normalized to `224×224` RGB (`MAX_SIDE_PX=1600`); tabular features imputed (`median`/`Unknown`), scaled (`StandardScaler`), and one-hot encoded strictly on training splits (`ml/hybrid_npk_fusion.py`).

## 7–10. Models & Hybrid Fusion Architecture
- **Soil Type CNN:** `EfficientNet-B0` (`models/soil_classifier/best_model.pth`, `91.71%` clean test acc).
- **Soil Texture CNN:** `EfficientNet-B0` (`models/soil_texture_classifier/best_model.pth`, `90.24%` grouped test acc).
- **Tabular XGBoost NPK (`models/npk_deficiency_xgboost/`):** `XGBClassifier` on OTSP (`56` transformed features).
- **Multi-Task Hybrid Fusion (`HybridNPKFusionNet`, `ml/hybrid_npk_fusion.py`):**

```text
Soil Image (224x224) ──► Frozen EfficientNet-B0 (1280-D) ──► Linear(1280,128)+LN+ReLU ──┐
                                                                                         ├──► Concat(192) ──► Fusion MLP(128) ──► N / P / K Heads (3 classes each)
Non-Leaking Tabular  ──► Impute+Scale+OHE ──► Tabular MLP (64-D) ────────────────────────┘
```

## 11–13. Experimental Methodology, Training Config & Performance Evaluation
- **Leakage-Free Splitting:** Grouped strictly by `farm_group_id` / `SURVEY_ID` (`GroupShuffleSplit` / `StratifiedGroupKFold`).
- **Training Config (`train_hybrid_npk_experiment`):** Class-weighted `CrossEntropyLoss`, `AdamW(lr=1e-3, weight_decay=1e-4)`, `ReduceLROnPlateau`, early stopping (`patience=5`), deterministic seeds, checkpointing to `models/hybrid_fusion/experiments/`.
- **Performance Results (`HYBRID_MODEL_PERFORMANCE_ANALYSIS.md`):**
  - **OTSP Tabular XGBoost (`n=302` test, `101` farms):** `Macro-F1`: N `0.7877`, P `0.5672`, K `0.6513`.
  - **Indian Cross-State (`AgriNet <-> Pune`):** `Macro-F1`: `0.2639–0.4179` (`LORO 0.18–0.45` for P/K).
  - **Controlled NPK-50 Pilot (`n=50` liquid extracts):** `C_Hybrid_Linear` Macro-F1: N `0.4127`, P `0.3589` (below `B_Tabular_RF = 0.4512`), K `0.5110`.
  - **Genuine Indian Raw-Soil Hybrid Training:** **Blocked at `n = 0` eligible pairs** (`min_required = 50`).

## 14–15. Explainability (`reports/npk_shap/` & `reports/hybrid_explainability/`)
- **XGBoost SHAP (`n=302` OTSP test):** Exact TreeExplainer margin reconstruction (`< 3e-6` error). Top `Low`-class drivers: `TOC` (`1.8726`) for N, `Potassium` (`0.6349`) for P, `Clay` (`0.8973`) for K.
- **Hybrid Explainability (`ml/explain_hybrid_fusion.py`):** Grad-CAM (`image_features[-1]`), Gradient×Input structured attributions, and L2 modality gradient shares verified in `reports/hybrid_explainability/` (`infrastructure_test_only_untrained`).

## 16. End-to-End System Workflow
Verified across all 12 steps (`tests/test_end_to_end_verified_collection.py` + `HYBRID_END_TO_END_VALIDATION_REPORT.md`): Farmer → Field → `SoilSample` → Raw `SoilImage` → `SoilTest` → Private PDF Evidence → Independent Reviewer Approval → Verified Dataset Export → `validate_paired_csv()` → Advisory.

## 17–20. Discussion, Limitations, Future Work & Conclusion
The complete engineering, verification, fusion architecture, explainability, and export stack is tested and production-safe. **No Indian hybrid accuracy gain is claimed** because `0` genuine paired Indian raw-soil + approved lab samples exist yet. Collecting `>= 50–300` verified pairs across `>= 15–20` Indian farms via the deployed E7.1–E7.6.2 workflow will immediately unlock `ml.run_hybrid_npk_experiments` on real Indian data.

### Visualizations Referenced
- `reports/hybrid_indian_soil_pipeline/{dataset_distribution,indian_shc_location_distribution,phase_e3_model_comparison}.png`
- `reports/phase_e3_controlled_npk/{cm_n_comparison,cm_p_comparison,cm_k_comparison}.png`
- `reports/npk_shap/{n_low_summary_bar,p_low_summary_bar,k_low_summary_bar}.png`
- `reports/hybrid_explainability/{hybrid_gradcam_n,hybrid_gradcam_p,hybrid_gradcam_k,hybrid_modality_shares}.png`

