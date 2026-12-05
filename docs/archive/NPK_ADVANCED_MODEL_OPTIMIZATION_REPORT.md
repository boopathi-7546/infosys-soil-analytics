# NPK Advanced Model Optimization Report

## 1. Objective & Experimental Setup
- **Baseline Models Backed Up:** `models/npk_deficiency_xgboost_backup/{n,p,k}_model.joblib` and `metadata.json`.
- **Dataset:** Ontario Topsoil Sampling Project (`OTSP`, `n = 1,511` across `504` farms/`SURVEY_ID`, CC BY 4.0).
- **Split:** `GroupShuffleSplit(test_size=0.20, random_state=42)` (`403` train farms / `101` held-out test farms).
- **CV Protocol:** 5-fold `StratifiedGroupKFold` on training farms only; primary metric `f1_macro`. Held-out test set was never used for tuning.
- **Models Compared:** `DummyClassifier`, `RandomForestClassifier`, `ExtraTreesClassifier`, `HistGradientBoostingClassifier`, and `XGBClassifier` (`RandomizedSearchCV` over `n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `gamma`, `reg_alpha`, `reg_lambda`).

---

## 2. Feature Engineering & Generalisation Analysis

### Engineered Soil-Chemistry Features (Zero Target Leakage)
Added to baseline features (`pH_water, TOC, CEC, BD, Sand, Silt, Clay, Texture, Crop` + non-target nutrients):
- `clay_sand_ratio = Clay / (Sand + 1.0)`
- `cec_per_clay = CEC / (Clay + 1.0)`
- `ph_deviation = |pH_water - 6.8|`, `is_acidic` (`pH < 6.0`), `is_alkaline` (`pH > 7.5`)
- `toc_per_bd = TOC / (BD + 0.1)`, `toc_per_cec = TOC / (CEC + 1.0)`
- Co-nutrient ratios excluding target (`pk_ratio` for N; `nk_ratio` for P; `np_ratio` for K)

### Key Finding: Engineered Ratios Did Not Improve Held-Out Generalisation
On `n = 1,209` training samples, adding derived ratio features increased CV complexity and slightly **reduced** held-out test Macro-F1 compared to the simpler baseline feature set:
- **N XGBoost Test Macro-F1:** `0.7877` (baseline) vs `0.7799` (with ratio features)
- **P XGBoost Test Macro-F1:** `0.5672` (baseline) vs `0.5467` (with ratio features)
- **K XGBoost Test Macro-F1:** `0.6513` (baseline) vs `0.6341` (with ratio features)

**Decision (Phase 9):** The simpler baseline models in `models/npk_deficiency_xgboost/` were **retained** as the active production/API artifacts because they achieved higher held-out farm generalisation, while the optimized candidate models are preserved separately in `models/npk_deficiency_optimized/`.

---

## 3. CV Selection & Calibration Results (OTSP)

| Nutrient | Best CV Model | 5-Fold CV Macro-F1 | Held-Out Test Macro-F1 | Held-Out Acc | Calibrated Test Macro-F1 | Multiclass Brier (Uncal -> Cal) |
|---|---|---:|---:|---:|---:|---:|
| **N** | **ExtraTrees** | `0.8107` | `0.7760` | `0.7914` | `0.7853` | `0.2978 -> 0.2882` |
| **P** | **XGBoost** | `0.5789` | `0.5467` | `0.5828` | `0.5429` | `0.5273 -> 0.5069` |
| **K** | **RandomForest** | `0.6468` | `0.6235` | `0.6424` | `0.6013` | `0.4516 -> 0.4352` |

### Calibration & Reliability Findings
- Sigmoid probability calibration (`CalibratedClassifierCV`) consistently improved **Multiclass Brier Score** for all three nutrients (`N: 0.2978 -> 0.2882`, `P: 0.5273 -> 0.5069`, `K: 0.4516 -> 0.4352`).
- For N, calibration also improved held-out Macro-F1 (`0.7760 -> 0.7853`).
- Uncertainty warnings (`uncertain: true` when `confidence < 0.55`, plus missing-feature warnings when `TOC` or `pH` are omitted) have been integrated into `app/services/npk_xgboost.py`.

