# Phase C2 — Leakage-Safe Baseline Experiment Report

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Code & Artifacts:** `ml/experiments/phase_c2/run_baselines.py`, `models/experiments/phase_c2/`, `reports/phase_c2/`  
**Status:** Executed in strict isolation — **Production models, PostgreSQL, APIs, dashboard, production SHAP, and Grad-CAM remain untouched.**

---

## 1. Datasets, Feature Matrices & Leakage Controls

1. **AgriNet (`data/external/npk_verified/agrinet_prepared.csv`, `n = 257`, Bareilly, UP):**
   - **Permitted Predictors (`9` numeric):** `pH`, `EC`, `OC`, `S`, `Zn`, `B`, `Fe`, `Mn`, `Cu`.
   - **Excluded:** `Sample`, `Area in Acre`, `Bigha`, `N`, `P`, `K`, `N_status_SHC`, `P_status_SHC`, `K_status_SHC`.
   - **Preprocessing (`Pipeline` per fold):** `SimpleImputer(strategy="median")` → `StandardScaler()`.
   - **Validation:** `5-fold KFold(shuffle=True, random_state=42)` for regression; `5-fold StratifiedKFold(shuffle=True, random_state=42)` for binary classification (`P_status_SHC`, `K_status_SHC`; `N_status_SHC` skipped because it is 100% `Low`).
2. **Pune SHC (`data/external/npk_verified/pune_shc_prepared.csv`, `n = 130`, Pune, MH):**
   - **Permitted Predictors (`8`):** Numeric `pH`, `OC`; Ordinal `S_cat`, `Zn_cat`, `B_cat`, `Fe_cat`, `Mn_cat`, `Cu_cat` (`Low < Medium < High`).
   - **Excluded:** `dataset`, `state`, `region` (used strictly as `GroupKFold` group key), `year`, `N_kg_ha`, `N_status`, `P_status`, `K_status`.
   - **Preprocessing (`ColumnTransformer` per fold):** Median imputer + `StandardScaler()` for numeric; most-frequent imputer + `OrdinalEncoder()` for categorical.
   - **Validation:** `GroupKFold(n_splits=5)` by `region` (`Mawal: 41`, `Haveli: 38`, `Indapur: 36`, `Bhor: 10`, `Khed+Pune: 5`).

---

## 2. Experiment 1: AgriNet NPK Regression (`n = 257`, Pooled OOF)

| Target | Model | MAE (`kg/ha`) | RMSE (`kg/ha`) | $R^2$ | Top XGBoost SHAP Features (`raw_predicted_value_kg_ha`) |
|---|---|---:|---:|---:|---|
| **N** | `dummy_median` | `26.7899` | `32.8640` | `-0.0572` | — |
| **N** | `ridge` | `6.5732` | `8.1853` | `0.9344` | — |
| **N** | `random_forest` | `6.3432` | `8.2434` | `0.9335` | — |
| **N** | `xgboost` | **`6.2774`** | **`8.0477`** | **`0.9366`** | `OC` (`19.29`), `pH` (`5.39`), `Zn` (`3.61`), `B` (`1.19`), `EC` (`1.15`) |
| **P** | `dummy_median` | `5.2006` | `5.7962` | `-0.0533` | — |
| **P** | `ridge` | `1.4824` | `1.8509` | `0.8926` | — |
| **P** | `random_forest` | **`1.1550`** | **`1.6225`** | **`0.9175`** | — |
| **P** | `xgboost` | `1.1650` | `1.7022` | `0.9092` | `Mn` (`2.62`), `Zn` (`1.14`), `Fe` (`0.85`), `OC` (`0.75`), `pH` (`0.71`) |
| **K** | `dummy_median` | `39.2198` | `54.1011` | `-0.0495` | — |
| **K** | `ridge` | **`10.2002`** | **`12.7070`** | **`0.9421`** | — |
| **K** | `random_forest` | `10.2673` | `12.8481` | `0.9408` | — |
| **K** | `xgboost` | `10.7843` | `13.6936` | `0.9328` | `EC` (`17.57`), `Fe` (`12.77`), `OC` (`7.39`), `pH` (`5.15`), `B` (`3.36`) |

---

## 3. Experiment 2: AgriNet P & K Fertility Classification (`n = 257`, Pooled OOF)

| Target | Model | Accuracy | Macro-F1 | Balanced Acc | Confusion Matrix (`[Low, Medium]`) | Top XGBoost SHAP (`log_odds_margin`) |
|---|---|---:|---:|---:|---|---|
| **P_status_SHC** | `dummy_most_frequent` | `0.5136` | `0.3393` | `0.5000` | `[[0, 125], [0, 132]]` | — |
| **P_status_SHC** | `logistic_regression` | **`0.9844`** | **`0.9844`** | **`0.9848`** | `[[125, 0], [4, 128]]` | — |
| **P_status_SHC** | `random_forest` | **`0.9844`** | **`0.9844`** | **`0.9848`** | `[[125, 0], [4, 128]]` | — |
| **P_status_SHC** | `xgboost` | `0.9728` | `0.9727` | `0.9728` | `[[122, 3], [4, 128]]` | `Mn` (`2.12`), `OC` (`1.14`), `Zn` (`0.69`), `Cu` (`0.57`), `B` (`0.34`) |
| **K_status_SHC** | `dummy_most_frequent` | `0.6109` | `0.3792` | `0.5000` | `[[0, 100], [0, 157]]` | — |
| **K_status_SHC** | `logistic_regression` | **`0.9494`** | **`0.9461`** | **`0.9404`** | `[[90, 10], [3, 154]]` | — |
| **K_status_SHC** | `random_forest` | `0.9377` | `0.9343` | `0.9327` | `[[91, 9], [7, 150]]` | — |
| **K_status_SHC** | `xgboost` | `0.9261` | `0.9215` | `0.9177` | `[[88, 12], [7, 150]]` | `Fe` (`1.43`), `pH` (`1.42`), `B` (`0.99`), `OC` (`0.58`), `Mn` (`0.15`) |

---

## 4. Experiment 3: Pune SHC N/P/K Classification (`n = 130`, `GroupKFold` by `region`, Pooled OOF)

| Target | Model | Accuracy | Macro-F1 | Balanced Acc | Confusion Matrix (`[Low, Med, High]`) | Top XGBoost SHAP (`log_odds_margin`) |
|---|---|---:|---:|---:|---|---|
| **N_status** | `dummy_most_frequent` | `0.5615` | `0.2397` | `0.3333` | `[[73,0,0],[45,0,0],[12,0,0]]` | — |
| **N_status** | `logistic_regression` | **`0.6154`** | **`0.4799`** | **`0.6552`** | `[[64,8,1],[10,4,31],[0,0,12]]` | — |
| **N_status** | `random_forest` | `0.5462` | `0.4794` | `0.6084` | `[[57,16,0],[31,2,12],[0,0,12]]` | — |
| **N_status** | `xgboost` | `0.5000` | `0.4204` | `0.4706` | `[[54,19,0],[30,4,11],[1,4,7]]` | `OC` (`1.12`), `Mn_cat` (`0.49`), `pH` (`0.42`), `Fe_cat` (`0.21`), `S_cat` (`0.20`) |
| **P_status** | `dummy_most_frequent` | `0.3846` | `0.2546` | `0.2751` | `[[35,25,0],[47,15,0],[2,6,0]]` | — |
| **P_status** | `logistic_regression` | **`0.5154`** | **`0.4558`** | **`0.5102`** | `[[27,26,7],[17,36,9],[0,4,4]]` | — |
| **P_status** | `random_forest` | `0.5000` | `0.3999` | `0.3911` | `[[30,30,0],[25,34,3],[0,7,1]]` | — |
| **P_status** | `xgboost` | `0.4615` | `0.3119` | `0.3265` | `[[22,38,0],[24,38,0],[0,8,0]]` | `Cu_cat` (`0.54`), `pH` (`0.45`), `OC` (`0.31`), `B_cat` (`0.14`), `Zn_cat` (`0.12`) |
| **K_status** | `dummy_most_frequent` | `0.5692` | `0.2418` | `0.3333` | `[[0,0,10],[0,0,46],[0,0,74]]` | — |
| **K_status** | `logistic_regression` | `0.3154` | `0.2780` | `0.3123` | `[[3,1,6],[13,15,18],[21,30,23]]` | — |
| **K_status** | `random_forest` | `0.5000` | `0.3951` | `0.4025` | `[[2,6,2],[6,19,21],[9,21,44]]` | — |
| **K_status** | `xgboost` | **`0.5462`** | **`0.4372`** | **`0.4433`** | `[[2,4,4],[5,24,17],[6,23,45]]` | `pH` (`0.69`), `OC` (`0.38`), `Cu_cat` (`0.15`), `Zn_cat` (`0.14`), `Fe_cat` (`0.14`) |

- **Pune Fold-Level & Missing-Class Flags:** `Bhor` (`n=10`) is 100% `Low` for `N_status`; `Haveli` (`n=38`) and `Indapur` (`n=36`) have `0` `High` N/P cases; `Khed+Pune` (`n=5`) has `0` `Medium` N and `0` `High` P. Full per-fold metrics are recorded in `reports/phase_c2/phase_c2_results.json`.

---

## 5. Experiment 4: Pune Nitrogen Regression (`N_kg_ha`, `n = 130`, `GroupKFold` by `region`)

| Model | Pooled MAE (`kg/ha`) | Pooled RMSE (`kg/ha`) | Pooled $R^2$ | Failed / Notes |
|---|---:|---:|---:|---|
| **`dummy_median`** | **`166.6528`** | **`221.8632`** | **`-0.2185`** | Baseline |
| `ridge` | `183.4594` | `236.6098` | `-0.3859` | Worse than Dummy |
| `random_forest` | `193.5121` | `277.4463` | `-0.9055` | Worse than Dummy |
| `xgboost` | `180.5259` | `277.7423` | `-0.9096` | Worse than Dummy (Top SHAP: `OC` `101.58`, `Mn_cat` `58.90`, `pH` `35.86`) |

---

## 6. Failed Models, Warnings & Scientific Limitations
- **Failed Fits:** `0` training exceptions across all 36 model-target runs.
- **Warnings Recorded:** `sklearn` emitted expected single-label / unseen-label `UserWarning`s on Pune `GroupKFold` test folds (where a held-out sub-district lacked minority classes) — captured and logged rather than suppressed.
- **SHAP Interpretation Note:** SHAP values (`TreeExplainer`) reflect statistical associations learned by the tree ensemble on these regional datasets, **not causal soil-chemistry mechanisms**.
- **Limitations:** Small sample sizes (`n=257`, `n=130`), missing farm-level grouping IDs in AgriNet (spatial dependence within Bareilly cannot be ruled out), only 6 sub-district groups in Pune, and zero soil images.

---

## 7. Final GO / NO-GO Recommendations

1. **AgriNet NPK Regression:** **CONDITIONAL GO** — Strongly beats `Dummy` (`R^2 = 0.9175–0.9421`), valid as a **Bareilly-only** tabular baseline (do not claim pan-India generalization).
2. **AgriNet P/K Classification:** **CONDITIONAL GO** — Strong Low/Medium discrimination (`Macro-F1 = 0.9461–0.9844`), limited to binary Low/Medium within Bareilly.
3. **Pune SHC N/P/K Classification:** **CONDITIONAL GO (Research Baseline Only) / NO-GO for Production** — Beats `Dummy` on Macro-F1 (`0.4372–0.4799`), but cross-sub-district generalization is weak due to `n=130` and sparse minority classes.
4. **Pune Nitrogen Regression (`N_kg_ha`):** **NO-GO** — Every ML model underperformed `DummyRegressor(strategy="median")` under `GroupKFold` by `region` (`R^2 = -0.3859` to `-0.9096` vs. Dummy `-0.2185`).

