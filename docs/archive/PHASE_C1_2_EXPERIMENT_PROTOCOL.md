# Phase C1.2: Leakage-Safe Experiment Protocol

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Environment Verified:** `scikit-learn 1.9.1`, `xgboost 3.2.0`  
**Status:** Read-Only Protocol Specification — **No model training executed; no datasets, DB, APIs, or checkpoints modified.**

---

## 1. Strict Leakage & Separation Rules (All 4 Experiments)

1. **No Dataset Mixing:** `agrinet_prepared.csv` (`n = 257`, Bareilly, UP) and `pune_shc_prepared.csv` (`n = 130`, Pune, MH) are evaluated in **completely separate experiments**.
2. **No Target-Derived Predictors:**
   - Never use `N_status_SHC`, `P_status_SHC`, or `K_status_SHC` when predicting continuous `N`, `P`, or `K` in AgriNet (or vice versa).
   - Never use `N_status` when predicting `N_kg_ha` in Pune SHC (or `N_kg_ha` when classifying `N_status`).
3. **No Identifier / Administrative Metadata Predictors:** Exclude `Sample`, `Area in Acre`, `Bigha`, `dataset`, `state`, `region`, and `year` from predictor matrices.
4. **Pipeline-Only Preprocessing:** All `SimpleImputer(strategy="median")`, `StandardScaler()`, and `OrdinalEncoder` / `OneHotEncoder` steps must live inside `sklearn.pipeline.Pipeline` / `ColumnTransformer`, fitted **exclusively on each training fold** (`fit` on train fold only, `transform` on validation/test fold). Zero full-dataset preprocessing or test-fold tuning.
5. **Reproducibility:** Fixed `random_state = 42` across all splitters and estimators.

---

## 2. Feature Matrices by Experiment

### Experiment 1: AgriNet NPK Regression (`agrinet_prepared.csv`, `n = 257`)
- **Targets (3 separate single-output regressions):** `N` (`kg/ha`, range `59–179`), `P` (`kg/ha`, range `1.26–21.18`), `K` (`kg/ha`, range `58–275`).
- **Permitted Predictors (all `float64` numeric soil covariates, 9 features):** `pH`, `EC`, `OC`, `S`, `Zn`, `B`, `Fe`, `Mn`, `Cu`.
- **Excluded Columns & Why:**
  - `Sample` (sequential ID — non-physical).
  - `Area in Acre`, `Bigha` (farm plot size metadata — not soil chemistry).
  - `N_status_SHC`, `P_status_SHC`, `K_status_SHC` (**direct deterministic threshold leakage** of `N`, `P`, `K`).
  - *Note on cross-nutrient predictors:* Primary baseline uses non-NPK soil chemistry (`pH, EC, OC, S..Cu`) to avoid circularity; if a secondary sensitivity run includes the *other* two continuous nutrients (e.g., `P, K` when predicting `N`), it must be reported separately.

### Experiment 2: AgriNet P & K Fertility Classification (`agrinet_prepared.csv`, `n = 257`)
- **Targets (2 separate binary classifications):** `P_status_SHC` (`Medium: 132`, `Low: 125`) and `K_status_SHC` (`Medium: 157`, `Low: 100`). *(Skip `N_status_SHC`: single-class `Low: 257`.)*
- **Permitted Predictors (9 numeric features):** `pH`, `EC`, `OC`, `S`, `Zn`, `B`, `Fe`, `Mn`, `Cu`.
- **Excluded Columns & Why:** `Sample`, `Area in Acre`, `Bigha`, `N`, `P`, `K` (continuous `P`/`K` directly determine `P_status_SHC`/`K_status_SHC`), and all `*_status_SHC` columns.

### Experiment 3: Pune SHC N/P/K Classification (`pune_shc_prepared.csv`, `n = 130`)
- **Targets (3 separate 3-class classifications):** `N_status` (`Low: 73, Medium: 45, High: 12`), `P_status` (`Medium: 62, Low: 60, High: 8`), `K_status` (`High: 74, Medium: 46, Low: 10`).
- **Permitted Predictors:**
  - Numeric (`2`): `pH`, `OC`.
  - Ordinal/Categorical (`6`): `S_cat`, `Zn_cat`, `B_cat`, `Fe_cat`, `Mn_cat`, `Cu_cat` (ordered `Low < Medium < High`).
- **Excluded Columns & Why:** `dataset`, `state` (constants), `region` (used **only** as `GroupKFold` group key, never as a predictor), `year` (temporal metadata, 1 null), `N_kg_ha` (**direct leakage** for `N_status`), and the non-target `*_status` columns in the primary independent baseline.

### Experiment 4: Pune Nitrogen Regression (`pune_shc_prepared.csv`, `n = 130`)
- **Target:** `N_kg_ha` (`kg/ha`, continuous).
- **Permitted Predictors:** Numeric `pH`, `OC`; Ordinal/Categorical `S_cat`, `Zn_cat`, `B_cat`, `Fe_cat`, `Mn_cat`, `Cu_cat`.
- **Excluded Columns & Why:** `dataset`, `state`, `region` (group key only), `year`, `N_status` (**direct deterministic leakage** of `N_kg_ha`), and `P_status`/`K_status` in the primary covariate-only baseline.

---

## 3. Validation & Exact Fold Distributions

### 3.1 AgriNet (`n = 257`, no farm/village IDs)
- **Regression (Exp. 1):** `KFold(n_splits=5, shuffle=True, random_state=42)` (`52, 52, 51, 51, 51` test samples per fold).
- **Classification (Exp. 2):** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`:
  - **`P_status_SHC`:** Folds 1–2 (`Medium: 27, Low: 25`), Folds 3–5 (`Medium: 26, Low: 25`).
  - **`K_status_SHC`:** Folds 1–2 (`Medium: 32, Low: 20`), Folds 3–5 (`Medium: 31, Low: 20`).
- **Limitation:** Because `AgriNet_Dataset-G7TD2K.csv` contains only `Sample 1..257` with no farm/village IDs, shuffled 5-fold CV cannot prevent spatial autocorrelation within Bareilly district.

### 3.2 Pune SHC (`n = 130`, `GroupKFold(n_splits=5)` by `region`)
Region counts: `Mawal: 41`, `Haveli: 38`, `Indapur: 36`, `Bhor: 10`, `Khed: 4`, `Pune (missing sub-district fallback): 1`.  
**Observed `GroupKFold(n_splits=5)` folds (regions are NEVER merged just to inflate metrics):**

| Fold | Regions (`n`) | `N_status` Counts | `P_status` Counts | `K_status` Counts | Class-Coverage Flag |
|---:|---|---|---|---|---|
| **1** | `['Mawal']` (`41`) | `Low: 19, Med: 14, High: 8` | `Low: 21, Med: 14, High: 6` | `High: 21, Med: 17, Low: 3` | All 3 classes present |
| **2** | `['Haveli']` (`38`) | `Med: 26, Low: 12` | `Med: 20, Low: 18` | `Med: 19, High: 18, Low: 1` | **Missing `High` N & `High` P** |
| **3** | `['Indapur']` (`36`) | `Low: 31, Med: 5` | `Med: 19, Low: 17` | `High: 31, Med: 5` | **Missing `High` N, `High` P, `Low` K** |
| **4** | `['Bhor']` (`10`) | `Low: 10` | `Med: 8, High: 2` | `Low: 6, Med: 4` | **Single-class `N` (`Low` only); missing `Low` P & `High` K** |
| **5** | `['Khed', 'Pune']` (`5`) | `High: 4, Low: 1` | `Low: 4, Med: 1` | `High: 4, Med: 1` | **Tiny fold (`n=5`); missing `Med` N, `High` P, `Low` K** |

- **Why `StratifiedGroupKFold` does not solve this:** Testing `StratifiedGroupKFold(n_splits=5)` only swaps fold ordering (e.g., pairing `Bhor` + `Pune` as `n=11` and leaving `Khed` as `n=4`) because 5 of the 6 sub-districts physically lack at least one minority class (`High` N, `High` P, or `Low` K).
- **Reporting Rule:** Always report **both per-fold metrics (with missing-class flags) AND pooled out-of-fold (OOF) metrics** across all `130` samples.

---

## 4. Baseline Models & Metrics

- **Regression Baselines (Exp. 1 & 4):** `DummyRegressor(strategy="median")`, `Ridge(random_state=42)`, `RandomForestRegressor(n_estimators=200, random_state=42)`, `XGBRegressor(random_state=42)`.
  - **Metrics:** `MAE`, `RMSE` (in `kg/ha`), and `$R^2$` (per-fold mean ± std and pooled OOF).
- **Classification Baselines (Exp. 2 & 3):** `DummyClassifier(strategy="most_frequent")`, `LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)`, `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)`, `XGBClassifier(random_state=42)`.
  - **Metrics:** **Macro-F1**, **Balanced Accuracy**, Accuracy, per-class precision/recall/support, and OOF confusion matrix. *(Never rely on accuracy alone.)*

---

## 5. Scientific Limitations & GO / NO-GO Criteria

- **Shared Limitations:** Small sample sizes (`n = 257` and `n = 130`), missing farm-level IDs in AgriNet, unprinted exact extraction reagents in raw CSV/XLSX files, SHC-threshold-derived labels, regional scope (Bareilly UP & Pune MH only), and **zero soil photographs** (cannot validate raw-image-to-lab-NPK prediction).
- **GO Criteria to Proceed to Phase C2 Execution:**
  - Every experiment runs inside a clean `sklearn.pipeline.Pipeline` with zero target leakage, reports `Dummy` vs. ML baselines on all required metrics, and explicitly prints per-fold + pooled OOF results with rare-class flags.
- **NO-GO Criteria (Abort / Reject Model Claim):**
  - Any run that fails to beat `Dummy` on Macro-F1 / Balanced Accuracy (classification) or RMSE / $R^2$ (regression) must be reported honestly as **non-predictive / baseline-insufficient** rather than tuned on test folds.

