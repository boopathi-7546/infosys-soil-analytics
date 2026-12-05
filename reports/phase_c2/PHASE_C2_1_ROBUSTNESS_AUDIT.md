# Phase C2.1 — Baseline Robustness & Scientific Validation Audit

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Read-Only Scientific Audit Complete — **No models retrained; no files, DB, APIs, or checkpoints modified.**

---

## 1. AgriNet Regression Robustness (`N`, `P`, `K`, `n = 257`, 5-Fold `KFold`)

### 1.1 Per-Fold Performance vs. `DummyRegressor(strategy="median")`
Every ML model (`Ridge`, `RandomForest`, `XGBoost`) outperformed `Dummy` in **all 5 folds**:

| Target | Model | Fold 1 ($R^2$) | Fold 2 ($R^2$) | Fold 3 ($R^2$) | Fold 4 ($R^2$) | Fold 5 ($R^2$) | Pooled $R^2$ | Pooled Bias (Mean `yp - y`) | `> 2*RMSE` Outliers (`n=257`) | Top-10 SSE Share |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **N** | `dummy_median` | `-0.2182` | `-0.2135` | `-0.1341` | `-0.0673` | `-0.0473` | `-0.0572` | `-5.911` | `5` | `16.0%` |
| **N** | `ridge` | `0.8792` | `0.9227` | `0.9465` | `0.9588` | `0.9247` | `0.9344` | `-0.089` | `9` | `24.5%` |
| **N** | `random_forest` | `0.8672` | `0.9436` | `0.9546` | `0.9351` | `0.9212` | `0.9335` | `-0.325` | `14` | `31.4%` |
| **N** | `xgboost` | `0.8789` | `0.9403` | `0.9547` | `0.9338` | `0.9336` | **`0.9366`** | `-0.001` | `10` | `31.0%` |
| **P** | `dummy_median` | `-0.0004` | `-0.0159` | `-0.1618` | `-0.0276` | `-0.1068` | `-0.0533` | `+0.703` | `0` | `10.4%` |
| **P** | `ridge` | `0.8845` | `0.9032` | `0.8990` | `0.8803` | `0.8964` | `0.8926` | `0.000` | `14` | `23.1%` |
| **P** | `random_forest` | `0.9358` | `0.9294` | `0.9420` | `0.8904` | `0.8924` | **`0.9175`** | `+0.048` | `13` | `39.6%` |
| **P** | `xgboost` | `0.9239` | `0.8905` | `0.9397` | `0.9158` | `0.8772` | `0.9092` | `+0.014` | `12` | `45.3%` |
| **K** | `dummy_median` | `-0.1638` | `-0.1242` | `-0.1343` | `-0.0227` | `-0.0902` | `-0.0495` | `-10.099` | `29` | `26.0%` |
| **K** | `ridge` | `0.8200` | `0.9495` | `0.9548` | `0.9446` | `0.9535` | **`0.9421`** | `-0.060` | `9` | `23.5%` |
| **K** | `random_forest` | `0.8414` | `0.9385` | `0.9413` | `0.9679` | `0.9431` | `0.9408` | `-0.060` | `11` | `22.0%` |
| **K** | `xgboost` | `0.8343` | `0.9375` | `0.9324` | `0.9507` | `0.9357` | `0.9328` | `-0.054` | `12` | `23.9%` |

- **Distribution & Outlier Check:** Actual vs. predicted means and standard deviations match closely (`N`: `114.32 ± 31.96` vs `114.31 ± 31.06`; `P`: `10.62 ± 5.65` vs `10.63 ± 5.36`; `K`: `139.41 ± 52.81` vs `139.35 ± 50.26`). Performance is **not** driven by a few samples (`top-10 SSE share = 22.0%–31.4%` for N/K, `39.6%–45.3%` for P).

---

## 2. Potential Target Leakage & Collinearity Investigation (AgriNet)

1. **Predictor Independence Check:** In `AgriNet_Dataset-G7TD2K.csv`, `pH`, `EC`, `OC`, and micronutrients (`S, Zn, B, Fe, Mn, Cu`) are original laboratory columns — **none were calculated from N, P, or K by our preparation scripts**, and our `Pipeline` preprocessing ran strictly inside each training fold.
2. **Sample Ordering Check:** Lag-1 autocorrelations along `Sample 1..257` are near zero (`N: 0.022`, `P: 0.042`, `K: 0.044`, `OC: 0.023`, `pH: 0.012`, `EC: 0.077`), ruling out sequential ordering leakage.
3. **Critical Collinearity Finding:** `AgriNet` exhibits **exceptionally tight linear correlation** within this narrow Bareilly cohort (`pH` std `0.20`, `OC` std `0.07`):
   - `OC` vs. `N`: **$r = 0.946$** | `pH` vs. `N`: **$r = -0.851$**
   - `EC` vs. `K`: **$r = 0.891$** | `OC` vs. `K`: **$r = 0.844$** | `pH` vs. `K`: **$r = -0.819$**
   - `Mn` vs. `P`: **$r = 0.568$**
   This explains why simple `Ridge` regression achieves $R^2 = 0.9344$ (`N`) and $0.9421$ (`K`). **Because this collinearity is specific to 257 local Bareilly samples without farm-level grouping IDs, it must NOT be assumed to generalize to other Indian districts.**

---

## 3. SHAP Stability & Feature Importance

- **N:** `OC`, `pH`, and `Zn` rank top-3 in both `TreeExplainer` SHAP (`19.29`, `5.39`, `3.61`) and `XGBoost` gain (`0.6894`, `0.0899`, `0.1605`), aligning with Pearson `|r|`.
- **P:** `Mn` ranks `#1` in SHAP (`2.62`) and `#1` in Pearson `|r|` (`0.568`), followed by `Zn`, `Fe`, `OC`, `pH`.
- **K:** `EC`, `Fe`, `OC`, `pH` rank top-4 in SHAP (`17.57`, `12.77`, `7.39`, `5.15`), aligning with Pearson `|r|` (`EC: 0.891`, `OC: 0.844`, `pH: -0.819`, `Fe: 0.637`).
- **Causal Disclaimer:** These rankings reflect **statistical covariance** in Bareilly rice soils, **not causal soil-chemistry mechanisms**.

---

## 4. AgriNet P/K Classification Robustness

- **Per-Fold Stability (`5-fold StratifiedKFold`):**
  - `P_status_SHC` (`Low: 125, Medium: 132`): `LogisticRegression` & `RandomForest` achieve `96.08%–100.0%` accuracy across all 5 folds (pooled `[[125, 0], [4, 128]]`); `XGBoost` achieves `94.12%–98.08%` (pooled `[[122, 3], [4, 128]]`).
  - `K_status_SHC` (`Low: 100, Medium: 157`): `LogisticRegression` achieves `92.31%–96.15%` (pooled `[[90, 10], [3, 154]]`); `RandomForest` `92.16%–98.04%`; `XGBoost` `88.24%–96.08%`.
- **Critical Provenance Caveat:** `P_status_SHC` and `K_status_SHC` were **derived from continuous `P` and `K` using SHC thresholds** — they are **not** independent laboratory categorical validations.

---

## 5. Pune SHC OOF Errors by Held-Out Region (`GroupKFold`, `n = 130`)

| Region (`n`) | `N_status` Acc (`LogReg` / `XGB`) | `P_status` Acc (`LogReg` / `XGB`) | `K_status` Acc (`LogReg` / `XGB`) | `N_kg_ha` Mean (`kg/ha`) | `N_kg_ha` `Dummy` RMSE | `N_kg_ha` `XGB` RMSE (Bias) |
|---|---:|---:|---:|---:|---:|---:|
| **`Mawal`** (`41`) | `0.634` / `0.537` | `0.683` / `0.366` | `0.463` / `0.439` | `346.8` | `247.12` | `387.04` (`+116.65`) |
| **`Haveli`** (`38`) | **`0.289` / `0.158`** | **`0.316`** / `0.526` | `0.342` / `0.737` | `304.9` | `135.93` | `251.51` (`+176.46`) |
| **`Indapur`** (`36`) | `0.778` / `0.639` | `0.444` / **`0.389`** | **`0.111`** / `0.472` | `158.9` | `162.70` | `122.37` (`+76.77`) |
| **`Bhor`** (`10`) | `1.000` / `1.000` | `0.700` / `0.800` | **`0.100`** / `0.400` | `141.3` | `144.34` | `38.01` (`+25.28`) |
| **`Khed`** (`4`) | `1.000` / `0.750` | `0.750` / `0.500` | `0.750` / `0.750` | **`872.5`** | **`708.77`** | **`481.97` (`-304.48`)** |
| **`Pune`** (`1`) | `1.000` / `1.000` | `1.000` / `1.000` | `1.000` / `1.000` | `90.0` | `149.40` | `9.92` (`+9.92`) |

- **Missing Minority-Class Effect:** `Haveli` (`N_status` 26/38 `Medium`) suffers severe `Medium` misclassification (`acc_xgb = 0.158`); `Mawal` contains 6 of the 8 total `High` P samples (causing `XGBoost` to predict `0` `High` P cases when `Mawal` is held out); `Khed` (`n=4`, mean `872.5 kg/ha`) is an extreme high-N outlier, while `Mawal` and `Haveli` cause `XGBoost` `N_kg_ha` RMSE to nearly double `Dummy`.

---

## 6. Final Scientific GO / NO-GO Decisions

1. **Experiment 1 — AgriNet NPK Regression:** **CONDITIONAL GO (Local Bareilly Baseline Only)** — Statistically stable across all 5 folds with near-zero bias, but high $R^2$ (`0.918–0.942`) reflects tight local collinearity (`OC`–`N` `r=0.946`) without farm-level grouping IDs. **NO-GO for pan-India generalization.**
2. **Experiment 2 — AgriNet P/K Classification:** **CONDITIONAL GO (Local Binary Benchmark Only)** — Stable (`Macro-F1 = 0.946–0.984`), but labels are SHC-threshold transforms of continuous `P`/`K`, not independent lab categories.
3. **Experiment 3 — Pune SHC N/P/K Classification:** **CONDITIONAL GO (Research Benchmark Only) / NO-GO for Deployment** — Weak cross-sub-district generalization (`Macro-F1 = 0.437–0.480`) driven by `Haveli`/`Indapur`/`Mawal` errors and sparse minority classes.
4. **Experiment 4 — Pune Nitrogen Regression (`N_kg_ha`):** **NO-GO** — Underperformed `DummyRegressor(strategy="median")` (`RMSE = 236.6–277.7` vs `Dummy 221.9`, $R^2 = -0.386$ to $-0.910$).

