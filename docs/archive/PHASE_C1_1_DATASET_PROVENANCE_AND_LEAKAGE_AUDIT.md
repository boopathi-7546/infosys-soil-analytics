# Phase C1.1: Indian Dataset Provenance & Leakage Audit

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Read-Only Scientific Audit Complete — **No model training; no dataset, DB, API, or checkpoint changes.**

---

## 1. Provenance Verification

### 1.1 `data/external/npk_verified/agrinet_prepared.csv`
- **Original Source:** `data/external/npk_verified/agrinet/AgriNet_Dataset-G7TD2K.csv` (`257 × 15`)
- **Institution & Repository:** ICAR – Indian Veterinary Research Institute (IVRI, KVK Bareilly, Uttar Pradesh), Mendeley Data DOI `10.17632/c7tr9j78td.1` (*AgriNet: A Soil Fertility Dataset for Deep Learning-Based Fertilizer Recommendation in Rice Cultivation*).
- **Licence & Attribution:** **CC BY 4.0** (requires attribution to ICAR–IVRI KVK Bareilly / Mendeley Data `10.17632/c7tr9j78td.1`).
- **Correspondence & Transformations:** All 15 original columns (`Sample` through `Bigha`) in `agrinet_prepared.csv` (`257 × 18`) are **bit-for-bit identical** (`ag_raw.equals(...) == True`) to `AgriNet_Dataset-G7TD2K.csv`. Three derived columns (`N_status_SHC`, `P_status_SHC`, `K_status_SHC`) were appended using Indian Soil Health Card (SHC) thresholds; zero rows were removed and zero unit conversions were applied.

### 1.2 `data/external/npk_verified/pune_shc_prepared.csv`
- **Original Source:** `data/external/npk_verified/pune_shc/Crop Adv data/Cat data all pub.xlsx` (`1,682 × 19`)
- **Institution & Repository:** Vispute & Sankhla, Mendeley Data DOI `10.17632/6n3jjhncbp.1` (*Soil Nutrient Dataset for Crop Advice — Official Indian Soil Health Cards, 2016–2018, Pune District, Maharashtra*).
- **Licence & Attribution:** **CC BY 4.0** (requires attribution to Vispute & Sankhla / Mendeley Data `10.17632/6n3jjhncbp.1`).
- **Correspondence & Transformations (`scripts/audit_indian_npk_datasets.py`):**
  1. Dropped `29` rows missing `N_5`, `P_6`, or `K_7` (`1,682 → 1,653`).
  2. Deduplicated across `16` physical soil-test and location columns (excluding `Crop Advice_14`, which repeated each physical soil sample across multiple recommended crops) → **`130` unique physical SHC samples**.
  3. Collapsed 5-tier official SHC ratings (`VL, L, M, H, VH`) into 3 tiers (`Low, Medium, High`) for `N_status`, `P_status`, `K_status`, and `S_cat..Cu_cat`.
  4. Dropped `Village_17` (`8` unique villages) and `District_15`, retaining `region` (`Sub District_16`, with `1` missing value filled as `"Pune"`) and `year` (`1` missing value).

---

## 2. Scientific Measurement Verification

| Dataset | Column | Meaning | Native Unit | Lab / Extraction Method | Nutrient Fraction | Documentation Status |
|---|---|---|---|---|---|---|
| **AgriNet** | `N` | Soil Nitrogen (`59–179`) | `kg/ha` (per `DATASET_MANIFEST.csv`) | Not printed in CSV (KVK/IVRI STL SHC convention) | Available N | Unit documented in manifest; exact reagent **not printed in CSV** |
| **AgriNet** | `P` | Soil Phosphorus (`1.26–21.18`) | `kg/ha` (per `DATASET_MANIFEST.csv`) | Not printed in CSV | Available P | Unit documented in manifest; exact reagent **not printed in CSV** |
| **AgriNet** | `K` | Soil Potassium (`58–275`) | `kg/ha` (per `DATASET_MANIFEST.csv`) | Not printed in CSV | Available K | Unit documented in manifest; exact reagent **not printed in CSV** |
| **AgriNet** | `pH`, `EC`, `OC` | Soil pH (`6.76–7.45`), EC (`0.08–0.27`), Organic Carbon (`0.11–0.41`) | Standard SHC (`pH` unitless; `EC`/`OC` units not printed in CSV) | Not printed in CSV | Soil reaction / salinity / OC | Numeric ranges match Indian SHC; units **not printed in CSV** |
| **Pune SHC** | `N_kg_ha` | Soil Nitrogen (`N_4` in `.xlsx`) | `kg/ha` (explicit in column name & manifest) | Not printed in `.xlsx` (Govt. SHC STL) | Available N | Unit documented (`kg/ha`); exact reagent **not printed in `.xlsx`** |
| **Pune SHC** | `N_status`, `P_status`, `K_status` | 3-tier collapsed SHC ratings | Categorical (`Low`, `Medium`, `High`) | Official Govt. of India SHC 5-tier (`VL/L/M/H/VH`) collapsed to 3 | Available N, P, K status | Provenance explicitly documented; **no continuous `P` or `K` values exist** |
| **Pune SHC** | `pH`, `OC` | Soil pH (`Ph_0`), Organic Carbon (`OC_2`) | Unitless (`pH`); `OC` unit not printed in `.xlsx` | Not printed in `.xlsx` | Soil reaction / OC | Continuous numeric values; exact lab method **not printed** |

---

## 3. Target Leakage Audit

- **AgriNet (`agrinet_prepared.csv`):**
  - `N_status_SHC`, `P_status_SHC`, and `K_status_SHC` are **deterministic threshold transforms** of continuous `N`, `P`, and `K`.
  - **Rule:** When predicting continuous `N`, `P`, or `K`, **exclude** `N_status_SHC`, `P_status_SHC`, `K_status_SHC`, and `Sample` (sequential ID). When classifying `P_status_SHC` or `K_status_SHC`, **exclude** the corresponding continuous `P` or `K` (and exclude `N_status_SHC`, which is single-class `100% Low`).
- **Pune SHC (`pune_shc_prepared.csv`):**
  - `N_status` is derived directly from `N_kg_ha`.
  - **Rule:** When predicting `N_kg_ha`, **exclude** `N_status`. When classifying `N_status`, **exclude** `N_kg_ha`. Also note `dataset` (`"pune_shc"`) and `state` (`"Maharashtra"`) are constants.

---

## 4. Sample Independence & Validation Strategy

- **AgriNet (`n = 257`):** Contains only `Sample 1..257` with **no farm, village, or plot grouping IDs**. Ordinary `5-fold KFold` / `StratifiedKFold` can be used, **but** we cannot guarantee spatial independence across samples within Bareilly district (potential spatial autocorrelation must be reported as a limitation).
- **Pune SHC (`n = 130`):** Physical deduplication (`1,682 → 130`) already eliminated crop-advice duplicate leakage. `region` (`Mawal: 41`, `Haveli: 38`, `Indapur: 36`, `Bhor: 10`, `Khed: 4`, `Pune: 1`) provides spatial sub-district groups. Use **`GroupKFold` (`n_splits=5` by `region`, merging or noting the 1-row `Pune` fallback)** so sub-districts are held out cleanly.

---

## 5. Independent Experiment Designs & GO / NO-GO Decisions

| Experiment | Target(s) | Permissible Predictors | Splitting Strategy | Metrics | Decision |
|---|---|---|---|---|---|
| **1. AgriNet NPK Regression** | Continuous `N`, `P`, `K` (separate models) | `pH`, `EC`, `OC`, `S`, `Zn`, `B`, `Fe`, `Mn`, `Cu` (exclude `Sample`, `Area in Acre`, `Bigha`, `*_status_SHC`, and other-target leakage if evaluating independent covariates) | `5-fold KFold` (report spatial-grouping absence) | `MAE`, `RMSE`, `$R^2$` | **CONDITIONAL GO** (valid Indian lab baseline; report `n=257`, no spatial group IDs, and unprinted reagent details) |
| **2. AgriNet Fertility Classification** | `P_status_SHC` (Low/Med), `K_status_SHC` (Low/Med) *(Skip `N_status_SHC`: 100% Low)* | `pH`, `EC`, `OC`, `S`, `Zn`, `B`, `Fe`, `Mn`, `Cu` (exclude continuous target & `*_status_SHC`) | `5-fold StratifiedKFold` | Accuracy, Macro-F1, ROC-AUC | **CONDITIONAL GO** (P & K binary classification only; N is single-class) |
| **3. Pune SHC Classification / Advisory** | `N_status`, `P_status`, `K_status` (3-tier) | `pH`, `OC`, `S_cat..Cu_cat` (exclude `N_kg_ha` when predicting `N_status`) | `GroupKFold` by `region` | Accuracy, Macro-F1 | **CONDITIONAL GO** (small `n=130`; `High` N/P have only `12`/`8` samples) |
| **4. Pune Nitrogen Regression** | `N_kg_ha` | `pH`, `OC`, `S_cat..Cu_cat`, `P_status`, `K_status` (exclude `N_status`) | `GroupKFold` by `region` | `MAE`, `RMSE`, `$R^2$` (in `kg/ha`) | **CONDITIONAL GO** (`N_kg_ha` unit is explicitly `kg/ha`, but `n=130` and exact `KMnO4` method is unprinted in `.xlsx`) |

