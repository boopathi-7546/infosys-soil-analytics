# Phase C1 – Step 2: Read-Only Local Dataset Inspection Report

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Read-Only Inspection Complete — **No model training; no dataset edits; no PostgreSQL, API, or checkpoint changes.**

---

## 1. Located Files & Sizes

| Dataset | Exact File Path | File Size | Encoding | Shape (`rows × cols`) |
|---|---|---:|---|---:|
| **Rice NPK Fertility (Zenodo 15307297)** | `data/external/rice_npk_fertility/Machine_Learning_Training_Data_Rice.csv` | `24,041` bytes (~`24.0 KB`) | UTF-8 | `2,000 × 4` |
| **SoilHealthDB V2 (Zenodo 17565204)** | `data/external/soilhealthdb_v2/SoilHealthDB_V2.csv` | `3,545,298` bytes (~`3.55 MB`) | `latin-1` / `cp1252` (fails UTF-8 at byte `0x9f`) | `5,907 × 270` |
| **AgriNet IVRI Bareilly (also in `data/external/`)** | `data/external/npk_verified/agrinet_prepared.csv` | `23,755` bytes (~`23.8 KB`) | UTF-8 | `257 × 18` |
| **Pune SHC (also in `data/external/`)** | `data/external/npk_verified/pune_shc_prepared.csv` | `12,763` bytes (~`12.8 KB`) | UTF-8 | `130 × 16` |

---

## 2. Detailed Schema & Data-Quality Findings

### 2.1 `Machine_Learning_Training_Data_Rice.csv` (Zenodo `15307297`)
- **Columns & Types (`0` nulls across all 4 columns):**
  - `Nitrogen` (`int64`, `83` unique, range `17–99`)
  - `Phosphorus` (`int64`, `51` unique, range `10–60`)
  - `Potassium` (`int64`, `31` unique, range `15–45`)
  - `Fertility` (`int64`, `4` classes: `{0: 331, 1: 694, 2: 654, 3: 321}`)
- **Missing / Quality Findings:**
  - `1` exact duplicate row (`1,999` unique rows).
  - **Missing `pH`, `EC`, `OC`/`SOC`, sample IDs, geographic fields (`farm/village/district/state`), units, and laboratory analytical methods.**
  - **Total vs. Available:** Undocumented.
  - **Experiment Suitability:** Supports **4-class `Fertility` classification** only (`StratifiedKFold`). **Not** scientifically valid for Indian laboratory NPK regression because it lacks soil covariates (`pH`, `OC`, `EC`), units, lab methods, and geographic provenance.

### 2.2 `SoilHealthDB_V2.csv` (Zenodo `17565204`)
- **Shape & Duplicates:** `5,907` rows × `270` columns; **`17` exact duplicate rows**; `321` unique `StudyID`s across `42` countries (`367` unique `SiteInfor` values; `23` missing lat/lon).
- **Indian Coverage:** Only **`13` rows** have `Country == "India"`.
- **Target & Soil Property Columns (Control `_C` / Treatment `_T` meta-analysis structure):**
  - `SoilpH`: `3,433 / 5,907` nulls (`58.1%` missing)
  - `OC_C` / `OC_T`: `4,334 / 5,907` nulls (`73.4%` missing); `4.OC_Comments` mixes `Organic Matter`, `SOC`, `TC`
  - `N_C` / `N_T`: `4,292 / 5,907` nulls (`72.7%` missing); `5.N_Comments` mixes `TN` (Total N), `Nitrate-nitrogen in ppm`, and `From CN ratio, t per ha of 15 cm soil`
  - `P_C` / `P_T`: `5,331 / 5,907` nulls (`90.2%` missing); `6.P_Comments` mixes `mg/kg`, `Extractable P (mg kg-1)`, and `'Units of N need check'`
  - `K_C` / `K_T`: `5,501 / 5,907` nulls (`93.1%` missing); `7.K_Comments` mixes `Extractable K (mg kg-1)`, `g/kg to %`, and `c mol per kg`
  - `EC`: No clean harmonized Indian-standard `EC` column.
- **Experiment Suitability:** **Unsuitable** as a direct Indian NPK regression dataset due to `72.7%–93.1%` missingness in N/P/K, mixed total vs. extractable definitions and units inside the same columns, and only `13` Indian rows. (If ever used for global `SOC` meta-analysis, it must be grouped by `StudyID` and filtered to a single unit/method.)

### 2.3 Bonus Finding: `agrinet_prepared.csv` & `pune_shc_prepared.csv` (Already in `data/external/npk_verified/`)
- **`agrinet_prepared.csv` (`257 × 18`, `0` nulls, `0` exact duplicates):**
  - `Sample` (`Sample 1`..`Sample 257`), `pH` (`6.76–7.45`), `EC` (`0.08–0.27`), `OC` (`0.11–0.41`), `N` (`59–179`), `P` (`1.26–21.18`), `K` (`58–275`), `S`, `Zn`, `B`, `Fe`, `Mn`, `Cu`, `Area in Acre`, `Bigha`, `N_status_SHC`, `P_status_SHC`, `K_status_SHC`.
  - **Suitability:** Supports **continuous Indian regression (`MAE`, `RMSE`, `R²`)** and **SHC classification** on `257` real KVK/IVRI Bareilly lab-tested samples (`KFold` / `StratifiedKFold`).
- **`pune_shc_prepared.csv` (`130 × 16`, `0` exact duplicates):**
  - `region` (`Haveli`, `Mawal`, `Indapur`, `Pune`, `Bhor`, etc.), `state` (`Maharashtra`), `pH`, `OC`, `N_kg_ha`, `N_status`, `P_status`, `K_status`, `S_cat..Cu_cat`, `year`.
  - **Suitability:** Supports continuous `N_kg_ha` regression and `N/P/K_status` classification (`GroupKFold` by `region`).

---

## 3. Cross-Dataset Schema Comparison (No Merging)

| Dimension | `Rice NPK Fertility` (`15307297`) | `SoilHealthDB_V2` (`17565204`) | `AgriNet` (`npk_verified`) | `Pune SHC` (`npk_verified`) |
|---|---|---|---|---|
| **Overlapping Records** | None | None | None | None |
| **N, P, K Type** | Integer `17–99`, `10–60`, `15–45` (no units) | Mixed `TN`, `NO3`, `Extractable P/K`, mixed units | Continuous `N, P, K` (KVK/IVRI STL) | Continuous `N_kg_ha`; categorical `P/K_status` |
| **pH / OC / EC** | None | Sparse (`58%–73%` null) | Complete (`0` nulls) | `pH`, `OC` complete (no `EC`) |
| **Geographic Key** | None | `Country`, `StudyID`, `SiteInfor`, `Lat/Lon` | `Sample 1..257` (Bareilly, UP) | `region`, `state` (Pune, MH) |
| **Recommended Split** | `StratifiedKFold` (classification only) | `GroupKFold` by `StudyID` (SOC only, single-unit subset) | `5-fold KFold` / `70/15/15` | `GroupKFold` by `region` |

---

## 4. GO / NO-GO Recommendation for Next Experiment

- **NO-GO** for using `SoilHealthDB_V2.csv` (`13` India rows, mixed units, `73%–93%` NPK missingness) or `Machine_Learning_Training_Data_Rice.csv` (no units/pH/OC/lab provenance) for **Indian laboratory NPK regression**.
- **GO (Immediate, 0-Byte Download)** for running an **isolated Track 1 Indian Tabular Baseline** on **`agrinet_prepared.csv` (`n = 257`)** and **`pune_shc_prepared.csv` (`n = 130`, `N_kg_ha` regression + `N/P/K_status` classification)**, OR **GO (Pending Download Approval)** for **CIMMYT Bihar (`hdl:11529/10548646`, `~3,183` Indian wet-chemistry samples)** as the large-scale Indian regression benchmark.

