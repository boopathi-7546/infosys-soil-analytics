# Phase E2 — Controlled NPK-50 Dataset Verification Report

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Isolation Directory:** `data/external_benchmarks/controlled_npk_50/`  
**Final Verdict:** **PARTIALLY READY** *(Valid as an isolated **50-sample methodological pilot** for controlled soil-extract image classification; **NOT suitable** for raw-soil smartphone inference, Indian Soil Health Card validation, or strong generalization claims).*

---

## 1. Source, Access, Checksums & License

- **Dataset Title:** *Controlled Soil-Extract Image Dataset and Code for NPK_Classification*
- **Zenodo DOI:** `10.5281/zenodo.22485202` (`https://zenodo.org/records/22485202`)
- **Associated Paper:** Maqsood et al. (2026), *"Controlled image-based prediction of soil nutrient concentrations (NPK) using machine and deep learning"*, *PLOS ONE* (`10.1371/journal.pone.0360517`)
- **Access & License:** `open` (no registration or payment), **Creative Commons Attribution 4.0 International (`CC BY 4.0`)**
- **Downloaded File:** `data/external_benchmarks/controlled_npk_50/PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results.zip`
  - **Size:** `133,531,681` bytes (~`133.5 MB`)
  - **MD5:** `c3837f1bfa07b3756f375d16971f087a` (matches Zenodo record)
  - **SHA-256:** `c2dc6ffe37de7bb443b5add71ddbe8fc07ba98d429b25bb8a5b33ffaf510de33`

---

## 2. Verified Counts, Schema & Pairing Integrity

### 2.1 Original Images (`Soil Extract dataset.zip` -> `Extract dataset/`)
- **Image Count:** **`50`** `.jpg` images (`U1.jpg` through `U50.jpg`)
- **Exact MD5 Duplicates:** **`0`**
- **Image Subject:** **Chemically prepared liquid soil extracts** (oven-dried `2 mm` sieved soil extracted with chemical solutions, filtered, and photographed inside a controlled `12 W` white-LED black-box), **NOT** raw field soil photographs.

### 2.2 Laboratory Table (`Labeled_NPK_Dataset.xlsx`, `Sheet1`)
- **Valid Sample Rows:** **`50`** (`U1..U50`, with `23` at `0–15 cm` depth and `27` at `15–30 cm` depth; note `949` trailing empty rows exist in the `.xlsx` sheet and are cleanly dropped via `dropna(how="all")`).
- **Missing Values in Valid `50` Rows:** **`0`** across all 10 columns.
- **Columns:** `Sample Name`, `NITROGEN`, `PHOSPHORUS`, `POTASSIUM`, `RED`, `GREEN`, `BLUE`, `N_class`, `P_class`, `K_class`.
- **Missing SoilSense Tabular Properties:** Does **not** include `pH`, `organic_matter`, `moisture`, `CEC`, or `bulk_density`.

### 2.3 Nutrient Class Distributions (`n = 50`)
| Nutrient | `Low` | `Medium` | `High` | Imbalance Note |
|---|---:|---:|---:|---|
| **Nitrogen (`N_class`)** | **`1`** | `18` | `31` | Extreme minority (`Low = 1` sample) |
| **Phosphorus (`P_class`)** | `41` | `6` | **`3`** | Skewed toward `Low` (`82%`) |
| **Potassium (`K_class`)** | `6` | `22` | `22` | Moderate imbalance |

### 2.4 Physical-Sample Fold Assignments (`Final_Physical_Sample_Fold_Assignment.csv`)
- **Rows:** `250` (`5` outer folds × `50` samples: `40` `Training` + `10` `Testing` per fold; `50` pooled out-of-fold test predictions).
- **1-to-1 Pairing Integrity:** Exact `50 / 50` set equality across `Labeled_NPK_Dataset.xlsx` (`U1..U50`), `Extract dataset/*.jpg` (`U1..U50`), and `Final_Physical_Sample_Fold_Assignment.csv` (`U1..U50`).

---

## 3. Suitability Assessment & Sample-Size Limitations

- **Image-Only (`50` extract images):** Suitable as an isolated proof-of-concept benchmark using the authors' 5 physical-sample outer folds (`readme_CNN.txt` reports `N` Macro-F1 `0.330`, Acc `0.580`).
- **Tabular-Only (`RED`, `GREEN`, `BLUE` / `185` image-derived features):** `readme_ML.txt` reports `N` Macro-F1 `0.385`, `P` Macro-F1 `0.300` (equal to `0.820` majority baseline), `K` Macro-F1 `0.434`. Note that using lab `NITROGEN`/`PHOSPHORUS`/`POTASSIUM` as inputs to predict `N_class`/`P_class`/`K_class` would be trivial target leakage.
- **Hybrid (`HybridSoilFusionNet`):** **Not directly compatible** — the dataset lacks `pH`, `organic_matter`, `moisture`, and raw-soil field imagery, and its only tabular inputs (`RED`, `GREEN`, `BLUE`) are derived from the same extract images.
- **Why `n = 50` is sufficient for a pilot but insufficient for generalization claims:**
  - `50` independent samples (`10` per outer test fold, `N_class='Low'` having only `1` sample across the entire dataset) yields wide confidence intervals (e.g., `0.442–0.706` for N CNN accuracy) and cannot support stratified multi-class generalization claims or production deployment.
  - Strictly isolated from Indian Soil Health Card data and `data/raw/` / `soildb`.

