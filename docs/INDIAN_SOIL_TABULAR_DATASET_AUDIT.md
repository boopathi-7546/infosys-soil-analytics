# Indian Soil Tabular Dataset Audit (Phase C1)

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Audit Complete — **No model training started; no large downloads started; no PostgreSQL or production changes.**

---

## 1. Existing Project Tabular Assets & Models

- **Production/Experimental NPK XGBoost Models (`models/npk_deficiency_xgboost/`):**
  - `n_model.joblib`, `p_model.joblib`, `k_model.joblib` — 3-class classifiers (`Low`, `Medium`, `High`) trained on **Ontario Topsoil Sampling Project** (`Zenodo 22681515`, `CC BY 4.0`, `1,209` train / `302` test samples across `403` train / `101` test farms) with `TreeExplainer` SHAP explainability in `app/services/npk_xgboost.py`.
  - Secondary reference recorded in `models/npk_deficiency_xgboost/metadata.json`: **AgriNet IVRI Bareilly** (`Mendeley 10.17632/c7tr9j78td.1`, `CC BY 4.0`, `258` Indian samples).
- **Local Manifested Tabular Datasets (`data/DATASET_MANIFEST.csv`):**
  1. **Training Data of Soil NPK Fertility for Rice Cultivation** (`10.5281/zenodo.15307297`, `CC BY 4.0`, `2,000` rows) — structured NPK soil fertility CSV for rice cultivation.
  2. **SoilHealthDB V2** (`10.5281/zenodo.17565204`, `CC BY 4.0`, `5,907` rows) — global longitudinal soil health database (`SOC`, `TN`, management covariates).

---

## 2. Indian Soil Laboratory Tabular Datasets Audited

| Dataset | Source / Persistent ID | Licence | Region / Crop | Sample Count | Key Soil Parameters | Units & Lab Methods | Regression Suitability (`MAE/RMSE/R²`) |
|---|---|---|---|---:|---|---|---|
| **AgriNet (IVRI Bareilly)** | Mendeley `10.17632/c7tr9j78td.1` | **CC BY 4.0** | Bareilly, Uttar Pradesh, India (Rice) | `258` | Available `N`, `P`, `K`, `pH`, `OC`, `EC`, `S`, `Zn`, `B`, `Fe`, `Mn`, `Cu` + STCR fertilizer targets | Lab-tested at KVK/IVRI STL; continuous Indian Soil Health Card parameters | **High (Small Indian Lab Cohort)** — supports continuous NPK / OC / pH regression & cross-validation |
| **CIMMYT Bihar Soil Wet Chemistry & MIR** | CIMMYT Dataverse `hdl:11529/10548646` (*Sherpa et al., 2022*) | Open Research (Dataverse) | Bihar, India (Rice-Wheat farmers' fields) | `~3,183` | `N`, `P`, `K`, `pH`, `EC`, `SOC`, `S`, `B`, `Zn`, `Cu`, `Mn`, `Fe` (+ MIR spectra) | Wet-chemistry laboratory analysis across Bihar districts | **Very High (Primary Indian Regression Benchmark)** — large continuous wet-chemistry sample count; supports field/district-grouped splits |
| **Rice NPK Soil Fertility CSV** | Zenodo `10.5281/zenodo.15307297` (already in `data/DATASET_MANIFEST.csv`) | **CC BY 4.0** | Rice cultivation | `2,000` | `N`, `P`, `K` fertility columns | Requires schema inspection to confirm exact continuous units vs. synthetic/discretized origin | **Moderate (Verify provenance before regression)** |
| **Pune Soil Macro Nutrient Dataset** | Mendeley `10.17632/tfvgnm8rxt.1` (*Vispute et al.*) | **CC BY 4.0** | Pune, Maharashtra (5 talukas, SHC 2016–2018) | SHC records | `N`, `P`, `K`, `S`, `Zn`, `B`, `Cu`, `Fe`, `Mn`, `pH`, `OC` + fertilizer combo | **Categorized nutrient classes** (not continuous numeric values) | **Not suitable for continuous regression** (classification/advisory only) |
| **Data.gov.in Soil Health Card (SHC) Tables** | `data.gov.in` / Ministry of Agriculture | Govt. Open Data (India) | Pan-India districts/villages | Large / regional | `N`, `P`, `K`, `OC`, `pH`, `EC`, `S`, micronutrients | Often aggregated or categorical (Low/Med/High shares) at village/block level | **Conditional** — use only sample-level continuous tables, not village-aggregated percentages |

---

## 3. Unit Compatibility, Missing Values & Scientific Limitations

1. **No Silent Unit Mixing:** Indian Soil Health Card datasets typically report `N, P, K` in `kg/ha` (alkaline `KMnO4`-N, Olsen/Bray-P, `NH4OAc`-K), whereas Ontario (`OTSP`), `LUCAS`, and some wet-chemistry datasets report `mg/kg`, `ppm`, or `g/kg` (e.g., Total N vs. Available N). Datasets with different extraction methods (`Total N` vs. `Available N`) must **never** be pooled into a single regression target.
2. **Missing-Value Handling:** Fit any imputer (e.g., median imputation for missing secondary covariates, never imputing the target `N`/`P`/`K` itself) **strictly inside the training fold**. Drop rows with missing/non-finite target values.
3. **Leakage Prevention:** Split by **district/farm/field group** (`GroupKFold` / `StratifiedGroupKFold`) where spatial identifiers exist, and fit all scalers/encoders on the training split only.
4. **Domain Boundary:** Tabular Indian datasets contain **zero soil photographs** and must remain strictly separate from image datasets.

