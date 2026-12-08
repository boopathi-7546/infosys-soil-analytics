# Ontario (OTSP) Soil Dataset Location Report

**Investigation Mode:** Strictly Read-Only  
**Status:** **FOUND LOCALLY** — Both the prepared training CSV and the original Zenodo Excel workbook are present on your laptop.

---

## 1. Exact Local File Locations

### A. Prepared Training Dataset (Used Directly by Training Scripts)
- **Filename:** `otsp_prepared.csv`
- **Full Absolute Windows Path:**  
  `D:\Infosys 7.0 Al-Powered Soil Analytics System for Nutrient Assessment and Intelligent Crop Advisory\soil-analytics\data\external\npk_verified\otsp_prepared.csv`
- **Relative Project Path:** `data/external/npk_verified/otsp_prepared.csv`
- **File Format & Size:** CSV (`.csv`), **`658,280` bytes** (~`642.85 KB`)
- **Dimensions:** **`1,511` rows × `53` columns** (`504` unique `SURVEY_ID` farms)
- **Role:** **Original Training Dataset** (used for both training and 80/20 farm-grouped held-out evaluation; **not** merely an evaluation dataset).

### B. Original Raw Source File (Downloaded from Zenodo)
- **Filename:** `OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx`
- **Full Absolute Windows Path:**  
  `D:\Infosys 7.0 Al-Powered Soil Analytics System for Nutrient Assessment and Intelligent Crop Advisory\soil-analytics\data\external\npk_verified\ontario_topsoil\OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx`
- **Relative Project Path:** `data/external/npk_verified/ontario_topsoil/OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx`
- **File Format & Size:** Excel Workbook (`.xlsx`), **`548,539` bytes** (~`535.68 KB`)
- **SHA-256 (`DATASET_MANIFEST.csv`):** `7d3bee5c1643e71f1f97a2f4d02c0c651032a5959fec12f3750a9d5f726edd84`
- *(Note: `openpyxl` is not installed in `venv`, so internal XLSX sheets were not parsed directly; `DATASET_MANIFEST.csv` records `1,511` samples across `504` farms.)*

---

## 2. All 53 Column Names (`otsp_prepared.csv`)

`SURVEY_ID`, `SITE_ID`, `HORIZON_ID`, `SAMPLE_ID`, `Latitude (WGS84)`, `Longitude (WGS84)`, `Slope Position`, `Lower depth of the horizon (cm)`, `Moisture`, `Structure_Class`, `Structure_Grade`, `Structure_Kind`, `Consistence`, `U_SUBMISSIONID`, `S_SAMPLEID`, `CEC`, `Calcium`, `Potassium`, `Magnesium`, `Sodium`, `Gravel`, `VCSand`, `CSand`, `MSand`, `FSand`, `VFSand`, `Sand`, `Silt`, `Clay`, `Texture`, `TC`, `IC`, `TOC`, `LOI`, `PyroFe`, `PyroAl`, `Nitrogen`, `OlsenP`, `pH_water`, `pH_CaCl2`, `BD`, `PMN`, `Short Term C Mineralization`, `Permanganate-oxidizable carbon`, `Mean Weight Diameter`, `WSA`, `Survey_ID`, `Current field crop`, `Cropping_System`, `Sampling_Date`, `N_status`, `P_status`, `K_status`

---

## 3. Models Using This Dataset

- **All three N, P, and K XGBoost models** in `models/npk_deficiency_xgboost/` (`n_model.joblib`, `p_model.joblib`, `k_model.joblib`) and `models/npk_deficiency_optimized/` (`n_best_model.joblib`, `p_best_model.joblib`, `k_best_model.joblib`) were trained on `data/external/npk_verified/otsp_prepared.csv` via `ml/train_npk_deficiency_xgboost.py` and `ml/optimize_npk_models.py`, and explained via `ml/run_npk_shap_experiment.py`.
- Target columns: `N_status`, `P_status`, `K_status` (`Low` / `Medium` / `High`).

---

## 4. Source URL & Provenance

- **Title:** *Ontario Topsoil Sampling Project: Soil Health Baseline Study*
- **Publisher:** Ontario Ministry of Agriculture, Food and Agribusiness (OMAFA)
- **Source URL:** `https://zenodo.org/records/22681515` (`DOI: 10.5281/zenodo.22681515`)
- **License:** `CC BY 4.0`

---

## 5. Open Folder in Windows File Explorer (PowerShell)

```powershell
explorer.exe "D:\Infosys 7.0 Al-Powered Soil Analytics System for Nutrient Assessment and Intelligent Crop Advisory\soil-analytics\data\external\npk_verified"
```

