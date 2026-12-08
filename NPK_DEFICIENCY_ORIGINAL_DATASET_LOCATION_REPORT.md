# Original Soil NPK Deficiency Training Dataset Location Report

**Investigation Mode:** Strictly Read-Only  
**Conclusion:** All three frozen XGBoost NPK deficiency models (`n_model.joblib`, `p_model.joblib`, `k_model.joblib` in `models/npk_deficiency_xgboost/`) were trained on the **exact same Ontario, Canada dataset**: the **Ontario Topsoil Sampling Project (`OTSP`)**. It is **not** an Indian dataset.

---

## 1. Confirmed Original Training Dataset Location

- **Prepared Training CSV (`ml/train_npk_deficiency_xgboost.py:217`):**
  - **Filename:** `otsp_prepared.csv`
  - **Relative Path:** `data/external/npk_verified/otsp_prepared.csv`
  - **Absolute Path:** `D:\Infosys 7.0 Al-Powered Soil Analytics System for Nutrient Assessment and Intelligent Crop Advisory\soil-analytics\data\external\npk_verified\otsp_prepared.csv`
  - **Present Locally:** Yes (`658,280` bytes)
- **Original Raw Source File (`data/external/npk_verified/DATASET_MANIFEST.csv`):**
  - **Filename:** `OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx`
  - **Relative Path:** `data/external/npk_verified/ontario_topsoil/OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx`
  - **Absolute Path:** `D:\Infosys 7.0 Al-Powered Soil Analytics System for Nutrient Assessment and Intelligent Crop Advisory\soil-analytics\data\external\npk_verified\ontario_topsoil\OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx`
  - **SHA-256 (Manifest):** `7d3bee5c1643e71f1f97a2f4d02c0c651032a5959fec12f3750a9d5f726edd84`

---

## 2. Provenance, Provider, License & Geographic Origin

- **Title:** *Ontario Topsoil Sampling Project: Soil Health Baseline Study*
- **Provider / Publisher:** Ontario Ministry of Agriculture, Food and Agribusiness (OMAFA)
- **Original Download URL:** `https://zenodo.org/records/22681515` (`DOI: 10.5281/zenodo.22681515`)
- **License:** `CC BY 4.0`
- **Geographic Origin:** **Ontario, Canada** (`504` unique `SURVEY_ID` farms)

---

## 3. N, P & K Checkpoint-to-Dataset Mapping

| Model | Checkpoint Path | Training Dataset | Target Column | Split (`GroupShuffleSplit(test_size=0.20, random_state=42)` on `SURVEY_ID`) |
|---|---|---|---|---|
| **Nitrogen (N)** | `models/npk_deficiency_xgboost/n_model.joblib` | `otsp_prepared.csv` | `N_status` | `1,209` train (`403` farms) / `302` test (`101` farms) |
| **Phosphorus (P)** | `models/npk_deficiency_xgboost/p_model.joblib` | `otsp_prepared.csv` | `P_status` | `1,206` train (`403` farms) / `302` test (`101` farms) *(3 `NaN` rows dropped)* |
| **Potassium (K)** | `models/npk_deficiency_xgboost/k_model.joblib` | `otsp_prepared.csv` | `K_status` | `1,209` train (`403` farms) / `302` test (`101` farms) |

- **Artifact Metadata:** `models/npk_deficiency_xgboost/metadata.json` explicitly records `"primary_dataset": "Ontario Topsoil Sampling Project (Zenodo 22681515, CC BY 4.0)"`.
- **Zero-Leakage Feature Sets (`ml/train_npk_deficiency_xgboost.py:223-239`):**
  - Categorical (all 3): `texture_clean` (`Texture`), `crop_clean` (`Current field crop`)
  - Numeric (`N`): `pH_water`, `TOC`, `OlsenP`, `Potassium`, `CEC`, `BD`, `Sand`, `Silt`, `Clay`
  - Numeric (`P`): `pH_water`, `TOC`, `Nitrogen`, `Potassium`, `CEC`, `BD`, `Sand`, `Silt`, `Clay`
  - Numeric (`K`): `pH_water`, `TOC`, `Nitrogen`, `OlsenP`, `CEC`, `BD`, `Sand`, `Silt`, `Clay`

---

## 4. Dataset Schema, Units & Target Labels (`otsp_prepared.csv`)

- **Dimensions:** `1,511` rows × `53` columns.
- **Columns:** `SURVEY_ID`, `SITE_ID`, `HORIZON_ID`, `SAMPLE_ID`, `Latitude (WGS84)`, `Longitude (WGS84)`, `Slope Position`, `Lower depth of the horizon (cm)`, `Moisture`, `Structure_Class`, `Structure_Grade`, `Structure_Kind`, `Consistence`, `U_SUBMISSIONID`, `S_SAMPLEID`, `CEC`, `Calcium`, `Potassium`, `Magnesium`, `Sodium`, `Gravel`, `VCSand`, `CSand`, `MSand`, `FSand`, `VFSand`, `Sand`, `Silt`, `Clay`, `Texture`, `TC`, `IC`, `TOC`, `LOI`, `PyroFe`, `PyroAl`, `Nitrogen`, `OlsenP`, `pH_water`, `pH_CaCl2`, `BD`, `PMN`, `Short Term C Mineralization`, `Permanganate-oxidizable carbon`, `Mean Weight Diameter`, `WSA`, `Survey_ID`, `Current field crop`, `Cropping_System`, `Sampling_Date`, `N_status`, `P_status`, `K_status`.
- **Target Distributions (`Low` / `Medium` / `High`):**
  - `N_status`: `Medium: 811`, `High: 414`, `Low: 286` (Total Nitrogen `%` LECO CN828; Hazelton & Murphy 2016 thresholds)
  - `P_status`: `High: 689`, `Low: 419`, `Medium: 400`, `NaN: 3` (`OlsenP` `ug/g` = `ppm`; OMAFRA Pub 811/611)
  - `K_status`: `High: 814`, `Medium: 400`, `Low: 297` (`Potassium` `mg/L` = `ppm`, `NH4OAc`; OMAFRA Pub 811/611)

---

## 5. Distinction from Evaluation & Other Datasets

1. **Secondary Indian Evaluation Datasets (NOT used to train the `n/p/k_model.joblib` checkpoints):**
   - `data/external/npk_verified/agrinet_prepared.csv` (`AgriNet`, Bareilly UP, `n=257`, `Mendeley 10.17632/c7tr9j78td.1`): evaluated separately in `ml/train_npk_deficiency_xgboost.py` (`agrinet_evaluation` in `metadata.json`).
   - `data/external/npk_verified/pune_shc_prepared.csv` (`Pune SHC`, Pune MH, `n=130`, `Mendeley 10.17632/6n3jjhncbp.1`) & `indian_shc_combined.csv`: used in `ml/optimize_npk_models.py` for cross-state Indian evaluation (`Macro-F1 0.2639–0.4179`).
2. **Unrelated Datasets:** `data/external/rice_npk_fertility/` (demo tabular), `data/processed/phase_d2_clean/` (RGB soil images), `data/external/soil_texture_92k/` (texture patches), `data/external_benchmarks/controlled_npk_50/` (50 liquid-extract pilot).

