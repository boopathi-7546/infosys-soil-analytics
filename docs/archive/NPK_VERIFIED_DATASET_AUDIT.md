# Verified NPK Dataset Acquisition & Audit Report

## 1. Candidate Dataset Investigation Summary

| Candidate | Status | Source / Identifier | License | Reason |
|---|---|---|---|---|
| **Ontario Topsoil Sampling Project (OTSP)** | **ACQUIRED & VERIFIED** | Zenodo `22681515` (`OMAFA`) | CC BY 4.0 | 1,511 lab-tested samples across 504 farms (`SURVEY_ID`), full analytical methods (`ANALYTICAL_REFERENCES`), crop & geospatial metadata. |
| **AgriNet (KVK IVRI Bareilly)** | **ACQUIRED & VERIFIED** | Mendeley `10.17632/c7tr9j78td.1` | CC BY 4.0 | 257 lab-tested Indian Soil Health Card samples (`N, P, K, pH, EC, OC, S, Zn, B, Fe, Mn, Cu`). |
| **IndSoilSpec-Lab** | **NOT ACCESSIBLE** | Zenodo `21204735` | Restricted | Zenodo record has `access_right: restricted` with 0 public files attached. |
| **WELL Labs Soil Nutrient Dataset** | **NOT AVAILABLE** | — | — | No standalone public soil nutrient dataset hosted on Zenodo, GitHub, or Dataverse. |
| **PLOS One 2026 NPK Dataset** | **NOT AVAILABLE** | DOI `10.1371/journal.pone.0360517` | — | Controlled image study (50 samples); no public dataset repository linked. |

---

## 2. Dataset 1: Ontario Topsoil Sampling Project (OTSP)

- **Source URL:** https://zenodo.org/records/22681515
- **Publisher:** Ontario Ministry of Agriculture, Food and Agribusiness (OMAFA)
- **License:** CC BY 4.0
- **Local File:** `data/external/npk_verified/ontario_topsoil/OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx`
- **Total Samples:** `1511` across `504` unique farm surveys (`SURVEY_ID`)
- **Duplicate `SAMPLE_ID`:** `0`
- **Missing Values (key columns):** Nitrogen=0, OlsenP=3, Potassium=0, pH_water=0, TOC=0, Clay=7

### Laboratory Methods & Units (from `ANALYTICAL_REFERENCES`)
- **Nitrogen (`Nitrogen`):** Total Nitrogen (`%`), LECO CN828 Elemental Analyzer (plus `PMN` in `ug/g dry/week`, Cornell CSH 08).
- **Phosphorus (`OlsenP`):** Olsen sodium bicarbonate extractable P (`ug/g = mg/L = ppm`).
- **Potassium (`Potassium`):** Ammonium acetate (`NH4OAc`) extractable K (`mg/L soil dry = ppm`).
- **Auxiliary:** `pH_water` (1:1), `pH_CaCl2` (1:2), `TOC` (`%`, LECO), `LOI` (`%`), `CEC` (`cmol+/kg`, BaCl2), `Sand/Silt/Clay` (`%`), `Texture`, `BD` (`g/cm3`), `Current field crop`.

### Nutrient Distributions & Derived Class Counts (Phase 3)
All original numerical measurements are preserved. Because OTSP provides continuous lab concentrations without pre-assigned Low/Medium/High labels, categories were derived using documented regional standards:
- **Nitrogen (`N_status`):** Hazelton & Murphy (2016) / Landon (1991) temperate topsoil Total N (`%`): Low `< 0.15%`, Medium `0.15–0.25%`, High `> 0.25%` -> **Medium: 811 (53.7%), High: 414 (27.4%), Low: 286 (18.9%)**
- **Phosphorus (`P_status`):** OMAFRA Publication 811 & 611 Olsen-P (`ppm`): Low `< 10.0`, Medium `10.0–20.0`, High `> 20.0` -> **High: 689 (45.6%), Low: 419 (27.7%), Medium: 400 (26.5%), nan: 3 (0.2%)**
- **Potassium (`K_status`):** OMAFRA Publication 811 & 611 NH4OAc-K (`ppm`): Low `< 80.0`, Medium `80.0–120.0`, High `> 120.0` -> **High: 814 (53.9%), Medium: 400 (26.5%), Low: 297 (19.7%)**

---

## 3. Dataset 2: AgriNet (ICAR / KVK Bareilly, India)

- **Source URL:** https://data.mendeley.com/datasets/c7tr9j78td/1 (`DOI: 10.17632/c7tr9j78td.1`)
- **Publisher:** ICAR – Indian Veterinary Research Institute (KVK Bareilly)
- **License:** CC BY 4.0
- **Local File:** `data/external/npk_verified/agrinet/AgriNet_Dataset-G7TD2K.csv`
- **Total Samples:** `257`
- **Missing Values:** `0`
- **Exact Feature Duplicates (excluding Sample ID):** `0`

### Units & Derived Indian SHC Class Counts
- **Units:** `N, P, K` in `kg/ha` (Indian Soil Health Card standard); `OC` in `%`; `EC` in `dS/m`; `S, Zn, B, Fe, Mn, Cu` in `ppm`.
- **Nitrogen (`N_status_SHC`, `<280 / 280–560 / >560 kg/ha`):** **Low: 257 (100.0%)** *(Single class — 100% Low in Bareilly samples; cannot train multi-class N classifier on AgriNet alone.)*
- **Phosphorus (`P_status_SHC`, `<10 / 10–25 / >25 kg/ha`):** **Medium: 132 (51.4%), Low: 125 (48.6%)**
- **Potassium (`K_status_SHC`, `<120 / 120–280 / >280 kg/ha`):** **Medium: 157 (61.1%), Low: 100 (38.9%)**

---

## 4. Compatibility Decision (Phase 3)
OTSP (Canada; `%` Total N, `ppm` Olsen-P, `ppm` NH4OAc-K) and AgriNet (India; `kg/ha` available N, P, K) use **incompatible extraction methods and regional units**. They are **NOT** merged into a single table:
- **Primary multi-nutrient (N, P, K) XGBoost training:** Uses **OTSP** (`1,511` samples, group-split by `SURVEY_ID` to prevent farm-level leakage).
- **Secondary Indian SHC validation (P, K):** Evaluated separately on **AgriNet** (`257` samples).
