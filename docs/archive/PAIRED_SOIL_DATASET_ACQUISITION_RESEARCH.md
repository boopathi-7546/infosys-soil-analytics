# Paired Soil Dataset Acquisition Research Report

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Mode:** Research only (no datasets downloaded; no code, checkpoints, or PostgreSQL modified).

---

## 1. Executive Summary & Recommendation

Publicly available datasets that pair **standard RGB soil surface photographs** with **co-located laboratory N, P, K, pH, and organic carbon/matter** on the **exact same physical sample** are rare.

- **#1 Recommended Public Candidate (European Benchmark):** **LUCAS 2018 Topsoil (ESDAC) + `LUCAS_COVER` (`F40` Bare-Soil Photos, JRC FTP)**
  - **Why:** It is the **only** large-scale public dataset verified to contain centralized laboratory **`N`, `P`, `K`, `pH`, and `OC`**, geographic coordinates, unique **`POINT_ID`** join keys, **`CC BY 4.0`** licensing, and co-located downward close-up ground photographs (`LUCAS2018_<POINT_ID>_Cover.jpg`) across 28 European countries — enabling leakage-safe spatial/NUTS/point grouping.
  - **Key Caveats:** Requires submitting the free **ESDAC Request Form** for the tabular lab file; `LUCAS_COVER` photos must be filtered to bare-soil **`F40`** (*Other bare soil*) and visually QA'd; and European air-dried lab units (`g/kg` N, `mg/kg` P/K) are **domain-distinct** from Indian Soil Health Card (`kg/ha`) soils.
- **#2 Secondary Public Candidate (Small RGB + SOC/pH Pilot):** **STEROPES / INIAV Portugal Soil Grid Dataset** (`Zenodo DOI: 10.5281/zenodo.10118120`)
  - Immediately downloadable without registration, `63` bare-soil grid samples with `.jpg` surface photos + lab `SOC` and `pH` across `4` fields — but **lacks N, P, K** and has only `4` fields (insufficient for multi-farm CV).

---

## 2. Candidate-by-Candidate Investigation

### 2.1 LUCAS 2018 Topsoil + `LUCAS_COVER` (ESDAC / EC JRC)
- **Sources:**
  - Lab tabular data + shapefiles: ESDAC (`https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data`)
  - Cover photographs: JRC Open Data FTP (`https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/LUCAS/LUCAS_COVER/`)
- **Paired Information (Verified):**
  - **Soil Images:** Downward close-up ground-cover photos (`LUCAS2018_<NUTS0>/LUCAS2018_<POINT_ID>_Cover.jpg`) indexed in `tables/lucas_cover_attr.csv.zip` (`138 MB`).
  - **Lab Properties:** `18,984` harmonized `0–20 cm` samples analyzed in a single JRC lab: Total `N` (`g/kg`), extractable `P` (`mg/kg`), extractable `K` (`mg/kg`), `pH (H2O)`, `pH (CaCl2)`, `OC`, `CaCO3`, `EC`, `Clay/Silt/Sand`, `BD`.
  - **Identifiers & Coordinates:** Unique **`POINT_ID`**, `SURVEY_DATE`, `NUTS0/1/2/3`, and spatial shapefiles.
- **Quality & Leakage Assessment:**
  - Images and lab assays correspond to the **exact same `POINT_ID`**.
  - **Unverified without download:** The exact count of `2018` points that simultaneously have `F40` bare-soil cover, an unoccluded soil photo, and complete `N, P, K, pH, OC` cannot be verified until `LUCAS-SOIL-2018` and `lucas_cover_attr.csv.zip` are downloaded and joined.
  - Supports leakage-safe grouping by `POINT_ID` or regional `NUTS2/NUTS3` blocks.
- **Cost & Access:** **Free** (`CC BY 4.0` + ESDAC non-re-identification & attribution terms). `LUCAS_COVER` is open FTP; `LUCAS-SOIL-2018` requires a free **ESDAC Request Form**.

### 2.2 Zenodo — *Soil grid data for 4 agricultural fields in PT* (STEROPES / INIAV)
- **Source:** Zenodo `DOI: 10.5281/zenodo.10118120` (Paz, Farzamian, & Antunes, 2023).
- **Paired Information (Verified):**
  - **Soil Images:** Ground-level bare-soil surface `.jpg` pictures taken post-harvest.
  - **Lab Properties:** `63` regular-grid samples (`0–20 cm`) with **SOC** (Walkley-Black), **`pH 1:5`**, **`ECe` / `EC1:5`**, and **Soil Water Content** (`.xlsx`). **No N, P, or K.**
  - **Identifiers:** Grid sample IDs across **4 agricultural fields** (Lezíria Grande, Portugal).
- **Quality & Leakage Assessment:** Same physical grid sample; however, only `4` fields (`63` samples total) limits farm-grouped CV (`< 5` fields).
- **Cost & Access:** **Free, open access** (no registration or approval required).

### 2.3 European Soil Data Centre (ESDAC — Non-LUCAS Datasets)
- **Paired Information:** Hosts European point/raster soil datasets (e.g., LUCAS 2009/2015/2018, SPADE). Non-LUCAS datasets generally lack paired field surface RGB photos.
- **Cost & Access:** Free for research via ESDAC registration/request forms; strict non-re-identification terms.

### 2.4 ISRIC World Soil Information (`WoSIS` + World Soil Reference Collection)
- **Sources:** `WoSIS` via ISRIC Soil Data Hub (`https://data.isric.org/`) and World Soil Reference Collection / Image Library.
- **Paired Information:**
  - `WoSIS`: Hundreds of thousands of georeferenced soil profiles (`pH`, `OC`, `N`, `P`, `CEC`, `Sand/Silt/Clay`, `BD`) across `> 170` countries.
  - Image Library / Monoliths: Separate vertical profile and landscape photos.
- **Quality & Accessibility Assessment:** `WoSIS` is primarily **tabular/profile-horizon** data; standardized topsoil surface RGB photos paired 1-to-1 with `WoSIS` lab rows are **not** bundled for multimodal training (unverified/incomplete linkage). Mixed per-provider licenses (`CC BY`, `CC BY-NC`, or provider-restricted).

### 2.5 Kaggle & University / Mendeley Repositories
- **Kaggle (*Digital Soil Properties Dataset*, *Soil Carbon Images*, *Crop Recommendation*):**
  - Either tabular-only, chromatographic scans (Pfeiffer), or unlinked RGB texture/carbon image sets lacking verified 1-to-1 physical sample IDs to lab NPK+pH+OM. Free with Kaggle account.
- **Mendeley Data (*High Resolution Measurement of Soil Carbon and Nitrogen with Imaging Spectroscopy*, DOI `10.17632/dkv9y73wwv.1`):**
  - **Imaging spectroscopy** (hyperspectral cubes, not smartphone RGB) paired with `C` and `N` (no `P`, `K`); heavy raw spectral files require request/download.
- **Other Zenodo Datasets Already Audited Locally:**
  - `92k Soil Texture` (`10.5281/zenodo.20404766`, `CC BY 4.0`): RGB patches only, **no** lab chemistry.
  - `MPLD` (`10.5281/zenodo.10041514`, `CC BY 4.0`): Maize **leaf** photos, **not** soil.
  - `OTSP` (`10.5281/zenodo.22681515`), `AgriNet`, `Pune SHC`, `Rice NPK`, `SoilHealthDB V2`: Tabular only, **0** images.

---

## 3. Comparative Ranking Table

| Rank | Candidate | Genuine Paired Image+Lab? | Lab Params (`N,P,K,pH,OM`) | Sample / Location Scale | Access & Cost | Hybrid Experiment Suitability |
|---:|---|---|---|---|---|---|
| **1** | **LUCAS 2018 (`ESDAC`) + `LUCAS_COVER` (`F40`)** | **Yes** (`POINT_ID` join; `F40` QA needed) | **`N, P, K, pH, OC`** + texture/BD | Up to `18,984` EU points (*exact `F40` subset unverified until download*) | **Free** (`CC BY 4.0`; ESDAC form + open FTP) | **High** (Image-only, Tabular-only, & Hybrid on identical EU `POINT_ID`s) |
| **2** | **STEROPES PT Soil Grid (`Zenodo 10118120`)** | **Yes** (`.jpg` + `.xlsx`) | `SOC, pH, EC, moisture` (**no NPK**) | `63` samples across `4` fields | **Free** (direct download) | **Low–Moderate** (no NPK; only 4 fields; pilot/OC-pH only) |
| **3** | **Mendeley Imaging Spectroscopy (`dkv9y73wwv.1`)** | **Hyperspectral** (not RGB) | `C, N` (**no P, K**) | Lab/field cores | **Free** (raw cubes on request) | **Low** (incompatible with RGB `EfficientNet-B0`) |
| **4** | **ISRIC `WoSIS` + Image Library** | **No** (tabular & photos separate) | `N, P, pH, OC` (tabular) | `> 170` countries | **Free** (mixed per-provider licenses) | **Not Suitable** for paired RGB+tabular |
| **5** | **Kaggle Soil Image / NPK Sets** | **No verified 1:1 physical pairing** | Separate image vs. tabular sets | Varies | **Free** (Kaggle login) | **Not Suitable** (risk of artificial pairing) |

---

## 4. Recommended Next Step

1. **For a Public Multimodal Benchmark (Separate from Indian Soils):** Request `LUCAS-SOIL-2018` via the free **ESDAC Request Form**, download `tables/lucas_cover_attr.csv.zip` (`138 MB`) from the JRC FTP, join on `POINT_ID`, filter to `YEAR == 2018` and `LC == 'F40'` (*Other bare soil*) with complete `N, P, K, pH, OC`, and selectively fetch only matched `LUCAS2018_<POINT_ID>_Cover.jpg` files into an isolated `data/external_benchmarks/lucas_2018/` directory.
2. **For Indian Production Validation (SoilSense AI Target Domain):** Continue collecting genuine co-located Indian smartphone soil photos + lab Soil Health Card assays (`>= 50–150` pairs across `>= 10–20` fields) using `data/templates/paired_soil_collection_template.csv` — never mixing European `LUCAS` samples into Indian Soil Health Card claims.

