# Free Public Soil Dataset Discovery Report — SoilSense AI

**Date:** 2026-12-03  
**Objective:** Identify freely downloadable, open-licensed datasets containing **genuine raw-soil RGB photographs paired with laboratory-measured N, P, and K** (prioritizing India, then global repositories).  
**Status:** Discovery Complete — **No large archives downloaded; no model training; no PostgreSQL or production changes.**

---

## 1. Executive Finding

Across **GitHub, Zenodo, Mendeley Data, Kaggle, institutional Dataverse/ISRIC/ICAR repositories, and Data.gov.in**, **zero freely downloadable (registration-free), open-licensed datasets** currently provide **raw-soil RGB photographs paired with verified laboratory-measured N, P, and K** for Indian soils (or globally without registration/modality gaps).

- **Indian soil data is split across disconnected silos:** Indian open portals (**Data.gov.in Soil Health Card**, **CIMMYT Bihar Dataverse**, **ICAR-NBSS&LUP**, **Mendeley Pune/AgriNet**) provide rich **tabular/spectral** laboratory NPK data without RGB photographs, while **Kaggle/Mendeley** soil-image datasets provide **RGB soil-type photos** without laboratory NPK.
- **CIMMYT Bihar Dataset (`hdl:11529/10548646`):** Confirmed to contain **`~3,183` Bihar farmer-field soil samples** with **wet-chemistry N, P, K, pH, EC, SOC, and micronutrients** paired with **Mid-Infrared (MIR) spectra** — it contains **zero RGB soil photographs** (MIR spectra are infrared spectroscopy, not camera images).

---

## 2. Candidate Evaluation & Classification Table

Classification Key:
- **A. Exact match:** Raw-soil RGB + laboratory NPK
- **B. Partial match:** Raw-soil RGB + some lab measurements (or registration-gated)
- **C. Alternative modality:** Spectroscopy, hyperspectral, or liquid-extract colorimetry
- **D. Unsuitable:** No reliable image-to-lab linkage, missing licence/provenance, or non-soil subject

| Candidate | Platform / Source | Raw RGB Soil Photos | Lab NPK | Sample Linkage | Licence & Registration | Size / Access | Class |
|---|---|---|---|---|---|---|---|
| **LUCAS 2018 Topsoil + LUCAS Cover Photos** | ESDAC (`esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data`) & JRC FTP (`jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/LUCAS/LUCAS_COVER/`) | Yes (outdoor `F40` bare-soil cover photos) | Yes (`N` g/kg, `P` & `K` mg/kg, `pH`, `OC`) | `POINT_ID` + year `2018` | **CC BY 4.0**, but Topsoil CSV requires **manual ESDAC Request Form** | `138 MB` metadata ZIP + `~5–30 MB` lab ZIP + selective JPEGs (`0.5–2 MB`/img) | **B (Partial match / registration-gated / EU-only)** |
| **ISRIC / ESDAC Soil Images Catalogue (SIC)** | ESDAC / ISRIC (`isric.org`) | Soil profile / monolith photos | Profile metadata (not standardized topsoil NPK pairs) | Profile ID | Open academic | Web catalogue | **B (Partial match — profiles, not topsoil surface NPK)** |
| **Mendeley Smartphone Soil Moisture Images** | Mendeley Data | Yes (Sony Xperia RGB) | **No** (moisture classes only) | Sample ID | Open access | Modest | **B (Partial match — no NPK)** |
| **CIMMYT Bihar Wet Chemistry & MIR Spectra** | CIMMYT Dataverse (`hdl:11529/10548646`) | **No** (MIR spectra only) | Yes (`~3,183` Bihar samples: N, P, K, pH, SOC, micronutrients) | Sample ID | Dataverse / open research | Tabular/spectral `.csv` / `.RData` | **C (Alternative modality — MIR spectra, India)** |
| **Controlled Soil-Extract NPK Dataset** | Zenodo `10.5281/zenodo.22485202` (*Maqsood et al., 2026, PLOS ONE*) | **No** (liquid chemical soil extracts in black-box) | Yes (`50` samples, Low/Med/High N, P, K) | Sample-level | **CC BY 4.0**, open (no registration) | **`133.5 MB`** ZIP | **C (Alternative modality — liquid extracts)** |
| **Soil Preparation NPK Spectroscopy** | Mendeley `10.17632/ny6ks93bnp.1` / GitHub `spectral-datasets/soil-npk` | **No** (DRIFTS & ATR-FTIR 1D spectra) | Yes (Total N, avail. P, K) | Sample ID | **CC BY 4.0**, open | Small/medium | **C (Alternative modality — IR spectra)** |
| **Soil C & N Imaging Spectroscopy / ICAR NSSL** | Mendeley `10.17632/dkv9y73wwv.1` / ICAR-NBSS&LUP | **No** (imaging/VIS-NIR spectroscopy) | Partial / spectral | Sample ID | Open / institutional | Varies | **C (Alternative modality — spectroscopy)** |
| **`yousaf2018/Final-Year-Project-Soil-Analysis-using-machine-learning`** | GitHub | Claims `1,064` soil images (Pakistan) | Claims NPK (mentions hardware NPK sensor too) | Unverified | **`LICENSE: None`** (no reuse permission; no lab methods/units documented) | `~267 MB` repo | **D (Unsuitable — unlicensed & unverified)** |
| **Kaggle Soil Image Datasets & Mendeley `SoilClass`** | Kaggle / Mendeley Data | Yes (`552`+ RGB soil-type photos) | **No** | Soil class folder only | Open / Kaggle terms | `10–200 MB` | **D (Unsuitable — no lab NPK)** |
| **Data.gov.in SHC / Mendeley Pune / `AgriNet`** | Data.gov.in / Mendeley / SoilWise | **No** (tabular CSV only) | Yes (Indian N, P, K, pH, OC) | Sample/district ID | Open government / academic | Tabular | **D (Unsuitable — no images)** |
| **Bitter Gourd Leaf NPK / UAV Wheat / Ukraine GeoTIFF** | Figshare / Zenodo `12739483` / Zenodo `10.5281/zenodo.16889567` | **No** (leaves / UAV canopy / satellite rasters) | Leaf stress / plot / gridded | Plot/grid | Open | Varies | **D (Unsuitable — non-soil imagery)** |

---

## 3. Best Three Candidates Ranked

1. **#1: LUCAS 2018 Topsoil + LUCAS Cover Photos (`F40` Bare-Soil Subset)** — *Class B*  
   - **Why #1:** The **only** large, centralized-laboratory, peer-reviewed dataset with genuine outdoor bare-soil close-up RGB photos (`F40`) deterministically linked via `POINT_ID` to `N`, `P`, `K`, `pH`, and `OC` under **CC BY 4.0**.  
   - **Limitation:** EU/UK geography (not India), requires manual ESDAC Request Form for the Topsoil CSV, and needs `F40` + visual filtering (`138 MB` metadata ZIP + `~5–30 MB` lab ZIP + selective JPEGs).
2. **#2: Zenodo `10.5281/zenodo.22485202` (*Maqsood et al., 2026, PLOS ONE*)** — *Class C*  
   - **Why #2:** Completely registration-free (**CC BY 4.0**, `133.5 MB` ZIP), peer-reviewed, leakage-controlled 5-fold sample splits, and verified lab NPK labels (`50` samples).  
   - **Limitation:** Images are **liquid soil extracts**, not raw soil surface photos — unsuitable for validating raw-soil field models.
3. **#3: CIMMYT Bihar Soil Wet Chemistry & MIR Spectra (`hdl:11529/10548646`)** — *Class C*  
   - **Why #3:** Genuine **Indian (Bihar)** agricultural dataset (`~3,183` samples) with comprehensive wet-chemistry `N, P, K, pH, EC, SOC, micronutrients` for tabular/spectral modeling.  
   - **Limitation:** Contains **zero RGB soil photographs** (MIR spectra only).

---

## 4. GO / NO-GO Recommendation

- **NO-GO for any freely downloadable, registration-free raw-soil RGB + lab NPK benchmark:** None exists with verified provenance, open licensing, and raw-soil photography.
- **CONDITIONAL GO (Two Viable Paths Only):**
  1. **For Indian Raw-Soil Hybrid Training (Primary SoilSense AI Goal):** Proceed with local co-located Indian sample collection (`>= 50` `laboratory_verified` + `EVIDENCE_APPROVED` pairs) using `data/templates/paired_soil_collection_template.csv` and `ml/validate_paired_soil_dataset.py`.
  2. **For an Isolated European Raw-Soil Proof-of-Concept:** Only if you submit the manual **ESDAC Request Form** for `LUCAS-SOIL-2018` and approve downloading `lucas_cover_attr.csv.zip` (`138 MB`) + selective `F40` JPEGs into a strictly separated external directory.

