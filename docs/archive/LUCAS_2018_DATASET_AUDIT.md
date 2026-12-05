# LUCAS 2018 Topsoil & Cover Photos Dataset Audit

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Documentation & Server-Listing Audit Complete — **No dataset files downloaded; no model training; no PostgreSQL or production changes.**

---

## 1. Official Sources, Files, Access & Licences

| Component | Official Source | Access & Registration | Licence | Verified File / Structure |
|---|---|---|---|---|
| **LUCAS 2018 Topsoil (Lab Data + Shapefiles)** | European Soil Data Centre (ESDAC / EC JRC): `https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data` | **Registration-gated:** Requires manual submission of the **ESDAC Request Form**; prohibits landowner re-identification | **CC BY 4.0** (mandatory JRC/ESDAC attribution) | Compressed `.zip` with tabular lab data (`18,984` samples) + ESRI Shapefiles |
| **LUCAS Cover Photos (2006–2018)** | *d'Andrimont et al. (2022), ESSD*; JRC Open Data FTP: `https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/LUCAS/LUCAS_COVER/` | **Open access** (no registration gate) | **CC BY 4.0** | `tables/lucas_cover_attr.csv.zip` (`138 MB`), `tables/lucas_cover_attr.csv` (`1.2 GB`), `tables/lucas_cover_exif.csv` (`638 MB`), and `LUCAS2018/<NUTS0>/LUCAS2018_<POINT_ID>_Cover.jpg` (28 EU+UK country folders) |

---

## 2. Laboratory NPK Measurements, Units, and Methods

From official ESDAC/JRC LUCAS 2018 Topsoil documentation (`18,984` harmonized EU+UK topsoil samples, `0–20 cm` depth, air-dried and sieved `<= 2 mm`, analyzed in a single centralized laboratory):
- **Total Nitrogen (`N`):** `g/kg` (dry combustion / elemental analyzer)
- **Phosphorus (`P`):** `mg/kg` (extractable phosphorus per JRC laboratory SOP)
- **Potassium (`K`):** `mg/kg` (extractable potassium)
- **Additional Soil Properties:** `pH (H2O)`, `pH (CaCl2)`, Organic Carbon (`OC`), `CaCO3`, `EC`, oxalate-extractable `Fe` and `Al`, particle-size distribution (`Clay`, `Silt`, `Sand`), and bulk density (2018 module).
- **Important Schema Difference vs. SoilSense AI:** LUCAS laboratory data is measured on air-dried soil and uses `g/kg` for N and `mg/kg` for P/K (different units and extraction protocols from Indian Soil Health Card `kg/ha` standards), and does not provide an in-situ smartphone `moisture` sensor feature.

---

## 3. Image-to-Laboratory Linkage & Visual Suitability

- **Deterministic Join Key:** Both `LUCAS-SOIL-2018` and `lucas_cover_attr.csv` use **`POINT_ID`** (plus survey year `2018` and `NUTS0`), and cover photos are named `LUCAS2018_<POINT_ID>_Cover.jpg`.
- **Photograph Type Distinction:**
  - General LUCAS cardinal (`N, E, S, W`) and point (`P`) photos capture field scenery/horizons and are **unsuitable**.
  - `LUCAS_COVER` (`C`) photos are downward close-up ground-cover shots at the exact `POINT_ID`, **not** standardized laboratory soil trays. Most points show crops, grass, or vegetation.
- **Bare-Soil Filtering Requirement:**
  - Only points with bare-soil land cover (specifically **`F40`** *Other bare soil*, while excluding `F10` *Rocks/stones*, vegetation `B–E`, artificial `A`, water `G`, wetlands `H`) expose bare soil.
  - Native resolutions vary (`480×640` up to `3504×4672` px, mostly `1600×1200` / `2048×1536`), with natural outdoor lighting, shadows, and occasional crop residue — requiring manual/scripted visual QA after filtering.
- **Exact Eligible Count (Unverified Without Download):**
  - The exact number of `2018` points that simultaneously have complete `N, P, K, pH, OC` values, `F40` bare-soil cover, and an unoccluded soil photo **cannot be verified until `LUCAS-SOIL-2018` (via ESDAC Request Form) and `lucas_cover_attr.csv.zip` (`138 MB`) are downloaded and joined**.

---

## 4. Download Size Estimates (Approval Required Before Any Download)

| Artifact | Estimated / Verified Size | Purpose |
|---|---:|---|
| `LUCAS-SOIL-2018` (ESDAC Request Form) | **~5–30 MB** (`.zip` with CSV + Shapefile) | Lab `N, P, K, pH, OC` + `POINT_ID` |
| `tables/lucas_cover_attr.csv.zip` (JRC FTP) | **`138 MB`** (`1.2 GB` uncompressed) | Filter `YEAR == 2018` & `F40` bare-soil `POINT_ID`s |
| `tables/lucas_cover_exif.csv` (JRC FTP, optional) | **`638 MB`** | Camera/EXIF metadata (optional) |
| Selective `LUCAS2018/<NUTS0>/LUCAS2018_<POINT_ID>_Cover.jpg` | **~0.5–2 MB per photo** (e.g., ~`100–500 MB` for 200–500 bare-soil photos) | Only matched bare-soil `POINT_ID`s (never download the full 874k-photo archive) |

---

## 5. Verdict: **CONDITIONAL GO** (For a Separate European Raw-Soil Benchmark Only)

- **Why CONDITIONAL GO (not immediate GO):**
  1. LUCAS 2018 **does** offer genuine, centralized-laboratory `N, P, K, pH, OC` paired deterministically via `POINT_ID` with downward close-up bare-soil (`F40`) photographs under **CC BY 4.0**.
  2. However, proceeding is **blocked on two user actions**:
     - You must manually submit the **ESDAC Request Form** at `https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data` to obtain `LUCAS-SOIL-2018`.
     - You must approve downloading `lucas_cover_attr.csv.zip` (**`138 MB`**) and selectively fetching matched `F40` `LUCAS2018` JPEGs into an isolated `data/external_benchmarks/lucas_2018/` directory.
- **Strict Domain Separation:** Any LUCAS 2018 benchmark must remain **completely separate** from SoilSense AI's Indian dataset (`data/paired_images/` and `soildb`) and must never be used to claim validation on Indian agricultural soils.

