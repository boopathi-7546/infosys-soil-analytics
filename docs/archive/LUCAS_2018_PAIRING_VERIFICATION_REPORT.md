# Phase E1 — LUCAS 2018 Dataset Access & Pairing Verification Report

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Isolation Directory:** `data/external_benchmarks/lucas_2018/`  
**Final Verdict:** **BLOCKED** (Cover-photo metadata downloaded and verified; `LUCAS 2018` laboratory NPK/pH/OC table requires manual **ESDAC Request Form** submission, and `lucas_cover_attr.csv` contains **`0` `F40` bare-soil rows in `2018`**).

---

## 1. Access and Licensing Status

| Component | Source | Access Status | License & Terms |
|---|---|---|---|
| **`LUCAS_COVER` Metadata & Photos (`2006–2018`)** | JRC Open Data FTP (`https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/LUCAS/LUCAS_COVER/`) | **Publicly accessible** (`HTTP 200`, no registration) | **CC BY 4.0** (*d'Andrimont et al., 2022*) |
| **`LUCAS 2018 TOPSOIL` Lab Data (`18,984` samples)** | ESDAC (`https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data`) | **Manual Request-Form Gated** (requires ESDAC Request Form registration; not submitted) | Personal, non-transferable, perpetual, non-exclusive license; no sub-licensing; landowner non-re-identification terms |

---

## 2. Downloaded Files & Provenance

Only the lightweight cover-photo index was downloaded into `data/external_benchmarks/lucas_2018/` (no photo archives or unrelated datasets were downloaded):

- **File:** `data/external_benchmarks/lucas_2018/lucas_cover_attr.csv.zip`
- **Source URL:** `https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/LUCAS/LUCAS_COVER/tables/lucas_cover_attr.csv.zip`
- **Download Date:** `2026-12-05`
- **Compressed Size:** `144,688,425` bytes (~`138.0 MiB`)
- **Uncompressed CSV:** `lucas_cover_attr.csv` (`1,331,902,842` bytes, `874,646` total rows)
- **SHA-256:** `93306a5cfe0cad4426bcb2c799530b6996a9c403b579c93a7691a596db4f84bb`

---

## 3. Actual Schemas & Identifier Details

### 3.1 `lucas_cover_attr.csv` (Verified Directly)
- **Primary Join Key:** `point_id` (lowercase integer, e.g. `51844666`; composite `pointidyear` also present).
- **Survey Year & Geography:** `year` (`2006, 2009, 2012, 2015, 2018`), `survey_date`, `nuts0`, `nuts1`, `nuts2`, `nuts3`, `th_lat`, `th_long`, `gps_lat`, `gps_long`.
- **Land Cover & Soil Sampling Flags:** `letter_group`, `lc1`, `lc1_label`, `crop_residues`, `soil_stones_perc`, `standard_sample`, `soil_std_taken`, `soil_blk_0_10_taken`, `soil_bio_taken`.
- **Cover Photo URL:** `file_path_ftp_cover` (e.g. `https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/LUCAS/LUCAS_COVER/LUCAS2018/FI/518/446/LUCAS2018_51844666_Cover.jpg`).

### 3.2 `LUCAS 2018 TOPSOIL` Lab Table (From ESDAC Page — Unverified Schema Until Downloaded)
- Documented as `18,984` samples with `pH (CaCl2 and H2O)`, `organic carbon`, `CaCO3`, `nitrogen`, `phosphorus`, `potassium`, `EC`, `oxalate-extractable Fe` and `Al`, plus point shapefile. Exact column names and `POINT_ID` join overlap cannot be verified until the ESDAC Request Form is completed.

---

## 4. Exact Image–Laboratory Pairing Counts (Verified vs. Blocked)

- **Total rows in `lucas_cover_attr.csv` (`2006–2018`):** `874,646`
  - `2006`: `107,022` | `2009`: `149,993` | `2012`: `204,806` | `2015`: `217,609` | **`2018`: `195,216`**
- **`F40` (*Other bare soil*) across all years in `lucas_cover_attr.csv`:**
  - `2012`: `34` rows
  - `2015`: `5` rows
  - **`2018`: `0` rows** *(Important correction to earlier assumption: `2018` `LUCAS_COVER` has `0` `F40` rows; `2018` `letter_group` contains only `A=898`, `B=74330`, `C=55893`, `D=9747`, `E=54343`, `G=4`, `'8'=1`.)*
- **`2018` Rows with `soil_std_taken == 'Yes'` in `lucas_cover_attr.csv`:**
  - **Total rows:** **`11,822`**
  - **Unique `point_id`:** **`11,822`** (`0` duplicate `point_id`s; `1` cover photo URL per point)
  - **Non-null `file_path_ftp_cover`:** **`11,822`**
  - **Land-cover breakdown (`letter_group`):** `B` (Cropland): `4,734`, `C` (Woodland): `3,984`, `E` (Grassland): `2,582`, `D` (Shrubland): `496`, `A` (Artificial): `26`.
  - **`crop_residues`:** `No` (`10,028`), `Yes` (`1,792`), `Not relevant` (`2`).
- **Exact Lab-Paired Counts (`N, P, K, pH, OC`):** **NOT VERIFIED / BLOCKED** — requires downloading `LUCAS 2018 TOPSOIL` via ESDAC Request Form and joining on `point_id`.

---

## 5. Complete NPK Pairing Count

- **NOT VERIFIED / BLOCKED** until `LUCAS 2018 TOPSOIL` is obtained via the ESDAC Request Form and joined on `point_id` against the `11,822` `2018` `soil_std_taken == 'Yes'` cover-photo rows.

---

## 6. Missing-Value & Duplicate Analysis

- **`lucas_cover_attr.csv` (`2018`, `soil_std_taken == 'Yes'`):**
  - `0` duplicate `point_id`s among the `11,822` points (`1` cover photo per `point_id`).
  - `0` missing `file_path_ftp_cover` URLs among the `11,822` points.
  - Note: Legacy `soil_taken` column is unused/empty in `2018` (`2018` uses `soil_std_taken`).
  - Visual caveat: Because `F40` bare soil is absent in `2018` `LUCAS_COVER`, `B` (cropland) / `E` (grassland) / `C` (woodland) cover photos frequently contain vegetation/crop cover rather than clean bare soil and would require visual/vegetation-cover filtering after matching.
- **Lab Table Missing Values:** **NOT VERIFIED / BLOCKED** until ESDAC download.

---

## 7. Geographic & Grouping Analysis

Among the `11,822` `2018` `soil_std_taken == 'Yes'` points in `lucas_cover_attr.csv`:
- **Distinct Countries (`nuts0`):** **`28`**
- **Distinct Regions (`nuts2`):** **`254`**
- **Unique Coordinates (`th_lat`, `th_long`) / `point_id`:** `11,822` distinct points.

---

## 8. Leakage-Safe Splitting Recommendation

Once `LUCAS 2018 TOPSOIL` is downloaded and joined on `point_id` (plus visual bare-soil QA on `B`-cropland `crop_residues == 'No'` photos):
1. Group splits by **`nuts2`** (or `nuts3` / spatial grid block) using **`StratifiedGroupKFold`** so geographically adjacent points from the same region never span train/val/test.
2. Enforce MD5 + perceptual dHash deduplication on downloaded `.jpg` cover photos before splitting.
3. Keep all LUCAS data isolated in `data/external_benchmarks/lucas_2018/` and never mix with Indian Soil Health Card data.

---

## 9. Limitations & Unresolved Access Requirements

1. **ESDAC Request Form Required:** To unblock lab pairing, manually register/submit the ESDAC Request Form at `https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data` and save the downloaded `.zip` into `data/external_benchmarks/lucas_2018/`.
2. **Zero `F40` Bare-Soil Rows in `2018` `LUCAS_COVER`:** Any `2018` visual soil benchmark using `LUCAS_COVER` must filter `soil_std_taken == 'Yes'` (e.g., `B` cropland with `crop_residues == 'No'`, `<= 4,734` candidates) and perform visual bare-soil QA, since `F40` is absent in `2018`.
3. **Domain & Unit Mismatch:** Air-dried European lab values (`g/kg` N, `mg/kg` P/K) differ from Indian Soil Health Card (`kg/ha`) protocols.

---

## 10. Final Verdict: **BLOCKED**

- **Cover-photo metadata (`11,822` `2018` `soil_std_taken == 'Yes'` points):** Downloaded and verified (`lucas_cover_attr.csv.zip`), revealing **`0` `F40` rows in `2018`**.
- **Laboratory `N, P, K, pH, OC` pairing:** **BLOCKED** on manual ESDAC Request Form submission for `LUCAS 2018 TOPSOIL`.

