# Phase C2.2 — Independent Indian Dataset Validation Readiness Audit

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Candidate Dataset:** `hdl:11529/10548646` (CIMMYT Dataverse)  
**Status:** Read-Only Metadata Audit Complete — **No files downloaded; no models trained; no DB, API, or checkpoint changes.**

---

## 1. CIMMYT Bihar Dataset Availability & Official Metadata

Verified directly via the official CIMMYT Dataverse REST API (`https://data.cimmyt.org/api/datasets/:persistentId/?persistentId=hdl:11529/10548646`):

- **Title:** *Soil wet chemistry data and mid-infrared spectra collected from rice-wheat farmers’ fields in Bihar, India* (*Sherpa et al., 2022*)
- **Total Sample Count:** **`3,182` soil samples** collected from randomly selected rice-wheat farmer fields within KVK domains/districts in **Bihar, India** (2018, 2019, and 2020 seasons).
- **Available Properties (per official description):** `pH`, `EC`, `OC`, `N`, `P`, `K`, `S`, `B`, `Zn`, `Cu`, `Mn`, `Fe` + MIR spectra (`drychem.csv`) + district/year/geo-location (`sample_identifier.csv`).
- **Independence from AgriNet:** **Completely independent** (Bihar 2018–2020 rice-wheat fields vs. Bareilly, UP `257` rice samples).
- **Licensing & Terms of Use (CRITICAL):**
  - **Licence:** **`None`**
  - **Official Terms:** *"This dataset is made available without information on how it can be used. You should communicate with the Contact(s) specified before use."*

### Exact Files & Sizes on CIMMYT Dataverse (Not Downloaded)

| File Name | Size (Bytes) | Human Size | Content |
|---|---:|---:|---|
| `drychem.csv` | `106,801,128` | ~`106.8 MB` | Mid-infrared (MIR) spectra |
| `soil_analysis_protocol_SIS-Bihar.pdf` | `441,687` | ~`441.7 KB` | Laboratory analytical methods |
| `wetchem.csv` | `337,422` | ~`337.4 KB` | Wet-chemistry measurements (`N, P, K, pH, EC, OC, S, B, Zn, Cu, Mn, Fe`) |
| `sample_identifier.csv` | `109,412` | ~`109.4 KB` | District, year, geo-location |
| `soil_sampling_protocol_SIS-Bihar.pdf` | `55,792` | ~`55.8 KB` | Field sampling protocol |
| `README-1.md` | `3,832` | ~`3.8 KB` | Dataset documentation |

---

## 2. Scientific Comparison: AgriNet vs. CIMMYT Bihar

| Dimension | AgriNet (`agrinet_prepared.csv`) | CIMMYT Bihar (`hdl:11529/10548646`) | Compatibility Risk |
|---|---|---|---|
| **Geography & Crop** | Bareilly District, Uttar Pradesh (Rice) | Multiple KVK districts, Bihar (Rice–Wheat) | Different states & cropping systems (domain shift) |
| **Sample Size** | `257` | `3,182` | Sufficient external test power if protocols match |
| **Predictor Overlap** | `pH, EC, OC, S, Zn, B, Fe, Mn, Cu` | `pH, EC, OC, S, Zn, B, Fe, Mn, Cu` | Column names match, **definitions/units unverified until `wetchem.csv` & protocol PDF are inspected** |
| **Targets (`N, P, K`)** | Available `N, P, K` (`kg/ha` per manifest; exact reagent unprinted in CSV) | `N, P, K` wet chemistry (may be `Total N` / `Mehlich-3` / `Olsen` / `mg/kg` — **unverified without protocol PDF**) | **HIGH RISK:** Never assume matching column names mean matching extraction methods or units |
| **Licence** | **CC BY 4.0** | **`None`** (requires contacting dataset owners before use) | **BLOCKING LEGAL/USAGE RESTRICTION** |
| **Grouping / Independence** | `Sample 1..257` (no farm/village IDs) | District, year, geo-location (`sample_identifier.csv`) | Independent of AgriNet |

---

## 3. Independent Validation Protocol (If & Only If Approved & Compatible)

If and only if **(1)** explicit permission/licence is obtained from the CIMMYT contacts, and **(2)** `soil_analysis_protocol_SIS-Bihar.pdf` + `wetchem.csv` confirm **identical** nutrient definitions, extraction methods, and units to AgriNet (or a documented, scientifically valid subset):
1. **Strict Train/Test Separation:** Train `DummyRegressor`, `Ridge`, `RandomForestRegressor`, and `XGBRegressor` **exclusively on AgriNet (`n = 257`)**; evaluate **zero-shot on CIMMYT Bihar (`wetchem.csv`)** with **zero test-set tuning, zero re-fitting, and zero silent unit conversions**.
2. **Metrics & Coverage:** Report **MAE, RMSE, and $R^2$** separately for `N`, `P`, and `K` against a `DummyRegressor` baseline, alongside exact missing-value counts and valid target coverage.
3. **Incompatible Protocol Rule:** If CIMMYT reports **Total N** (`%` or `g/kg`) or **Mehlich-3 P** while AgriNet reports **Available N/P (`kg/ha`)**, **do NOT silently convert or evaluate AgriNet models on incompatible targets — declare `NO-GO` for cross-dataset testing.**

---

## 4. Final Decision: **NO-GO (Currently Blocked)**

- **Current Decision:** **NO-GO** for immediate download or independent validation using `hdl:11529/10548646` because:
  1. **No Open Licence (`LICENSE: None`):** CIMMYT Dataverse explicitly requires communicating with the dataset contacts before use.
  2. **Unverified Extraction Methods & Units:** Without inspecting `soil_analysis_protocol_SIS-Bihar.pdf` and `wetchem.csv` (pending permission), we cannot confirm whether `N`, `P`, `K` and micronutrient fractions match AgriNet's Indian SHC `kg/ha` definitions.
- **Path to Unblock (`CONDITIONAL GO`):** Only if you obtain usage permission from the CIMMYT contacts (or use an alternative **CC BY 4.0** Indian lab dataset) and verify method/unit compatibility in `soil_analysis_protocol_SIS-Bihar.pdf` (`441.7 KB`) + `wetchem.csv` (`337.4 KB`).

