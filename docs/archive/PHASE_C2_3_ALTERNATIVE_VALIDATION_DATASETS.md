# Phase C2.3 — Alternative Independent Indian Dataset Search & CIMMYT Permission Review

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Read-Only Research Complete — **No files downloaded; no external emails/requests sent; no models trained; no DB, API, or checkpoint changes.**

---

## 1. CIMMYT Bihar Permission Review (`hdl:11529/10548646`)

Verified via the official CIMMYT Dataverse REST API (`https://data.cimmyt.org/api/datasets/:persistentId/?persistentId=hdl:11529/10548646`):

- **Dataset Contact:** **Sherpa Sonam** (`CIMMYT`, `s.sherpa@cgiar.org`).
- **Authors:** Sherpa Sonam (CIMMYT), Poonia Shishpal (CIMMYT), Kumar Sunil (Dept. of Soil Science & Agricultural Chemistry, BAU Sabour, Bihar), Sharma Sachin, Ajay Anurag, Wu William, Singh Balwinder, McDonald Andrew (Cornell University).
- **Technical Accessibility:** `FILE_ACCESS_REQUEST: False`, and all 6 files (`README-1.md` `3,832` B, `soil_analysis_protocol_SIS-Bihar.pdf` `441,687` B, `soil_sampling_protocol_SIS-Bihar.pdf` `55,792` B, `wetchem.csv` `337,422` B, `sample_identifier.csv` `109,412` B, `drychem.csv` `106,801,128` B) have `restricted = False`, meaning the protocol PDF and data files are technically reachable without a Dataverse access-request workflow.
- **Legal / Terms Restriction (Blocking):** The record explicitly states **`LICENSE: None`** and **`TERMS: "This dataset is made available without information on how it can be used. You should communicate with the Contact(s) specified before use."`**
- **Decision:** **NO-GO** until explicit usage permission is obtained from `s.sherpa@cgiar.org`. (No contact or download was initiated.)

---

## 2. Alternative Independent Indian Datasets Evaluated

| Candidate Dataset | Source / Identifier | Sample Count | Nutrients & Covariates | Units & Lab Methods | Licence | Compatibility with AgriNet (`pH, EC, OC, S..Cu -> Avail. N/P/K kg/ha`) | Recommendation |
|---|---|---|---|---|---|---|---|
| **CIMMYT Bihar Wet Chemistry & MIR** | CIMMYT Dataverse `hdl:11529/10548646` | `3,182` | `N, P, K, pH, EC, OC, S, B, Zn, Cu, Mn, Fe` | Exact methods in `soil_analysis_protocol_SIS-Bihar.pdf` (`441.7 KB`, not downloaded) | **`None`** (must contact `s.sherpa@cgiar.org`) | High covariate overlap, but **unverified units/methods & no licence** | **NO-GO (until permission)** |
| **Northern Western Ghats Forest Soils (`Sahyadri2024`)** | Zenodo (Nature Conservation Foundation community) | Forest/restoration sites | `Total N` (LECO), `Avail. P2O5`, `Avail. K2O`, `pH`, `OC` | LECO elemental analyzer (`Total N`); forest soils | **CC BY 4.0** | **Incompatible:** `Total N` (LECO) ≠ AgriNet `Available N`; forest soils ≠ rice farms | **NO-GO** |
| **Dodamarg Cashew Orchard Soils (Western Ghats)** | Zenodo | Orchard samples | `Total N`, `Avail. P`, `Avail. K`, `pH`, `EC`, `OC` | `Total N` + available P/K (missing micronutrients `S..Cu`) | **CC BY 4.0** | **Incompatible** for `N` (`Total N`) and missing micronutrients (`S, Zn, B, Fe, Mn, Cu`) | **NO-GO** |
| **Crop Predication Dataset (Nashik District, India)** | Kaggle | Regional Nashik samples | `N, P, K, pH, EC, OC, CaCO3` | Units & extraction methods require Kaggle schema inspection | **CC0: Public Domain** | Missing micronutrients (`S, Zn, B, Fe, Mn, Cu`), so cannot test AgriNet's 9-feature model directly | **CONDITIONAL GO (Only for `pH/EC/OC`-only sub-model after schema check)** |
| **Soil Nutrient Dataset of Southern Indian States** | Kaggle | District records | `N, P, K, pH` | Missing `EC`, `OC`, and micronutrients | **Apache 2.0** | **Incompatible:** lacks `EC`, `OC`, and all micronutrients | **NO-GO** |
| **`india-soil-health-card` Pipeline** | GitHub (`google-research-datasets`) | Scraper / portal pipeline | SHC portal fields | Village/location SHC scraping tool | Open-source code | Not a ready-to-use sample-level continuous wet-chemistry CSV | **NO-GO** |

---

## 3. Recheck of Existing Project Assets (`data/external/` & `data/DATASET_MANIFEST.csv`)

Inspected all 5 directories under `data/external/`:
1. `mpld_nutrient_deficiency/` (`10.5281/zenodo.10041514`) — maize **leaf** images (non-soil).
2. `soil_texture_92k/` (`10.5281/zenodo.20404766`) — RGB soil texture patches (no lab NPK).
3. `rice_npk_fertility/` (`10.5281/zenodo.15307297`) — `2,000` rows, no `pH`/`EC`/`OC`, no units/lab provenance (**NO-GO**).
4. `soilhealthdb_v2/` (`10.5281/zenodo.17565204`) — only `13` India rows, `73%–93%` NPK nulls, mixed units (**NO-GO**).
5. `npk_verified/` — contains `agrinet_prepared.csv` (`257`), `pune_shc_prepared.csv` (`130`), `indian_shc_combined.csv` (`387`), and `ontario_topsoil` (`1,511`).

**Finding:** No other unexamined suitable independent Indian wet-chemistry dataset exists locally.

---

## 4. Overall Conclusion

No freely downloadable, **CC BY 4.0 / CC0** Indian agricultural dataset currently matches `AgriNet`'s full 9-covariate (`pH, EC, OC, S, Zn, B, Fe, Mn, Cu`) + `Available N/P/K (kg/ha)` schema without either **(a)** obtaining explicit permission for **CIMMYT Bihar (`hdl:11529/10548646`)** or **(b)** collecting new Indian laboratory-verified samples under Phase B.

