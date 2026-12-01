# NPK Dataset Readiness Report

## 1. Verified & Acquired Datasets (`data/external/npk_verified/`)

| Dataset | Publisher | DOI / Source | License | Clean Samples | Units & Methods | Readiness Status |
|---|---|---|---|---:|---|---|
| **Ontario Topsoil Sampling Project (OTSP)** | OMAFA (Ontario, Canada) | `10.5281/zenodo.22681515` | **CC BY 4.0** | `1,511` (`504` farms) | LECO `Total N %`, `OlsenP ppm`, `NH4OAc-K ppm`, `pH`, `TOC %`, `CEC`, `Sand/Silt/Clay %`, `Crop` | **Ready & Validated** (Ontario domain) |
| **AgriNet** | ICAR – IVRI KVK Bareilly (UP, India) | `10.17632/c7tr9j78td.1` | **CC BY 4.0** | `257` | Indian SHC `N, P, K (kg/ha)`, `pH`, `OC %`, `EC`, micronutrients | **Partial** (`N` is `100%` Low; P & K Low/Medium only) |
| **Pune SHC (Crop Advice)** | Vispute & Sankhla / Govt. SHC (MH, India) | `10.17632/6n3jjhncbp.1` | **CC BY 4.0** | `130` unique physical (from `1,682` raw rows) | Numerical `pH, OC, N (kg/ha)`; 5-tier SHC labels for `N, P, K, S, Zn, B, Fe, Mn, Cu` | **Partial** (small `n=130`; `High N=12`, `High P=8`) |

---

## 2. Candidate Datasets Investigated & Excluded / Blocked

| Candidate | Source / DOI | Status | Blocker |
|---|---|---|---|
| **IndSoilSpec-Lab** | Zenodo `21204735` | Restricted | `access_right: restricted`, 0 public files attached |
| **Pune FertComb** | Mendeley `10.17632/tfvgnm8rxt.1` | CC BY 4.0 | Same Pune SHC categorical `VL/L/M/H/VH` strings; no new numerical P/K or new states |
| **WELL Labs** | — | Unavailable | No standalone public soil nutrient dataset on Zenodo/GitHub/Dataverse |
| **PLOS One 2026 NPK** | `10.1371/journal.pone.0360517` | Unavailable | 50-sample controlled image study; no linked public dataset |
| **Google Research India SHC** | GitHub `india-soil-health-card` | Tooling only | Scraper infrastructure only; no pre-hosted CSV data |

---

## 3. Data Blockers for Pan-Indian ML Training
1. **No multi-state numerical Indian SHC dataset** with balanced `Low / Medium / High` classes across N, P, and K is currently available under an open license.
2. **Minimum Requirement to Unblock:** `>= 500` unique deduplicated physical samples per agro-climatic zone across `>= 5` Indian states, with numerical `N, P, K (kg/ha)`, `pH`, `OC %`, `EC`, soil texture, and crop metadata.

