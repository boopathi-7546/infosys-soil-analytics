# Hybrid Dataset Quality Report (Phase 3 & 4)

**Date:** 2026-12-07  
**Pipeline Script:** `ml/build_hybrid_indian_soil_dataset.py`  
**Output Directory:** `data/processed/hybrid_indian_soil/`

---

## 1. Summary Counts

| Metric | Count | Notes |
|---|---:|---|
| **Indian Sources Audited** | `12` | Zenodo, Mendeley, Figshare, DataCite, ICAR-NBSS&LUP, IEEE DataPort, `soildb` |
| **Downloaded Unpaired Indian Tabular Records** | `2,386` | `AgriNet` (`257`), `Pune SHC` (`130`), `Rice NPK` (`1,999`) — `0` images |
| **Clean Unpaired RGB Soil Images (`phase_d2_clean`)** | `1,205` | `843` train / `181` val / `181` test (`0` lab NPK/pH/OC) |
| **PostgreSQL `soildb` `soil_tests` Audited** | `32` | `0` `soil_samples`, `42` `soil_images`, `0` `evidence_review_events` |
| **Verified Image–Laboratory Indian Pairs** | **`0`** | All `32` `soildb` tests excluded (`not_laboratory_verified: 32`) |
| **QC Duplicates Excluded** | `0` | — |
| **Final Eligible Paired Sample Count** | **`0`** | Target `150–300` **NOT** met; zero synthetic pairs fabricated |

---

## 2. Unpaired Resource Quality & Missingness

- **AgriNet (`data/external/npk_verified/agrinet_prepared.csv`, Bareilly, UP):** `257` rows, `18` columns, `0` missing cells, `0` soil images.
- **Pune SHC (`data/external/npk_verified/pune_shc_prepared.csv`, Pune, MH):** `130` rows, `16` columns, `1` missing cell, `0` soil images.
- **SoilSense Clean RGB (`data/processed/phase_d2_clean/`):** `1,205` deduplicated RGB images across `6` classes, `0` laboratory chemistry rows.

---

## 3. Deterministic Manifest Hashes (`data/processed/hybrid_indian_soil/manifests/dataset_manifest.json`)

- `verified_paired_indian.csv`: `7994b44ef3df9e747464dc7a86663c5d9d7a4750b882858cb27bc4f3a91d8504`
- `train.csv` / `validation.csv` / `test.csv`: `7994b44ef3df9e747464dc7a86663c5d9d7a4750b882858cb27bc4f3a91d8504`

