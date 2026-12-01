# Indian Soil Health Card (SHC) Dataset Audit

## 1. Verified Indian Datasets Acquired

| Dataset | Publisher / Source | DOI | License | Raw Rows | Clean Unique Physical Samples | Geographic Coverage |
|---|---|---|---|---:|---:|---|
| **AgriNet** | ICAR – IVRI KVK Bareilly (Mendeley) | `10.17632/c7tr9j78td.1` | CC BY 4.0 | 257 | **257** | Bareilly District, Uttar Pradesh |
| **Pune SHC** | Vispute & Sankhla / Govt. SHC (Mendeley) | `10.17632/6n3jjhncbp.1` | CC BY 4.0 | 1682 | **130** | 5 sub-districts (Mawal, Haveli, Indapur, Bhor, Khed), Pune, Maharashtra |
| **Combined Indian SHC** | Harmonized Indian SHC Schema | — | CC BY 4.0 | — | **387** | 2 Indian States (UP & Maharashtra) |

### Critical Deduplication Finding in Pune SHC
The raw Pune SHC file (`1,682` rows) repeats each physical soil test across multiple recommended crops (`Crop Advice` column). Deduplicating strictly on physical soil-test & location columns yields **130 unique physical Soil Health Card samples** (eliminating crop-advice row duplication leakage).

---

## 2. Nutrient Class Distributions (Indian SHC Standard)

### AgriNet (`n = 257`, Bareilly, UP)
- **Nitrogen (`N_status`):** Low: 257 (100.0%) *(Single-class: 100% Low — cannot evaluate multi-class N alone.)*
- **Phosphorus (`P_status`):** Medium: 132 (51.4%), Low: 125 (48.6%)
- **Potassium (`K_status`):** Medium: 157 (61.1%), Low: 100 (38.9%)

### Pune SHC (`n = 130`, Pune, Maharashtra — Official SHC Labels)
- **Nitrogen (`N_status`):** Low: 73 (56.2%), Medium: 45 (34.6%), High: 12 (9.2%)
- **Phosphorus (`P_status`):** Medium: 62 (47.7%), Low: 60 (46.2%), High: 8 (6.2%)
- **Potassium (`K_status`):** High: 74 (56.9%), Medium: 46 (35.4%), Low: 10 (7.7%)

### Combined Indian SHC (`n = 387`, UP + Maharashtra)
- **Nitrogen (`N_status`):** Low: 330 (85.3%), Medium: 45 (11.6%), High: 12 (3.1%)
- **Phosphorus (`P_status`):** Medium: 194 (50.1%), Low: 185 (47.8%), High: 8 (2.1%)
- **Potassium (`K_status`):** Medium: 203 (52.5%), Low: 110 (28.4%), High: 74 (19.1%)

---

## 3. Compatibility & Limitations
- **Compatible within India:** Both AgriNet and Pune SHC follow Indian Soil Health Card standards (`pH`, `OC %`, `kg/ha` NPK, `S, Zn, B, Fe, Mn, Cu`).
- **Incompatible with OTSP (Canada):** OTSP uses `Total N %` (LECO), `Olsen-P ppm`, `NH4OAc-K ppm`, and `Sand/Silt/Clay %`, which cannot be merged with Indian SHC `kg/ha` or categorical ratings.
- **Limitation:** Even combined (`n = 387`), the Indian dataset has only `12` High-N samples (`3.1%`) and `12` High-P samples (`3.1%`), all from Pune, so Indian multi-class generalization for `High` N and `High` P remains data-limited.
