# Indian Soil Dataset Provenance Report (Phase 2)

**Date:** 2026-12-07  
**Target:** `150–300` genuine paired Indian raw-soil RGB + laboratory NPK/pH/OC samples  
**Observed Eligible Paired Indian Samples:** **`0`**

---

## 1. Audited Indian Sources

1. **AgriNet (`Mendeley Data DOI: 10.17632/c7tr9j78td.1`):**
   - **Origin:** Bareilly District, Uttar Pradesh, India (soil samples analyzed at KVK / IVRI Bareilly laboratory).
   - **Modality & Schema:** Tabular Soil Health Card records (`pH`, `EC`, `OC`, available `N`, `P`, `K`, `S`, `Zn`, `B`, `Fe`, `Mn`, `Cu`, crop/fertilizer targets; `257` prepared rows in `data/external/npk_verified/agrinet_prepared.csv`).
   - **Pairing Status:** **Unpaired** (`0` raw-soil photographs).
2. **Soil Nutrient Dataset for Crop Advice — Pune (`Mendeley Data DOI: 10.17632/6n3jjhncbp.1`):**
   - **Origin:** Pune District (Mawal, Bhor, Haveli, Indapur, Khed), Maharashtra, India (`soilhealth.dac.gov.in`, 2016–2018).
   - **Modality & Schema:** Tabular Soil Health Card (`N`, `P`, `K`, `pH`, `OC`, crop mappings; `130` prepared rows in `data/external/npk_verified/pune_shc_prepared.csv`).
   - **Pairing Status:** **Unpaired** (`0` raw-soil photographs).
3. **SoilSense Raw & Clean Soil Images (`data/raw/`, `data/processed/phase_d2_clean/`):**
   - **Modality & Schema:** `1,355` raw / `1,205` deduplicated RGB soil images across `6` classes (`alluvial`, `black`, `clay`, `laterite`, `red`, `sandy`).
   - **Pairing Status:** **Unpaired** (`0` laboratory NPK/pH/OC records).
4. **ICAR-NBSS&LUP National Soil Spectral Library (NSSL) & BHOOMI Geoportal:**
   - **Origin:** Indian Council of Agricultural Research (ICAR-NBSS&LUP).
   - **Modality & Access:** `36,000+` VNIR hyperspectral curves / geospatial raster layers; institutional registration required and **not** smartphone RGB soil photographs.
5. **UAV VNIR Hyperspectral Imagery of Agricultural Soil from Odisha (`IEEE DataPort DOI: 10.21227/gtzr-t642`):**
   - **Modality:** UAV VNIR hyperspectral cubes, not smartphone RGB soil photos paired with SHC NPK.
6. **SoilSense Live PostgreSQL (`soildb`):**
   - **Records:** `32` `soil_tests`, `42` `soil_images`, `0` `soil_samples`, `0` `evidence_review_events`.
   - **Pairing Status:** `0` eligible pairs (`not_laboratory_verified: 32`).

---

## 2. Scientific Pairing Integrity Decision

No Indian dataset discovered across Zenodo, Figshare, Mendeley Data, DataCite, ICAR portals, or Kaggle provides genuine 1-to-1 physical sample linkage between raw-soil RGB photographs and laboratory NPK/pH/OC values. Per strict scientific integrity rules, **unpaired Indian image and tabular datasets were NOT artificially joined**.

