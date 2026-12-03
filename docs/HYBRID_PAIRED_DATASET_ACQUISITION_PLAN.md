# HybridSoilFusionNet — Paired Dataset Acquisition & Local Indian Collection Plan

**Status:** Investigation Complete — **No model training started.**
**Actual Eligible Paired Samples in `soildb`:** `0` `laboratory_verified` pairs (`8` `user_entered_unverified` FK pairs; `38` total images; `24` total lab tests).

---

## 1. European Commission LUCAS 2018 Topsoil Investigation

| Dimension | Findings |
|---|---|
| **Source & Scope** | European Soil Data Centre (ESDAC / JRC): `~18,984` topsoil samples across the EU & UK (`https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data`). |
| **Sample Linkage (`POINT_ID`)** | Tabular laboratory CSV and ESRI shapefile link to the separate **LUCAS Cover Photos (2006–2018)** archive via `POINT_ID` (and survey year/coordinates). |
| **Photograph Type & Suitability** | Surveys include 4 cardinal **landscape photos** (`N, E, S, W`), a **point photo**, and a **cover/close-up photo**. Only points with bare land/soil cover (`FXX`) show exposed soil; the majority show crops, grass, or landscape horizons and are **not** standardized bare-soil sample photographs for `EfficientNet-B0`. |
| **Laboratory Measurements** | `N`, `P`, `K`, `pH` (H2O & CaCl2), Organic Carbon (`OC`), `CaCO3`, `EC`, oxalate-extractable `Fe/Al`, and `Clay/Silt/Sand` texture. |
| **Access & Licence** | Free for academic/research use under a **non-exclusive, non-transferable** JRC data use agreement, **gated behind a manual ESDAC Request Form / registration**. Prohibits landowner re-identification and exact-coordinate redistribution. |
| **Download Decision** | **Not downloaded.** Automated downloading without completing the official ESDAC Request Form would violate access rules. |

---

## 2. Other Open Paired Soil-Image + Lab Datasets Investigated

| Candidate | Repository / DOI | Modality | Suitability for `HybridSoilFusionNet` |
|---|---|---|---|
| *Influence of soil sample preparation on NPK via spectroscopy* | Mendeley `10.17632/ny6ks93bnp.1` | DRIFTS & ATR-FTIR spectra + NPK | **Not suitable** (1D IR spectra, not RGB soil photos) |
| *Database of hyperspectral images of phosphorus in soil* | Mendeley Data | VIS-NIR hyperspectral cubes (420–1000 nm) + P | **Not suitable** (hyperspectral cubes, no N/K, not smartphone RGB) |
| *Ukraine Soil Nutrient Datasets* | Zenodo `10.5281/zenodo.16889567` | 250 m satellite GeoTIFF rasters | **Not suitable** (remote-sensing rasters, not soil sample photos) |
| *Bitter Gourd Leaf Dataset for NPK Deficiency* | Figshare | Plant leaf RGB images + N/P/K stress | **Not suitable** (crop foliage, not soil photographs) |

**Conclusion:** No directly downloadable, open-licensed RGB soil-photograph + laboratory-NPK paired dataset is currently available without manual registration or domain mismatch.

---

## 3. Recommended Local Indian Soil Sample Collection Plan

Because LUCAS 2018 is EU-based, registration-gated, and mostly landscape/cover photos, the scientifically valid path for **SoilSense AI** is collecting co-located Indian field samples using our existing template:
- **Template:** `data/templates/paired_soil_collection_template.csv`

### Collection Protocol
1. **Target Volume:** Minimum **`50`** pairs (recommended **`150–300`** pairs across **`>= 5` distinct farms / agro-climatic zones**) with balanced target classes (`>= 30` samples per class).
2. **Co-Located Sampling Rule:** Capture the smartphone RGB soil photograph **immediately before** bagging the exact same `0–15 cm` topsoil core for laboratory analysis, tagging both with a shared `sample_id`.
3. **Required Metadata & Units:**
   - Consistent lab extraction & units (`kg/ha` under Indian Soil Health Card standard, or `mg/kg` Olsen-P / NH4OAc-K — never mixed without documented conversion).
   - Mandatory `testing_method`, `sample_depth_cm`, `soil_texture`, `collection_date`, and `verification_status = "laboratory_verified"`.
4. **Leakage-Safe Splitting:** When `>= 50` verified pairs are ingested, run `.\venv\Scripts\python.exe -m ml.evaluate_hybrid_fusion` (splits by `field_id` via `GroupShuffleSplit` and fits `StandardScaler` on training data only).
