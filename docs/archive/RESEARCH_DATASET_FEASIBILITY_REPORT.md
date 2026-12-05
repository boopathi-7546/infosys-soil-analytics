# Research Dataset Feasibility Report — SoilSense AI (`HybridSoilFusionNet`)

**Date:** 2026-12-03  
**Git Baseline:** `bfd32ca` (`Preserve hybrid fusion readiness and NPK SHAP explainability`)  
**Status:** Investigation Complete — **No model training started; no large datasets downloaded; no production files modified.**

---

## 1. Executive Summary

We investigated whether existing, legitimate, open-access research datasets can support a scientifically valid **paired RGB soil photograph + laboratory soil-test (N, P, K, pH, organic carbon/matter)** experiment for `HybridSoilFusionNet` (which fuses `EfficientNet-B0` visual embeddings with 6 tabular laboratory features: `nitrogen`, `phosphorus`, `potassium`, `ph`, `organic_matter`, `moisture`).

**Key Finding:**
- **No immediately downloadable, open-licensed dataset** currently provides **raw RGB soil photographs paired with laboratory-measured N, P, and K** for **Indian soils**.
- **European Commission LUCAS 2018 Topsoil + LUCAS Cover Photos (2006–2018)** is the strongest foreign research candidate with genuine `POINT_ID` linkage and central-laboratory N, P, K measurements, **but**:
  1. The LUCAS 2018 Topsoil laboratory CSV/Shapefile is **gated behind a manual ESDAC Request Form / user registration** (not downloaded; access rules respected).
  2. Photographs are stored separately in the **LUCAS Cover Photos** archive, where most images show vegetation, crops, or landscape horizons rather than bare soil; only the bare-soil subset (`F4` / `FXX`) exposes soil, and under unstandardized outdoor lighting.
  3. LUCAS represents **EU/UK soils**, not Indian agro-climatic soils, so it can only support a **foreign proof-of-concept (partial experiment)** and **cannot validate Indian soil performance**.
- **All other investigated open datasets** (Indian and international) fail at least one mandatory requirement: they either contain RGB soil photos without lab NPK (`SoilClass`, Kaggle Indian Soil datasets), lab NPK without soil photos (Mendeley Pune Soil Macro Nutrient dataset, `AgriNet`), chemical extract photos instead of raw soil photos (Zenodo `10.5281/zenodo.22485202`), spectroscopy/hyperspectral cubes instead of RGB (`10.17632/ny6ks93bnp.1`, `10.17632/dkv9y73wwv.1`), satellite rasters (`10.5281/zenodo.16889567`), or plant leaf/UAV crop imagery.

**Recommendation:**
1. **Primary Path (Recommended for SoilSense AI):** Execute **Phase B — Co-located Indian Soil Sample Collection** using `data/templates/paired_soil_collection_template.csv` (`>= 50` laboratory-verified pairs minimum; `150–300` recommended across `>= 5` distinct fields).
2. **Optional Secondary Proof-of-Concept (Only if User Manually Registers on ESDAC):** Download LUCAS 2018 Topsoil via the official ESDAC Request Form, cross-match `POINT_ID` with 2018 bare-soil LUCAS Cover Photos (`d'Andrimont et al., 2022`), and run a strictly separated **European-only** fusion benchmark — never mixing EU and Indian validation metrics.

---

## 2. Dataset Comparison Table

| Candidate Dataset | Source / DOI | RGB Soil Photos | Lab NPK | Matching ID | Geographic Scope | Size | Licence / Access | `EfficientNet-B0` Suitability | Classification |
|---|---|---|---|---|---|---|---|---|---|
| **LUCAS 2018 Topsoil + LUCAS Cover Photos (2006–2018)** | ESDAC / JRC (`esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data`); *d'Andrimont et al. (2022), ESSD* | Yes (outdoor cover/point photos; bare-soil subset only) | Yes (Total N, extractable P, K, pH, OC, texture) | `POINT_ID` + survey year (`2018`) | EU + UK (Non-Indian) | ~18,984 topsoil points; 874,646 cover photos (2006–2018) | **CC BY 4.0**, but Topsoil CSV **registration-gated** (ESDAC Request Form) | Partial (only `F4`/`FXX` bare-soil cover photos; variable outdoor lighting, `480×640` to `3504×4672` px) | **Access restricted / Suitable for partial experiments only** |
| **Controlled Image-Based NPK Soil Extract Dataset** | *Maqsood et al. (PLOS ONE)*; Zenodo `10.5281/zenodo.22485202` | **No** (RGB images of *chemical soil extracts* in black-box prototype) | Yes (N, P, K Low/Med/High + lab values) | Sample-level | Research lab | 50 samples | Open-access (PLOS ONE / Zenodo) | **No** (extract liquid color, not raw soil surface) | **Unsuitable** |
| **SoilClass** | Mendeley Data | Yes (mobile RGB soil photos) | **No** | N/A | General | 552 images (5 visual types) | Open-access (Mendeley) | Visual only (no lab ground truth) | **Unsuitable** |
| **Indian Region Soil Image Datasets** | Kaggle | Yes (Alluvial, Black, Red, Laterite) | **No** | N/A | India | Varies by upload | Kaggle terms | Visual classification only (no lab NPK) | **Unsuitable** |
| **Pune Soil Macro Nutrient Dataset / AgriNet** | Mendeley Data / SoilWise (ICAR/KVK) | **No** (tabular CSV only) | Yes (Indian N, P, K, pH, OC) | Sample ID | India | Regional | Open academic | **No** (no images) | **Unsuitable** |
| **NPK Quantification via Spectroscopy** | Mendeley `10.17632/ny6ks93bnp.1` | **No** (DRIFTS & ATR-FTIR 1D spectra) | Yes (Total N, avail. P, K) | Sample ID | Lab samples | Lab dataset | CC BY / Mendeley | **No** (1D IR spectra, not RGB) | **Unsuitable** |
| **Soil Carbon & Nitrogen Imaging Spectroscopy** | Mendeley `10.17632/dkv9y73wwv.1` | **No** (imaging/diffuse reflectance spectroscopy) | Partial (C, N; no P/K) | Sample ID | Lab cores | Lab dataset | Open-access (Mendeley) | **No** (spectral data, not smartphone RGB) | **Unsuitable** |
| **Hyperspectral Images of Phosphorus in Soil** | Mendeley Data | **No** (VIS-NIR hyperspectral cubes, 420–1000 nm) | P only (no N/K) | Sample ID | Lab | Lab dataset | Open-access (Mendeley) | **No** (hyperspectral cubes) | **Unsuitable** |
| **Ukraine Soil Nutrient Datasets** | Zenodo `10.5281/zenodo.16889567` | **No** (250 m satellite GeoTIFF rasters) | Mapped/gridded nutrients | Spatial grid | Ukraine | National raster | Open-access (Zenodo) | **No** (remote sensing, not soil photos) | **Unsuitable** |
| **Bitter Gourd Leaf NPK / UAV Wheat Trial** | Figshare / Zenodo `12739483` | **No** (plant leaves / UAV crop canopy) | Leaf stress / plot treatments | Plot/leaf ID | Crop trials | Varies | Open-access | **No** (foliage/canopy, not soil) | **Unsuitable** |

---

## 3. Detailed Investigation of LUCAS 2018 Topsoil

### 3.1 Official Sources & Documentation
- **LUCAS 2018 Topsoil Data (ESDAC / European Commission JRC):** `https://esdac.jrc.ec.europa.eu/content/lucas-2018-topsoil-data`
- **LUCAS Cover Photos (2006–2018):** d'Andrimont, R., Yordanov, M., Martinez-Sanchez, L., et al. (2022). *"LUCAS cover photos 2006–2018 over the EU: 874 646 spatially distributed geo-tagged close-up photos with land cover and plant species label."* *Earth System Science Data (ESSD)*.
- **LUCAS Copernicus Module (2018):** d'Andrimont, R., Verhegghen, A., Meroni, M., et al. (2021). *"LUCAS Copernicus 2018: Earth-observation-relevant in situ data on land cover and use throughout the European Union."* *ESSD*.

### 3.2 Verified Facts vs. Assumptions
- **Verified Facts:**
  - **Access Procedure:** Direct download of the LUCAS 2018 Topsoil CSV and ESRI Shapefile is gated behind a user registration / **Request Form** on ESDAC.
  - **Laboratory Measurements:** Topsoil samples (`0–20 cm`, `~18,984` points across EU + UK) were analyzed in a central laboratory for **Total Nitrogen (`N`)**, **Phosphorus (`P`)**, **Potassium (`K`)**, **pH (`H2O` and `CaCl2`)**, **Organic Carbon (`OC`)**, `CaCO3`, `EC`, oxalate-extractable `Fe/Al`, and `Clay/Silt/Sand` particle-size distribution.
  - **Identifier Linkage:** Both the Topsoil laboratory CSV and the LUCAS Cover Photos metadata table share **`POINT_ID`** and survey year (`2018`), enabling deterministic one-to-one joining.
  - **Photograph Types & Resolution:** Field surveys capture 4 cardinal landscape photos (`N, E, S, W`), a downward **point photo (`P`)**, and a close-up **cover photo (`C`)**. Resolutions in the 2006–2018 cover archive vary from `480×640` up to `3504×4672` pixels (mostly `1600×1200` or `2048×1536` JPEG/PNG).
  - **Licensing:** Distributed under **CC BY 4.0** with mandatory JRC/ESDAC attribution, plus ESDAC microdata conditions prohibiting landowner re-identification or tracing to private parcels.
- **Assumptions / Unverified Without Download:**
  - The exact count of 2018 LUCAS points that simultaneously have **(a)** complete lab `N, P, K, pH, OC`, **(b)** a clear, unoccluded bare-soil (`F4`/`FXX`) close-up cover photo with minimal residue/shadow, and **(c)** no moisture metadata gap (note: LUCAS Topsoil laboratory CSV measures air-dried soil properties and does not match SoilSense AI's in-situ `moisture` sensor feature directly without imputation or feature adjustment) **cannot be verified without completing ESDAC registration and inspecting the archive**.

### 3.3 Verdict on LUCAS 2018
- **Can LUCAS support hybrid training?** **Partially, as a European-only proof-of-concept** if and only if the user completes the official ESDAC Request Form, filters strictly to 2018 bare-soil (`F4`/`FXX`) `POINT_ID`s, and documents that `moisture` is unavailable or substituted.
- **Can LUCAS validate SoilSense AI for India?** **No.** EU/UK soils, climate, and laboratory extraction methods differ from Indian Soil Health Card standards (`kg/ha` alkaline KMnO4-N, Olsen/Bray-P, NH4OAc-K).

---

## 4. Detailed Assessment of Alternative Datasets

1. **Zenodo `10.5281/zenodo.22485202` (PLOS ONE — Maqsood et al.):**
   - Contains `50` soil samples with lab NPK concentrations and Low/Medium/High labels, **but** the RGB images were captured of **laboratory chemical soil extracts** inside a black-box prototype. Training `EfficientNet-B0` on liquid extract colors would be scientifically invalid for smartphone photos of physical soil. **Rejected.**
2. **SoilClass (Mendeley) & Kaggle Indian Soil Image Datasets:**
   - Provide RGB soil photographs (`552` images in SoilClass; various Indian soil-type folders on Kaggle) suitable only for visual soil-type classification, with **zero** paired laboratory NPK measurements. **Rejected.**
3. **Mendeley Pune Soil Macro Nutrient Dataset & AgriNet (SoilWise):**
   - Provide genuine Indian laboratory NPK/pH/OC tabular records, with **zero** paired soil images. **Rejected for hybrid fusion** (already useful only for tabular models).
4. **Spectroscopy / Hyperspectral / Remote-Sensing / Leaf Datasets:**
   - `10.17632/ny6ks93bnp.1` (DRIFTS/ATR-FTIR), `10.17632/dkv9y73wwv.1` (imaging spectroscopy), Mendeley Phosphorus hyperspectral cubes, `10.5281/zenodo.16889567` (250 m Ukraine satellite GeoTIFFs), and Figshare/Zenodo leaf/UAV crop datasets all fail modality requirements (non-RGB or non-soil). **Rejected.**

---

## 5. Recommended Experiment Design (For Verified Paired Data)

Once **either** (A) `>= 50` laboratory-verified Indian paired samples are collected under Phase B, **or** (B) the user manually obtains ESDAC approval for a European-only LUCAS 2018 bare-soil proof-of-concept, the following strictly controlled 3-arm ablation experiment must be run:

### 5.1 Three Experimental Arms
- **Experiment A (Image-Only Baseline):** `EfficientNet-B0` visual backbone trained/evaluated solely on RGB soil photographs (`224×224`).
- **Experiment B (Structured Lab-Data-Only Baseline):** Tabular MLP / XGBoost trained/evaluated solely on the 6 standardized laboratory features (`nitrogen`, `phosphorus`, `potassium`, `ph`, `organic_matter`, `moisture` — or 5 features if `moisture` is absent in an external dataset).
- **Experiment C (Hybrid Fusion Model):** `HybridSoilFusionNet` combining `EfficientNet-B0` image embeddings + standardized tabular features.

### 5.2 Evaluation Metrics, Splitting, and Leakage Prevention
- **Metrics:** Macro-F1, Balanced Accuracy, Overall Accuracy, Per-Class Precision/Recall, and ROC-AUC (one-vs-rest) reported across stratified/grouped folds.
- **Data Splitting Strategy:**
  - **Indian Collection:** `GroupShuffleSplit` / `StratifiedGroupKFold` grouped by **`field_id`** so images from the same farm/field never appear in both train and test sets.
  - **LUCAS 2018 (if approved):** Grouped by **`POINT_ID`** and spatial tile/region (`NUTS_2` or spatial block) to prevent spatial autocorrelation leakage.
- **Leakage Prevention:**
  - Fit `StandardScaler` (tabular) and image normalization **strictly on the training fold** (`fit_transform` on train, `transform` on validation/test).
  - Never mix augmented/cropped copies of the same sample across splits.
  - **Strict Domain Separation:** European (LUCAS) proof-of-concept results must be reported in a separate section and **never merged** with Indian field validation metrics.

