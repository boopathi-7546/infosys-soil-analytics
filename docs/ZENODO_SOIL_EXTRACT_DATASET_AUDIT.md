# Zenodo Soil-Extract Dataset Audit (`10.5281/zenodo.22485202`)

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Metadata & Literature Audit Complete — **Archive NOT downloaded (`133.5 MB` pending user approval); no model training; no PostgreSQL or production changes.**

---

## 1. Official Zenodo Record, Files, and Licence

Verified directly via the official Zenodo REST API (`https://zenodo.org/api/records/22485202`):

| Field | Verified Value |
|---|---|
| **Title** | *Controlled Soil-Extract Image Dataset and Code for NPK_Classification* |
| **Zenodo DOI** | `10.5281/zenodo.22485202` (`https://zenodo.org/records/22485202`) |
| **Creator** | Maqsood, Umair (Taylor's University) |
| **Publication Date** | `2026-09-06` |
| **Access Right** | `open` (no registration gate) |
| **Licence** | **Creative Commons Attribution 4.0 International (`cc-by-4.0`)** |
| **Associated Paper** | Maqsood et al. (2026), *"Controlled image-based prediction of soil nutrient concentrations (NPK) using machine and deep learning"*, *PLOS ONE* (`10.1371/journal.pone.0360517`, published Oct 27, 2026) |
| **Archive File** | `PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results.zip` |
| **File Size** | **`133,531,681` bytes (~`133.5 MB` / `127.35 MiB`)** |
| **Checksum** | `md5:c3837f1bfa07b3756f375d16971f087a` |

---

## 2. Downloadability & Current Inspection Boundary

- **Can the 50 soil-extract images and lab NPK measurements be downloaded?**  
  **Yes.** The archive is `open` under `cc-by-4.0` and directly downloadable from Zenodo without bypassing any registration or access control.
- **Why it has not been downloaded yet:**  
  The single ZIP archive is **`133.5 MB`**. Per project rules, large archives are not downloaded without first reporting their size and obtaining explicit user approval.
- **Verified vs. Unverified Details:**  
  - **Verified** from Zenodo API + *PLOS ONE* article: `50` independent physical soil samples, `50` original controlled soil-extract images, sample-level lab NPK measurements, `Low`/`Medium`/`High` nutrient-status labels for N, P, K, extracted color/texture features, and leakage-controlled `5` outer / `3` inner physical-sample cross-validation fold assignments.
  - **Not yet verified (inside the 133.5 MB ZIP):** Exact internal `README` text, exact CSV column names, exact sample IDs (`S1..S50` or similar), exact image filenames, exact numeric units per column, and whether `pH`, `organic_matter`, or `moisture` are recorded.

---

## 3. NPK Units, Laboratory Methods, and Labels

From the *PLOS ONE* study (*Maqsood et al., 2026*):
- **Sample Preparation & Extraction:** `~10 g` soil sub-samples (oven-dried, `2 mm` sieved) collected at `0–15 cm` and `15–30 cm` depths were chemically extracted using extracting solutions (AB-DTPA / sodium bicarbonate / potassium chloride / calcium chloride), shaken, and filtered.
- **Image Acquisition:** Liquid soil extracts were photographed inside a **custom black-box prototype** illuminated by a standardized `12 W` white LED bulb using a fixed mobile mount.
- **Measurements & Labels:** Reference laboratory N, P, K measurements (`mg/kg` / `ppm` concentration basis in the study) were discretized into ordinal classes (`Low`, `Medium`, `High`) for each macronutrient, with notable class imbalance (e.g., skewed toward `Low` Phosphorus and very few `Low` Nitrogen samples).

---

## 4. Soil-Extract Images vs. Raw-Soil Photographs

| Dimension | Zenodo `22485202` (Soil Extracts) | SoilSense AI Target (Raw Soil Photos) |
|---|---|---|
| **Visual Subject** | Filtered **liquid chemical soil extracts** | **Raw physical topsoil** (aggregates, texture, color, moisture) |
| **Lighting & Setup** | Enclosed black-box with fixed `12 W` white LED | Smartphone field photography under natural/ambient light |
| **Domain Transfer** | **Invalid** — models learn extract solution colorimetry, not bare-soil surface features | Required for `EfficientNet-B0` and Indian farmer field uploads |

---

## 5. Adaptability to Our Paired-Dataset Validation Pipeline

- **Can it be added to the Indian dataset?** **No.** Merging Malaysian/foreign soil-extract images into SoilSense AI's Indian raw-soil dataset would corrupt domain validity and falsify geographic/modality provenance.
- **Can it be adapted to `ml/validate_paired_soil_dataset.py` without falsifying provenance?**
  - **Not directly without a separate external-benchmark profile:** Our Indian validator requires `photo_capture_stage` (`pre_bagging_in_situ`, `composite_tray_pre_quartering`, `core_exposed_face`), which would be **false** for liquid chemical extracts. It also checks 6 tabular features (`nitrogen`, `phosphorus`, `potassium`, `ph`, `organic_matter`, `moisture`) used by `HybridSoilFusionNet`.
  - If adapted for a **separate, isolated benchmark**, it must use a distinct manifest/directory (never `data/paired_images/` or `soildb`), preserve `data_source = "Zenodo 10.5281/zenodo.22485202 (Maqsood et al., 2026)"`, and clearly label the modality as `controlled_soil_extract`.

---

## 6. Licensing & Academic Citation Requirements

Under **CC BY 4.0**, reuse and adaptation (including for research benchmarks) are permitted provided you:
1. Give appropriate credit to **Umair Maqsood et al. (2026)**, *PLOS ONE* (`10.1371/journal.pone.0360517`) and Zenodo (`10.5281/zenodo.22485202`).
2. Provide a link to the CC BY 4.0 licence (`https://creativecommons.org/licenses/by/4.0/`).
3. Indicate if any changes/adaptations were made to the dataset or code.

---

## 7. GO / NO-GO Recommendation

- **For SoilSense AI Production / `HybridSoilFusionNet` Raw-Soil Validation:** **NO-GO.**  
  Liquid soil-extract images cannot validate or train a model intended for smartphone photographs of natural field soil, and the dataset has only `50` samples with class imbalance.
- **For a Separate, Isolated Methodological Benchmark (Extract-Only Proof-of-Concept):** **CONDITIONAL GO (Only if explicitly approved).**  
  If you wish to inspect the exact sample IDs, `README`, CSV columns, and units inside `PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results.zip` (`133.5 MB`), please approve downloading that archive into a separate `data/external_benchmarks/zenodo_22485202/` folder.

