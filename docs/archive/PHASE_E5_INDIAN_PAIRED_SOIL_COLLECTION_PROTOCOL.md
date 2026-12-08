# Phase E5 — Indian Paired Soil Dataset Collection Protocol

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Reference Template (Unmodified):** [`data/templates/paired_soil_collection_template.csv`](data/templates/paired_soil_collection_template.csv)  
**Reference Guide (Unmodified):** [`docs/archive/INDIAN_SOIL_SAMPLE_COLLECTION_GUIDE.md`](docs/archive/INDIAN_SOIL_SAMPLE_COLLECTION_GUIDE.md)  
**Mode:** Planning & read-only inspection only (no farmer contact, no DB/template/model edits, no commits/pushes).

---

## 1. End-to-End Collection Workflow

1. **Site Selection & Consent:** Select homogeneous field units across diverse farms, districts, and soil classes; obtain signed anonymized farmer consent (`consent_id`) before any sampling.
2. **Pre-Sampling Tagging:** Assign a unique sequential `sample_id` (`SAMPLE_0001`), anonymized `farm_id` / `field_id`, and physical bag tag `collection_linkage_id` (`BAG_<STATE>_<DIST>_0001`).
3. **In-Situ Raw-Soil Photography:** Clear surface litter/stones, capture the primary raw-soil photograph **immediately before** bagging (or on a clean neutral composite tray pre-quartering), recording camera/lighting/reference metadata.
4. **Composite Sampling & Quartering (TNAU / ICAR):** Collect `10–15` zig-zag spot cores at standardized `0–15 cm` (`sample_depth_cm = 15.0`) into a clean bucket, mix, quarter down to `500 g – 1 kg`, and seal with inner/outer waterproof `collection_linkage_id` labels.
5. **Laboratory Analysis & Evidence Archival:** Submit tagged bags to an accredited Soil Testing Laboratory; archive the signed/stamped lab report PDF/scan (`lab_report_id`, `lab_evidence_ref`).
6. **Ingestion & QA Gate:** Join lab records to images strictly via `sample_id` + `collection_linkage_id`, run SHA-256/dHash deduplication, validate units/methods, and mark `verification_status = "laboratory_verified"` only after independent `evidence_review_status = "APPROVED"`.

---

## 2. Standard Sample Schema

### 2.1 Image Information
- `sample_id` (unique primary key, e.g. `SAMPLE_0001`), `image_filename` (`sample_0001.jpg`), `image_sha256`
- `photo_capture_stage` (`pre_bagging_in_situ` | `composite_tray_pre_quartering` | `core_exposed_face`)
- `collection_date` (`YYYY-MM-DD`), `camera_device` (make/model), `lighting_condition` (`diffuse_daylight` | `shaded` | `neutral_led`)
- `color_card_present` (`bool`), `scale_ref_present` (`bool`), `sample_prep_notes` (raw undisturbed vs. shade-dried/clod-broken; **never** chemically extracted)

### 2.2 Laboratory Information
- `nitrogen`, `nitrogen_unit` (`kg/ha` or `mg/kg`), `n_method`
- `phosphorus`, `phosphorus_unit` (`kg/ha` or `mg/kg`), `p_method`
- `potassium`, `potassium_unit` (`kg/ha` or `mg/kg`), `k_method`
- `ph`, `ph_method`, `organic_carbon_pct`, `organic_matter`, `oc_method`
- `moisture`, `moisture_method`, `bulk_density`, `bulk_density_unit`, `soil_texture`
- `lab_report_id`, `lab_evidence_ref`, `laboratory_name`

### 2.3 Location & Agronomic Context
- `farm_id` (anonymized), `field_id` (anonymized)
- `village`, `district`, `state` (standardized names)
- `latitude`, `longitude` (WGS84, recorded only with explicit farmer consent; rounded/fuzzed for public release)
- `collection_date`, `sample_depth_cm` (default `15.0`), `crop_type`, `crop_stage`

### 2.4 Verification & Integrity
- `collection_linkage_id` (physical bag tag tying photo to lab sample)
- `verification_status` (`laboratory_verified` | `pending_lab` | `rejected`)
- `evidence_review_status` (`APPROVED` | `PENDING_EVIDENCE_REVIEW` | `REJECTED`), `evidence_reviewer`, `evidence_review_date`
- `missing_value_status` (`complete` | `partial`), `duplicate_check_status` (`unique_sha256_dhash` | `flagged_duplicate`)

---

## 3. Standard Raw-Soil Image Capture SOP

- **Raw Soil Only (Not Extracts):** Photograph **physical raw soil** (never filtered liquid chemical extracts, dyed soil, or artificially wetted samples).
- **Camera Distance & Angle:** Top-down perpendicular (`90°` to surface) at `25–35 cm` distance so soil fills the primary frame (`>= 640×640` px minimum; native JPEG/PNG).
- **Lighting & Background:** Diffuse natural daylight (overcast or shaded) or uniform neutral LED; **no** harsh direct sun shadows, camera flash, or colored indoor bulbs. For tray shots, use a matte neutral-gray background.
- **Colour & Scale Reference:** Place a small neutral-gray/color-checker card and metric ruler edge at one corner when capturing the reference frame (or capture 1 clean soil-only frame + 1 card-included frame linked to the same `sample_id`).
- **No Filters / Enhancement:** Disable HDR beauty/AI scene-optimizer filters; preserve native EXIF where permitted.
- **Multiple Angles Without Duplicate Samples:** If multiple angles are captured for one physical sample, store them under **one `sample_id`** (e.g., `sample_0001_a.jpg`, `sample_0001_b.jpg`) and keep them strictly in the same CV fold — never treat multiple photos of one bag as independent samples.

---

## 4. Laboratory Measurement SOP

Do **not** assume different laboratories use interchangeable methods or units. Every record must explicitly record both value, unit, and analytical method:
- **Available Nitrogen (`N`):** Alkaline Permanganate method (*Subbiah & Asija, 1956*), reported in `kg/ha` (or `mg/kg`).
- **Available Phosphorus (`P`):** **Olsen's method** (`0.5 M NaHCO3`, pH `8.5`) for neutral/alkaline soils, or **Bray's No. 1** (`0.03 M NH4F + 0.025 M HCl`) for acidic soils (`pH < 6.5`); never mix Olsen and Bray values without method indicator.
- **Available Potassium (`K`):** Neutral `1N NH4OAc` (pH `7.0`) extraction with Flame Photometer (`kg/ha` or `mg/kg`).
- **Soil `pH`:** `1:2` or `1:2.5` soil-to-water suspension (`pH_method` recorded explicitly).
- **Organic Carbon / Matter:** Walkley-Black wet oxidation (`organic_carbon_pct`; if `organic_matter` is derived via Van Bemmelen `1.724`, store `organic_carbon_pct` directly and note derivation).
- **Moisture (`%`):** Gravimetric oven-dry method (`105 °C` to constant weight) or calibrated field probe (record `moisture_method`).
- **Missing Values & QC:** Preserve unmeasured parameters as `NULL` / empty (**never fabricate**). Include `5–10%` blind lab duplicate splits (`QC_DUP_*`) to measure inter-assay repeatability.

---

## 5. Collection Targets & Stratified Diversity

- **Minimum Pilot Gate:** **`60`** `laboratory_verified` pairs across **`>= 10` distinct fields** (clears `MINIMUM_PAIRED_SAMPLES = 50` with holdout margin).
- **Recommended Benchmark Target:** **`150–300`** `laboratory_verified` pairs across **`>= 20` distinct fields** and **`>= 10–15` distinct farms**.
- **Balanced Coverage:** Cap samples per single field (e.g., `<= 5–10` spatially distinct units/field) to avoid near-duplicate dominance, and target representation across major Indian soil classes (`alluvial`, `black`, `red`, `laterite`, `clay`, `sandy`) and multiple crops/seasons.

---

## 6. Data Governance, Consent & Privacy

- **Informed Consent:** Written/digital farmer consent (`consent_id`) covering soil photography, anonymized location use, and academic/research modeling.
- **Anonymization & PII Removal:** Never store farmer names, phone numbers, or survey/khasra numbers in the ML dataset; use anonymized `farm_id` and `field_id`, and round/obfuscate public coordinates to district/block precision if published.
- **Licensing:** Specify explicit open research license (e.g., `CC BY 4.0` or `CC BY-NC 4.0`) in dataset metadata.
- **Storage, Retention & Deletion:** Store raw reports and consent forms separately from ML images; back up encrypted archives; honor farmer deletion requests by purging matching `sample_id` rows and images.

---

## 7. Leakage-Safe Experimental Design

- **Grouping Key:** Group all splits strictly by **`farm_id`** (fallback `field_id`), ensuring all samples and multi-angle photos from one farm stay in the same split.
- **Validation Strategy:**
  - `5`-fold **`StratifiedGroupKFold`** grouped by `farm_id` (plus `0` MD5/dHash image overlap).
  - When `>= 20` farms are available, reserve **`20%` of farms** (`>= 4` farms) as a locked final holdout test set, using 4-fold `StratifiedGroupKFold` on the remaining `80%` for model selection.
- **Minimum Class Counts & Rare-Class Handling:**
  - Target `>= 20–30` samples per nutrient class (`Low`, `Medium`, `High`) across `>= 5` distinct farms.
  - If rare classes persist (`< 5` samples in a fold), report **Balanced Accuracy**, **Macro-F1**, and exact per-fold support honestly; use training-fold-only `class_weight="balanced"` — **never** fabricate synthetic pairs or oversample across folds.

---

## 8. Recommended Improvements to `paired_soil_collection_template.csv` (Not Edited)

1. Add `farm_id`, `village`, `district`, `state`, `crop_type`, and `crop_stage`.
2. Add image-capture metadata: `camera_device`, `lighting_condition`, `color_card_present`, `scale_ref_present`, `image_sha256`, `duplicate_check_status`.
3. Split `testing_method` into `n_method`, `p_method`, `k_method`, `ph_method`, `oc_method`, `moisture_method`, plus `organic_carbon_pct` and `missing_value_status`.
4. Add `consent_id` and `consent_status` for governance traceability.

---

## 9. Collection Budget Categories (No Invented Prices)

1. **Field Sampling Supplies:** Soil augers, buckets, quartering tarps, waterproof sample bags/tags, neutral-gray/color-checker cards, metric scales.
2. **Field Travel & Coordination:** Farmer outreach, consent documentation, multi-district field visits.
3. **Accredited Laboratory Assays:** N, P, K, pH, OC, moisture, bulk density, and `5–10%` blind QC duplicate assays.
4. **Data Curation & QA:** Lab report digitization, `evidence_review_status` verification, and encrypted backup storage.

---

## 10. Prioritized Next Steps

1. Review and approve the recommended column additions for a `v2` collection template.
2. Pilot the SOP on `2–3` accessible fields (`~10–15` samples) to verify turnaround time, bag-to-photo linkage, and lab report formatting.
3. Scale to the `60`-sample pilot gate across `>= 10` fields before unlocking `HybridSoilFusionNet` training.

