# Indian Soil Sample Collection Protocol (Phase F1)

**Version:** `F1-v1.0`  
**Target Cohort:** `50` initial genuine paired samples → `150–300` preferred paired samples across `>= 15–20` Indian farms  
**Compatible Infrastructure:** `POST /api/soil-samples`, `POST /api/fields/{field_id}/images`, `POST /api/soil-tests/{test_id}/evidence`, `POST /api/soil-tests/{test_id}/evidence/approve`, `ml/export_verified_paired_dataset.py`

---

## A. Sampling Methodology

1. **Farm and Field Identification:**
   - Assign a unique `farm_id` (e.g. `IN-TN-FARM001`) and `field_id` mapped to `Field.id` in SoilSense AI.
   - Record district, state, village, and GPS coordinates (`latitude`, `longitude`) while keeping farmer PII (`full_name`, `email`) out of research exports.
2. **Sampling Location, Date & Soil Depth:**
   - Record ISO-8601 `collection_date` (`YYYY-MM-DD`).
   - Standardize plough-layer sampling depth (`15.0 cm` default; allowed `(0, 300]` cm), recording exact `sample_depth_cm`.
3. **Crop Type & Growth Stage:**
   - Record `crop_type` (e.g. `Paddy`, `Cotton`, `Groundnut`, `Sugarcane`) and `crop_stage` (e.g. `pre_sowing`, `vegetative`, `post_harvest`).
4. **Sample Collection & Composite Sampling Procedure:**
   - Collect `5–8` cores per uniform field management zone in a zig-zag pattern using a clean auger/spade, avoiding bunds, manure heaps, and irrigation channels.
   - Mix thoroughly in a clean plastic bucket/tray, quarter, and retain ~`500 g` in a labeled sample bag with physical tag matching `sample_id` (e.g. `IN-TN-FARM001-SAMPLE001`) and `collection_linkage_id` (e.g. `BAG-TN-FARM001-001`).
5. **Sample Preparation & Laboratory Submission:**
   - Submit the sealed physical bag to an accredited soil testing laboratory (e.g. TNAU / KVK / ICAR / State SHC Lab) with `sample_id` and `collection_linkage_id` recorded on the lab intake slip.
6. **Raw-Soil Image Capture Procedure:**
   - Capture raw-soil photographs **before** any laboratory drying, sieving, or chemical extraction.

---

## B. Image Capture Requirements

- **Allowed Capture Stages (`photo_capture_stage`):**
  - `pre_bagging_in_situ` (exposed field soil surface before bagging)
  - `composite_tray_pre_quartering` (mixed composite soil on clean tray before quartering)
  - `core_exposed_face` (freshly exposed soil core face)
- **Strictly Prohibited:** `liquid_extract` images, edited/filtered images, synthetic/generated images, or stock photos.
- **Metadata & Quality:**
  - Record `lighting_condition` (`natural_daylight`, `overcast`, `shaded`), `camera_device`, `color_card_present` (`true`/`false`), and `scale_ref_present` (`true`/`false`).
  - Preserve original unedited JPEG/PNG files; server computes `image_sha256` and enforces `uq_soil_images_sha256`.

---

## C. Laboratory Measurements

Required and optional fields (preserving original values, units, and analytical methods — never silently converting incompatible methods):

| Parameter | Required? | Allowed Units | Typical Indian SHC / Lab Methods |
|---|---|---|---|
| **Available Nitrogen (N)** | Yes | `kg/ha`, `mg/kg`, `ppm` | Alkaline KMnO₄ (Subbiah & Asija) |
| **Available Phosphorus (P)** | Yes | `kg/ha`, `mg/kg`, `ppm` | Olsen P (neutral/alkaline) / Bray P1 (acidic) |
| **Available Potassium (K)** | Yes | `kg/ha`, `mg/kg`, `ppm` | Neutral Normal NH₄OAc Flame Photometry |
| **Soil pH** | Yes | pH units (`0–14`) | 1:2 or 1:2.5 Soil:Water Suspension |
| **Organic Carbon / Organic Matter** | Recommended (at least one) | `%` | Walkley-Black Wet Oxidation |
| **Electrical Conductivity (EC)** | Optional | `dS/m`, `mS/cm` | 1:2 Soil:Water Extract |
| **Soil Texture** | Optional | `clay`, `clay_loam`, `loam`, `sandy_loam`, `sandy`, etc. | Hydrometer / Feel Method |
| **Moisture** | Yes (in SoilTest) | `%` (`0–100`) | Gravimetric Oven-Dry |
| **Lab Identity & Dates** | Yes | — | `laboratory_name`, `lab_report_id`, `test_date` |

---

## D. Verification Requirements

1. **Unique Sample Identity:** Every physical sample has globally unique `sample_id` and `collection_linkage_id`.
2. **Matching Linkage:** Both `SoilImage` and `SoilTest` must reference the same `soil_sample_id` and `field_id`.
3. **Original Laboratory Evidence:** Upload original PDF/JPEG/PNG lab report via `POST /api/soil-tests/{test_id}/evidence` (`lab_evidence_sha256` computed and stored).
4. **Independent Reviewer Approval:** Only an authorized reviewer (`Farmer.is_reviewer == True`) who did **not** submit the evidence or own the field can approve (`EVIDENCE_APPROVED` + `laboratory_verified`) or reject (`EVIDENCE_REJECTED` with mandatory reason), recorded atomically in `evidence_review_events` with `reviewer_id` and `reviewed_at`.
5. **Unverified Isolation:** Unverified or rejected records must **never** be auto-upgraded or used as laboratory ground truth.

---

## E. Dataset Integrity, Leakage Prevention & Future Hybrid Research Plan

- **Deduplication & Splitting:** Deduplicate on `image_sha256`, `lab_evidence_sha256`, `sample_id`, and `collection_linkage_id`; split strictly by **`farm_id`** (`StratifiedGroupKFold` / `GroupShuffleSplit`) so all images/records of one farm stay in a single split (`train` / `validation` / `test`).
- **Future 3-Way Comparison (on identical verified `sample_id`s & farm-grouped splits):**
  - **Model A (Image-Only):** `EfficientNet-B0` (`models/soil_classifier/best_model.pth` backbone).
  - **Model B (Structured-Only):** `XGBoost` / `RandomForest` / Tabular MLP on non-target structured features.
  - **Model C (Hybrid Fusion):** `HybridSoilFusionNet` (`EfficientNet-B0` embedding + Tabular MLP -> Fusion Head).
- **Metrics:** Accuracy, Macro-F1, Precision, Recall, per-class metrics, confusion matrices, 95% confidence intervals, cross-farm generalization, and nutrient-specific N/P/K performance. Hybrid superiority will **not** be claimed unless held-out evaluation proves it.
- **Explainability:** Retain `TreeExplainer` SHAP for the experimental XGBoost structured-data model; use Grad-CAM (`GET /api/images/{id}/gradcam`) and modality-ablation / permutation analysis separately for image and fusion models.

