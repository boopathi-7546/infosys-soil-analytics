# Indian Soil Sample Collection & Paired Dataset Guide (SoilSense AI)

**Purpose:** Collect **co-located, laboratory-verified** RGB soil photographs and soil-test records across Indian farms so `HybridSoilFusionNet` can be trained and evaluated without data leakage or domain mismatch.  
**Target Volume:** Minimum **`50`** `laboratory_verified` paired samples (recommended **`150–300`** samples across **`>= 5` distinct farms/fields**).

---

## 1. Soil Sampling Procedure (TNAU / ICAR Standard)
1. **Timing:** Collect samples during the **fallow period** before sowing/planting (or between crop rows for standing crops).
2. **Homogeneous Units:** Divide the farm into uniform sampling units based on visible soil color, slope, texture, drainage, and crop/fertilizer history.
3. **Avoid Contamination Spots:** Do **not** sample near bunds, dead furrows, wet/marshy patches, manure heaps, irrigation channels, or under trees.
4. **Tools:** Screw auger or tube auger (preferred), or spade/khurpi, plus a clean plastic bucket/tray and clean cloth or polythene sample bags.
5. **Composite Sampling (Zig-Zag Pattern):**
   - Clear surface plant litter and stones.
   - Collect **10 to 15 spot cores** per homogeneous field unit in a **zig-zag pattern**.
   - Mix all cores thoroughly in the clean bucket; remove roots, pebbles, and gravel.
6. **Quartering Reduction:**
   - Spread mixed soil on a clean hard surface, divide into **4 equal quarters**, discard **2 opposite quarters**, and repeat until **`500 g – 1 kg`** remains.

---

## 2. Consistent Sampling Depth
- **Standard Topsoil Depth for SoilSense AI Pairing:** **`0–15 cm`** (`sample_depth_cm = 15.0`) — plough depth recommended by TNAU for cereals, pulses, oilseeds, vegetables, and cotton.
- For deep-rooted crops (`0–30 cm`) or orchards (profile depths), record the exact `sample_depth_cm` in the CSV.

---

## 3. Sample Preparation and Labeling
- Air-dry in shade if overly wet before bagging for the lab (do not oven-dry or heat over fire).
- Place the `500 g – 1 kg` sample in a clean cloth or polythene bag with a waterproof inner and outer label recording:
  - `sample_id` (e.g., `SAMPLE_0001`)
  - `field_id` / Survey Number
  - Farmer Name & Village/District
  - Previous & Upcoming Crop
  - `collection_date` (`YYYY-MM-DD`)

---

## 4. Photograph Capture Procedure
- Capture the smartphone RGB photograph **immediately before** bagging the exact same physical soil core/exposed topsoil spot (or of the thoroughly mixed composite sample on a clean neutral tray before quartering).
- **Never** photograph one field and pair it with a laboratory report from a different field or date.

---

## 5. Lighting and Camera Guidance
- **Lighting:** Diffuse natural daylight (overcast or shaded) or uniform neutral LED lighting. Avoid harsh direct sunlight, deep shadows, flash glare, or tinted indoor bulbs.
- **Framing:** Hold the camera **perpendicular (top-down)** at ~`25–35 cm` above the bare soil surface so soil fills **100% of the frame**. Exclude boots, hands, plastic bags, weeds, or sky.
- **Resolution & Format:** Standard smartphone JPEG/PNG (`>= 640×640` px; `EfficientNet-B0` resizes to `224×224`).
- **Moisture Honesty:** Do not artificially wet or dye soil; record actual field `moisture` (`%`).

---

## 6. Unique Sample ID Generation
- Use zero-padded sequential IDs: `SAMPLE_0001`, `SAMPLE_0002`, ..., `SAMPLE_0150`.
- Each `sample_id` must be **strictly unique** across the entire CSV.

---

## 7. Image and Laboratory Record Matching
- Name each image file to match its `sample_id` (e.g., `SAMPLE_0001` → `sample_0001.jpg`) and store all images in a dedicated directory (e.g., `data/paired_images/`).
- **Filename matching alone is NOT proof of physical correspondence.** Every row must also record:
  - `collection_linkage_id`: the unique physical sample-bag/field tag ID (e.g., `BAG_TN_CBE_0001`) tying the field photograph to the laboratory sample bag.
  - `photo_capture_stage`: `pre_bagging_in_situ`, `composite_tray_pre_quartering`, or `core_exposed_face`.
- Never assign the same `image_filename` or `collection_linkage_id` to two different `sample_id`s.

---

## 8. NPK Laboratory Testing (Standard Indian Methods)
Government and university Soil Testing Laboratories in Tamil Nadu issue **Soil Health Cards (SHC)** using standard analytical procedures:
- **Available Nitrogen (N):** **Subbiah & Asija (1956) Alkaline Permanganate Method** (`0.32% KMnO4` + `2.5% NaOH` distillation & titration).
- **Available Phosphorus (P):**
  - **Olsen's Method** (`0.5 M NaHCO3`, pH `8.5`) for neutral to alkaline soils (common across Tamil Nadu Red & Black soils).
  - **Bray's No. 1 Method** (`0.03 M NH4F + 0.025 M HCl`) for acidic soils.
  - Quantified via Spectrophotometer / Colorimeter.
- **Available Potassium (K):** **Neutral Normal Ammonium Acetate (`1N NH4OAc`, pH `7.0`) Extraction** (Merwin & Peech), quantified via **Flame Photometer**.

---

## 9. Measurement Units and Methods
- **Supported NPK Units:** `kg/ha` (Indian Soil Health Card standard), `mg/kg`, or `ppm`.
- **Consistency Rule:** `nitrogen_unit`, `phosphorus_unit`, and `potassium_unit` must be identical within every row (recommended: `kg/ha` across the entire Indian dataset).
- **Standard Tamil Nadu SHC Fertility Reference Ranges (`kg/ha`):**
  - Available N: Low `< 280`, Medium `280–560`, High `> 560`
  - Available P (`P2O5`): Low `< 11`, Medium `11–22`, High `> 22`
  - Available K (`K2O`): Low `< 120`, Medium `120–280`, High `> 280`
- Always record the exact extraction/analytical method in `testing_method` (e.g., `Alkaline KMnO4 / Olsen P / NH4OAc K`).

---

## 10. Laboratory Verification & Human Evidence-Review Gate
- Set `verification_status = laboratory_verified` **only** after receiving the official laboratory report / Soil Health Card and filling in `laboratory_name`, `testing_method`, `lab_report_id`, and `lab_evidence_ref` (path or document reference to the Soil Health Card / lab PDF).
- `verification_status = laboratory_verified` and non-empty `lab_report_id` / `lab_evidence_ref` **do not** automatically approve a sample for training. Every new record must start with `evidence_review_status = PENDING_EVIDENCE_REVIEW`.
- A human reviewer must inspect the original laboratory report (`lab_evidence_ref`), confirm the NPK values, units, and methods match the CSV, and explicitly set:
  - `evidence_review_status = EVIDENCE_APPROVED` (or `EVIDENCE_REJECTED` if discrepancies exist)
  - `evidence_reviewer` (reviewer name or ID)
  - `evidence_review_date` (`YYYY-MM-DD`)
- Records with `PENDING_EVIDENCE_REVIEW`, `EVIDENCE_REJECTED`, or `EVIDENCE_APPROVED` without `evidence_reviewer` and `evidence_review_date` are **never** eligible for hybrid training.
- Samples awaiting lab results must remain `pending_lab_verification` or `user_entered_unverified`. Misleading status strings (e.g., `verified`, `lab_ok`) are rejected as `INVALID`.

---

## 11. Practical Laboratory Options in Tamil Nadu
1. **Department of Agriculture, Govt. of Tamil Nadu — District Soil Testing Laboratories (STLs)** and **Mobile Soil Testing Laboratories (MSTLs)** operating across Tamil Nadu districts.
2. **Tamil Nadu Agricultural University (TNAU)** laboratories (Coimbatore main campus and regional research stations).
3. **ICAR Krishi Vigyan Kendras (KVKs)** located in Tamil Nadu districts (often assist farmers with Soil Health Card sampling and submission).

---

## 12. TNAU & Government Soil Testing Laboratories (Official References)
- **TNAU Soil Testing Laboratory:** Department of Soil Science and Agricultural Chemistry, **Tamil Nadu Agricultural University (TNAU), Coimbatore – 641003, Tamil Nadu**.
  - Official Agritech Portal: `https://agritech.tnau.ac.in/`
- **Government of Tamil Nadu — Department of Agriculture Soil Testing Laboratories:**
  - Managed under the **Soil Health Card (SHC)** scheme and **AGRISNET Tamil Nadu / Tamil Mannvalam** portals (`https://www.tnagrisnet.tn.gov.in/`, `https://tnagriculture.in/`).
- *Note:* Always verify current sample submission hours, turnaround time, and applicable testing fees directly with your nearest KVK, Assistant Director of Agriculture (ADA) office, or TNAU Soil Science department before shipping samples.

---

## 13. How to Complete `data/templates/paired_soil_collection_template.csv`

| Column | Required | Example | Rule |
|---|---|---|---|
| `sample_id` | Yes | `SAMPLE_0001` | Unique ID across CSV |
| `field_id` | Yes | `1` | Farm/field identifier (used for `GroupShuffleSplit`) |
| `image_filename` | Yes | `sample_0001.jpg` | Must exist in `--images-dir` and match `sample_id` |
| `collection_linkage_id` | Yes | `BAG_TN_CBE_0001` | Unique physical bag/tag ID linking photo to lab sample |
| `photo_capture_stage` | Yes | `pre_bagging_in_situ` | `pre_bagging_in_situ`, `composite_tray_pre_quartering`, or `core_exposed_face` |
| `collection_date` | Yes | `2026-12-01` | `YYYY-MM-DD` |
| `latitude`, `longitude` | Optional | `11.0168`, `76.9558` | Decimal degrees (`[-90,90]`, `[-180,180]`) |
| `nitrogen`, `phosphorus`, `potassium` | Yes | `240.0`, `18.5`, `195.0` | Non-negative finite lab values |
| `nitrogen_unit`, `phosphorus_unit`, `potassium_unit` | Yes | `kg/ha` | Must be `kg/ha`, `mg/kg`, or `ppm` and identical per row |
| `ph` | Yes | `6.6` | `0.0 – 14.0` |
| `organic_matter` | Yes | `2.1` | `0.0 – 100.0` (`%`) |
| `moisture` | Yes | `28.0` | `0.0 – 100.0` (`%`) |
| `soil_texture` | Optional | `clay_loam` | Textural class |
| `sample_depth_cm` | Yes | `15.0` | `0.5 – 200.0` (`cm`) |
| `bulk_density`, `bulk_density_unit` | Optional | `1.32`, `g/cm3` | `g/cm3` or `kg/m3` |
| `testing_method` | Yes | `Alkaline KMnO4 / Olsen P / NH4OAc K` | Exact lab method (must be consistent across training cohort) |
| `verification_status` | Yes | `laboratory_verified` | Only `laboratory_verified` (with evidence) is eligible |
| `lab_report_id` | Yes (for verified) | `TNAU-SHC-2026-0001` | Official lab report / Soil Health Card ID |
| `lab_evidence_ref` | Yes (for verified) | `evidence/lab_reports/TNAU-SHC-2026-0001.pdf` | Path or document reference to lab report |
| `evidence_review_status` | Yes | `PENDING_EVIDENCE_REVIEW` | `PENDING_EVIDENCE_REVIEW`, `EVIDENCE_APPROVED`, or `EVIDENCE_REJECTED` |
| `evidence_reviewer` | Required for `EVIDENCE_APPROVED` | `Dr. A. Kumar` | Human reviewer who inspected the original lab report |
| `evidence_review_date` | Required for `EVIDENCE_APPROVED` | `2026-12-03` | `YYYY-MM-DD` date of human evidence inspection |
| `target_label` | Yes | `Medium` | Verified ground-truth class (`Low` / `Medium` / `High` or soil class) |
| `laboratory_name` | Yes | `TNAU Soil Testing Laboratory Coimbatore` | Accredited/govt lab name |
| `data_source` | Yes | `Tamil Nadu Field Collection` | Provenance |

### Running the Validator
```powershell
.\venv\Scripts\python.exe -m ml.validate_paired_soil_dataset --csv data/templates/paired_soil_collection_template.csv --images-dir data/paired_images --output-dir reports/paired_dataset_validation
```

