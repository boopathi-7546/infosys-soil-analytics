# NPK Nutrient Deficiency Classification Report

## 1. Executive Summary

SoilSense AI provides an NPK nutrient deficiency classification endpoint (`POST /api/ml/predict-nutrient-deficiency`) that identifies **Nitrogen (N)**, **Phosphorus (P)**, and **Potassium (K)** deficiencies, low/marginal levels, multiple deficiencies, or adequate nutrient status from structured soil test inputs.

**Important Architectural Decision:**
This endpoint uses a **transparent rule-based classifier** (`model_maturity: "rule_based"`) grounded in documented USDA NRCS, FAO, and ICAR soil-test interpretation thresholds rather than a trained XGBoost model. No machine learning model was trained for NPK deficiency because an audit of all structured soil datasets in the project confirmed that **none contain genuine, scientifically validated NPK deficiency labels**. In accordance with project integrity rules, deficiency labels were not fabricated or synthetically generated.

---

## 2. Structured Dataset Audit Findings

All structured datasets in `data/external/` were audited prior to implementation:

1. **`data/external/rice_npk_fertility/Machine_Learning_Training_Data_Rice.csv`** (Zenodo `10.5281/zenodo.15307297`, CC BY 4.0, 2,000 rows)
   - Columns: `Nitrogen`, `Phosphorus`, `Potassium`, `Fertility` (integer classes `0–3`).
   - Finding: All 4 `Fertility` classes have nearly identical NPK distributions (mean N ≈ 57.8, P ≈ 35.2, K ≈ 29.8), and 15 identical `(N, P, K)` triples appear with conflicting target labels. The existing `nutrient_classifier` trained on this dataset achieves only 26.25% accuracy (below the 34.75% majority-class baseline).
   - Conclusion: Labels are uninformative for nutrient deficiency classification and cannot be used to train a reliable XGBoost deficiency model.

2. **`data/external/soilhealthdb_v2/SoilHealthDB_V2.csv`** (Zenodo `10.5281/zenodo.17565204`, CC BY 4.0, 5,907 rows)
   - Columns: Control vs. treatment pairs (`OC_C`/`OC_T`, `N_C`/`N_T`, `P_C`/`P_T`, `K_C`/`K_T`).
   - Finding: Measures management treatment response relative to a control plot, not soil nutrient deficiency status. Used for degradation trend/forecasting experiments only.

3. **Conclusion:**
   - **Genuine deficiency labels available:** None.
   - **Existing `POST /api/ml/predict-nutrient-fertility` endpoint:** Preserved unchanged (`model_maturity: "experimental"`).
   - **New `POST /api/ml/predict-nutrient-deficiency` endpoint:** Implemented as a deterministic, auditable rule-based baseline (`model_maturity: "rule_based"`).

---

## 3. Scientific Thresholds & Citations

All nutrient thresholds are in **mg/kg of dry soil** (Olsen-P equivalent for phosphorus; exchangeable K for potassium; available/mineral N for nitrogen).

### General Thresholds (Default)

| Nutrient | Deficient (`< low`) | Low (`low .. < medium`) | Adequate (`>= medium`) | Sources |
|---|---:|---:|---:|---|
| **Nitrogen (N)** | `< 20.0 mg/kg` | `20.0 – < 40.0 mg/kg` | `>= 40.0 mg/kg` | USDA NRCS Soil Test Interpretation Guide (2011); FAO Plant Nutrition for Food Security Bulletin 16, Table 5.2 |
| **Phosphorus (P)** | `< 10.0 mg/kg` | `10.0 – < 20.0 mg/kg` | `>= 20.0 mg/kg` | Havlin et al., *Soil Fertility and Fertilizers*, 8th Ed. (2014), Table 7-1; FAO Bulletin 16, Table 5.4 |
| **Potassium (K)** | `< 100.0 mg/kg` | `100.0 – < 150.0 mg/kg` | `>= 150.0 mg/kg` | ICAR Soil Fertility Handbook, 3rd Ed. (2011), Table 3; Havlin et al., 8th Ed., Table 8-1 |

### Crop-Specific Threshold Overrides (`mg/kg`)

Supported `crop_type` values (`rice`, `wheat`, `maize`, `cotton`, `sugarcane`, `soybean`):
- **Rice:** N (`20 / 40`), P (`7.5 / 15`), K (`80 / 120`)
- **Wheat:** N (`25 / 50`), P (`10 / 20`), K (`100 / 150`)
- **Maize:** N (`30 / 60`), P (`12 / 25`), K (`110 / 165`)
- **Cotton:** N (`20 / 40`), P (`10 / 20`), K (`120 / 180`)
- **Sugarcane:** N (`30 / 60`), P (`10 / 20`), K (`150 / 220`)
- **Soybean:** N (`15 / 30`, lower due to rhizobial N fixation), P (`10 / 20`), K (`100 / 150`)

Unrecognised `crop_type` values automatically fall back to the General Thresholds.

### Auxiliary Soil Parameters
- **Soil pH:** Generates availability notes for very acidic (`< 5.5`), mildly acidic (`5.5–6.0`), optimal (`6.0–7.5`), alkaline (`7.5–8.5`), and strongly alkaline (`>= 8.5`) soils.
- **Organic Matter (`%`):** Flags very low (`< 1.0%`) or low (`1.0–2.0%`) organic matter in the overall assessment.

---

## 4. API Reference

### `POST /api/ml/predict-nutrient-deficiency`

- **Authentication:** Required (`Authorization: Bearer <JWT>`)
- **Implementation:** `app/routers/npk_deficiency.py` → `app/services/npk_deficiency.py`

#### Example Request
```json
{
  "nitrogen": 12.0,
  "phosphorus": 8.0,
  "potassium": 180.0,
  "ph": 5.2,
  "organic_matter": 0.9,
  "crop_type": "maize"
}
```

#### Example Response
```json
{
  "deficiencies": ["N_DEFICIENT", "P_DEFICIENT"],
  "nutrient_details": [
    {
      "nutrient": "Nitrogen (N)",
      "status": "DEFICIENT",
      "value": 12.0,
      "threshold_low": 30.0,
      "threshold_medium": 60.0,
      "unit": "mg/kg",
      "explanation": "Nitrogen (N) = 12.0 mg/kg is below the deficiency threshold of 30.0 mg/kg. Fertiliser application is likely required.",
      "citation": "USDA NRCS Soil Test Interpretation Guide (2011); FAO Plant Nutrition for Food Security Bulletin 16, Table 5.2 (adjusted for maize)"
    }
  ],
  "ph_note": "Very acidic soil (pH < 5.5): P, K, Ca, and Mg availability sharply reduced; Al and Mn toxicity likely. Lime application recommended. (FAO Bulletin 16, Ch. 4)",
  "overall_assessment": "Multiple nutrient deficiencies detected (2 nutrients below critical threshold). Comprehensive soil amendment is recommended. Organic matter (0.90%) is very low (<1%). Adding compost or green manure will improve nutrient retention and microbial activity.",
  "model_maturity": "rule_based",
  "disclaimer": "This assessment uses rule-based thresholds from USDA, FAO, and ICAR references. It is NOT a substitute for a certified laboratory soil test or agronomist consultation...",
  "feature_importance": ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"]
}
```

---

## 5. Limitations & Future Work

1. **Units Dependency:** Inputs must be in `mg/kg` (Olsen-P equivalent for P, exchangeable K for K). Supplying values in `kg/ha` or Bray-P without conversion will produce inaccurate classifications.
2. **Not a Laboratory Replacement:** Rule-based thresholds provide general agronomic guidance only and cannot account for soil texture, cation exchange capacity (CEC), moisture regime, or local cultivar requirements.
3. **Future ML Path:** Once genuine, lab-verified soil test records with confirmed deficiency diagnoses are collected, an XGBoost classifier with SHAP explanations can be trained and validated on real data.
