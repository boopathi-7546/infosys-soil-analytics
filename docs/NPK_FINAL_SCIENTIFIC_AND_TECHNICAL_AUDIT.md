# Final Independent Scientific & Technical Audit: NPK XGBoost Deficiency Classifiers

**Audit Scope:** Verification of dataset provenance, threshold validity, target/group leakage, preprocessing isolation, per-class metrics, baseline comparisons, SHAP consistency, API security/validation, and backward compatibility of the rule-based NPK classifier.  
**Models Audited:** `models/npk_deficiency_xgboost/{n,p,k}_model.joblib`  
**No models were retrained, overwritten, or modified during this audit.**

---

## Executive Maturity Classification

| Scope | Classification | Justification |
|---|---|---|
| **Ontario Topsoil (OTSP) Domain** | **Validated within its dataset** | Beats `DummyClassifier` by `+0.558` (N), `+0.363` (P), and `+0.425` (K) Macro-F1 on a strictly held-out 101-farm (`n = 302`) group-split test set with zero target or farm leakage. |
| **Indian / Global Generalisation** | **Experimental (Not Production-Ready)** | Primary training data is exclusively from Ontario, Canada (`OTSP`). The Indian dataset (`AgriNet`, `n = 257`, Bareilly) has incompatible units (`kg/ha`) and **100% Low Nitrogen**, preventing multi-class Indian N training or cross-regional validation. **Do not claim Indian regional generalisation without independent Indian validation data.** |
| **Fertilizer Dosage Decisions** | **Not Approved** | Models predict nutrient deficiency risk (`Low / Medium / High`) from co-measured properties and must not replace certified laboratory testing or local agronomic recommendations. |

---

## 1. N, P, and K Label Thresholds & Scientific References

All original continuous lab measurements are preserved in `otsp_prepared.csv` and `agrinet_prepared.csv`. Because neither dataset shipped with pre-assigned 3-tier `Low / Medium / High` deficiency labels, thresholds were derived strictly using documented regional standards matching each dataset's laboratory extraction method:

1. **Ontario Topsoil Sampling Project (`OTSP`)**
   - **Phosphorus (`OlsenP`, `ug/g = ppm`, Olsen sodium bicarbonate):**
     - `Low < 10.0 ppm`, `Medium 10.0–20.0 ppm`, `High > 20.0 ppm`
     - *Reference:* **OMAFRA Publication 811** (*Agronomy Guide for Field Crops*) & **Publication 611** (*Soil Fertility Handbook*).
   - **Potassium (`Potassium`, `mg/L = ppm`, NH4OAc ammonium acetate):**
     - `Low < 80.0 ppm`, `Medium 80.0–120.0 ppm`, `High > 120.0 ppm`
     - *Reference:* **OMAFRA Publication 811** & **Publication 611**.
   - **Nitrogen (`Nitrogen`, Total N `%`, LECO CN828 Elemental Analyzer):**
     - `Low < 0.15%`, `Medium 0.15–0.25%`, `High > 0.25%`
     - *Reference:* **Hazelton & Murphy (2016)** (*Interpreting Soil Test Results*) / **Landon (1991)** (*Booker Tropical Soil Manual*) temperate agricultural topsoil Total N ratings.
     - *Note:* Total N (`%`) reflects total organic + mineral N reserves rather than immediately plant-available mineral N (`NO3- / NH4+`), which explains why `TOC` (Total Organic Carbon) is its strongest physical predictor.

2. **AgriNet (`KVK IVRI Bareilly`, India)**
   - **Indian Soil Health Card (`SHC`) thresholds (`kg/ha`):**
     - N: `< 280` Low, `280–560` Medium, `> 560` High -> **257/257 (100.0%) Low** (single-class; unusable for multi-class N training).
     - P: `< 10` Low, `10–25` Medium, `> 25` High -> `125 Low (48.6%)`, `132 Medium (51.4%)`.
     - K: `< 120` Low, `120–280` Medium, `> 280` High -> `100 Low (38.9%)`, `157 Medium (61.1%)`.

---

## 2. Dataset Provenance, License & Measurement Methods

| Dataset | Publisher | Source / DOI | License | Samples | Methods & Units |
|---|---|---|---|---:|---|
| **OTSP** | Ontario Ministry of Agriculture, Food and Agribusiness (OMAFA) | Zenodo `22681515` (`10.5281/zenodo.22681515`) | **CC BY 4.0** | 1,511 (504 farms) | LECO CN828 (`N %`, `TOC %`), Olsen-P (`ppm`), NH4OAc-K (`ppm`), BaCl2 `CEC` (`cmol+/kg`), 1:1 `pH_water`, Sieve & Pipette `Sand/Silt/Clay %` |
| **AgriNet** | ICAR – IVRI KVK Bareilly | Mendeley `10.17632/c7tr9j78td.1` | **CC BY 4.0** | 257 | Indian SHC lab methods (`N, P, K` in `kg/ha`; `OC %`; `EC dS/m`; micronutrients in `ppm`) |

Both datasets are excluded from Git via `.gitignore` (`data/external/`).

---

## 3. Target Leakage & Correlated Proxy-Feature Risks

Programmatic inspection of the saved `.joblib` bundles confirmed:
- **N model features:** `['pH_water', 'TOC', 'OlsenP', 'Potassium', 'CEC', 'BD', 'Sand', 'Silt', 'Clay', 'texture_clean', 'crop_clean']` — **`Nitrogen` and `PMN` are strictly excluded.**
- **P model features:** `['pH_water', 'TOC', 'Nitrogen', 'Potassium', 'CEC', 'BD', 'Sand', 'Silt', 'Clay', 'texture_clean', 'crop_clean']` — **`OlsenP` is strictly excluded.**
- **K model features:** `['pH_water', 'TOC', 'Nitrogen', 'OlsenP', 'CEC', 'BD', 'Sand', 'Silt', 'Clay', 'texture_clean', 'crop_clean']` — **`Potassium` is strictly excluded.**

**Proxy-Feature Risk Assessment:**
- **Nitrogen model (`TOC` mean |SHAP| = `1.6162`):** Total Organic Carbon (`TOC`) and Total Nitrogen (`Nitrogen`) are physically co-coupled in soil organic matter (typically C:N ≈ 10:1–12:1 in temperate topsoils). While `TOC` is a legitimate independent laboratory measurement (LECO Total C minus Inorganic C) and not derived from `Nitrogen`, it acts as a strong biogeochemical proxy for Total N. Consequently, if a user omits `organic_carbon` / `organic_matter` at inference time, N prediction accuracy will drop toward the median-imputed baseline.
- **P and K models:** `Potassium` (`0.5294`) and `OlsenP` (`0.5953`) respectively appear as top co-measured predictors alongside `Clay` (`0.1481` / `0.5362`) and `pH_water`, reflecting management co-application (fertilized fields tend to have higher both P and K) and soil mineralogy.

---

## 4. Group-Aware Train/Test Separation by `SURVEY_ID`

Verified programmatically on `otsp_prepared.csv`:
- **Split Method:** `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` grouped by `SURVEY_ID`.
- **N model:** `1,209` train (`403` farms) / `302` test (`101` farms) — **Farm overlap: `0`**.
- **P model:** `1,206` train (`403` farms) / `302` test (`101` farms) — **Farm overlap: `0`** (3 NaN `OlsenP` rows dropped).
- **K model:** `1,209` train (`403` farms) / `302` test (`101` farms) — **Farm overlap: `0`**.

---

## 5. Training-Only Preprocessing & Feature Encoding

Verified in `ml/train_npk_deficiency_xgboost.py`:
- `ColumnTransformer` (`SimpleImputer(strategy="median")` for numeric; `SimpleImputer("constant", "Unknown")` + `OneHotEncoder(handle_unknown="ignore")` for categorical) is fit **strictly** via `prep.fit_transform(X_train)` and applied to the held-out test set via `prep.transform(X_test)`.
- No test-set statistics leak into imputation medians or one-hot vocabularies.

---

## 6. Per-Class Precision, Recall, F1 & Confusion Matrices (OTSP Held-Out Test Set, `n = 302`)

Class order for all confusion matrices: `['Low', 'Medium', 'High']` (rows = true, cols = predicted).

### Nitrogen (`N`)
- **Confusion Matrix:** `[[39, 14, 0], [17, 129, 13], [0, 16, 74]]`
- **Low (`n=53`):** Precision `0.696`, Recall `0.736`, F1 `0.716`
- **Medium (`n=159`):** Precision `0.811`, Recall `0.811`, F1 `0.811`
- **High (`n=90`):** Precision `0.851`, Recall `0.822`, F1 `0.836`

### Phosphorus (`P`)
- **Confusion Matrix:** `[[63, 27, 8], [25, 23, 23], [8, 28, 97]]`
- **Low (`n=98`):** Precision `0.656`, Recall `0.643`, F1 `0.649`
- **Medium (`n=71`):** Precision `0.295`, Recall `0.324`, F1 `0.309` *(weakest class — borderline 10–20 ppm frequently overlaps with Low and High)*
- **High (`n=133`):** Precision `0.758`, Recall `0.729`, F1 `0.743`

### Potassium (`K`)
- **Confusion Matrix:** `[[42, 9, 0], [14, 55, 27], [13, 42, 100]]`
- **Low (`n=51`):** Precision `0.609`, Recall `0.824`, F1 `0.700`
- **Medium (`n=96`):** Precision `0.519`, Recall `0.573`, F1 `0.545`
- **High (`n=155`):** Precision `0.787`, Recall `0.645`, F1 `0.709`

---

## 7. XGBoost vs Random Forest vs DummyClassifier

| Nutrient | Dummy Acc / Macro-F1 | Random Forest Acc / Macro-F1 | XGBoost Acc / Macro-F1 | XGB Train Macro-F1 (Gap) |
|---|---:|---:|---:|---:|
| **N** | 0.5265 / 0.2299 | 0.8046 / 0.7873 | **0.8013 / 0.7877** | 0.9548 (+0.1671) |
| **P** | 0.4404 / 0.2038 | 0.6026 / 0.5722 | **0.6060 / 0.5672** | 0.8762 (+0.3090) |
| **K** | 0.5132 / 0.2261 | 0.6722 / 0.6593 | **0.6523 / 0.6513** | 0.9137 (+0.2624) |

- All three XGBoost models substantially outperform `DummyClassifier` on both Accuracy and Macro-F1.
- Performance is comparable to `RandomForestClassifier` (XGB slightly ahead on N Macro-F1; RF slightly ahead on P/K Macro-F1).
- Noticeable train-test Macro-F1 gap (`+0.167` to `+0.309`) indicates moderate overfitting on P and K despite `max_depth=4` and `reg_lambda=2.0`, confirming the models should remain classified as **experimental / decision-support** rather than production-ready.

---

## 8. SHAP Explanation Correctness & Consistency

- Verified via `shap.TreeExplainer(model)` on `app/services/npk_xgboost.py`:
  - `expected_value[c] + sum(shap_values[c])` reproduces `model.predict(X_t, output_margin=True)[c]` with max absolute difference **`4.77e-07`**, confirming exact mathematical additivity.
  - Per-prediction API responses return the top non-zero SHAP contributors for the **predicted class** (`shap_value` and `impact`).

---

## 9. API Authentication, Validation & Error Handling

Verified in `app/routers/npk_deficiency.py` and `tests/test_npk_deficiency.py`:
- `POST /api/ml/predict-nutrient-deficiency-xgb` requires `Depends(get_current_farmer)` -> unauthenticated requests return **HTTP 401**.
- `NutrientDeficiencyXGBIn` enforces numeric bounds (`ph` `0..14`, `nitrogen_pct` `0..20`, `phosphorus_ppm` `0..2000`, `potassium_ppm` `0..5000`, `sand/silt/clay` `0..100`, etc.) -> invalid inputs return **HTTP 422**.
- Missing model artifacts return **HTTP 503** cleanly rather than crashing.
- No sensitive farmer data or DB writes occur during prediction.

---

## 10. Existing Rule-Based NPK API Compatibility

Verified that `POST /api/ml/predict-nutrient-deficiency` (`app/services/npk_deficiency.py`) remains completely untouched and all 34 existing rule-based unit and endpoint tests pass alongside the 6 new XGBoost/SHAP tests (`173 passed` total across the full suite).

