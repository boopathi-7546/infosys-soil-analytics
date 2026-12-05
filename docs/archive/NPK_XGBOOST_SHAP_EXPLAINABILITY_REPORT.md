# Experimental XGBoost NPK Deficiency — SHAP Explainability Report

## 1. Scope & Separation from Rule-Based & Fertility Models
- **Models Explained:** `models/npk_deficiency_xgboost/{n,p,k}_model.joblib` (`model_version: npk_deficiency_xgb_v1.0_otsp`).
- **Explainer:** `shap.TreeExplainer` over the preprocessed feature matrix (`num__` + `cat__` from training-only `ColumnTransformer`).
- **Output Scale:** Multiclass **log-odds (margin)** contributions relative to each class's `expected_value` (`base_value`), **not** probability percentages and **not** causal effects.
- **Strict Separation:** Rule-based NPK diagnosis (`POST /api/ml/predict-nutrient-deficiency`) and the Rice fertility XGBoost model (`POST /api/ml/predict-nutrient-fertility`) remain completely separate.

## 2. Numerical Additivity Verification (Held-Out OTSP Test Set, `n = 302`)

| Nutrient | Held-Out Samples | Max Reconstruction Error `|margin - (base + sum(SHAP))|` | Status |
|---|---:|---:|---|
| **N** | 302 | `2.38e-06` | Verified (`< 1e-4`) |
| **P** | 302 | `1.91e-06` | Verified (`< 1e-4`) |
| **K** | 302 | `2.38e-06` | Verified (`< 1e-4`) |

## 3.N — N Deficiency Classifier SHAP Breakdown

**Global Top Features (Mean `|SHAP|` across Low, Medium, High classes):**

| Rank | Feature | Mean `|SHAP|` (log-odds) |
|---:|---|---:|
| 1 | `TOC` | `1.6162` |
| 2 | `CEC` | `0.3142` |
| 3 | `BD` | `0.2169` |
| 4 | `Silt` | `0.1809` |
| 5 | `Sand` | `0.1250` |
| 6 | `Potassium` | `0.1054` |
| 7 | `OlsenP` | `0.0884` |
| 8 | `pH_water` | `0.0881` |

**Class-Specific Top Features:**
- **Low:** `TOC` (1.8726), `CEC` (0.4398), `Silt` (0.2285), `BD` (0.1644), `Potassium` (0.1275)
- **Medium:** `TOC` (0.9515), `Sand` (0.1334), `BD` (0.1175), `CEC` (0.1065), `Potassium` (0.0987)
- **High:** `TOC` (2.0245), `CEC` (0.3963), `BD` (0.3687), `Silt` (0.2480), `Sand` (0.1639)
- **Example Local Explanation (Test Sample #0):** Predicted `Medium` (prob=0.912, base_margin=0.1337) -> `TOC` (+1.1646), `Sand` (+0.1810), `CEC` (-0.0982), `Potassium` (+0.0952), `OlsenP` (+0.0896)

## 3.P — P Deficiency Classifier SHAP Breakdown

**Global Top Features (Mean `|SHAP|` across Low, Medium, High classes):**

| Rank | Feature | Mean `|SHAP|` (log-odds) |
|---:|---|---:|
| 1 | `Potassium` | `0.5294` |
| 2 | `Clay` | `0.1481` |
| 3 | `crop_clean_Pasture` | `0.1466` |
| 4 | `BD` | `0.1206` |
| 5 | `pH_water` | `0.1023` |
| 6 | `Nitrogen` | `0.0965` |
| 7 | `TOC` | `0.0867` |
| 8 | `Sand` | `0.0847` |

**Class-Specific Top Features:**
- **Low:** `Potassium` (0.6349), `crop_clean_Pasture` (0.2799), `Clay` (0.1988), `BD` (0.1581), `pH_water` (0.1207)
- **Medium:** `Potassium` (0.1751), `BD` (0.1288), `TOC` (0.0996), `crop_clean_Pasture` (0.0958), `Nitrogen` (0.0776)
- **High:** `Potassium` (0.7781), `Clay` (0.2008), `Nitrogen` (0.1274), `pH_water` (0.1217), `Sand` (0.1206)
- **Example Local Explanation (Test Sample #0):** Predicted `Medium` (prob=0.675, base_margin=0.0507) -> `TOC` (+0.1516), `Clay` (+0.1110), `pH_water` (+0.1094), `Silt` (+0.1004), `BD` (+0.0967)

## 3.K — K Deficiency Classifier SHAP Breakdown

**Global Top Features (Mean `|SHAP|` across Low, Medium, High classes):**

| Rank | Feature | Mean `|SHAP|` (log-odds) |
|---:|---|---:|
| 1 | `OlsenP` | `0.5953` |
| 2 | `Clay` | `0.5362` |
| 3 | `Silt` | `0.1443` |
| 4 | `crop_clean_Forage` | `0.1310` |
| 5 | `Sand` | `0.1214` |
| 6 | `pH_water` | `0.1082` |
| 7 | `BD` | `0.1054` |
| 8 | `CEC` | `0.0948` |

**Class-Specific Top Features:**
- **Low:** `Clay` (0.8973), `OlsenP` (0.7193), `Sand` (0.1845), `crop_clean_Forage` (0.1520), `Silt` (0.1390)
- **Medium:** `OlsenP` (0.2238), `Silt` (0.1423), `Clay` (0.1352), `BD` (0.0952), `CEC` (0.0901)
- **High:** `OlsenP` (0.8429), `Clay` (0.5763), `crop_clean_Forage` (0.2209), `Silt` (0.1516), `pH_water` (0.1142)
- **Example Local Explanation (Test Sample #0):** Predicted `Medium` (prob=0.347, base_margin=0.1074) -> `pH_water` (-0.2873), `Nitrogen` (+0.1194), `Clay` (-0.0962), `Silt` (+0.0686), `BD` (-0.0635)

## 4. Limitations
- Trained on Ontario topsoil (`OTSP`, `n = 1,511`); SHAP explanations reflect Ontario soil-chemistry correlations (`TOC`, `CEC`, `Clay`, `pH_water`, co-measured `OlsenP`/`Potassium`).
- Do not interpret SHAP contributions as causal fertilizer prescriptions or apply directly to Indian soils without local multi-state validation.