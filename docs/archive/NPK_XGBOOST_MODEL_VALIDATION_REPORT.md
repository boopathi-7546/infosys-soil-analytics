# NPK XGBoost Deficiency Model Validation & Explainability Report

## 1. Methodology & Leakage Prevention
- **Primary Dataset:** Ontario Topsoil Sampling Project (`n = 1,511` across `504` farms, CC BY 4.0).
- **Group-Aware Splitting:** `GroupShuffleSplit` (80% train / 20% independent test) grouped by `SURVEY_ID` so samples from the same farm never span train and test sets.
- **Zero Target Leakage:** When predicting `N_status`, both `Nitrogen` and `PMN` are excluded from inputs; when predicting `P_status`, `OlsenP` is excluded; when predicting `K_status`, `Potassium` is excluded.
- **Class Imbalance Handling:** Balanced sample weights (`compute_sample_weight('balanced')`) applied to XGBoost and `class_weight='balanced'` to Random Forest.

## 2. Primary OTSP Results (Held-Out Farm Test Set)

| Nutrient | Train / Test (Farms) | Dummy Acc / Macro-F1 | RF Acc / Macro-F1 | XGBoost Acc / Macro-F1 | Weighted-F1 | Train Macro-F1 (Overfit Gap) |
|---|---|---:|---:|---:|---:|---:|
| **N** | 1209 / 302 (403 / 101) | 0.5265 / 0.2299 | 0.8046 / 0.7873 | **0.8013 / 0.7877** | 0.8019 | 0.9548 (+0.1671) |
| **P** | 1206 / 302 (403 / 101) | 0.4404 / 0.2038 | 0.6026 / 0.5722 | **0.6060 / 0.5672** | 0.6107 | 0.8762 (+0.3090) |
| **K** | 1209 / 302 (403 / 101) | 0.5132 / 0.2261 | 0.6722 / 0.6593 | **0.6523 / 0.6513** | 0.6553 | 0.9137 (+0.2624) |

### N Deficiency Classifier — Detailed Metrics & SHAP
- **Accuracy:** `0.8013` | **Macro Precision:** `0.7861` | **Macro Recall:** `0.7898` | **Macro F1:** `0.7877` | **Weighted F1:** `0.8019`
- **Confusion Matrix (rows=true, cols=pred; order=`['Low', 'Medium', 'High']`):** `[[39, 14, 0], [17, 129, 13], [0, 16, 74]]`
- **Per-Class F1:** Low: 0.716 (support=53), Medium: 0.811 (support=159), High: 0.836 (support=90)
- **Top SHAP Features (mean |SHAP|):** `TOC` (1.6162), `CEC` (0.3142), `BD` (0.2169), `Silt` (0.1809), `Sand` (0.1250), `Potassium` (0.1054)

### P Deficiency Classifier — Detailed Metrics & SHAP
- **Accuracy:** `0.6060` | **Macro Precision:** `0.5696` | **Macro Recall:** `0.5654` | **Macro F1:** `0.5672` | **Weighted F1:** `0.6107`
- **Confusion Matrix (rows=true, cols=pred; order=`['Low', 'Medium', 'High']`):** `[[63, 27, 8], [25, 23, 23], [8, 28, 97]]`
- **Per-Class F1:** Low: 0.649 (support=98), Medium: 0.309 (support=71), High: 0.743 (support=133)
- **Top SHAP Features (mean |SHAP|):** `Potassium` (0.5294), `Clay` (0.1481), `crop_clean_Pasture` (0.1466), `BD` (0.1206), `pH_water` (0.1023), `Nitrogen` (0.0965)

### K Deficiency Classifier — Detailed Metrics & SHAP
- **Accuracy:** `0.6523` | **Macro Precision:** `0.6383` | **Macro Recall:** `0.6805` | **Macro F1:** `0.6513` | **Weighted F1:** `0.6553`
- **Confusion Matrix (rows=true, cols=pred; order=`['Low', 'Medium', 'High']`):** `[[42, 9, 0], [14, 55, 27], [13, 42, 100]]`
- **Per-Class F1:** Low: 0.700 (support=51), Medium: 0.545 (support=96), High: 0.709 (support=155)
- **Top SHAP Features (mean |SHAP|):** `OlsenP` (0.5953), `Clay` (0.5362), `Silt` (0.1443), `crop_clean_Forage` (0.1310), `Sand` (0.1214), `pH_water` (0.1082)

## 3. Secondary Dataset Evaluation: AgriNet (ICAR / KVK Bareilly, n=257)
Evaluated separately due to incompatible units (`kg/ha`) and single-class Nitrogen (`100% Low`):

| Target | Train / Test | Dummy Acc / Macro-F1 | RF Acc / Macro-F1 | XGBoost Acc / Macro-F1 |
|---|---:|---:|---:|---:|
| **P_AgriNet** | 205 / 52 | 0.5192 / 0.3418 | 0.9615 / 0.9615 | 0.9615 / 0.9615 |
| **K_AgriNet** | 205 / 52 | 0.6154 / 0.3810 | 0.9808 / 0.9795 | 0.9615 / 0.9585 |

## 4. Scientific Limitations & Deployment Guidance
- These XGBoost models predict nutrient deficiency risk (`Low / Medium / High`) from **co-measured soil properties** (e.g., pH, TOC, CEC, texture, crop, other nutrients) without peeking at the target nutrient itself.
- They are **decision-support / experimental ML models** trained on Ontario topsoil (`OTSP`) and should **not** be used for prescriptive fertilizer dosage calculations without local agronomic validation.
- The deterministic **rule-based USDA/FAO/ICAR classifier** remains preserved when direct N, P, K laboratory values are evaluated against official thresholds.