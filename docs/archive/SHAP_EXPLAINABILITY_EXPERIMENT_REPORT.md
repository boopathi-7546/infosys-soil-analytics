# SHAP Explainability Experiment Report — Experimental XGBoost NPK Deficiency Classifier

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Experiment Script:** [`ml/run_npk_shap_experiment.py`](ml/run_npk_shap_experiment.py)  
**Artifact Directory:** `reports/npk_shap/` (`shap_experiment_summary.json` + 12 PNG plots)

---

## 1. Configuration, Provenance & Reproducibility

- **Frozen Model Bundles (Not Retrained):**
  - `models/npk_deficiency_xgboost/n_model.joblib`
  - `models/npk_deficiency_xgboost/p_model.joblib`
  - `models/npk_deficiency_xgboost/k_model.joblib`
- **Dataset & Split:**
  - **Dataset:** Ontario Topsoil Sampling Project (`OTSP`, OMAFA, Zenodo `22681515`, `CC BY 4.0`, `n=1,511` across `504` farms), `data/external/npk_verified/otsp_prepared.csv`.
  - **Split:** `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` on `SURVEY_ID` (`0` farm overlap):
    - **N:** `1,209` train (`403` farms) / `302` test (`101` farms)
    - **P:** `1,206` train (`403` farms) / `302` test (`101` farms)
    - **K:** `1,209` train (`403` farms) / `302` test (`101` farms)
- **Preprocessing & Feature Alignment:** Preserved each bundle's fitted `ColumnTransformer` (`9` numeric + `2` categorical -> **`56` transformed features** in exact bundle order).
- **SHAP Configuration:** `shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")`.
- **Output Scale:** **Log-odds margin contributions** relative to `expected_value` (additive in raw XGBoost margin space, *not* direct probability percentages).
- **Package Versions:** `shap==0.51.0`, `xgboost==3.2.0`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `pandas==3.1.1`, `matplotlib==3.11.2`.

---

## 2. Dimension, Feature Alignment & Margin Reconstruction Validation

| Nutrient | Test Matrix Shape | SHAP Tensor Shape | `expected_value` (`Low`, `Medium`, `High`) | Max Margin Reconstruction Error (`n=302`, 3 classes) |
|---|---|---|---|---:|
| **N** | `(302, 56)` | `(302, 56, 3)` | `0.0335`, `0.1337`, `-0.0949` | `2.5860e-06` |
| **P** | `(302, 56)` | `(302, 56, 3)` | `-0.0542`, `0.0507`, `-0.0918` | `1.7247e-06` |
| **K** | `(302, 56)` | `(302, 56, 3)` | `-0.0444`, `0.1074`, `-0.1045` | `2.2935e-06` |

All 3 models satisfy exact TreeExplainer additivity (`expected_value[c] + sum(shap_values[:, c]) == model.predict(X_t, output_margin=True)[:, c]`) within floating-point precision (`< 3e-6`).

---

## 3. Global & `Low`-Class (Deficiency Risk) SHAP Importance

### 3.1 Nitrogen (`N`)
- **Top 5 Global Features (`mean(|SHAP|)` across 3 classes):** `TOC` (`1.6162`), `CEC` (`0.3142`), `BD` (`0.2169`), `Silt` (`0.1809`), `Sand` (`0.1250`).
- **Top 5 `Low` (Deficiency) Class Features:** `TOC` (`1.8726`), `CEC` (`0.4398`), `Silt` (`0.2285`), `BD` (`0.1644`), `Potassium` (`0.1275`).
- **Plots:** [`reports/npk_shap/n_low_summary_bar.png`](reports/npk_shap/n_low_summary_bar.png), [`reports/npk_shap/n_low_beeswarm.png`](reports/npk_shap/n_low_beeswarm.png)

### 3.2 Phosphorus (`P`)
- **Top 5 Global Features:** `Potassium` (`0.5294`), `Clay` (`0.1481`), `crop_clean_Pasture` (`0.1466`), `BD` (`0.1206`), `pH_water` (`0.1023`).
- **Top 5 `Low` (Deficiency) Class Features:** `Potassium` (`0.6349`), `crop_clean_Pasture` (`0.2799`), `Clay` (`0.1988`), `BD` (`0.1581`), `pH_water` (`0.1207`).
- **Plots:** [`reports/npk_shap/p_low_summary_bar.png`](reports/npk_shap/p_low_summary_bar.png), [`reports/npk_shap/p_low_beeswarm.png`](reports/npk_shap/p_low_beeswarm.png)

### 3.3 Potassium (`K`)
- **Top 5 Global Features:** `OlsenP` (`0.5953`), `Clay` (`0.5362`), `Silt` (`0.1443`), `crop_clean_Forage` (`0.1310`), `Sand` (`0.1214`).
- **Top 5 `Low` (Deficiency) Class Features:** `Clay` (`0.8973`), `OlsenP` (`0.7193`), `Sand` (`0.1845`), `crop_clean_Forage` (`0.1520`), `Silt` (`0.1390`).
- **Plots:** [`reports/npk_shap/k_low_summary_bar.png`](reports/npk_shap/k_low_summary_bar.png), [`reports/npk_shap/k_low_beeswarm.png`](reports/npk_shap/k_low_beeswarm.png)

---

## 4. Six Representative Individual Waterfall Explanations (2 per Nutrient)

| Nutrient | Case | `SURVEY_ID` (CSV Row) | True -> Pred (`Prob`) | `base_value` -> `model_margin` (`reconstructed`) | Plot |
|---|---|---|---|---|---|
| **N** | 1 (`high_conf_low_deficiency`) | `OTSP_355` (`1062`) | `Low` -> `Low` (`0.9962`) | `0.0335` -> `3.0792` (`3.0792`) | [`n_waterfall_case_1.png`](reports/npk_shap/n_waterfall_case_1.png) |
| **N** | 2 (`borderline_case`) | `OTSP_484` (`1448`) | `High` -> `Medium` (`0.5040`) | `0.1337` -> `0.3289` (`0.3289`) | [`n_waterfall_case_2.png`](reports/npk_shap/n_waterfall_case_2.png) |
| **P** | 1 (`high_conf_low_deficiency`) | `OTSP_071` (`212`) | `Low` -> `Low` (`0.9891`) | `-0.0542` -> `3.5943` (`3.5944`) | [`p_waterfall_case_1.png`](reports/npk_shap/p_waterfall_case_1.png) |
| **P** | 2 (`borderline_case`) | `OTSP_484` (`1448`) | `High` -> `High` (`0.4635`) | `-0.0918` -> `0.2614` (`0.2614`) | [`p_waterfall_case_2.png`](reports/npk_shap/p_waterfall_case_2.png) |
| **K** | 1 (`high_conf_low_deficiency`) | `OTSP_452` (`1352`) | `Low` -> `Low` (`0.9805`) | `-0.0444` -> `3.0701` (`3.0701`) | [`k_waterfall_case_1.png`](reports/npk_shap/k_waterfall_case_1.png) |
| **K** | 2 (`borderline_case`) | `OTSP_173` (`516`) | `Medium` -> `High` (`0.4774`) | `-0.1045` -> `0.3116` (`0.3116`) | [`k_waterfall_case_2.png`](reports/npk_shap/k_waterfall_case_2.png) |

---

## 5. Limitations & Mandatory Disclosures

1. **Ontario (`OTSP`) Validity Only (`experimental_ml`):** Cross-state Indian external validation (`AgriNet <-> Pune`) yielded `Macro-F1` of `0.2639–0.4179` (`LORO 0.18–0.45` for P/K). Do not generalize these explanations or predictions to Indian soils without local validation.
2. **Moderate P & K Accuracy:** Held-out OTSP `Macro-F1` is `0.7877` (`N`), `0.5672` (`P`), and `0.6513` (`K`). SHAP attributions explain model behavior, not causal soil chemistry.
3. **Log-Odds Margin Scale:** Positive/negative SHAP values shift class log-odds margins relative to `expected_value`; they are not additive probability percentages.
4. **Imputation Effects:** Omitted numeric inputs in live API calls receive OTSP median values via `SimpleImputer`, which still contribute to SHAP attributions.

