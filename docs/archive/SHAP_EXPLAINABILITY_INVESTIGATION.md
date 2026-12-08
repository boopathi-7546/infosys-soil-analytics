# SHAP Explainability Investigation — Experimental XGBoost NPK Deficiency Classifier

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Scope:** Strictly read-only investigation (no files, checkpoints, datasets, or DB records modified).

---

## 1. Existing Models, Scripts, Features, and Provenance

### 1.1 Checkpoints & Metadata
- `models/npk_deficiency_xgboost/n_model.joblib` (N classifier bundle)
- `models/npk_deficiency_xgboost/p_model.joblib` (P classifier bundle)
- `models/npk_deficiency_xgboost/k_model.joblib` (K classifier bundle)
- `models/npk_deficiency_xgboost/metadata.json` (OTSP + AgriNet evaluation metrics)

### 1.2 Training, Evaluation, Audit & Inference Scripts
- **Training:** `ml/train_npk_deficiency_xgboost.py`
- **SHAP Report Generator:** `ml/generate_npk_shap_report.py`
- **Optimization / Cross-State Validation:** `ml/optimize_npk_models.py`
- **Dataset Audits:** `scripts/audit_npk_verified_datasets.py`, `scripts/audit_indian_npk_datasets.py`
- **Production Runtime Service:** `app/services/npk_xgboost.py` (uses `@lru_cache(maxsize=1)` `_load_bundles()` and `shap.TreeExplainer`)

### 1.3 Model Configurations (Identical Across N, P, K)
- **Estimator:** `xgboost.XGBClassifier`
- **Hyperparameters:**
  - `n_estimators=220`, `max_depth=4`, `learning_rate=0.05`
  - `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=2.0`
  - `objective="multi:softprob"`, `eval_metric="mlogloss"`, `random_state=42`
  - `sample_weight=compute_sample_weight("balanced", y_train)`
- **Classes:** `["Low", "Medium", "High"]` (`{"Low": 0, "Medium": 1, "High": 2}` where `Low` indicates deficiency).

### 1.4 Dataset Provenance & Preprocessing Pipeline
- **Primary Dataset:** Ontario Topsoil Sampling Project (`OTSP`, OMAFA, Zenodo `22681515`, `CC BY 4.0`, `n=1,511` across `504` farms), prepared at `data/external/npk_verified/otsp_prepared.csv`.
- **Leakage-Free Split:** `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` grouped by `SURVEY_ID`:
  - **N:** `1,209` train / `302` test (`403` train / `101` test farms)
  - **P:** `1,206` train / `302` test (`403` train / `101` test farms)
  - **K:** `1,209` train / `302` test (`403` train / `101` test farms)
- **Preprocessor (`ColumnTransformer`):**
  - Numeric (`num`, `SimpleImputer(strategy="median")`):
    - **N model (`9` cols):** `pH_water`, `TOC`, `OlsenP`, `Potassium`, `CEC`, `BD`, `Sand`, `Silt`, `Clay`
    - **P model (`9` cols):** `pH_water`, `TOC`, `Nitrogen`, `Potassium`, `CEC`, `BD`, `Sand`, `Silt`, `Clay`
    - **K model (`9` cols):** `pH_water`, `TOC`, `Nitrogen`, `OlsenP`, `CEC`, `BD`, `Sand`, `Silt`, `Clay`
  - Categorical (`cat`, `SimpleImputer(strategy="constant", fill_value="Unknown")` -> `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`):
    - `texture_clean` (`22` one-hot categories)
    - `crop_clean` (`25` one-hot categories)
  - **Total Transformed Features:** **`56`** per model (`feature_names` stored in exact order in each `.joblib` bundle).

### 1.5 Existing SHAP Implementation
- `app/services/npk_xgboost.py` already initializes `shap.TreeExplainer(bundle["model"])` at load time, computes `explainer.shap_values(X_t)`, verifies exact margin additivity (`base_value + sum(sv)` vs `model.predict(X_t, output_margin=True)`), and returns the top 8 features (`shap_output_scale: "log_odds_margin"`).
- `ml/generate_npk_shap_report.py` validates exact margin additivity across all `302` held-out OTSP test samples and writes text tables to `docs/archive/NPK_XGBOOST_SHAP_EXPLAINABILITY_REPORT.md` (no visual plots or interactive/saved per-sample deficiency artifacts yet).

---

## 2. Safe Model Loading & Environment Feasibility — **PASS**

- **Installed Versions:** `shap==0.51.0`, `xgboost==3.2.0`, `scikit-learn==1.9.1`.
- **Direct Verification (No Retraining):** All three `.joblib` bundles (`n_model.joblib`, `p_model.joblib`, `k_model.joblib`) loaded cleanly; `shap.TreeExplainer(bundle["model"])` initialized without error and produced `(1, 56, 3)` SHAP tensors with `expected_value`:
  - **N:** `[0.0335, 0.1337, -0.0949]`
  - **P:** `[-0.0542, 0.0507, -0.0918]`
  - **K:** `[-0.0444, 0.1074, -0.1045]`

---

## 3. Generating SHAP Explanations (Global, Summary Plots, Local, Deficiency Risk)

Because `shap_values(X_t)` returns a 3D array `(n_samples, 56, 3)` (one slice per class `["Low", "Medium", "High"]`):
1. **Global Feature Importance:** Compute `mean(|sv[:, :, c]|)` per class and averaged across all 3 classes; aggregate one-hot columns back to parent features (`texture_clean`, `crop_clean`) or keep top granular categories for transparency.
2. **SHAP Summary Plots (Beeswarm & Bar):** Generate `shap.summary_plot(sv[:, :, 0], X_t_df, ...)` specifically for **`Low` (class index `0`, deficiency risk)** as well as multi-class bar summaries (`show=False`, saved via `matplotlib` to PNG artifacts).
3. **Individual N, P, K Predictions:** Generate `shap.Explanation(values=sv[i, :, pred_idx], base_values=ev[pred_idx], data=X_t_df.iloc[i], feature_names=clean_names)` for waterfall plots (`shap.plots.waterfall`) and structured JSON summaries.
4. **Deficiency-Risk Feature Contributions:** Specifically slice `class_idx = 0` (`"Low"`) so positive SHAP values indicate drivers increasing **deficiency risk**, even when the predicted class is `"Medium"` or `"High"`.

---

## 4. Existing Evaluation Results & Mandatory Limitations

### 4.1 Verified OTSP Held-Out Performance (`n=302`, `101` farms)
| Nutrient | Train / Test | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|
| **N** | `1,209 / 302` | `0.8013` | `0.7877` | `0.8019` |
| **P** | `1,206 / 302` | `0.6060` | `0.5672` | `0.6107` |
| **K** | `1,209 / 302` | `0.6523` | `0.6513` | `0.6553` |

### 4.2 Mandatory Disclosures
1. **Ontario-Only Validity (`experimental_ml`):** Models were trained on Ontario topsoil (`OTSP`). Cross-state Indian external validation (`AgriNet <-> Pune`) yielded `Macro-F1` of `0.2639–0.4179` (`LORO 0.18–0.45` for P/K). Do not claim pan-Indian generalization or prescriptive fertilizer dosing.
2. **Moderate P/K Discrimination:** OTSP `P` (`Macro-F1 0.5672`) and `K` (`Macro-F1 0.6513`) are materially weaker than `N` (`0.7877`); SHAP explanations explain *model behavior*, not causal agronomy.
3. **Log-Odds Margin Scale:** TreeExplainer SHAP values are additive in **log-odds margin space** relative to `expected_value`, not direct probability percentages.
4. **Imputation Sensitivity:** When optional inputs (`CEC`, `BD`, `Sand`, `Silt`, `Clay`) are omitted in API calls, `SimpleImputer(strategy="median")` injects OTSP medians, which still receive non-zero SHAP attributions.

---

## 5. Proposed Reproducible SHAP Experiment Plan

1. **Frozen Checkpoints & Split:** Load `models/npk_deficiency_xgboost/{n,p,k}_model.joblib` and `data/external/npk_verified/otsp_prepared.csv` using the exact `GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)` on `SURVEY_ID` (`0` farm overlap).
2. **Explainer & Background Sample:**
   - **Primary (Exact Tree-Path):** `shap.TreeExplainer(bundle["model"], feature_perturbation="tree_path_dependent")` (exact additivity, `reconstruction_error < 1e-5`).
   - **Optional Interventional Cross-Check:** `n = 100` stratified sample from the `1,209` (`1,206` for P) OTSP training split (`random_state=42`) as background `data` to compare interventional vs. tree-path feature attributions.
3. **Evaluation Cohort (`n = 302` held-out test samples):**
   - Compute full `(302, 56, 3)` SHAP tensors for N, P, and K and verify `max_reconstruction_error < 1e-5`.
   - Select **6 representative individual test cases** per nutrient (2 `Low` deficiency, 2 `Medium`, 2 `High`, including 1 high-confidence and 1 borderline/`uncertain` case) for waterfall plots and narrative inspection.
4. **Planned Outputs (upon approval):**
   - `reports/npk_shap/` summary bar/beeswarm PNGs (global & `Low` deficiency class) + waterfall PNGs for representative cases.
   - Quantitative additivity & global ranking JSON/Markdown report.

