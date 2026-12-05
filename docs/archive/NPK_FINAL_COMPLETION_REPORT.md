# NPK Final Completion Report

## 1. System Architecture & Production-Readiness Decision

| Component | Endpoint | Maturity Status | Production Decision |
|---|---|---|---|
| **Rule-Based NPK Classifier** | `POST /api/ml/predict-nutrient-deficiency` | `rule_based` | **Primary Recommended Method** for measured lab `N, P, K` (`mg/kg` / `ppm`) |
| **XGBoost NPK Classifiers + SHAP** | `POST /api/ml/predict-nutrient-deficiency-xgb` | `experimental_ml` | **Decision Support Only** (validated within Ontario OTSP; **not** approved for pan-Indian generalisation or fertilizer dosage) |

---

## 2. Implemented Reliability & Validation Controls
1. **Explicit Input-Unit Validation (HTTP 422):**
   - `NutrientDeficiencyIn.unit` accepts only `mg/kg` or `ppm` and rejects unsupported units (e.g., `kg/ha`) without silent conversion.
   - `NutrientDeficiencyXGBIn.unit_system` accepts only `otsp_standard` (`ppm_pct`) and rejects incompatible unit systems (e.g., `kg/ha`).
2. **Physical Consistency Validation (HTTP 422):**
   - Rejects `sand + silt + clay` outside `95%–105%` when all three are supplied.
   - Rejects `organic_carbon > organic_matter` when both are supplied.
3. **Region-Awareness & OOD Safeguards:**
   - Missing `region` is **never** treated as Ontario (`uncertain = True` + explicit warning).
   - Unfamiliar regions (e.g., `India`) and values outside observed OTSP min–max bounds emit explicit warnings and set `uncertain = True`.
4. **SHAP Explainability & Non-Dosage Disclaimer:**
   - Every prediction returns per-nutrient `SHAP TreeExplainer` top factors (verified additive within `4.77e-07`), confidence scores, and a mandatory non-dosage disclaimer.

---

## 3. Preserved Assets & Verification
- **Active XGBoost Artifacts:** `models/npk_deficiency_xgboost/{n,p,k}_model.joblib` (preserved unchanged).
- **Model Backups:** `models/npk_deficiency_xgboost_backup/` (preserved unchanged).
- **Calibrated Candidate Artifacts:** Stored separately in `models/npk_deficiency_optimized/` (not wired to production inference).
- **CNN Checkpoint (`models/soil_classifier/best_model.pth`):** SHA-256 unchanged.
- **Database Records:** Untouched; all authentication, soil history, CNN, and Grad-CAM features preserved.

