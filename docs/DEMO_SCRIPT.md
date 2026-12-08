# SoilSense AI — 8-Minute Live Demo Script

**Base URL:** `http://127.0.0.1:8000` (API Docs: `http://127.0.0.1:8000/docs`)  
**Scope:** Verified features only (Weeks 1–4).

---

## Step 1 — System Health & Model Registry (1 min)
- **URL:** `GET http://127.0.0.1:8000/health` and `GET http://127.0.0.1:8000/api/ml/registry` *(Verified in Phase 5 smoke test)*
- **Expected Output:** `{"status": "ok", "db": "connected"}` and 8 registered models with honest maturity labels (`trained_and_validated`, `active_rule_based`, `architecture_ready_untrained`).
- **Talking Point:** Every model exposes its exact dataset provenance, metrics, and limitations via the live registry—no hard-coded fake accuracies.

## Step 2 — Register / Login & Create Farm Plot (1 min)
- **UI / URL:** Open `http://127.0.0.1:8000/` -> Sign In / Register -> `+ New Farm` (`POST /api/auth/register`, `POST /api/auth/login`, `POST /api/fields`) *(Verified in Phase 5 smoke test & `tests/test_auth.py`)*
- **Expected Output:** JWT bearer token issued; new field created with strict farmer ownership isolation.
- **Talking Point:** Every image, soil test, and prediction is strictly scoped to the authenticated farmer's own fields.

## Step 3 — Upload Soil Image & 5-Stage OpenCV Preprocessing (1.5 min)
- **UI / URL:** **Analyze Soil** -> upload a soil photograph (`POST /api/fields/{field_id}/images`, `GET /api/images/{id}/preprocessed`) *(Verified in Phase 5 smoke test & `tests/test_images.py`)*
- **Expected Output:** Image saved with SHA-256/dHash; 5-stage OpenCV pipeline returns Original, Color-Corrected, Background-Removed (GrabCut RGBA), Removed Background, and 224×224 CNN input.
- **Talking Point:** Automated Gray-World + CLAHE lighting normalization and GrabCut background removal isolate bare soil before classification.

## Step 4 — Soil-Type CNN Prediction + Grad-CAM Explainability (1.5 min)
- **UI / URL:** Click **Analyze** (`POST /api/images/{id}/predict`, `GET /api/images/{id}/gradcam`) *(Verified in Phase 5 smoke test: `black_soil`, `confidence: 0.9961`, `191,872`-byte JPEG Grad-CAM overlay)*
- **Expected Output:** 6-class softmax distribution summing to `1.0` (`T=0.991`) and a warm-color Grad-CAM heatmap highlighting surface soil regions.
- **Talking Point:** Grad-CAM verifies the CNN attends to soil texture/hue rather than sky or border artifacts, while clearly disclaiming that visual pixels cannot measure chemical NPK.

## Step 5 — Enter Soil Test, Rule-Based NPK Diagnosis & SHAP View (1.5 min)
- **UI / URL:** **Soil History / Advisory** (`POST /api/fields/{id}/soil-tests`, `POST /api/ml/predict-nutrient-deficiency`, `POST /api/ml/predict-nutrient-deficiency-xgb`) *(Verified in `tests/test_soil_tests.py`, `tests/test_npk_deficiency.py`, `tests/test_weeks_3_4_ml_suite.py`)*
- **Expected Output:** Rule-based NPK status (`Low/Medium/High`) with crop advisory, plus experimental Ontario OTSP XGBoost NPK prediction + SHAP feature attributions and out-of-domain `uncertain: true` warning for Indian regions.
- **Talking Point:** Rule-based ICAR/FAO/USDA thresholds remain primary; experimental XGBoost + SHAP explicitly warns when inputs fall outside its Ontario training domain.

## Step 6 — Unified Late Fusion (`POST /api/analyze`) & Hybrid Readiness Gate (1.5 min)
- **URL:** `POST http://127.0.0.1:8000/api/analyze` and `GET http://127.0.0.1:8000/api/ml/hybrid-fusion/status` *(Verified in Phase 5 smoke test)*
- **Expected Output:** `fusion_mode: "late_fusion_rule_based"`, `consistency.texture_triangle` (e.g. `clay_loam`, `consistent` or `inconsistent`), `consistency.soil_type_ph_moisture`, `uncertain` boolean, and `hybrid_neural_fusion_status: "architecture_ready_untrained"`.
- **CLI Readiness Gate:** `.\venv\Scripts\python.exe -m ml.run_hybrid_when_ready` exits with code `2` (`0` `laboratory_verified` pairs, `50` required across `5` farms). *(Verified in Phase 1 & Phase 5)*
- **Talking Point:** Because `0` laboratory-verified image+lab pairs exist, we never fabricate pairings; deterministic late fusion provides transparent cross-modal consistency checks while the joint neural gate awaits verified field data.

