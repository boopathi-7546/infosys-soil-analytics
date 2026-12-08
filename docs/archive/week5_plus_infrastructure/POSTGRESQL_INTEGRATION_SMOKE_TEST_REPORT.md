# SoilSense AI — PostgreSQL 16 Integration Smoke-Test Completion Report

**Branch:** `main`  
**HEAD Commit:** `b64b2aa`  
**Date:** 2026-12-05  
**Target API:** `http://127.0.0.1:8000`  

---

## 1. PostgreSQL Docker Health & Version

- **Container:** `soil-analytics-db-1` (`postgres:16`)
- **Docker Compose Status:** `Up 16 minutes (healthy)` on `0.0.0.0:5432->5432/tcp`
- **Database / User:** `soildb` / `soil`
- **PostgreSQL Server Version:** `16.16` (`(16, 16)`)

---

## 2. SQLAlchemy Connection Verification

- Verified via `app.database.engine` (`inspect(engine)` and `SELECT COUNT(*)` across all 5 tables).
- Connection succeeded against PostgreSQL `16.16` with `pool_pre_ping=True` and zero SQLAlchemy or connection-pool errors.
- All 5 ORM tables in `app/models.py` (`analysis_results`, `farmers`, `fields`, `soil_images`, `soil_tests`) match PostgreSQL table names, column names, primary keys, and foreign keys (`0` missing tables, `0` missing columns).

---

## 3. Existing Database Tables & Row Counts

| Table | Before Smoke Tests | After Smoke Tests | Delta |
|---|---:|---:|---:|
| `analysis_results` | `37` | `37` | `0` |
| `farmers` | `11` | `11` | `0` |
| `fields` | `19` | `19` | `0` |
| `soil_images` | `41` | `41` | `0` |
| `soil_tests` | `31` | `31` | `0` |
| **Total** | **`139`** | **`139`** | **`0`** |

---

## 4. API Health Endpoint Result

- **Request:** `GET http://127.0.0.1:8000/health`
- **Response (`HTTP 200`):**
  ```json
  {"status":"ok","db":"connected"}
  ```

---

## 5. Authentication Result (Test Farmer ID 3)

- **Request:** `POST http://127.0.0.1:8000/api/auth/login` (using existing test-fixture farmer `pred1@example.com`)
- **Response (`HTTP 200`):**
  - `farmer.id`: `3`
  - `farmer.full_name`: `Pred Farmer One`
  - `token_type`: `bearer`
  - `expires_in`: `86400`
  - *(Passwords, JWT `access_token`, and `.env` secrets omitted.)*

---

## 6. Hybrid-Fusion Status Endpoint Result

- **Request:** `GET http://127.0.0.1:8000/api/ml/hybrid-fusion/status` (with Bearer token)
- **Response (`HTTP 200`):**
  ```json
  {
    "model_name": "hybrid_fusion",
    "version": "hybrid_fusion_v1.0",
    "architecture": "EfficientNet-B0 (1280-D frozen backbone) + Tabular MLP Encoder -> Fusion Head",
    "dataset": "None (blocked: 0 paired image + soil_test records with ground-truth labels)",
    "dataset_version": "N/A",
    "training_date": null,
    "status": "architecture_ready_untrained",
    "checkpoint_path": "models/hybrid_fusion/best_model.pth",
    "metrics": {},
    "limitations": "Training is pending genuine paired soil-image and soil-test records with shared ground-truth labels.",
    "paired_records_in_db": 11,
    "minimum_required_for_training": 50
  }
  ```
- **Note:** `paired_records_in_db` is `11` (below the `50`-record minimum threshold), and `HybridSoilFusionNet` remains **`architecture_ready_untrained`**.

---

## 7. `POST /api/analyze` Response & Fusion Mode

- **Request:** `POST http://127.0.0.1:8000/api/analyze` (Bearer token for `farmer_id=3`)
  - Payload: `image_id = 10` (existing image owned by `farmer_id=3` on `field_id=4`) + inline tabular parameters (`nitrogen=45.0`, `phosphorus=18.0`, `potassium=160.0`, `ph=6.4`, `organic_matter=1.2`, `moisture=28.0`, `crop_type="Rice"`, `region="Tamil Nadu"`).
- **Observed Response (`HTTP 200`):**
  - `field_id`: `4`
  - `image_id`: `10`
  - `soil_test_id`: `null`
  - **`fusion_mode`: `"late_fusion_rule_based"`**
  - **`hybrid_neural_fusion_status`: `"architecture_ready_untrained"`**
  - **`cnn_prediction`:** `predicted_soil_type: "red_soil"`, `confidence: 0.2398` (`23.98%`), `model_version: "efficientnet_b0_v1.0"`, `best_epoch: 6`
  - **`soil_health`:** `health_score: 52.58`, `rating: "Moderate"`, warnings for low nitrogen and critical phosphorus deficiency, fertilizer recommendations, and crop suggestions (`Soybean`, `Groundnut`, `Chickpea`)
  - **`npk_xgboost`:** `model_maturity: "experimental_ml"`, `model_version: "npk_deficiency_xgb_v1.0_otsp"`, `deficiencies: ["N_DEFICIENT", "K_MODERATE"]`, with explicit regional warning:
    > `"Unfamiliar region 'Tamil Nadu': models were trained on Ontario (OTSP) soils only; cross-regional generalisation (e.g., to Indian soils) is unvalidated."`
  - **`late_fusion`:** `mode: "late_fusion_rule_based"`, `visual_soil_type: "red_soil"`, `tabular_health_score: 52.58`, `cross_modal_notes: ["Visual soil class (red_soil) and structured soil-test metrics are consistent under deterministic late-fusion checks."]`
  - **`limitations`:** `"Deterministic rule-based late fusion combines visual surface soil type with recorded soil-test metrics without fabricating unmeasured NPK/pH. End-to-end HybridSoilFusionNet remains architecture_ready_untrained."`

---

## 8. Before / After PostgreSQL Row-Count Comparison

All 5 PostgreSQL tables (`analysis_results=37`, `farmers=11`, `fields=19`, `soil_images=41`, `soil_tests=31`) had **zero row-count changes** (`139 -> 139`) before and after all smoke tests. `POST /api/analyze` is strictly read-only on the database.

---

## 9. Known Limitations & Observations

1. **Deterministic Late Fusion vs. Neural Hybrid Fusion:** `POST /api/analyze` executes **deterministic rule-based late fusion** (`late_fusion_rule_based`) combining the standalone EfficientNet-B0 visual classifier with structured soil-test scoring/advisory. End-to-end neural `HybridSoilFusionNet` (`hybrid_fusion`) remains **`architecture_ready_untrained`** (`11` paired DB records vs. `50` minimum required) and makes no claim of improved diagnostic accuracy.
2. **Experimental XGBoost NPK Model:** `npk_deficiency_xgboost` remains **`experimental_ml`**, trained only on Ontario Topsoil (`OTSP`, `n=1,511`), and automatically emits regional uncertainty warnings for Indian inputs (`Tamil Nadu`).
3. **Minor PostgreSQL Schema Drift (Non-Blocking, Read-Only Observed):**
   - `analysis_results` is missing 2 non-unique indexes (`ix_analysis_results_image_id`, `ix_analysis_results_soil_test_id`) declared in `app/models.py`.
   - `farmers.auth_provider` is `nullable=True` in PostgreSQL vs. `nullable=False` in `app/models.py`.
   - Datetime columns are stored as `TIMESTAMP` (without time zone) vs. `TIMESTAMP WITH TIME ZONE` in `app/models.py`.
4. **Automated Test Suite (`pytest -q`):** All `221` automated tests run against isolated SQLite fixtures (`tests/conftest.py`), separate from this live PostgreSQL smoke verification.

