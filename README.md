# SoilSense AI — AI-Powered Soil Analytics & Crop Advisory System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-336791.svg?style=flat&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8.svg?style=flat&logo=opencv&logoColor=white)](https://opencv.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-ML%20%2B%20SHAP-FF6600.svg?style=flat)](https://xgboost.readthedocs.io/)

An end-to-end agricultural soil analytics platform combining **OpenCV 5-stage image preprocessing**, **EfficientNet-B0 soil classification with Grad-CAM**, **structured soil-test & NPK deficiency analysis (rule-based + experimental XGBoost with SHAP)**, **PostgreSQL 16 persistence**, and a **mobile-responsive multilingual farmer dashboard**.

---

## Architecture Overview

- **Frontend (`app/static/index.html`):** Farmer authentication (Email/Password + Google OAuth), farm management, gallery & rear-camera upload (`getUserMedia` / `capture=environment`), persistent PostgreSQL-backed image gallery, 5-stage OpenCV visualization, CNN + Grad-CAM inspection, soil test entry, and NPK advisory.
- **Backend (`app/main.py`, `app/routers/`):** FastAPI REST API with JWT authentication, strict farmer/field ownership isolation, Pydantic validation, and PostgreSQL (`SQLAlchemy 2.0`) persistence.
- **Image Preprocessing (`app/services/preprocessing.py`):**
  1. **Stage 1 – Original:** Untouched uploaded image.
  2. **Stage 2 – Colour-Corrected:** Partial Gray-World balance + LAB lightness CLAHE.
  3. **Stage 3 – Background-Removed (Foreground):** Soil-aware GrabCut segmentation (HSV sky + Excess Green vegetation cues) returned as PNG RGBA with transparent background.
  4. **Stage 4 – Removed Background:** Actual removed pixels (sky, grass) on a dark contrasting canvas (`null` with honest failure notice if segmentation fails).
  5. **Stage 5 – Final 224×224 Input:** Resized tensor fed to EfficientNet-B0.

---

## Setup & Installation

### 1. Clone & Virtual Environment

```powershell
git clone https://github.com/boopathi-7546/infosys-soil-analytics.git
cd infosys-soil-analytics

python -m venv venv
.\venv\Scripts\activate          # Windows PowerShell
# source venv/bin/activate       # Linux / macOS

pip install -r requirements.txt
```

> **PyTorch CPU vs GPU:** `requirements.txt` installs `torch` and `torchvision`. On CPU-only servers without CUDA, install PyTorch first using:
> `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`

### 2. PostgreSQL & Environment Configuration

Start PostgreSQL 16 via Docker Compose (if using the included `docker-compose.yml`):

```powershell
docker compose up -d db
```

Create a `.env` file (never commit `.env` to Git) with your local settings:

```env
DATABASE_URL=postgresql+psycopg2://soil:<your_db_password>@localhost:5432/soildb
JWT_SECRET_KEY=<generate_a_strong_random_secret>
GOOGLE_CLIENT_ID=<optional_google_oauth_client_id>
GOOGLE_CLIENT_SECRET=<optional_google_oauth_client_secret>
```

### 3. Run the Application

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

- **Dashboard UI:** `http://127.0.0.1:8000/`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

---

## AI/ML Capabilities & Honesty Disclaimers

| Capability | Endpoint / Service | Maturity | Notes |
|---|---|---|---|
| **Soil Type CNN + Grad-CAM** | `POST /api/images/{id}/predict`, `GET /api/images/{id}/gradcam` | Active (Clean Split v2.0) | EfficientNet-B0 (`seed=42`, `91.71%` test acc on `phase_d2_clean`, 5-seed mean `88.95% ± 2.37%`; `sandy_soil n=8`) |
| **Unified Late-Fusion Analysis** | `POST /api/analyze` | `active_rule_based` | Combines CNN soil type + soil-test health/advisory + optional XGBoost NPK without fabricating missing lab values |
| **Soil Texture CNN** | `POST /api/images/{id}/predict-texture` | Demonstration | Parent-grouped `StratifiedGroupKFold` (`90.24%` test acc, `0.9093` Macro-F1, `0` parent overlap) |
| **Rule-Based NPK Deficiency** | `POST /api/ml/predict-nutrient-deficiency` | `rule_based` (**Primary**) | Uses cited USDA NRCS / FAO / ICAR thresholds (`mg/kg` / `ppm`); rejects unsupported units (`HTTP 422`) |
| **XGBoost NPK Deficiency + SHAP** | `POST /api/ml/predict-nutrient-deficiency-xgb` | `experimental_ml` | Separate N, P, K `XGBClassifier` bundles (`models/npk_deficiency_xgboost/`) trained on Ontario `OTSP` (`n=1,511`) without target leakage |
| **Maize Leaf Deficiency / Rice Fertility / Degradation / Fusion** | `app/routers/ml_models.py` | Demonstration / Experimental | Explicitly labelled with empirical caveats (`26.25%` Rice demo, `0.6788` Degradation); `HybridSoilFusionNet` remains `architecture_ready_untrained` |

### Fusion Architectures
- **`HybridSoilFusionNet` (`ml/train_fusion_model.py`):** Multimodal architecture combining frozen EfficientNet-B0 1280-D visual embeddings with six laboratory features (`nitrogen`, `phosphorus`, `potassium`, `ph`, `organic_matter`, `moisture`). Registered in `models/hybrid_fusion/metadata.json` as `architecture_ready_untrained` because `0` laboratory-verified paired image+lab records exist.
- **`HybridNPKFusionNet` (`ml/hybrid_npk_fusion.py`):** Multi-task architecture with separate N, P, and K classification heads, used only for the controlled NPK-50 liquid-extract pilot and Grad-CAM/Gradient×Input explainability infrastructure tests — **not in production**.
- **Live `/api/analyze` (`app/services/analysis.py`):** Uses deterministic rule-based **decision-level (late) fusion** across the visual soil CNN, structured soil-test health/advisory, and optional OTSP XGBoost NPK + SHAP without fabricating missing chemical values.

### Important NPK Model Limitations
- The active XGBoost NPK models are **validated within Ontario (`OTSP`) only** (`N Macro-F1 = 0.788`, `P = 0.567`, `K = 0.651` on 101 held-out farms).
- **Do NOT assume pan-Indian generalisation or use ML predictions for fertilizer dosage.** Cross-state Indian testing (`AgriNet UP` ↔ `Pune MH`) showed `0.26–0.42` Macro-F1 due to regional soil domain shift.
- Missing `region`, unfamiliar regions (e.g., `India`), and out-of-domain inputs automatically emit warnings and set `uncertain: true`.

---

## Verified Datasets, Licences & Reproducibility

Original external datasets are excluded from Git via `.gitignore` (`data/external/`).
- **Soil Image Corpus (`data/raw`, `1,355` raw images):** Includes `900` images from *Soil Classification Research Dataset (Phantom-fs / Sheth et al. 2025)* licensed **`CC BY-NC 4.0` (non-commercial research/educational use only)**, `395` Kaggle (`CC0`) images, and `60` Wikimedia Commons (`CC BY-SA 4.0` / `CC BY` / Public Domain) `sandy_soil` images.
- **Verified public `CC BY 4.0` datasets used for NPK auditing & training:**

1. **Ontario Topsoil Sampling Project (OTSP)** — OMAFA, Zenodo `10.5281/zenodo.22681515` (`CC BY 4.0`, `n = 1,511` across `504` farms).
2. **AgriNet** — ICAR–IVRI KVK Bareilly, Mendeley `10.17632/c7tr9j78td.1` (`CC BY 4.0`, `n = 257`).
3. **Soil Nutrient Dataset for Crop Advice (Pune SHC)** — Vispute & Sankhla, Mendeley `10.17632/6n3jjhncbp.1` (`CC BY 4.0`, `130` deduplicated physical Soil Health Card samples).

Reproducibility scripts (run after downloading datasets into `data/external/npk_verified/`):
- `scripts/audit_npk_verified_datasets.py` — Audits OTSP & AgriNet and prepares `otsp_prepared.csv`.
- `scripts/audit_indian_npk_datasets.py` — Audits & deduplicates AgriNet + Pune SHC.
- `ml/train_npk_deficiency_xgboost.py` — Trains `models/npk_deficiency_xgboost/{n,p,k}_model.joblib` with `GroupShuffleSplit` (`SURVEY_ID`) and `SHAP TreeExplainer`.
- `ml/optimize_npk_models.py` — Runs 5-fold `StratifiedGroupKFold` comparisons, calibration checks, and Indian cross-state validation.

---

## Testing

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

- **Latest verified result on the project environment (`2026-12-08`):** `280 passed, 43 warnings` (`.\venv\Scripts\python.exe -m pytest -q`, observed on Windows Python 3.11 with SQLite isolated test fixtures via `tests/conftest.py`; results on other machines depend on local dependency installation).
- **Consolidated Weeks 1–4 Report:** See [`docs/WEEKS_1_4_CONSOLIDATED_REPORT.md`](docs/WEEKS_1_4_CONSOLIDATED_REPORT.md) (historical phase reports are archived in `docs/archive/`).
- **Review & Release Docs:** [`Review Summary`](docs/REVIEW_SUMMARY_WEEKS_1_4.md) · [`8-Min Demo Script`](docs/DEMO_SCRIPT.md) · [`Viva Q&A`](docs/VIVA_QA.md) · [`Weeks 5–6 Roadmap`](docs/WEEKS_5_6_ROADMAP.md)
