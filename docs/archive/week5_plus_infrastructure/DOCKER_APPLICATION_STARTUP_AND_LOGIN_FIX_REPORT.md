# Soil Analytics Docker Application Startup and Login Fix Report

**Status:** RESOLVED — Both `db` and `app` containers are running and healthy on `http://127.0.0.1:8000`.

---

## 1. Root Cause Identified

`docker-compose.yml` defines the `app` service with `build: .`, **but `Dockerfile` (and `.dockerignore`) did not exist in the repository**. Because no image could be built or started for `app`, only `soil-analytics-db-1` (`postgres:16`) was running and nothing was listening on port `8000` (`127.0.0.1:8000`), causing the browser to display **"This site can't be reached"** when submitting Sign In.

---

## 2. Why the Application Container Was Missing

- `docker images` showed only `postgres:16` (`63e83b5a3dc3`) with no `soil-analytics-app` image present.
- Without a `Dockerfile`, `docker compose up` could not build or create `soil-analytics-app-1`, leaving only the `db` container running.

---

## 3. Files Created / Modified and Reasons

| File | Action | Reason |
| :--- | :--- | :--- |
| `Dockerfile` | Created | Defines `python:3.11-slim` runtime with `libgl1`, `libglib2.0-0`, `libgomp1`, `libpq5`, CPU-only PyTorch wheels + `requirements.txt`, copies `app/`, `ml/`, `scripts/`, `models/`, creates `/app/uploads`, `/app/uploads/evidence`, `/app/data/processed`, and launches `uvicorn app.main:app --host 0.0.0.0 --port 8000`. |
| `.dockerignore` | Created | Excludes `.git`, `.env*`, `venv/`, `.venv/`, `__pycache__/`, `*.db`, `uploads/`, `reports/`, `tests/`, `backups/`, and `*.md` from the build context so host secrets/venvs are never baked into the image. |
| `docker-compose.yml` | Modified | Added `EVIDENCE_DIR: /app/uploads/evidence` and an `app` `healthcheck` polling `http://127.0.0.1:8000/health` while preserving `pgdata` volume and `db` configuration unchanged. |
| `app/main.py` | Modified | Ensured `config.EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)` runs during FastAPI `lifespan` startup alongside `UPLOAD_DIR`. |

---

## 4. Docker Build and Startup Results

- **Image Build:** `docker compose build app` succeeded (`Image soil-analytics-app Built`).
- **Service Startup:** `docker compose up -d app` started `soil-analytics-app-1` without recreating or modifying `soil-analytics-db-1` or `pgdata`.
- **Container Status (`docker compose ps -a`):**
  - `soil-analytics-app-1`: `Up (healthy)`, `0.0.0.0:8000->8000/tcp`
  - `soil-analytics-db-1`: `Up (healthy)`, `0.0.0.0:5432->5432/tcp`
- **Startup Logs (`docker compose logs --tail=30 app`):**
  - `[MIGRATION] Target database dialect: postgresql+psycopg2`
  - `INFO: Application startup complete.`
  - `INFO: Uvicorn running on http://0.0.0.0:8000`
  - Repeated `GET /health HTTP/1.1 200 OK` healthcheck passes with zero startup errors or exceptions.

---

## 5. PostgreSQL Connectivity Verification

- `GET http://127.0.0.1:8000/health` returned `200 OK`: `{"status":"ok","db":"connected"}`.
- `app` connects to `db:5432/soildb` over the Compose bridge network.

---

## 6. Authentication and Redirect Verification

- **Frontend Code Inspection (`app/static/index.html`):**
  - `handleLogin` posts to relative `/api/auth/login`, stores `soilsense_token` in `localStorage`, fetches `/api/auth/me`, calls `showAppScreen()`, and triggers hash routing (`handleRoute()`).
  - `handleLogout` clears `soilsense_token`, resets client state, and calls `showAuthScreen('login', 'You have been signed out successfully.')`.
  - No hardcoded bad hostnames or broken redirect URLs exist in the email/password login flow.
- **Live Docker HTTP Verification (`http://127.0.0.1:8000`):**
  - `GET /` (Dashboard): `200 OK`
  - `GET /docs` (Swagger UI): `200 OK`
  - `GET /health`: `200 OK` (`{"status":"ok","db":"connected"}`)
  - `POST /api/auth/login` (temporary verification account, deleted immediately after): `200 OK`
  - `GET /api/auth/me` (with Bearer token): `200 OK`
  - `GET /api/auth/me` (without token): `401 Unauthorized`

---

## 7. Automated Test Results

- **API & Auth Security Suite (`.\venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_soil_test_verification_security.py -v`):**
  - **`34 passed, 4 warnings in 3.10s`**

---

## 8. Database & Checkpoint Preservation Confirmation

- **PostgreSQL `soildb` Row Counts (Preserved):**
  - `analysis_results`: `37`
  - `evidence_review_events`: `0`
  - `farmers`: `11`
  - `fields`: `19`
  - `soil_images`: `41`
  - `soil_samples`: `0`
  - `soil_tests`: `31`
- **`verification_status` Distribution (Preserved):** `('user_entered_unverified', 20)`, `(None, 11)`.
- **`pgdata` Volume:** Untouched (`soil-analytics-db-1` stayed running throughout).
- **Model Checkpoint SHA-256 Hashes (Unchanged):**
  - `models\soil_classifier\best_model.pth`: `9B6B71A141B98E2EC2E7237BBF02A5AD965037B95AD74D77C572887AE1FE7B47`
  - `models\soil_texture_classifier\best_model.pth`: `75F070861CA5175CFC305ED43B9E1C9D9F7165010EA2B508722AC8423C7BD21`
  - `models\npk_deficiency_xgboost\n_model.joblib`: `BBDFFFC28A8A8A0BD7D903020CD1BB8EBA4EAFD840C7B0B55715F227CBE2D991`

---

## 9. Remaining Issues / Notes

- **Live Chrome UI Subagent:** Could not attach to Chrome on the host because Chrome remote debugging (`DevToolsActivePort`) was not enabled; live HTTP login/dashboard/docs/health endpoints were verified directly against the running Docker container.
- **Google OAuth Redirect URI:** `app/config.py` defaults `GOOGLE_REDIRECT_URI` to `http://localhost:8000/api/auth/google/callback`; if accessing via `127.0.0.1:8000`, email/password login works on either `localhost` or `127.0.0.1` via relative `/api/auth/login`, while Google OAuth requires `GOOGLE_CLIENT_ID`/`GOOGLE_CLIENT_SECRET` and a matching redirect URI in `.env`/Compose if enabled.

