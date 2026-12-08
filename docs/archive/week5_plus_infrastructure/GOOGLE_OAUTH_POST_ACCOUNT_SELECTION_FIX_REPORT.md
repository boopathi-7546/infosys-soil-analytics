# Google OAuth Post-Account-Selection Fix Report

**Status:** RESOLVED (Backend, Docker Environment & Redirect URI Fixed; Verify Live Google Cloud Console Redirect URI Matches)

---

## 1. Exact Root Cause & Failing OAuth Step

- **Failing Step:** **Google Authorization Response → Backend OAuth Callback** (immediately after selecting a Google account on Google's consent screen).
- **Root Causes Identified:**
  1. **Port Mismatch in `.env` (`GOOGLE_REDIRECT_URI`):** `.env` had `GOOGLE_REDIRECT_URI=http://localhost:8001/api/auth/google/callback` (port `8001`), whereas the Soil Analytics application runs on port `8000`. After selecting a Google account, Google redirected the browser to `http://localhost:8001/api/auth/google/callback`, where nothing was listening, producing **"This site can't be reached"**.
  2. **Missing OAuth Environment Variables in Docker (`docker-compose.yml`):** The `app` service did not include `env_file: .env`, so inside Docker `GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` were empty and `JWT_SECRET_KEY` fell back to the default development key.
  3. **POST Callback Consistency (`app/routers/auth.py`):** `google_callback_post()` did not forward `state_payload.get("redirect_uri")` into `exchange_code_for_tokens()`.

---

## 2. Files Modified & Changes Made

| File | Summary of Changes |
| :--- | :--- |
| `.env` | Updated `GOOGLE_REDIRECT_URI` from `http://localhost:8001/api/auth/google/callback` to `http://localhost:8000/api/auth/google/callback` (secrets untouched). |
| `docker-compose.yml` | Added `env_file: - .env` to `app` and set `GOOGLE_REDIRECT_URI: http://localhost:8000/api/auth/google/callback` in `environment:` (while preserving `DATABASE_URL` pointing to `db:5432/soildb` and `pgdata` volume). |
| `app/routers/auth.py` | Added safe diagnostic logging (callback entry, HTTP/unexpected errors, JWT issuance without logging codes/tokens/secrets) and forwarded `state_payload.get("redirect_uri")` in `google_callback_post()`. |
| `app/services/google_oauth.py` | Added safe diagnostic logging for OAuth URL generation, code exchange, UserInfo retrieval, and account linking/creation without logging secrets, codes, or tokens. |

---

## 3. Redirect URI Configuration

- **Configured Backend & Docker Redirect URI:**
  `http://localhost:8000/api/auth/google/callback`
- **Google Cloud Console Requirement (Manual Check):**
  In **Google Cloud Console → APIs & Services → Credentials → OAuth 2.0 Client IDs → Authorized redirect URIs**, ensure the exact URI below is present:
  ```text
  http://localhost:8000/api/auth/google/callback
  ```
  If you access the app via `http://127.0.0.1:8000` or previously only had port `8001` registered in Google Cloud Console, add `http://localhost:8000/api/auth/google/callback` (and always open the app on `http://localhost:8000/` when using Google Sign-In so `localStorage` on `localhost:8000` receives the `soilsense_token` from the `/api/auth/google/callback` bridge).

---

## 4. Test Results

- **Docker Container Config (`docker compose exec app`):**
  `{'has_client_id': True, 'has_client_secret': True, 'redirect_uri': 'http://localhost:8000/api/auth/google/callback', 'using_default_jwt': False}`
- **Live Docker OAuth & Normal Login Checks (`http://localhost:8000`):**
  - `GET /api/auth/google/url`: `200 OK` (`redirect_uri=http://localhost:8000/api/auth/google/callback`)
  - `GET /api/auth/google/login`: `302 Found` to `accounts.google.com/o/oauth2/v2/auth`
  - `GET /api/auth/google/callback?error=access_denied&state=s`: `302 Found` to `/?auth_error=access_denied`
  - `POST /api/auth/login` + `GET /api/auth/me` (normal login): `200 OK`
- **Automated Auth & Google OAuth Test Suite (`pytest tests/test_auth.py tests/test_google_auth.py tests/test_soil_test_verification_security.py -v`):**
  - **`34 passed, 4 warnings in 10.34s`** (covers state CSRF validation, code exchange, UserInfo retrieval, new user creation, existing email account linking, HTML bridge redirect to `/?token=...`, and normal login/isolation).
- **Note on Interactive Browser Google Sign-In:** Real interactive Google account selection in Chrome requires a live human Google session and Chrome remote debugging; end-to-end callback/exchange/linking/bridge behavior was verified via `tests/test_google_auth.py` plus live Docker `/api/auth/google/url`, `/api/auth/google/login`, and `/api/auth/google/callback` checks.

---

## 5. Database & Existing User Preservation Confirmation

- **PostgreSQL `soildb` Row Counts (Unchanged):**
  `analysis_results: 37`, `evidence_review_events: 0`, `farmers: 11`, `fields: 19`, `soil_images: 41`, `soil_samples: 0`, `soil_tests: 31`.
- **`verification_status` Distribution (Unchanged):**
  `('user_entered_unverified', 20)`, `(None, 11)`.
- Existing user accounts, passwords, and `pgdata` volume were 100% preserved.

