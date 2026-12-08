# Google OAuth Error 400: `redirect_uri_mismatch` Investigation & Fix Report

**Status:** Backend & Docker Verified (`http://localhost:8000/api/auth/google/callback`) — **Google Cloud Console Update & Live User Test Required**

---

## 1. Exact `redirect_uri` Observed Across All Layers

| Layer | Observed Value |
| :--- | :--- |
| **Host `.env` (`GOOGLE_REDIRECT_URI`)** | `http://localhost:8000/api/auth/google/callback` |
| **Docker `soil-analytics-app-1` (`os.getenv` & `config.GOOGLE_REDIRECT_URI`)** | `http://localhost:8000/api/auth/google/callback` |
| **`GET http://localhost:8000/api/auth/google/url` (`redirect_uri` query param)** | `http://localhost:8000/api/auth/google/callback` |
| **`GET http://127.0.0.1:8000/api/auth/google/url` (`redirect_uri` query param)** | `http://localhost:8000/api/auth/google/callback` |
| **Token Exchange (`exchange_code_for_tokens`)** | Uses `state_payload["redirect_uri"]` = `http://localhost:8000/api/auth/google/callback` |

### Mismatch Checks Performed
- **`localhost` vs `127.0.0.1`:** Backend sends `localhost:8000` consistently in both authorization and token-exchange requests.
- **Port `8000` vs other ports:** Both `.env` and `docker-compose.yml` now use port `8000` (previously `.env` had `8001`).
- **HTTP vs HTTPS:** Uses `http://` consistently.
- **Callback path & trailing slash:** Exact path `/api/auth/google/callback` with **no** trailing slash.
- **Stale host process check:** A stray host `python.exe` uvicorn PID (`20964`) on `127.0.0.1:8000` is gone; both `http://localhost:8000` and `http://127.0.0.1:8000` are served cleanly by `soil-analytics-app-1`.

---

## 2. Why Google Returned `Error 400: redirect_uri_mismatch`

Because the backend and Docker container now send the exact `redirect_uri` **`http://localhost:8000/api/auth/google/callback`**, Google's `Error 400: redirect_uri_mismatch` means the **OAuth 2.0 Client ID in Google Cloud Console** does not currently have `http://localhost:8000/api/auth/google/callback` registered under **Authorized redirect URIs** (for example, if it still has the earlier port `8001` URI or `127.0.0.1`).

---

## 3. Required Google Cloud Console Configuration

In **Google Cloud Console → APIs & Services → Credentials → OAuth 2.0 Client IDs → (your Soil Analytics Web client) → Authorized redirect URIs**, add this **exact** URI (no trailing slash, `http`, `localhost`, port `8000`):

```text
http://localhost:8000/api/auth/google/callback
```

Also ensure **Authorized JavaScript origins** (if configured) includes:

```text
http://localhost:8000
```

Save the OAuth client changes in Google Cloud Console (allow ~1–5 minutes for propagation), then open **`http://localhost:8000/`** in your browser and click **Continue with Google**.

---

## 4. Verification Status & Honest Scope

- **Backend / Docker / Normal Login / Automated OAuth Tests:** All verified (`34 passed` in `tests/test_auth.py`, `tests/test_google_auth.py`, `tests/test_soil_test_verification_security.py`; live `/health`, `/api/auth/login`, `/api/auth/google/url`, `/api/auth/google/login` returning `200`/`302` with `redirect_uri=http://localhost:8000/api/auth/google/callback`).
- **PostgreSQL `soildb` & Volumes:** Completely preserved (`farmers: 11`, `fields: 19`, `soil_tests: 31`, `pgdata` untouched).
- **Real Google Account Selection Test:** **Not yet completed** because Google Cloud Console must be updated by the account owner to authorize `http://localhost:8000/api/auth/google/callback`, after which a real interactive Google Sign-In in the browser will complete the callback and redirect to the dashboard.

