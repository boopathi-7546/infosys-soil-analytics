# SoilSense AI — Weeks 5–6 Implementation Roadmap (Plan Only)

**Scope Note:** Planning document only — no Weeks 5–6 code was added in this release. Below is an inventory of what already exists in the repository versus what remains to be built for Weeks 5–6.

---

## 1. Progressive Web App (PWA) & Offline Field Capture
- **Already in Repo:** Mobile-responsive single-file UI (`app/static/index.html`) with rear-camera capture (`getUserMedia` / `capture=environment`).
- **Missing (To Build):** Web App Manifest (`manifest.json`), Service Worker (`sw.js`) for offline shell/asset caching, IndexedDB queue for offline soil-image/test drafts, and Next.js PWA migration (if scheduled for Weeks 5–8).

## 2. Multilingual UI & Voice Read-Aloud
- **Already in Repo:** `app/static/index.html` already includes an `I18N` dictionary (`Module 7: English, Tamil, Hindi, Kannada`, lines `1689+`) and `applyTranslations()` over `[data-i18n]` attributes.
- **Missing (To Build):** Complete Hindi/Kannada/Tamil translations for dynamic modal/advisory strings (currently partial/English fallback in `t(key)`), Web Speech API (`window.speechSynthesis`) or Sarvam AI TTS integration for farmer-friendly voice read-aloud.

## 3. Recommendation Engine & Crop Suitability
- **Already in Repo:** Rule-based `_compute_health_score()` and `_make_advisory()` in `app/routers/soil_tests.py` already return `warnings`, `recommendations`, and `suitable_crops`, exposed via `POST /api/fields/{id}/soil-tests`, `GET /api/soil-tests/{id}/advisory`, and `POST /api/analyze`.
- **Missing (To Build):** Regional Indian crop-calendar & ICAR soil-series dosage tables, seasonal/irrigation constraints, and localized fertilizer product mapping (kept strictly rule-based until verified Indian ML pairs exist).

## 4. Farmer PDF Soil Health Report
- **Already in Repo:** `app/static/index.html` includes print-media CSS rules (`@media print` around line `945`) and a **Reports** navigation tab.
- **Missing (To Build):** Dedicated server-side PDF generator (`reportlab` / `weasyprint`) endpoint (`GET /api/soil-tests/{id}/report.pdf`) embedding farm metadata, Grad-CAM overlay, nutrient status, crop suitability, and model-honesty disclaimers.

