# NPK Model Generalisation Report

## 1. Executive Summary
- **Ontario Topsoil (`OTSP`, Canada):** The active XGBoost N, P, and K models in `models/npk_deficiency_xgboost/` are **validated within their regional domain** on a strictly held-out 101-farm (`n = 302`) `GroupShuffleSplit` (`SURVEY_ID` farm overlap = `0`).
- **Indian Soil Health Cards (`AgriNet` + `Pune SHC`):** Cross-regional ML generalisation is **Experimental / Insufficiently Validated** due to severe cross-state domain shift (`Macro-F1: 0.26–0.42` between UP and Maharashtra), dataset-source shortcutting (`98.97%` UP vs MH separability), and under-represented minority classes (`Nitrogen High = 12`, `Phosphorus High = 8`).

---

## 2. Ontario (`OTSP`) Regional Generalisation (Held-Out 101 Farms, `n = 302`)

| Nutrient | Dummy Macro-F1 | Active XGBoost Acc / Macro-F1 | Tuned XGBoost (Ratio Features) | Tuned ExtraTrees | Tuned RandomForest |
|---|---:|---:|---:|---:|---:|
| **N** | `0.2299` | **`0.8013 / 0.7877`** | `0.7799` | `0.7760` (`0.7853` cal) | `0.7626` |
| **P** | `0.2038` | **`0.6060 / 0.5672`** | `0.5467` | `0.5479` | `0.5301` |
| **K** | `0.2261` | **`0.6523 / 0.6513`** | `0.6341` | `0.6232` | `0.6235` |

- **Per-Class Held-Out F1 (Active XGBoost):**
  - **N:** Low `0.716` (`n=53`), Medium `0.811` (`n=159`), High `0.836` (`n=90`)
  - **P:** Low `0.649` (`n=98`), Medium `0.309` (`n=71`), High `0.743` (`n=133`)
  - **K:** Low `0.700` (`n=51`), Medium `0.545` (`n=96`), High `0.709` (`n=155`)

---

## 3. Indian Cross-State & Leave-One-Region-Out Generalisation

| Validation Protocol | `n` | N Macro-F1 | P Macro-F1 | K Macro-F1 | Interpretation |
|---|---:|---:|---:|---:|---|
| Pooled 75/25 Stratified (`AgriNet + Pune`) | 97 test | `0.9405` | `0.7751` | `0.8330` | **Inflated** by `98.97%` source separability & `24` duplicate vectors |
| **External `AgriNet (UP) -> Pune (MH)`** | 122 / 56 | — | **`0.4179`** | **`0.2639`** | Severe cross-state domain shift |
| **External `Pune (MH) -> AgriNet (UP)`** | 257 | `1.0000` *(1 class)* | **`0.3393`** | **`0.2727`** | Overconfident (`94.8%` wrong P confidence) |
| **5-Region LORO Range** | 15–257 | `0.0905–1.000` | `0.1818–0.4481` | `0.2727–0.3889` | Insufficient multi-state generalisation |

---

## 4. Calibration, Uncertainty & Domain Safeguards
- **Calibration Status:** Sigmoid calibration (`CalibratedClassifierCV`) improved multiclass Brier scores on OTSP (`N: 0.2978 -> 0.2882`, `P: 0.5273 -> 0.5069`, `K: 0.4516 -> 0.4352`). Calibrated artifacts are stored separately in `models/npk_deficiency_optimized/` and **not** connected to production inference pending explicit approval.
- **API Safeguards Added (`app/services/npk_xgboost.py`, `app/routers/npk_deficiency.py`):**
  - Missing `region` is **not** treated as Ontario (`uncertain = True` + warning).
  - Unfamiliar regions (e.g., `India`) emit explicit experimental warnings and set `uncertain = True`.
  - Out-of-domain numeric inputs outside OTSP observed min–max bounds emit explicit OOD warnings and set `uncertain = True`.

