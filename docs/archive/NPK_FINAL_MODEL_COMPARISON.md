# NPK Final Model Comparison

## 1. Ontario Topsoil (`OTSP`, Held-Out 101 Farms, `n = 302`)

| Nutrient | Baseline Dummy Macro-F1 | Original XGBoost Macro-F1 (Active) | Tuned XGBoost (Ratio Features) | Tuned Random Forest | Tuned Extra Trees | Tuned HistGradientBoosting | Best Model (Held-Out Test) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Nitrogen (N)** | `0.2299` | **`0.7877`** | `0.7799` | `0.7626` | `0.7760` (`0.7853` cal) | `0.7714` | **Original XGBoost (`0.7877`)** |
| **Phosphorus (P)** | `0.2038` | **`0.5672`** | `0.5467` | `0.5301` | `0.5479` | `0.5371` | **Original XGBoost (`0.5672`)** |
| **Potassium (K)** | `0.2261` | **`0.6513`** | `0.6341` | `0.6235` | `0.6232` | `0.6017` | **Original XGBoost (`0.6513`)** |

*Note: On 5-fold CV with engineered ratio features, `ExtraTrees` ranked 1st for N (`0.8107`), `XGBoost` 1st for P (`0.5789`), and `RandomForest` 1st for K (`0.6468`), but the simpler baseline feature set generalized better on the independent 101-farm held-out test set.*

---

## 2. Indian SHC (`AgriNet + Pune SHC`, `n = 387`, Stratified 75/25 Split)

| Nutrient | Dummy Macro-F1 | Random Forest Macro-F1 | XGBoost Macro-F1 | Best Within-India Model |
|---|---:|---:|---:|---|
| **Nitrogen (N)** | `0.3074` | `0.8545` | **`0.9405`** | **XGBoost (`0.9405`)** |
| **Phosphorus (P)** | `0.2237` | `0.7682` | **`0.7751`** | **XGBoost (`0.7751`)** |
| **Potassium (K)** | `0.2297` | **`0.8519`** | `0.8330` | **Random Forest (`0.8519`)** |

---

## 3. Active System Architecture in SoilSense AI
- **`POST /api/ml/predict-nutrient-deficiency`:** Preserved deterministic USDA/FAO/ICAR rule-based classifier (`model_maturity: "rule_based"`).
- **`POST /api/ml/predict-nutrient-deficiency-xgb`:** Active OTSP-trained XGBoost N/P/K classifiers (`model_maturity: "experimental_ml"`) with `SHAP TreeExplainer` explanations and uncertainty/missing-feature warnings.

