# Final Indian NPK Generalisation & Reliability Audit

**Audit Verdict:**  
- **Do NOT claim pan-Indian generalisation or production readiness.**  
- The previously reported high within-India stratified Macro-F1 scores (`N: 0.940`, `P: 0.775`, `K: 0.833` on `n = 97`) are **heavily inflated by dataset-source shortcutting (`98.97%` UP vs Maharashtra separability), exact feature duplicates (`24/387` rows), and tiny minority-class test supports (`N High = 3`, `P High = 2`)**.  
- Under rigorous **cross-state** and **Leave-One-Region-Out (LORO)** validation, Indian ML generalisation collapses to **`0.18–0.45` Macro-F1** for P and K, with **severe out-of-distribution overconfidence** (`94.8%` mean confidence on wrong P predictions).

---

## 1. Dataset-Level Sample Counts & Overlap / Leakage Audit

- **Total Harmonized Indian Samples:** `387`
  - **AgriNet (KVK IVRI Bareilly, Uttar Pradesh):** `257` samples (`100%` `Low` N)
  - **Pune SHC (Maharashtra, deduplicated physical samples):** `130` samples across `Mawal (41)`, `Haveli (38)`, `Indapur (36)`, `Bhor (10)`, `Khed (4)`, `Pune unspecified (1)`.
- **Exact Feature Duplicates (`8` harmonized features `pH, OC, S_cat, Zn_cat, B_cat, Fe_cat, Mn_cat, Cu_cat`):** **`24` duplicate rows** (`50` duplicate `(pH, OC)` pairs).
- **Train/Test Feature Overlap in the 75/25 Stratified Split (`test n = 97`):**
  - `N`: `8` test rows had exact 8-feature matches in the training split.
  - `P`: `5` test rows had exact 8-feature matches in the training split.
  - `K`: `10` test rows had exact 8-feature matches in the training split.
- **Dataset-Source Shortcutting Test:** An XGBoost classifier trained solely to predict `dataset == pune_shc` vs `agrinet_bareilly` from the 8 SHC features achieved **`98.97%` accuracy**. Because `AgriNet` is `100% Low N` (`257/257`) while `Pune SHC` contains `Medium` and `High` N/P/K, pooled stratified evaluation leaks geographic/source identity as a proxy for nutrient status.

---

## 2. Minority-Class Per-Class Evaluation (`n = 97` Stratified Split)

| Nutrient | Class | Test Support | Precision | Recall | F1 | Validation Status |
|---|---|---:|---:|---:|---:|---|
| **N** | Low | 83 | 1.000 | 0.952 | 0.975 | Inflated by UP source shortcut |
| **N** | Medium | 11 | 0.733 | 1.000 | 0.846 | **Insufficiently validated** (small n=11, single district) |
| **N** | **High** | **3** | 1.000 | 1.000 | 1.000 | **Insufficiently validated** (`12` total, `3` test) |
| **P** | Low | 46 | 0.875 | 0.913 | 0.894 | Source-confounded |
| **P** | Medium | 49 | 0.909 | 0.816 | 0.860 | Source-confounded |
| **P** | **High** | **2** | **0.400** | 1.000 | **0.571** | **Insufficiently validated** (`8` total, `2` test) |
| **K** | Low | 28 | 0.923 | 0.857 | 0.889 | Source-confounded |
| **K** | Medium | 51 | 0.913 | 0.824 | 0.866 | Source-confounded |
| **K** | **High** | **18** | **0.640** | 0.889 | **0.744** | Moderate support, single district (Pune only) |

**Confusion Matrices (`[Low, Medium, High]`):**
- **N:** `[[79, 4, 0], [0, 11, 0], [0, 0, 3]]` (Brier = `0.0695`)
- **P:** `[[42, 4, 0], [6, 40, 3], [0, 0, 2]]` (Brier = `0.2165`)
- **K:** `[[24, 3, 1], [1, 42, 8], [1, 1, 16]]` (Brier = `0.2129`)

---

## 3. Stronger External & Leave-One-Region-Out (LORO) Validation

### A. Cross-State Bidirectional Validation
1. **AgriNet (UP, `n = 257`) -> Pune SHC (Maharashtra):**
   - **P (`257 -> 122`, Low vs Medium):** Accuracy = `0.4836`, Macro-F1 = **`0.4179`** (`CM = [[50, 10], [53, 9]]`)
   - **K (`257 -> 56`, Low vs Medium):** Accuracy = `0.3036`, Macro-F1 = **`0.2639`** (`CM = [[2, 8], [31, 15]]`)
2. **Pune SHC (Maharashtra, `n = 130`) -> AgriNet (UP, `n = 257`):**
   - **N:** Accuracy = `1.0000`, Macro-F1 = `1.0000` *(Trivial: AgriNet has `257/257` Low N only; no Medium/High N exists to test discrimination.)*
   - **P:** Accuracy = `0.5136`, Macro-F1 = **`0.3393`** (`CM = [[0, 125, 0], [0, 132, 0], [0, 0, 0]]` — predicted `Medium` for all 257 samples)
   - **K:** Accuracy = `0.3774`, Macro-F1 = **`0.2727`** (`CM = [[66, 17, 17], [90, 31, 36], [0, 0, 0]]`)

### B. Leave-One-Region-Out (LORO) Validation Across 5 Regions

| Held-Out Region | `n` | N Acc / Macro-F1 | P Acc / Macro-F1 | K Acc / Macro-F1 |
|---|---:|---:|---:|---:|
| **Bareilly (UP)** | 257 | `1.0000 / 1.0000` *(1 class)* | `0.5136 / 0.3393` | `0.3774 / 0.2727` |
| **Mawal (MH)** | 41 | `0.6585 / 0.6283` | `0.3415 / 0.3056` | `0.4390 / 0.3350` |
| **Haveli (MH)** | 38 | `0.1053 / 0.0905` | `0.2368 / 0.1818` | `0.4211 / 0.2795` |
| **Indapur (MH)** | 36 | `0.5556 / 0.3009` | `0.4167 / 0.3292` | `0.6667 / 0.3571` |
| **Pune_Other (Bhor+Khed+Pune)** | 15 | `0.8667 / 0.6333` | `0.4667 / 0.4481` | `0.4667 / 0.3889` |

---

## 4. Model Reliability & Out-of-Distribution (OOD) Confidence

- **In-Domain vs Cross-State Reliability:** While within-India Brier scores appear low (`0.0695–0.2165`), out-of-state confidence is **severely miscalibrated**:
  - When `Pune -> AgriNet` failed on Phosphorus (`125` Low samples misclassified as Medium), the model's **mean confidence on wrong predictions was `0.948` (94.8%)**.
  - On Potassium (`Pune -> AgriNet`), mean confidence on wrong predictions was `0.615` (`61.5%`).
- **Conclusion:** Confidence thresholds (`0.55`) cannot catch confident OOD errors across distinct Indian soil orders (alluvial vs basaltic/black soils).

---

## 5. Final Classification & Remaining Data Requirements

- **Current Status of Indian ML Generalisation:** **Experimental / Insufficiently Validated.**
- **Active SoilSense AI Recommendation:**
  - For **Indian soil tests with measured `N, P, K`**, rely on the deterministic **rule-based USDA/FAO/ICAR classifier** (`POST /api/ml/predict-nutrient-deficiency`).
  - Keep `POST /api/ml/predict-nutrient-deficiency-xgb` explicitly labelled **`experimental_ml`** (trained on Ontario `OTSP` `n = 1,511`, validated within Ontario only).
- **Data Required for True Pan-Indian ML Generalisation:**
  - Minimum `>= 500` unique, deduplicated physical Soil Health Card samples per agro-climatic zone across `>= 5` Indian states.
  - Balanced representation of `Low`, `Medium`, and `High` classes for **all three** nutrients (`>= 100` samples per class per region).
  - Consistent numerical lab values (`pH, EC, OC %, N/P/K kg/ha`, soil texture/type, and crop) rather than coarse categorical micronutrient buckets.

