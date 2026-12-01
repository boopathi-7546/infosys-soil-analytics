# Indian NPK External Validation Report

## 1. Datasets & Geographic Coverage
- **AgriNet (KVK IVRI Bareilly, Uttar Pradesh):** `n = 257` lab-tested Soil Health Card samples (`N, P, K` in `kg/ha`, `pH`, `OC %`, `EC`, `S, Zn, B, Fe, Mn, Cu`).
- **Pune SHC (Maharashtra — 5 sub-districts: Mawal, Haveli, Indapur, Bhor, Khed):** `n = 130` unique physical Soil Health Card samples (deduplicated from `1,682` crop-advice rows to eliminate sample duplication leakage).
- **Combined Indian SHC Dataset:** `n = 387` samples across **2 Indian states** (Uttar Pradesh and Maharashtra).

---

## 2. Combined Indian SHC Evaluation (`n = 387`, Stratified 75/25 Split, `test = 97`)

Using only harmonized SHC features present in both datasets (`pH`, `OC`, `S_cat`, `Zn_cat`, `B_cat`, `Fe_cat`, `Mn_cat`, `Cu_cat`):

| Nutrient | Class Counts (`n = 387`) | Dummy Acc / Macro-F1 | Random Forest Acc / Macro-F1 | XGBoost Acc / Macro-F1 | XGBoost Confusion Matrix |
|---|---|---:|---:|---:|---|
| **N** | Low: 330, Med: 45, High: 12 | `0.8557 / 0.3074` | `0.8545` (F1) | **`0.9588 / 0.9405`** | `[[79, 4, 0], [0, 11, 0], [0, 0, 3]]` |
| **P** | Low: 185, Med: 194, High: 8 | `0.5052 / 0.2237` | `0.7682` (F1) | **`0.8660 / 0.7751`** | `[[42, 4, 0], [6, 40, 3], [0, 0, 2]]` |
| **K** | Low: 110, Med: 203, High: 74 | `0.5258 / 0.2297` | **`0.8519`** (F1) | `0.8454 / 0.8330` | `[[24, 3, 1], [1, 42, 8], [1, 1, 16]]` |

---

## 3. Cross-State Generalisation Test (`AgriNet UP -> Pune Maharashtra`)

To test true **out-of-state Indian generalisation** without any geographic leakage, models were trained exclusively on **AgriNet (`n = 257`, Bareilly UP)** and evaluated on **Pune SHC (`Maharashtra`)** for `Low` vs `Medium` classes:

| Target | Train (`UP`) -> Test (`MH`) | Accuracy | Macro-F1 | Confusion Matrix (`[Low, Medium]`) |
|---|---:|---:|---:|---|
| **P** | `257 -> 122` | `0.4836` | `0.4179` | `[[50, 10], [53, 9]]` |
| **K** | `257 -> 56` | `0.3036` | `0.2639` | `[[2, 8], [31, 15]]` |

### Critical Generalisation Findings & Limitations
1. **Severe Cross-State Domain Shift:** While stratified within-India evaluation achieves high F1 (`0.78–0.94`), training on Bareilly (Indo-Gangetic alluvial soil) and testing on Pune (Deccan basaltic soil) drops Macro-F1 to `0.418` (P) and `0.264` (K).
2. **Nitrogen Class Limitation:** AgriNet contains **0 Medium** and **0 High** Nitrogen samples (`100% Low`), and Pune SHC contains only `12` High-N samples (`3` in test).
3. **Required Data for Production Indian Generalisation:** Multi-state, multi-season Indian Soil Health Card records (`>= 500` unique physical samples per agro-climatic zone) with full numerical `N, P, K, pH, OC, EC, texture` measurements are required before claiming pan-Indian ML generalisation.

