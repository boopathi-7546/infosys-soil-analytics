# Hybrid Model Performance Analysis (Phase 4)

**Date:** 2026-12-08  
**Important Methodological Rule:** Metrics from different datasets (`phase_d2_clean` RGB, `OTSP` Ontario tabular, `AgriNet`/`Pune` Indian SHC, `controlled_npk_50` liquid extracts) are **never** directly comparable as if evaluated on the same cohort. Each benchmark is reported separately with its exact sample size, origin, and limitations.

---

## 1. Cross-Model Summary Table (Distinct Cohorts — Not Directly Comparable)

| Model | Dataset & Origin | Modality | Split (Train / Val / Test) | Accuracy | Macro-F1 | Weighted-F1 | Limitations |
|---|---|---|---|---:|---:|---:|---|
| **Soil Type CNN (`EfficientNet-B0`)** | `phase_d2_clean` (6 soil classes) | Raw RGB Soil Images | `843 / 181 / 181` (`1,205` total) | `91.71%` | — | — | Predicts soil type, not NPK deficiency; 0 lab chemistry. |
| **Soil Texture CNN (`EfficientNet-B0`)** | `soil_texture_92k` (`zenodo.20404766`) | RGB Texture Patches | Grouped (`246` parents) | `90.24%` | — | — | Patch-level texture; not Indian lab particle-size assay. |
| **XGBoost N (`n_model.joblib`)** | `OTSP` (Ontario, Canada, `504` farms) | Tabular Chemistry | `1,209 / — / 302` (`101` test farms) | — | `0.7877` | — | Ontario domain; `experimental_ml`; degrades on Indian SHC. |
| **XGBoost P (`p_model.joblib`)** | `OTSP` (Ontario, Canada, `504` farms) | Tabular Chemistry | `1,206 / — / 302` (`101` test farms) | — | `0.5672` | — | Moderate P accuracy; cross-state Indian LORO `0.18–0.45`. |
| **XGBoost K (`k_model.joblib`)** | `OTSP` (Ontario, Canada, `504` farms) | Tabular Chemistry | `1,209 / — / 302` (`101` test farms) | — | `0.6513` | — | Ontario domain; requires Indian calibration. |
| **Indian Cross-State Tabular (`AgriNet <-> Pune`)** | Bareilly UP (`257`) ↔ Pune MH (`130`) | Tabular Indian SHC | Cross-region external | — | `0.2639–0.4179` | — | Strong regional domain shift between UP and MH. |
| **Hybrid Indian (`HybridNPKFusionNet`)** | `verified_paired_indian.csv` (`soildb`) | Raw-Soil RGB + Non-Leaking Lab | **`0 / 0 / 0`** | **Blocked** | **Blocked** | **Blocked** | `0` genuine Indian pairs (`min_required = 50`). |

---

## 2. Controlled 3-Way Pilot Comparison (`controlled_npk_50`, `n = 50` Liquid Soil Extracts)

Evaluated on **identical** 5 outer physical-sample folds (`11 / 9 / 10 / 10 / 10`) from `reports/phase_e3_controlled_npk/phase_e3_summary.csv`:

| Nutrient | Model | Pooled Acc | Pooled Bal-Acc | Pooled Macro-F1 | Fold Macro-F1 (Mean ± Std) |
|---|---|---:|---:|---:|---|
| **N** (`31H/18M/1L`) | `Majority` | `0.6200` | `0.3333` | `0.2551` | `0.3576 ± 0.0785` |
| **N** | `A_Image_Linear` | `0.6200` | `0.3955` | `0.4002` | `0.5075 ± 0.1899` |
| **N** | `B_Tabular_RF` | `0.6000` | `0.3925` | `0.3917` | `0.4948 ± 0.1354` |
| **N** | `C_Hybrid_Linear` | **`0.6200`** | **`0.4110`** | **`0.4127`** | `0.5428 ± 0.1709` |
| **P** (`41L/6M/3H`) | `Majority` | `0.8200` | `0.3333` | `0.3004` | `0.3635 ± 0.0889` |
| **P** | `A_Image_RF` | `0.7200` | `0.3401` | `0.3357` | `0.3433 ± 0.0727` |
| **P** | **`B_Tabular_RF`** | **`0.7600`** | **`0.4512`** | **`0.4512`** | **`0.5124 ± 0.1837`** |
| **P** | `C_Hybrid_Linear` | `0.6800` | `0.3713` | `0.3589` | `0.4112 ± 0.1786` |
| **K** (`22M/22H/6L`) | `Majority` | `0.4000` | `0.3030` | `0.2808` | `0.1909 ± 0.0086` |
| **K** | `A_Image_Linear` | `0.5800` | `0.4394` | `0.4240` | `0.4233 ± 0.0977` |
| **K** | `B_Tabular_Linear` | `0.4800` | `0.6061` | `0.4754` | `0.4573 ± 0.0970` |
| **K** | **`C_Hybrid_Linear`** | **`0.6000`** | `0.4949` | **`0.5110`** | `0.4519 ± 0.1194` |

---

## 3. Key Scientific Conclusions

1. **Hybrid Fusion Is Not Consistently Superior:** On `controlled_npk_50`, `C_Hybrid_Linear` improves Macro-F1 slightly on `K` (`+0.0356` over `B_Tabular_Linear`, `+0.0870` over `A_Image_Linear`) and marginally on `N` (`+0.0125` over `A_Image_Linear`, tied accuracy `0.6200`), **but degrades on `P`** (`0.3589` vs `B_Tabular_RF = 0.4512`) due to `82%` `Low` class imbalance and 26-feature dimensionality dilution.
2. **High Variance Across Folds:** `fold_macro_f1_std` is `0.17–0.19` at `n=50`, with overlapping Wilson 95% confidence intervals.
3. **Geographic Domain Shift Is Severe:** Ontario `OTSP` models do not transfer reliably to Indian SHC soils (`Macro-F1 0.26–0.42` cross-state).
4. **Indian Raw-Soil Hybrid Verdict:** Remains **untrained and unproven** until `>= 50–300` genuine paired Indian samples across `>= 15–20` farms are collected.

