# Phase E3 — Controlled NPK Image + Tabular Hybrid Pilot Report

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Script:** [`ml/run_phase_e3_controlled_npk.py`](../../ml/run_phase_e3_controlled_npk.py)  
**Dataset:** `data/external_benchmarks/controlled_npk_50/PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results.zip` (`Zenodo 10.5281/zenodo.22485202`, `CC BY 4.0`, `n = 50` physical soil-extract samples `U1..U50`)

---

## 1. Protocol, Anti-Leakage & Rare-Class Disclosures

- **Identical 5 Outer Folds (`Final_Physical_Sample_Fold_Assignment.csv`):** Fold 1 (`11`), Fold 2 (`9`), Fold 3 (`10`), Fold 4 (`10`), Fold 5 (`10`); `0` sample leakage across folds; `random_state = 42`.
- **Training-Fold-Only Preprocessing:** `SimpleImputer(median)`, `StandardScaler`, `PCA(n_components=8)` on `1280-D` frozen ImageNet `EfficientNet-B0` embeddings, and `class_weight="balanced"` are fitted **strictly inside each outer training fold** (`4` folds) with zero outer-test tuning.
- **Zero Target-Derived Inputs:**
  - `N_class`: Lab inputs = `["lab_PHOSPHORUS", "lab_POTASSIUM", "lab_depth_0_15"]` (`NITROGEN` excluded).
  - `P_class`: Lab inputs = `["lab_NITROGEN", "lab_POTASSIUM", "lab_depth_0_15"]` (`PHOSPHORUS` excluded).
  - `K_class`: Lab inputs = `["lab_NITROGEN", "lab_PHOSPHORUS", "lab_depth_0_15"]` (`POTASSIUM` excluded).
  - `RED/GREEN/BLUE` from the Excel table are image-derived and excluded from Experiment B (Tabular-Only).
- **Rare-Class & Absent-Fold Disclosures:**
  1. **Single `Low` Nitrogen Sample (`U4`, `15–30 cm`, `NITROGEN=0.119`):** Located in **Outer Fold 2** test set. Fold 2's training set (`41` samples) contains **`0` `Low` Nitrogen samples**, so no model can learn `Low` N out-of-fold on Fold 2 (`0 / 1` recall across all models).
  2. **Phosphorus (`41 Low / 6 Med / 3 High`):** Only `3` `High` P samples exist (`1` each in Folds 1, 3, 4; **`0` in Folds 2 & 5**).
  3. **Potassium (`22 Med / 22 High / 6 Low`):** `Low` has `1–2` test samples per fold.

---

## 2. Pooled Out-of-Fold & Fold-Wise (`mean ± std`) Comparison (`n = 50`)

| Target | Model | Pooled Acc | Pooled Bal-Acc | Pooled Macro-F1 | Fold Acc (`mean ± std`) | Fold Macro-F1 (`mean ± std`) |
|---|---|---:|---:|---:|---:|---:|
| **N** | `Majority` | `0.6200` | `0.3333` | `0.2551` | `0.6143 ± 0.0994` | `0.3576 ± 0.0785` |
| **N** | `A_Image_Linear` | `0.6200` | `0.3955` | `0.4002` | `0.6148 ± 0.1082` | `0.5075 ± 0.1899` |
| **N** | `A_Image_RF` | `0.5400` | `0.3680` | `0.3611` | `0.5380 ± 0.1077` | `0.4531 ± 0.1357` |
| **N** | `B_Tabular_Linear` | `0.4600` | `0.3250` | `0.3598` | `0.4679 ± 0.1298` | `0.3474 ± 0.1048` |
| **N** | `B_Tabular_RF` | `0.6000` | `0.3925` | `0.3917` | `0.6061 ± 0.1266` | `0.4948 ± 0.1354` |
| **N** | **`C_Hybrid_Linear`** | **`0.6200`** | **`0.4110`** | **`0.4127`** | `0.6202 ± 0.1122` | `0.5428 ± 0.1709` |
| **N** | `C_Hybrid_RF` | `0.5600` | `0.3632` | `0.3627` | `0.5580 ± 0.1252` | `0.4493 ± 0.1513` |
| **P** | `Majority` | `0.8200` | `0.3333` | `0.3004` | `0.8232 ± 0.0640` | `0.3635 ± 0.0889` |
| **P** | `A_Image_Linear` | `0.7000` | `0.3320` | `0.3354` | `0.7028 ± 0.1732` | `0.3425 ± 0.1154` |
| **P** | `A_Image_RF` | `0.7200` | `0.3401` | `0.3357` | `0.7210 ± 0.0701` | `0.3433 ± 0.0727` |
| **P** | `B_Tabular_Linear` | `0.2800` | `0.4065` | `0.2470` | `0.2804 ± 0.1597` | `0.2362 ± 0.1501` |
| **P** | **`B_Tabular_RF`** | **`0.7600`** | **`0.4512`** | **`0.4512`** | `0.7669 ± 0.1321` | `0.5124 ± 0.1837` |
| **P** | `C_Hybrid_Linear` | `0.6800` | `0.3713` | `0.3589` | `0.6847 ± 0.1837` | `0.4112 ± 0.1786` |
| **P** | `C_Hybrid_RF` | `0.7600` | `0.3564` | `0.3543` | `0.7632 ± 0.0964` | `0.3586 ± 0.0966` |
| **K** | `Majority` | `0.4000` | `0.3030` | `0.2808` | `0.4016 ± 0.0256` | `0.1909 ± 0.0086` |
| **K** | `A_Image_Linear` | `0.5800` | `0.4394` | `0.4240` | `0.5762 ± 0.1286` | `0.4233 ± 0.0977` |
| **K** | `A_Image_RF` | `0.4800` | `0.4040` | `0.4060` | `0.4717 ± 0.1355` | `0.3772 ± 0.1216` |
| **K** | `B_Tabular_Linear` | `0.4800` | `0.6061` | `0.4754` | `0.4820 ± 0.0819` | `0.4573 ± 0.0970` |
| **K** | `B_Tabular_RF` | `0.4200` | `0.4798` | `0.4204` | `0.4194 ± 0.1130` | `0.3973 ± 0.1462` |
| **K** | **`C_Hybrid_Linear`** | **`0.6000`** | `0.4949` | **`0.5110`** | `0.5925 ± 0.1277` | `0.4519 ± 0.1194` |
| **K** | `C_Hybrid_RF` | `0.5400` | `0.4495` | `0.4497` | `0.5259 ± 0.2405` | `0.4005 ± 0.1843` |

---

## 3. Per-Class Metrics & Confusion Matrices (`["Low", "Medium", "High"]`)

- **N (`C_Hybrid_Linear`, Macro-F1 `0.4127`):** `Low` (`0.0000`, `0/1`), `Medium` (`P=0.5000, R=0.5556, F1=0.5263`), `High` (`P=0.7500, R=0.6774, F1=0.7119`); CM: `[[0, 1, 0], [1, 10, 7], [1, 9, 21]]`.
- **P (`B_Tabular_RF`, Macro-F1 `0.4512`):** `Low` (`P=0.8537, R=0.8537, F1=0.8537`), `Medium` (`P=0.5000, R=0.5000, F1=0.5000`), `High` (`0.0000`, `0/3`); CM: `[[35, 3, 3], [3, 3, 0], [3, 0, 0]]`.
- **K (`C_Hybrid_Linear`, Macro-F1 `0.5110`):** `Low` (`P=1.0000, R=0.1667, F1=0.2857`), `Medium` (`P=0.5769, R=0.6818, F1=0.6250`), `High` (`P=0.6087, R=0.6364, F1=0.6222`); CM: `[[1, 3, 2], [0, 15, 7], [0, 8, 14]]`.
- **Visualizations:** [`cm_n_comparison.png`](cm_n_comparison.png), [`cm_p_comparison.png`](cm_p_comparison.png), [`cm_k_comparison.png`](cm_k_comparison.png).

---

## 4. Non-Causal Feature-Contribution Analysis (`C_Hybrid_RF`)

Mean non-negative outer-test permutation importance (`Macro-F1` drop, `n_repeats=20` on the `29` post-PCA features):
- **N:** Image group (`0.1007`) vs. Structured Lab group (`0.0164`) — [`feature_contributions_n.png`](feature_contributions_n.png)
- **P:** Image group (`0.0630`) vs. Structured Lab group (`0.0065`) — [`feature_contributions_p.png`](feature_contributions_p.png)
- **K:** Image group (`0.2670`) vs. Structured Lab group (`0.0336`) — [`feature_contributions_k.png`](feature_contributions_k.png)

**Interpretation (Non-Causal):** On `N` and `K`, combining image and lab features in `C_Hybrid_Linear` yielded modest Macro-F1 gains (`0.4127` vs `0.4002` for N; `0.5110` vs `0.4754` for K). On `P`, `B_Tabular_RF` (`0.4512`) outperformed `C_Hybrid_RF` (`0.3543`) because adding `26` image features on `40` training samples diluted tree splits under extreme `41/6/3` imbalance.

---

## 5. Limitations & Non-Generalization Disclaimer

1. **No Generalization Claim:** `n = 50` controlled soil-extract images cannot support field-level, raw-soil, or Indian Soil Health Card generalization claims.
2. **Modality Distinction:** Liquid soil extracts under `12 W` LED black-box lighting do not transfer to smartphone photos of raw field soil.
3. **Artifacts Saved:** `phase_e3_metrics.json`, `phase_e3_summary.csv`, `phase_e3_fold_results.csv`, `phase_e3_oof_predictions.csv`, `cm_{n,p,k}_comparison.png`, and `feature_contributions_{n,p,k}.png`.

