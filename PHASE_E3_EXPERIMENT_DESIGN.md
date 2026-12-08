# Phase E3 — Controlled NPK Image + Tabular Hybrid Pilot: Experiment Design

**Branch:** `main` (`HEAD b64b2aa`)  
**Date:** 2026-12-05  
**Dataset:** `data/external_benchmarks/controlled_npk_50/PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results.zip`  
**Reference Verification:** [`CONTROLLED_NPK_50_DATASET_VERIFICATION_REPORT.md`](CONTROLLED_NPK_50_DATASET_VERIFICATION_REPORT.md)  
**Status:** **DESIGN ONLY — Awaiting Explicit Approval Before Implementation or Training**

---

## 1. Experimental Objective & Scope

Evaluate three strictly isolated pilot approaches on the `50` independent physical soil-extract samples (`U1..U50`) from Zenodo `10.5281/zenodo.22485202` (*Maqsood et al., 2026*, `CC BY 4.0`):

- **Experiment A (Image-Only):** Controlled RGB soil-extract photographs (`Extract dataset/U1.jpg..U50.jpg`) + image-derived features (`RED`, `GREEN`, `BLUE`, HSV/LAB/GLCM/LBP or frozen `EfficientNet-B0` `1280-D` embeddings + PCA/Ridge/Logistic head).
- **Experiment B (Tabular-Only):** Only legitimate non-target-leaking structured laboratory measurements (`NITROGEN`, `PHOSPHORUS`, `POTASSIUM` *excluding the target nutrient itself*, plus sampling depth `depth_cm`: `0–15` vs `15–30`).
- **Experiment C (Hybrid):** Concatenation/fusion of Experiment A image features and Experiment B legitimate lab features.

**Strict Scope & Non-Generalization Guardrail:** This pilot tests methodological feasibility on controlled liquid soil-extract photos (`n = 50`). **No field-level, raw-soil, or Indian agricultural Soil Health Card generalization claims will be made.**

---

## 2. Verified Outer-Fold Structure & Class Imbalance

Using the exact `Final_Physical_Sample_Fold_Assignment.csv` (`5` outer folds, `0` sample leakage; Fold 1: `11`, Fold 2: `9`, Fold 3: `10`, Fold 4: `10`, Fold 5: `10` test samples):

### 2.1 Per-Fold Test Class Distributions
| Outer Fold | Test `n` | `N_class` (`High / Med / Low`) | `P_class` (`Low / Med / High`) | `K_class` (`Med / High / Low`) |
|---|---:|---|---|---|
| **1** | `11` | `8 / 3 / 0` | `8 / 2 / 1` | `4 / 6 / 1` |
| **2** | `9` | `4 / 4 / 1` | `8 / 1 / 0` | `4 / 4 / 1` |
| **3** | `10` | `7 / 3 / 0` | `8 / 1 / 1` | `5 / 4 / 1` |
| **4** | `10` | `6 / 4 / 0` | `8 / 1 / 1` | `5 / 4 / 1` |
| **5** | `10` | `6 / 4 / 0` | `9 / 1 / 0` | `4 / 4 / 2` |
| **Total** | **`50`** | **`31 / 18 / 1`** | **`41 / 6 / 3`** | **`22 / 22 / 6`** |

### 2.2 Rare-Class & Zero-Training-Support Analysis (Mandatory Disclosure)
1. **Single `Low` Nitrogen Sample (`U4`, `15–30 cm`, `NITROGEN=0.119`):** Resides in **Outer Fold 2** test set. Consequently, when Fold 2 is held out, **the training set (`41` samples) contains `0` `Low` Nitrogen examples** — making it mathematically impossible for any supervised classifier to predict `N_class='Low'` out-of-fold on Fold 2.
2. **Phosphorus Imbalance (`Low=41, Medium=6, High=3`):** `High` (`3` samples total) is absent from Folds 2 and 5 test sets and has only `2` training examples in Folds 1, 3, and 4.
3. **Potassium (`Medium=22, High=22, Low=6`):** `Low` has `1–2` test samples per fold (`4–5` training samples per fold).

Because of this severe imbalance, **Macro-F1** and **Balanced Accuracy** are the primary imbalance-aware metrics alongside **Accuracy**, **Per-Class Precision/Recall/F1**, and **Confusion Matrices**.

---

## 3. Strict Anti-Leakage & Feature Rules

1. **Zero Target-Derived Inputs:**
   - Predicting **`N_class`**: Tabular inputs = `["PHOSPHORUS", "POTASSIUM", "depth_0_15"]` (`NITROGEN` excluded; `RED/GREEN/BLUE` excluded from Tabular-only because they are image-derived).
   - Predicting **`P_class`**: Tabular inputs = `["NITROGEN", "POTASSIUM", "depth_0_15"]` (`PHOSPHORUS` excluded).
   - Predicting **`K_class`**: Tabular inputs = `["NITROGEN", "PHOSPHORUS", "depth_0_15"]` (`POTASSIUM` excluded).
2. **Image Features (Experiment A & C):**
   - Extract deterministic features from `Extract dataset/U*.jpg` (central 50% crop per `readme_CNN.txt`, e.g., frozen ImageNet `EfficientNet-B0` `1280-D` embeddings reduced via training-fold-only `PCA` + `StandardScaler`, plus color statistics `RGB/HSV/LAB` computed inside each training fold).
3. **Training-Fold-Only Preprocessing:**
   - All `SimpleImputer`, `StandardScaler`, `PCA`, and `class_weight="balanced"` calculations are fitted **strictly inside each outer training fold** (`4` folds) and only `.transform()`ed on the held-out outer test fold.
4. **Identical Test Samples & Baselines:**
   - All three experiments (A, B, C) plus **Majority-Class (`DummyClassifier`)** and **Simple Linear (`LogisticRegression(class_weight='balanced')`)** baselines are evaluated on the exact same `5` outer test folds (`n = 50` pooled OOF + fold-wise `mean ± std`).

---

## 4. Reporting, Explainability & Safety Plan

- **Metrics Reported (Fold-Wise `mean ± std` + Pooled OOF):**
  - Accuracy, Balanced Accuracy, Macro-F1, Per-Class Precision/Recall/F1, and 3×3 Confusion Matrices (`["Low", "Medium", "High"]`).
- **Explainability (Non-Causal):**
  - Inspect permutation importance / standardized coefficients / SHAP (`LinearExplainer` or `TreeExplainer`) on the Hybrid model to measure whether image-derived features and co-measured lab features contribute non-redundant signal, **without making causal agronomic claims**.
- **Isolation & Safety:**
  - All scripts and outputs will live solely under `ml/` (new isolated script) and `reports/phase_e3_controlled_npk/` (new directory).
  - Existing production models, PostgreSQL `soildb`, Indian Soil Health Card datasets, and existing reports remain untouched.

---

**Next Step:** Review this design. Reply with approval to implement and run Phase E3.

