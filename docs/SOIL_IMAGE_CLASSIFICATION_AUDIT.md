# Soil Image Classification Audit (Phase C1)

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Audit Complete — **No model training started; `best_model.pth` checkpoint untouched.**

---

## 1. Existing `EfficientNet-B0` Soil Classifier Audit

Inspected from `app/services/soil_classifier.py`, `models/soil_classifier/class_names.json`, and `models/soil_classifier/metrics.json`:

- **Architecture:** `torchvision.models.efficientnet_b0` with linear head (`num_classes = 6`), `224×224` deterministic resize, ImageNet mean/std normalization (`IMAGENET_MEAN`, `IMAGENET_STD`), `best_epoch = 7`.
- **Classes (`6`):** `alluvial_soil`, `black_soil`, `clay_soil`, `laterite_soil`, `red_soil`, `sandy_soil`.
- **Explainability:** Grad-CAM heatmap generation is integrated into the live CNN prediction service (`app/services/soil_classifier.py` + `app/routers/`) and must be **preserved without regression**.
- **Current Held-Out Test Performance (`n = 206` test images):**
  - **Overall Accuracy:** `89.81%` (`0.8981`)
  - **Macro-F1:** `0.8899` (Macro Precision `0.8838`, Macro Recall `0.9050`)
  - **Weighted-F1:** `0.8989`
- **Observed Per-Class Weaknesses (`metrics.json`):**
  1. **Severe minority-class scarcity:** `sandy_soil` has only **`9` test samples** (`clay_soil` `18`, `laterite_soil` `33`, `red_soil` `40`, `alluvial_soil` `52`, `black_soil` `54`).
  2. **Confusions:** `alluvial_soil` recall is **`76.92%`** (`40/52` — `7` misclassified as `laterite_soil`, `4` as `clay_soil`). `laterite_soil` precision is **`75.61%`** and `clay_soil` precision is **`77.27%`**.

---

## 2. Existing & Candidate Soil-Image Datasets (Strictly Separate from Lab NPK)

| Dataset | Source / DOI | Licence | Images & Classes | Role in Phase C1 |
|---|---|---|---|---|
| **Current `data/raw/` Combined Sources** (`data/sources.csv`) | `Phantom-fs/Soil-Classification-Dataset` (`CC BY-NC 4.0`, `900`), Kaggle `prasanshasatpathy/soil-types` (`CC0`, `395`), Wikimedia Commons (`60`) | `CC BY-NC 4.0` / `CC0` / `CC BY-SA` | `1,355` raw (`alluvial`, `black`, `clay`, `laterite`, `red`, `sandy`) | Baseline `EfficientNet-B0` training/eval corpus |
| **92k Soil Texture Image Patch Dataset** (`data/DATASET_MANIFEST.csv`) | Zenodo `10.5281/zenodo.20404766` (already in `data/external/`) | **CC BY 4.0** | `92,050` (`224×224` RGB patches: `Clay`, `Loam`, `Sand`) | **High-value texture pretraining / `sandy_soil` & `clay_soil` augmentation** (keep texture classes distinct from Indian pedological soil types unless mapped carefully) |
| **SoilClass** | Mendeley Data (*Dhal et al.*) | **CC BY 4.0** | `552` mobile RGB images (`Type 1–5`) | External visual benchmark only (requires class mapping check) |
| **Kaggle `jayaprakashpondy/soil-image-dataset`** | Kaggle | **Unknown (not specified)** | `~1,555` (`Alluvial`, `Black`, `Clay`, `Red`) | **Hold / Do not use for redistribution** unless licence is clarified |
| **MPLD Maize Leaf (`10.5281/zenodo.10041514`)** | Zenodo (in `data/external/`) | **CC BY 4.0** | `20,892` maize **leaf** images | **Exclude from soil-type classifier** (plant foliage, not soil) |

---

## 3. Scientific Boundary & Improvement Opportunities

- **Strict Scientific Claim Boundary:** **Soil-image classification (`EfficientNet-B0`) predicts visual soil type/texture (`alluvial`, `black`, `clay`, `laterite`, `red`, `sandy`) — it does NOT predict laboratory N, P, or K concentrations.**
- **Safe Improvements to Evaluate in Phase C2:**
  1. **Deduplication & Leakage Audit on `data/raw/` & `data/processed/`:** Use perceptual/MD5 hashing before splitting so near-duplicate augmented crops never leak across train/val/test.
  2. **Class-Balanced Loss / Focal Loss + Targeted `sandy_soil` & `clay_soil` Expansion:** Address `alluvial_soil` ↔ `laterite_soil` / `clay_soil` confusion and low `sandy_soil` support (`n = 9` in test).
  3. **Texture-Transfer Pretraining (`zenodo.20404766`):** Evaluate whether pretraining `EfficientNet-B0` on the `92k` `Clay/Loam/Sand` patches (`CC BY 4.0`) before fine-tuning on the 6-class Indian soil dataset improves Macro-F1 and Grad-CAM localization.
  4. **Grad-CAM Preservation:** Any candidate checkpoint must be evaluated in an experimental directory (`models/experiments/`) and verified to preserve `SoilClassifier` Grad-CAM target-layer hooks before any promotion.

