# Phase D1 — Soil Image Classifier Improvement Readiness Audit

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Status:** Read-Only Audit Complete — **No model training; `models/soil_classifier/best_model.pth` (`1B11F7E08C386E85F863C307C8256D8C4998A8F63B39B1A62AE4E03D6E2AC1E5`) untouched.**

---

## 1. Baseline Inspection (`EfficientNet-B0`)

Inspected from `app/services/soil_classifier.py`, `ml/train_cnn.py`, `models/soil_classifier/metrics.json`, and `models/soil_classifier/class_names.json`:

- **Architecture & Training:** `torchvision.models.efficientnet_b0` (ImageNet-pretrained), `224×224` resize, ImageNet normalization, `Weighted CrossEntropyLoss`, `set_seed(42)`, `best_epoch = 7` (`615.13 s` training time).
- **Grad-CAM:** `SoilClassifier.generate_gradcam()` hooks `self.model.features[-1]` to overlay attention heatmaps onto uploaded soil images.
- **Current Held-Out Test Metrics (`n = 206`):**
  - **Accuracy:** `89.81%` (`0.8981`) | **Macro-F1:** `0.8899` | **Weighted-F1:** `0.8989` | **Test Loss:** `0.4039`
  - **Per-Class Performance:**
    - `alluvial_soil` (`n=52`): Precision `0.9302`, Recall **`0.7692`**, F1 `0.8421` (`7` misclassified as `laterite_soil`, `4` as `clay_soil`)
    - `black_soil` (`n=54`): Precision `0.9811`, Recall `0.9630`, F1 `0.9720`
    - `clay_soil` (`n=18`): Precision **`0.7727`**, Recall `0.9444`, F1 `0.8500`
    - `laterite_soil` (`n=33`): Precision **`0.7561`**, Recall `0.9394`, F1 `0.8378`
    - `red_soil` (`n=40`): Precision `0.9737`, Recall `0.9250`, F1 `0.9487`
    - `sandy_soil` (`n=9`): Precision `0.8889`, Recall `0.8889`, F1 `0.8889`

---

## 2. Dataset Integrity, Duplicates & Cross-Split Leakage Audit

### 2.1 `data/raw/` (`1,355` real image files + `.gitkeep` / `sandy_soil_metadata.json`)
- **Counts:** `alluvial_soil: 342`, `black_soil: 355`, `clay_soil: 119`, `laterite_soil: 214`, `red_soil: 265`, `sandy_soil: 60` (plus `sandy_soil_metadata.json` and `.gitkeep` placeholders). Zero corrupted `.jpg`/`.png` image files.
- **Dimensions:** Heterogeneous (`(1160, 522): 153`, `(728, 728): 78`, `(275, 183): 70`, `(225, 225): 30`, `(100, 100): 29`, etc.).
- **Duplicates Found:** `1` exact MD5 duplicate group (`5` extra files) and **`91` perceptual dHash near-duplicate groups (`123` extra files)**.
- **Licensing (`data/sources.csv`):** `Phantom-fs` (`CC BY-NC 4.0`, `900` images), Kaggle `prasanshasatpathy/soil-types` (`CC0`, `395`), Wikimedia Commons (`CC BY-SA 4.0 / CC BY / Public Domain`, `60`).

### 2.2 `data/processed/` (`4,194` `224×224` images: `3,784` train, `203` val, `206` test)
- **CRITICAL LEAKAGE FINDING:** Because `data/raw/` contained `91` perceptual dHash near-duplicate groups before splitting, **`39` perceptual dHash duplicate groups span across `train`, `val`, and `test` in `data/processed/`** (e.g., `test/alluvial_soil/0515c4bffa5d.jpg` and `train/alluvial_soil/2198217b079c.jpg`; `test/alluvial_soil/172694b2d2f1.jpg`, `train/alluvial_soil/6c06df05f673.jpg`, and `val/alluvial_soil/4aeb52eb5903.jpg`).
- **Implication:** The current `89.81%` accuracy is likely **optimistically inflated** by near-duplicate leakage across splits. **All Phase D2 experiments MUST deduplicate `data/raw/` by MD5 + perceptual dHash BEFORE stratified splitting!**

### 2.3 `data/external/soil_texture_92k/extracted/dataset_v3/` (`92,050` `224×224` RGB patches)
- **Counts (`Zenodo 20404766`, `CC BY 4.0`):**
  - `train`: `Clay 24,623`, `Loam 29,082`, `Sand 16,528` (`70,233`)
  - `val`: `Clay 2,012`, `Loam 6,317`, `Sand 2,400` (`10,729`)
  - `test`: `Clay 2,352`, `Loam 6,336`, `Sand 2,400` (`11,088`)

---

## 3. Improvement Readiness & Scientific Appropriateness

1. **Deduplicated Stratified Splitting (Mandatory First Step):** **GO** — Remove exact MD5 + perceptual dHash duplicates from `data/raw/` first, then build a clean, leak-free `70/15/15` stratified split (`seed=42`) and re-benchmark the baseline before claiming any improvement.
2. **Class-Weighted Loss vs. Focal Loss:** **GO** — `ml/train_cnn.py` already uses `Weighted CrossEntropyLoss`. Evaluating **Focal Loss** ($\gamma = 1.5$ or $2.0$ with class weights) in an isolated experiment is scientifically sound to reduce `alluvial_soil` ↔ `laterite_soil` / `clay_soil` hard-example confusions.
3. **Texture-Transfer Pretraining (`soil_texture_92k`):** **CONDITIONAL GO (Backbone Pretraining Only)** — `Clay/Loam/Sand` (USDA texture) are **NOT** equivalent to the 6 Indian pedological/soil-type classes (`alluvial_soil`, `black_soil`, `clay_soil`, `laterite_soil`, `red_soil`, `sandy_soil`). However, pretraining the `EfficientNet-B0` convolutional backbone on the `92,050` `CC BY 4.0` soil-surface patches before replacing the head and fine-tuning on the deduplicated 6-class Indian dataset is scientifically valid as **domain-specific visual representation transfer**.
4. **Improved `alluvial_soil` & `sandy_soil` Classification:** **CONDITIONAL GO** — Clean deduplication + Focal Loss + texture-pretrained initialization should be tested; however, `sandy_soil` has only `60` raw images (`~9` test images), so expanding `sandy_soil` with additional `CC0`/`CC BY` images may still be needed for tight confidence intervals.

---

## 4. Leakage-Safe Experimental Plan & Order (Phase D2)

All experiments must output exclusively to `models/experiments/phase_d2/` and `reports/phase_d2/` (never overwriting `models/soil_classifier/best_model.pth`), use `seed = 42`, report **Accuracy, Macro-F1, Balanced Accuracy, Per-Class P/R/F1, and Confusion Matrix**, and verify **Grad-CAM** hook compatibility (`model.features[-1]`):

1. **Step 1 (Mandatory Clean Baseline):** Deduplicate `data/raw/` via MD5 + dHash, create a leak-free `70/15/15` stratified split, and evaluate the existing `Weighted CrossEntropyLoss` ImageNet-`EfficientNet-B0` baseline on the clean test set.
2. **Step 2 (Focal Loss):** Train `EfficientNet-B0` with class-weighted **Focal Loss** on the exact same clean split and compare Macro-F1 / `alluvial_soil` recall against Step 1.
3. **Step 3 (Texture-Transfer Pretraining):** Pretrain `EfficientNet-B0` on `soil_texture_92k` (`Clay/Loam/Sand`), then fine-tune the 6-class head on the clean Indian split and compare against Step 1 & Step 2.
4. **Step 4 (Grad-CAM Preservation Check):** Run `generate_gradcam()` checks on test samples across all 6 classes for the best candidate checkpoint.

