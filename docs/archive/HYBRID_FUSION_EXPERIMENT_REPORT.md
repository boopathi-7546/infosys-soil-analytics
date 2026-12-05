# Hybrid Soil Fusion Experiment Report

**Experimental Status:** **Blocked due to insufficient paired data** (`0` eligible `laboratory_verified` pairs; `8` total `user_entered_unverified` FK links in `soildb`; minimum required: `50`).

---

## 1. Existing Architecture Verified (`ml/train_fusion_model.py`)
- **Model:** `HybridSoilFusionNet`
  - **Image Branch:** Frozen `EfficientNet-B0` (`1280-D` pooled feature vector)
  - **Tabular Branch:** 2-layer MLP (`Linear(6, 64) -> ReLU -> Dropout(0.2) -> Linear(64, 64) -> ReLU`) over `["nitrogen", "phosphorus", "potassium", "ph", "organic_matter", "moisture"]`
  - **Fusion Head:** Concatenated `[1280 + 64 = 1344] -> Linear(1344, 128) -> ReLU -> Dropout(0.3) -> Linear(128, num_classes)`
- **Checkpoint Status:** Untrained (`status: "architecture_ready_untrained"` in `models/hybrid_fusion/metadata.json`). Existing CNN (`models/soil_classifier/best_model.pth`) and XGBoost checkpoints remain untouched.

---

## 2. Comparative Experiment Harness (`ml/evaluate_hybrid_fusion.py`)
`run_comparative_experiments()` implements the three required comparative experiments using `GroupShuffleSplit` by `field_id` and training-only `StandardScaler`:
- **Experiment A (Image-only baseline):** Frozen `EfficientNet-B0` 1280-D embeddings → `LogisticRegression`
- **Experiment B (Structured-only baseline):** Standardized tabular lab features → `LogisticRegression`
- **Experiment C (Hybrid fusion):** `HybridSoilFusionNet` trained end-to-end on fused embeddings

Metrics computed: `accuracy`, `balanced_accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`, `confusion_matrix`, and per-class `classification_report`.

---

## 3. Measured Comparative Results on Real Paired Data

| Experiment | Modality | Eligible Samples | Measured Result |
|---|---|---:|---|
| **Experiment A** | Image-only baseline | `0` verified (`8` unverified) | **Not Run — Blocked** (`InsufficientPairedDataError`) |
| **Experiment B** | Structured-only baseline | `0` verified (`8` unverified) | **Not Run — Blocked** (`InsufficientPairedDataError`) |
| **Experiment C** | `HybridSoilFusionNet` | `0` verified (`8` unverified) | **Not Run — Blocked** (`InsufficientPairedDataError`) |

**Honest Scientific Conclusion:**
Because `0` `laboratory_verified` co-located `(image, soil_test)` pairs exist in PostgreSQL (`soildb`) and no public paired soil-image + lab-NPK dataset is available in the project, **we cannot claim that hybrid fusion improves diagnostic accuracy** over image-only or structured-only baselines. Running the experiment on `8` unverified mixed-unit records or synthetic pairs would violate scientific integrity.

---

## 4. Reproducibility Instructions
1. Populate `>= 50` genuine `laboratory_verified` co-located pairs (see `data/templates/paired_soil_collection_template.csv`).
2. Audit readiness:
   ```powershell
   .\venv\Scripts\python.exe -m ml.evaluate_hybrid_fusion
   ```
3. Automated harness verification (tested in `tests/test_hybrid_and_npk_shap.py` using isolated temporary test fixtures): verifies `InsufficientPairedDataError` blocking as well as `Experiment A`, `B`, and `C` execution and metric shapes.
