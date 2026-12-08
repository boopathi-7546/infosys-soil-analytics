# SoilSense AI — Reviewer Viva Q&A (Weeks 1–4)

1. **Why was the initial 89.81% CNN accuracy dropped?**  
   The earlier split (`data/processed`) applied offline augmentation before splitting and contained cross-split near-duplicates (`10` conflicting files in `data/CONFLICTING_LABEL_QUARANTINE.csv`). Removing duplicates via SHA-256 and perceptual dHash (`phase_d2_clean`, `843/181/181`) eliminated data leakage. *(Evidence: `docs/WEEKS_1_4_CONSOLIDATED_REPORT.md`, `scripts/prepare_dataset.py`)*

2. **Why do you quote the 5-seed mean (`88.95% ± 2.37%`) alongside `91.71%`?**  
   With `181` test images (`sandy_soil n=8`), a single seed (`seed=42` = `91.71%`) has high variance. Reporting the 5-seed mean (`0.8895 ± 0.0237`, Macro-F1 `0.8549 ± 0.0307`) shows honest seed sensitivity. *(Evidence: `models/soil_classifier/metrics.json`)*

3. **Why did temperature scaling (`T=0.991`) barely change the CNN?**  
   Fitted strictly on `val (n=181)`, `T=0.9910` improved `val_log_loss` (`0.3283 -> 0.3282`) and `val_ece` (`0.0617 -> 0.0575`) while keeping `test_acc` at `0.9171`. Because `T` is near `1.0`, the model was already reasonably calibrated on `phase_d2_clean`. *(Evidence: `reports/phase_final/RESULTS.md`)*

4. **Why was the earlier 100% soil texture accuracy rejected?**  
   The `92k` Zenodo dataset contains `92,050` patches cropped from only `246` parent images; random patch splitting leaked patches from the same parent across train/test. Re-training with `StratifiedGroupKFold` by parent ID (`0` overlap) gave an honest `90.24%` (`0.9093` Macro-F1) across `1,250` test patches (`50` parents). *(Evidence: `models/soil_texture_classifier/metadata.json`)*

5. **What is decision-level late fusion, and why is the joint hybrid model untrained?**  
   `POST /api/analyze` (`app/services/analysis.py`) runs deterministic rule-based late fusion: combining CNN soil type, soil-test scoring/advisory, OTSP XGBoost NPK, USDA texture-triangle consistency, and uncertainty propagation without fabricating missing lab values. `HybridSoilFusionNet` (`ml/train_fusion_model.py`) is untrained because `0` `laboratory_verified` image+lab pairs exist. *(Evidence: `reports/hybrid_readiness/status.json`, `docs/WEEKS_1_4_CONSOLIDATED_REPORT.md`)*

6. **Why didn't you pair existing soil images with Indian SHC tabular rows?**  
   Pairing unrelated photos and lab rows fabricates ground truth and violates scientific integrity. Only same-physical-sample, `laboratory_verified`, unit-consistent pairs are eligible. *(Evidence: `ml/validate_paired_soil_dataset.py`, `ml/run_hybrid_when_ready.py`)*

7. **Why was LUCAS 2018 rejected as a paired dataset?**  
   `lucas_cover_attr.csv` has `0` `F40` bare-soil rows in `2018`, the `LUCAS 2018 TOPSOIL` lab table is ESDAC request-form gated, uses European units/domain, and cover photos from different survey years must not be paired with 2018 lab rows. *(Evidence: `docs/WEEKS_1_4_CONSOLIDATED_REPORT.md`, `docs/archive/LUCAS_2018_PAIRING_VERIFICATION_REPORT.md`)*

8. **What data is required to unlock `HybridNPKFusionNet` / `HybridSoilFusionNet`?**  
   At least `50` `laboratory_verified`, evidence-approved, unit-consistent, same-sample pairs across at least `5` distinct farms (`python -m ml.run_hybrid_when_ready` exits with code `2` until met). *(Evidence: `ml/run_hybrid_when_ready.py`, `reports/hybrid_readiness/status.json`)*

9. **Why is Ontario `OTSP` the training source for XGBoost NPK instead of Indian data?**  
   `OTSP` (`Zenodo 22681515`, `CC BY 4.0`, `n=1,511` across `504` farms) has complete, consistent lab chemistry (`pH`, `TOC`, `OlsenP`, `Potassium`, texture) without target leakage, whereas public Indian SHC sets (`AgriNet`, `Pune SHC`) are smaller (`387` combined) and lack aligned lab covariates. *(Evidence: `models/npk_deficiency_xgboost/metadata.json`, `README.md`)*

10. **How did the NPK models behave on Indian regions (`AgriNet` UP ↔ `Pune SHC` MH)?**  
    Cross-region generalisation is weak: `0.2639–0.4179` Macro-F1 (`LORO 0.18–0.45` for P/K), and Phase 3 `LORO` across the 4 pre-registered 2-feature candidates yielded `0.2397` on N->Pune and `0.1459–0.2907` on K, so none were adopted. *(Evidence: `reports/phase_final/RESULTS.md`, `README.md`)*

11. **What do Grad-CAM and SHAP actually show?**  
    Grad-CAM (`GET /api/images/{id}/gradcam`) highlights spatial pixels most influencing EfficientNet-B0's visual soil-type logits; TreeExplainer SHAP (`POST /api/ml/predict-nutrient-deficiency-xgb`) attributes tabular feature contributions to each OTSP XGBoost NPK prediction. Neither proves soil-chemistry causality. *(Evidence: `app/services/gradcam.py`, `app/services/npk_xgboost.py`)*

12. **Why does the visible deficiency model say "Plant leaf photo only"?**  
    `models/nutrient_deficiency_detector/best_model.pth` was trained on Maize Phosphorus Leaf Deficiency (`MPLD`, classes `-p`, `-p50`, `_c`), not soil photographs, so both UI and API explicitly warn users. *(Evidence: `app/services/deficiency_detector.py`, `app/static/index.html`)*

13. **Why are the Rice NPK and Degradation models marked demonstration/experimental?**  
    `nutrient_classifier` (Rice NPK) scored `26.25%` test accuracy (below `34.75%` majority dummy), and `degradation_forecaster` scored `67.88%` vs `87.96%` dummy (`R² = -0.0008`). *(Evidence: `docs/WEEKS_1_4_CONSOLIDATED_REPORT.md`)*

14. **How does `POST /api/analyze` handle missing or conflicting inputs?**  
    Missing chemical fields are never fabricated; if `sand_pct`, `silt_pct`, `clay_pct` are supplied, `classify_usda_texture()` checks consistency with the CNN prediction and sets `uncertain: true` on any inconsistency, low CNN confidence (`< 0.60`), or NPK domain warning. *(Evidence: `app/services/analysis.py`, `tests/test_analyze.py`)*

15. **What is the licence limitation on the raw soil image corpus?**  
    Of the `1,355` raw images in `data/raw`, `900` (*Phantom-fs / Sheth et al. 2025*) are licensed **`CC BY-NC 4.0`** (non-commercial use only); `395` are `CC0` and `60` are Wikimedia `CC BY-SA 4.0`/`CC BY`/PD. *(Evidence: `data/sources.csv`, `README.md`)*

16. **How is farmer data isolated in the API?**  
    All field, image, soil-test, and analysis endpoints require a JWT (`get_current_farmer`) and filter by `farmer_id`, returning `404` on cross-farmer access (IDOR protection). *(Evidence: `tests/test_cnn_predictions.py`, `tests/test_analyze.py`)*

17. **What does the 5-stage OpenCV preprocessing pipeline do?**  
    Produces Original, Gray-World + CLAHE color-corrected, GrabCut foreground RGBA, removed background, and `224×224` CNN input, returning `null` for background if segmentation fails. *(Evidence: `app/services/preprocessing.py`, `README.md`)*

18. **How do you prevent test runs from mutating production PostgreSQL or uploads?**  
    `tests/conftest.py` overrides `DATABASE_URL` with an isolated temporary SQLite DB and temporary `UPLOAD_DIR`. *(Evidence: `tests/conftest.py`, `README.md`)*

