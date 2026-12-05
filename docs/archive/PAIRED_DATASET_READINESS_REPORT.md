# Paired Soil-Image & Laboratory Dataset Readiness Report

**Status:** **Blocked due to insufficient paired data**
**Minimum Required for Hybrid Training:** `50` genuine, `laboratory_verified`, unit-consistent, same-field co-located `(SoilImage, SoilTest)` pairs with verified ground-truth diagnostic labels.

---

## 1. Live PostgreSQL (`soildb`) Audit Summary

Queried via `.\venv\Scripts\python.exe -m ml.evaluate_hybrid_fusion`:

| Metric | Count | Notes |
|---|---:|---|
| Farmers | 11 | Isolated multi-tenant accounts |
| Fields / Plots | 19 | — |
| Total `SoilImage` records (CNN-only) | 38 | — |
| Total `SoilTest` records (Lab-only) | 24 | — |
| Foreign-key paired (`SoilImage.soil_test_id IS NOT NULL`) | 8 | Only in `field_id = 2` and `field_id = 3` |
| Same-field verified (`image.field_id == test.field_id`) | 8 | Passed |
| Image file exists on disk | 8 | Passed |
| Unit-consistent within sample | 8 | 5 in `kg/ha`, 3 in `mg/kg` (mixed across the 8 records) |
| **`laboratory_verified` provenance** | **0** | All 8 are `user_entered_unverified` |
| **Eligible for Hybrid Fusion training** | **0** | **Blocked (`0 < 50` minimum required)** |

---

## 2. Scientific Integrity Restrictions Enforced
1. Unrelated CNN soil images (`n = 38`) and laboratory records (`n = 24`) are **never** randomly paired.
2. No synthetic pairs or synthetic ground-truth labels were created.
3. Image CNN predictions are **never** used as ground-truth laboratory labels.
4. `extract_real_paired_samples()` and `audit_paired_records_in_db()` reject mismatched fields, missing files, non-finite lab values, mixed units, non-`laboratory_verified` records, and duplicate `soil_test_id` links.

---

## 3. Data Collection Template & Next Steps
A standardized collection template has been created at:
- `data/templates/paired_soil_collection_template.csv`

To unblock Hybrid Fusion experiments:
1. Collect at least **50** (recommended `>= 150` across `>= 5` distinct farms) co-located soil photographs and accredited laboratory tests from the **same physical soil sample**.
2. Record `verification_status = "laboratory_verified"`, `testing_method`, `sample_depth_cm`, consistent units (`mg/kg` or `kg/ha`), and a verified ground-truth `target_label`.
3. Re-run `.\venv\Scripts\python.exe -m ml.evaluate_hybrid_fusion`.
