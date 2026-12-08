# Hybrid Data Split Integrity Report (Phase 5)

**Date:** 2026-12-07  
**Split Directory:** `data/processed/hybrid_indian_soil/{train,validation,test}/`

---

## 1. Split Integrity Verification

- **Eligible Paired Samples:** `0`
- **Split Counts:** `train = 0`, `validation = 0`, `test = 0` (header-only canonical CSVs).
- **Sample Overlap Across Splits:** `0`
- **Field / Farm Group Overlap Across Splits:** `0`
- **Near-Duplicate Image SHA-256 / dHash Leakage:** `0`
- **Programmatic Verification:** `split_leakage_verified = true` in `data/processed/hybrid_indian_soil/manifests/dataset_manifest.json`.

---

## 2. Limitation

Because `0` genuine paired Indian samples are currently available, `StratifiedGroupKFold` / `GroupShuffleSplit` cannot populate non-empty training/validation/test splits until genuine co-located Indian `(soil_sample, raw_soil_image, approved_lab_evidence)` records are collected via the Phase E7.1–E7.6.2 pipeline.

