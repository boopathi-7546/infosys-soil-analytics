# Hybrid Dataset Acquisition Report (Phase 2)

**Date:** 2026-12-07  
**Isolation Root:** `data/external/indian_soil_sources/`

## Summary

- **Sources Investigated:** `12` repositories/datasets across Zenodo, Figshare, Mendeley Data, DataCite, ICAR-NBSS&LUP, IEEE DataPort, ESDAC, and local PostgreSQL `soildb`.
- **Genuine Paired Indian Raw-Soil RGB + Lab NPK/pH/OC Datasets Found:** **`0`** (vs target `150–300`).
- **Why Target Was Not Artificially Met:** Public Indian soil repositories separate tabular Soil Health Card records (`AgriNet`, `Pune SHC`) from soil classification photographs (`phase_d2_clean`, `soil_texture_92k`). Artificially matching them by row order, crop, or region would constitute scientific data fabrication.
- **Next Action:** Proceed to Phase 3–5 to build the reproducible `data/processed/hybrid_indian_soil/` pipeline, audit & deduplicate all real available Indian unimodal datasets + live `soildb` export (`0` eligible pairs), and execute all feasible modeling, generalization, and SHAP evaluations honestly.

