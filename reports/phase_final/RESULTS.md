# Phase 3 Experimental Results

**Date:** 2026-12-08  
**Protocol:** `reports/phase_final/PRE_REGISTRATION.md`

---

## Experiment A — Soil-Type CNN TTA & Validation-Only Temperature Scaling

- **Checkpoint:** `models/soil_classifier/best_model.pth` (weights frozen; `val n=181`, `test n=181`)
- **Adopted Variant:** `TempScale_only` (`T=0.991`, `tta_mode=none`)
- **Caveat:** sandy_soil test support is n=8; single-sample shifts change recall by +/-12.5 percentage points.

| Candidate | T | TTA | Val Acc | Val Macro-F1 | Val LogLoss | Val ECE | Test Acc | Test Macro-F1 | Test LogLoss | Test ECE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 1.0000 | none | 0.9171 | 0.8941 | 0.3283 | 0.0617 | 0.9171 | 0.8877 | 0.3352 | 0.0463 |
| TTA_hflip | 1.0000 | hflip | 0.9006 | 0.8797 | 0.3270 | 0.0576 | 0.9171 | 0.8942 | 0.3284 | 0.0394 |
| TTA_4view | 1.0000 | 4view | 0.9116 | 0.8952 | 0.3252 | 0.0448 | 0.9116 | 0.8720 | 0.3209 | 0.0432 |
| TempScale_only | 0.9910 | none | 0.9171 | 0.8941 | 0.3282 | 0.0575 | 0.9171 | 0.8877 | 0.3352 | 0.0455 |
| TTA_hflip_TempScale | 0.9846 | hflip | 0.9006 | 0.8797 | 0.3269 | 0.0569 | 0.9171 | 0.8942 | 0.3285 | 0.0371 |
| TTA_4view_TempScale | 0.9942 | 4view | 0.9116 | 0.8952 | 0.3252 | 0.0420 | 0.9116 | 0.8720 | 0.3209 | 0.0391 |

---

## Experiment B — Indian NPK Generalisation (`AgriNet` + `Pune SHC`)

- **Dataset:** `indian_shc_combined.csv` (`n=387`, features `['pH', 'OC']`)
- **Adopted Variant:** `None (kept existing OTSP XGBoost models unchanged)`
- **Decision Rationale:** Although all 4 candidates beat the 2-feature Ontario baseline on within-India grouped CV (largely due to cohort base-rate alignment), cross-region Leave-One-Region-Out (`LORO`) Macro-F1 remained poor (`0.2397` on N->Pune; `0.1459–0.2907` on K), failing to demonstrate reliable cross-regional Indian generalisation. Therefore, no Indian NPK variant was adopted.

### Nutrient N (`n=387`)
| Candidate | Mean CV Macro-F1 ± Std | Diff vs OTSP Baseline (95% CI) | LORO Macro-F1 |
|---|---:|---|---|
| OTSP_Baseline | 0.4048 ± 0.0858 | Baseline | to_agrinet_bareilly=1.0000, to_pune_shc=0.3571 |
| RegLogReg | 0.5689 ± 0.1075 | +0.1641 [+0.0894, +0.2387] | to_agrinet_bareilly=1.0000, to_pune_shc=0.2397 |
| ShallowRF | 0.6723 ± 0.1482 | +0.2675 [+0.1728, +0.3621] | to_agrinet_bareilly=1.0000, to_pune_shc=0.2397 |
| MonotoneXGB | 0.6142 ± 0.1634 | +0.2094 [+0.1488, +0.2701] | to_agrinet_bareilly=1.0000, to_pune_shc=0.2397 |
| OTSP_Pretrained_Finetuned_XGB | 0.6032 ± 0.1690 | +0.1985 [+0.1213, +0.2757] | to_agrinet_bareilly=1.0000, to_pune_shc=0.2397 |

### Nutrient P (`n=387`)
| Candidate | Mean CV Macro-F1 ± Std | Diff vs OTSP Baseline (95% CI) | LORO Macro-F1 |
|---|---:|---|---|
| OTSP_Baseline | 0.0515 ± 0.0275 | Baseline | to_agrinet_bareilly=0.0000, to_pune_shc=0.1469 |
| RegLogReg | 0.4342 ± 0.1110 | +0.3827 [+0.3303, +0.4352] | to_agrinet_bareilly=0.3393, to_pune_shc=0.2623 |
| ShallowRF | 0.6456 ± 0.1165 | +0.5942 [+0.5353, +0.6530] | to_agrinet_bareilly=0.6359, to_pune_shc=0.2909 |
| MonotoneXGB | 0.5179 ± 0.0354 | +0.4664 [+0.4422, +0.4907] | to_agrinet_bareilly=0.6380, to_pune_shc=0.2690 |
| OTSP_Pretrained_Finetuned_XGB | 0.6069 ± 0.1105 | +0.5554 [+0.5001, +0.6106] | to_agrinet_bareilly=0.6380, to_pune_shc=0.2279 |

### Nutrient K (`n=387`)
| Candidate | Mean CV Macro-F1 ± Std | Diff vs OTSP Baseline (95% CI) | LORO Macro-F1 |
|---|---:|---|---|
| OTSP_Baseline | 0.3413 ± 0.0470 | Baseline | to_agrinet_bareilly=0.3792, to_pune_shc=0.2408 |
| RegLogReg | 0.6734 ± 0.0359 | +0.3321 [+0.3040, +0.3602] | to_agrinet_bareilly=0.1459, to_pune_shc=0.1864 |
| ShallowRF | 0.7927 ± 0.0409 | +0.4514 [+0.4215, +0.4813] | to_agrinet_bareilly=0.2801, to_pune_shc=0.1617 |
| MonotoneXGB | 0.7916 ± 0.0675 | +0.4503 [+0.4089, +0.4917] | to_agrinet_bareilly=0.2907, to_pune_shc=0.1533 |
| OTSP_Pretrained_Finetuned_XGB | 0.7793 ± 0.0592 | +0.4381 [+0.4021, +0.4740] | to_agrinet_bareilly=0.2907, to_pune_shc=0.1635 |
