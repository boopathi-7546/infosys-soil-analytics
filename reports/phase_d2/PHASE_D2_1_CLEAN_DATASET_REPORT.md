# Phase D2.1 — Clean Deduplicated Soil Image Dataset Report

- **Source:** `data/raw/` (`1355` valid images; `6` non-image metadata/placeholder files skipped)
- **Output Directory:** `data/processed/phase_d2_clean/` (`seed = 42`, `70/15/15` stratified split)
- **Duplicate Groups Found:** `101` (`0` exact MD5 removed, `140` perceptual dHash removed, `5` conflicting-label groups excluded)
- **Final Clean Representatives:** **`1205`**

## Class & Split Distribution

| Class | Original Raw | Clean Deduplicated | Train (70%) | Val (15%) | Test (15%) |
|---|---:|---:|---:|---:|---:|
| `alluvial_soil` | 342 | 237 | 166 | 35 | 36 |
| `black_soil` | 355 | 351 | 245 | 53 | 53 |
| `clay_soil` | 119 | 101 | 71 | 15 | 15 |
| `laterite_soil` | 214 | 211 | 148 | 32 | 31 |
| `red_soil` | 265 | 249 | 174 | 37 | 38 |
| `sandy_soil` | 60 | 56 | 39 | 9 | 8 |
| **Total** | **1355** | **1205** | **843** | **181** | **181** |

- **Small-Class Stratification Note:** Classes with `< 15` test samples: `sandy_soil` — interpret per-class metrics cautiously.

## Conflicting-Label Duplicate Groups

- Group 198 (['alluvial_soil', 'clay_soil']): `['clay_soil/clay_0089.jpg', 'alluvial_soil/alluvial_soil_0220.jpg']`
- Group 200 (['alluvial_soil', 'clay_soil']): `['clay_soil/clay_0100.jpg', 'alluvial_soil/alluvial_soil_0222.jpg']`
- Group 212 (['alluvial_soil', 'clay_soil']): `['clay_soil/clay_0004.jpg', 'alluvial_soil/alluvial_soil_0235.jpg']`
- Group 214 (['alluvial_soil', 'clay_soil']): `['clay_soil/clay_0005.jpg', 'alluvial_soil/alluvial_soil_0237.jpg']`
- Group 221 (['alluvial_soil', 'clay_soil']): `['clay_soil/clay_0112.jpg', 'alluvial_soil/alluvial_soil_0244.jpg']`

## Post-Split Integrity Verification

- Corrupted clean images: `0`
- Cross-split MD5 leaks: `0`
- Cross-split dHash leaks: `0`
- Within-split MD5 duplicates: `0`
- Within-split dHash duplicates: `0`
