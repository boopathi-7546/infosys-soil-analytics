# Phase D2.3 — Focal Loss EfficientNet-B0 Experiment Report

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Dataset:** `data/processed/phase_d2_clean/` (`train = 843`, `val = 181`, `test = 181`, `seed = 42`)  
**Focal Loss Checkpoint:** `models/experiments/phase_d2/focal_loss_efficientnet_b0.pth`  
**Checkpoint SHA-256:** `332df0f0ae667205a2e2b2d22978396190f7a3b1a0208bba3ccc9fd977ac58e1`  
**Clean Baseline Checkpoint SHA-256:** `9392a9fffd9a500359c323c3777582e52a304da43dc009644ceaddfb923eb605` *(unchanged)*  
**Production Checkpoint SHA-256:** `1B11F7E08C386E85F863C307C8256D8C4998A8F63B39B1A62AE4E03D6E2AC1E5` *(unchanged)*

---

## 1. Experimental Controls & Focal Loss Configuration

All dataset splits, transforms, `EfficientNet_B0_Weights.IMAGENET1K_V1`, `AdamW(lr=3e-4, weight_decay=1e-4)`, `ReduceLROnPlateau(factor=0.5, patience=3)`, `batch_size = 32`, early stopping (`patience = 7`), and `seed = 42` were held **identical** to Phase D2.2. Only the loss function changed:
- **Loss:** `WeightedFocalLoss(gamma=2.0)`
- **Normalized $\alpha$ (computed strictly from `train` split class counts, normalized by mean so $\bar{\alpha} = 1.0$):**
  - `alluvial_soil`: `0.5798`, `black_soil`: `0.3929`, `clay_soil`: `1.3557`, `laterite_soil`: `0.6504`, `red_soil`: `0.5532`, `sandy_soil`: `2.4680`
- **Best Epoch & Duration:** Best epoch **`8 / 15`**, training duration **`176.41 s`** (`cuda`).

---

## 2. Direct Comparison Against Phase D2.2 Clean Baseline (`n = 181`)

| Metric | Phase D2.2 Clean Baseline | Phase D2.3 Focal Loss (`gamma=2.0`) | Delta |
|---|---:|---:|---:|
| **Test Accuracy** | `91.71%` (`0.9171`) | **`92.27%` (`0.9227`)** | `+0.56%` |
| **Balanced Accuracy** | `89.21%` (`0.8921`) | **`89.85%` (`0.8985`)** | `+0.64%` |
| **Macro-F1** | **`0.8877`** | `0.8814` | `-0.0063` |
| **Weighted-F1** | `0.9191` | **`0.9255`** | `+0.0064` |

### Per-Class Comparison

| Class (`n_test`) | Baseline P / R / F1 | Focal Loss P / R / F1 | Key Observation |
|---|---|---|---|
| `alluvial_soil` (`36`) | `0.9429 / 0.9167 / 0.9296` | `1.0000 / 0.8889 / 0.9412` | Precision reached `1.0000` (`+0.0116` F1) |
| `black_soil` (`53`) | `1.0000 / 0.9811 / 0.9905` | `1.0000 / 0.9623 / 0.9808` | Minor `-1` sample shift |
| `clay_soil` (`15`) | `0.8750 / 0.9333 / 0.9032` | `0.8235 / 0.9333 / 0.8750` | Recall unchanged (`14/15`) |
| **`laterite_soil` (`31`)** | `0.7568 / 0.9032 / 0.8235` | **`0.8286 / 0.9355 / 0.8788`** | **Major gain (`+0.0718` precision, `+0.0553` F1)** |
| **`red_soil` (`38`)** | `1.0000 / 0.8684 / 0.9296` | `0.9722 / 0.9211 / 0.9459` | **`red_soil` → `laterite_soil` errors dropped `5 → 3`** |
| **`sandy_soil` (`8`)** | `0.7500 / 0.7500 / 0.7500` | `0.6000 / 0.7500 / 0.6667` | **Over-predicted (`4` false positives due to $\alpha=2.468$)** |

### Confusion Matrix (`[alluvial, black, clay, laterite, red, sandy]`)

```text
[[32,  0,  1,  1,  0,  2],
 [ 0, 51,  2,  0,  0,  0],
 [ 0,  0, 14,  0,  1,  0],
 [ 0,  0,  0, 29,  0,  2],
 [ 0,  0,  0,  3, 35,  0],
 [ 0,  0,  0,  2,  0,  6]]
```

---

## 3. Limitations & Recommendation

- **Trade-off Summary:** Focal Loss improved **overall accuracy (`92.27%`), balanced accuracy (`89.85%`), weighted-F1 (`0.9255`), `laterite_soil` precision/F1, and `red_soil` → `laterite_soil` confusion (`5 → 3`)**. However, the high inverse-frequency $\alpha = 2.4680$ on `sandy_soil` caused `4` false positives (`2` alluvial, `2` laterite) into `sandy_soil`, lowering `sandy_soil` precision (`0.75 → 0.60`) and Macro-F1 (`0.8877 → 0.8814`).
- **Recommendation:** **KEEP BOTH** Phase D2.2 (`Macro-F1 0.8877`) and Phase D2.3 (`Acc 92.27%`, `Bal Acc 89.85%`) as clean isolated references; proceed to **Phase D2.4** (`soil_texture_92k` backbone pretraining) next to test whether domain-specific soil-texture representations resolve both `laterite_soil` and `sandy_soil` errors without over-weighting `sandy_soil`.

