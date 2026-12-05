# Phase D2.4 — Multi-Seed Soil Classifier Robustness Report

**Date:** 2026-12-03  
**Project:** SoilSense AI  
**Dataset:** `data/processed/phase_d2_clean/` (`train = 843`, `val = 181`, `test = 181` fixed clean split)  
**Seeds Evaluated:** `42, 123, 2024, 3407, 7777` (`10` isolated runs total; checkpoints saved under `models/experiments/phase_d2/multiseed/`)  
**Untouched Checkpoints Verified:**  
- Production `models/soil_classifier/best_model.pth`: `1B11F7E08C386E85F863C307C8256D8C4998A8F63B39B1A62AE4E03D6E2AC1E5`  
- Phase D2.2 `clean_baseline_efficientnet_b0.pth`: `9392A9FFFD9A500359C323C3777582E52A304DA43DC009644CEADDFB923EB605`  
- Phase D2.3 `focal_loss_efficientnet_b0.pth`: `332DF0F0AE667205A2E2B2D22978396190F7A3B1A0208BBA3CCC9FD977AC58E1`

---

## 1. Reproducibility & Experimental Controls

For each seed, `set_seed(seed)` fixed Python `random`, `numpy`, `torch`, `cuda`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, the 6-class linear head initialization (`nn.Linear`), and `DataLoader` shuffling (`torch.Generator().manual_seed(seed)`), while `EfficientNet_B0_Weights.IMAGENET1K_V1` provided identical backbone initialization. Seed `42` reproduced Phase D2.2 (`Acc 0.9171`, `Macro-F1 0.8877`) and Phase D2.3 (`Acc 0.9227`, `Macro-F1 0.8814`) identically.

---

## 2. Per-Seed Results (`10` Runs)

| Loss | Seed | Best Epoch / Run | Duration (s) | Acc | Bal Acc | Macro-F1 | Weighted-F1 | Laterite P / F1 | Sandy P / F1 | `red→laterite` Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `weighted_ce` | `42` | `6 / 13` | `103.84` | `0.9171` | `0.8921` | `0.8877` | `0.9191` | `0.7568 / 0.8235` | `0.7500 / 0.7500` | `5` |
| `weighted_focal` | `42` | `8 / 15` | `118.40` | `0.9227` | `0.8985` | `0.8814` | `0.9255` | `0.8286 / 0.8788` | `0.6000 / 0.6667` | `3` |
| `weighted_ce` | `123` | `6 / 13` | `102.23` | `0.8785` | `0.8667` | `0.8441` | `0.8813` | `0.7179 / 0.8000` | `0.5455 / 0.6316` | `7` |
| `weighted_focal` | `123` | `6 / 13` | `102.52` | `0.9061` | `0.8834` | `0.8686` | `0.9077` | `0.8056 / 0.8657` | `0.6000 / 0.6667` | `4` |
| `weighted_ce` | `2024` | `3 / 10` | `78.55` | `0.8564` | `0.8153` | `0.8090` | `0.8574` | `0.7714 / 0.8182` | `0.6250 / 0.6250` | `3` |
| `weighted_focal` | `2024` | `2 / 9` | `70.90` | `0.8619` | `0.8246` | `0.8251` | `0.8606` | `0.7568 / 0.8235` | `0.7143 / 0.6667` | `5` |
| `weighted_ce` | `3407` | `6 / 13` | `102.33` | `0.8895` | `0.8687` | `0.8575` | `0.8907` | `0.8125 / 0.8254` | `0.6667 / 0.7059` | `4` |
| `weighted_focal` | `3407` | `6 / 13` | `102.39` | `0.8950` | `0.8763` | `0.8595` | `0.8969` | `0.8485 / 0.8750` | `0.6000 / 0.6667` | `4` |
| `weighted_ce` | `7777` | `6 / 13` | `102.29` | `0.9061` | `0.8889` | `0.8763` | `0.9069` | `0.8125 / 0.8254` | `0.7500 / 0.7500` | `2` |
| `weighted_focal` | `7777` | `6 / 13` | `102.49` | `0.8785` | `0.8677` | `0.8540` | `0.8807` | `0.7500 / 0.8060` | `0.8571 / 0.8000` | `6` |

*(Full per-class metrics and 6×6 confusion matrices for all 10 runs are stored in `reports/phase_d2/multiseed_metrics.json`.)*

---

## 3. Aggregate & Paired Difference Analysis (`Focal - CE`, $n = 5$ Seeds, $df = 4$, $t_{0.975, 4} = 2.7764$)

| Metric | Weighted CE (`mean ± std`) | Weighted Focal (`mean ± std`) | Paired Diff `Focal - CE` (`mean ± std`) | 95% $t$-CI of Paired Diff |
|---|---:|---:|---:|---|
| **Test Accuracy** | `0.8895 ± 0.0237` | `0.8928 ± 0.0236` | `+0.0033 ± 0.0198` | `[-0.0212, +0.0278]` |
| **Balanced Accuracy** | `0.8663 ± 0.0308` | `0.8701 ± 0.0278` | `+0.0038 ± 0.0145` | `[-0.0143, +0.0218]` |
| **Macro-F1** | `0.8549 ± 0.0307` | `0.8577 ± 0.0210` | `+0.0028 ± 0.0184` | `[-0.0201, +0.0257]` |
| **Weighted-F1** | `0.8911 ± 0.0238` | `0.8943 ± 0.0249` | `+0.0032 ± 0.0189` | `[-0.0202, +0.0266]` |
| **Laterite F1** | `0.8185 ± 0.0108` | `0.8498 ± 0.0329` | `+0.0313 ± 0.0365` | `[-0.0141, +0.0767]` |
| **Laterite Precision** | `0.7742 ± 0.0400` | `0.7979 ± 0.0434` | `+0.0237 ± 0.0622` | `[-0.0535, +0.1009]` |
| **Sandy F1** | `0.6925 ± 0.0614` | `0.6934 ± 0.0596` | `+0.0009 ± 0.0590` | `[-0.0724, +0.0742]` |
| **Sandy Precision** | `0.6674 ± 0.0870` | `0.6743 ± 0.1136` | `+0.0068 ± 0.1108` | `[-0.1308, +0.1444]` |
| **`red→laterite` Errors** | `4.20 ± 1.92` | `4.40 ± 1.14` | `+0.20 ± 2.86` | `[-3.36, +3.76]` |

---

## 4. Scientific Interpretation & Limitations

1. **Does Focal Loss cause repeatable `sandy_soil` degradation?** **No.** The `-0.0833` F1 drop seen on seed `42` did not repeat across seeds (`mean diff = +0.0009`, `95% CI [-0.0724, +0.0742]`; Focal outperformed CE on `sandy_soil` F1 in `3/5` seeds).
2. **Does Focal Loss consistently improve `laterite_soil`?** **Directionally positive (`+0.0313` mean F1, winning `4/5` seeds), but NOT statistically significant** (`95% CI [-0.0141, +0.0767]` crosses zero).
3. **Overall Performance:** Mean Accuracy (`0.8895` vs `0.8928`) and Macro-F1 (`0.8549` vs `0.8577`) are statistically indistinguishable across the 5 seeds, with Focal Loss showing slightly lower Macro-F1 variance (`std 0.0210` vs `0.0307`).
4. **Limitations:** Only `5` training seeds and a single fixed `n = 181` test split (`sandy_soil` has only `8` test images) limit statistical power; no significance claim is made.

