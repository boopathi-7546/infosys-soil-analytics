"""Pre-registered Phase 3 Experiments A (Soil CNN TTA + Temp Scaling) & B (Indian NPK).

Strictly follows `reports/phase_final/PRE_REGISTRATION.md`:
- Selection is performed ONLY on validation / grouped CV splits.
- Existing checkpoints are never overwritten.
- All candidates, seeds, metrics, and adoption decisions are logged to
  `reports/phase_final/phase3_results.json` and `reports/phase_final/RESULTS.md`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from torchvision.models import efficientnet_b0
import xgboost as xgb
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = PROJECT_ROOT / "data" / "processed" / "phase_d2_clean"
CNN_CKPT = PROJECT_ROOT / "models" / "soil_classifier" / "best_model.pth"
INDIAN_CSV = PROJECT_ROOT / "data" / "external" / "npk_verified" / "indian_shc_combined.csv"
OTSP_CSV = PROJECT_ROOT / "data" / "external" / "npk_verified" / "otsp_prepared.csv"
OUT_DIR = PROJECT_ROOT / "reports" / "phase_final"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
CLASSES_3 = ("Low", "Medium", "High")
CLASS_3_TO_IDX = {c: i for i, c in enumerate(CLASSES_3)}


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def _softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / max(float(temperature), 1e-6)
    scaled -= np.max(scaled, axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / np.sum(exp, axis=1, keepdims=True)


def _fit_temperature_val(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    def nll(temp: float) -> float:
        probs = np.clip(_softmax_np(val_logits, temp), 1e-12, 1.0)
        return float(log_loss(val_y, probs, labels=list(range(val_logits.shape[1]))))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def _eval_cnn_probs(probs: np.ndarray, y_true: np.ndarray, classes: list[str]) -> dict[str, Any]:
    preds = np.argmax(probs, axis=1)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(probs, 1e-12, 1.0), labels=list(range(len(classes))))), 4),
        "ece_15": round(_compute_ece(probs, y_true, n_bins=15), 4),
    }


def run_experiment_a() -> dict[str, Any]:
    ckpt = torch.load(CNN_CKPT, map_location="cpu")
    classes = list(ckpt.get("class_names", []))
    model = efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(classes))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    def collect_logits(split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        split_dir = CLEAN_DIR / split_name
        logits_1, logits_2, logits_4, labels = [], [], [], []
        with torch.no_grad():
            for cls_idx, cls_name in enumerate(classes):
                cls_dir = split_dir / cls_name
                for img_path in sorted(cls_dir.iterdir()):
                    if not img_path.is_file():
                        continue
                    with Image.open(img_path) as im:
                        rgb = im.convert("RGB")
                        v1 = tf(rgb)
                        v2 = tf(rgb.transpose(Image.FLIP_LEFT_RIGHT))
                        v3 = tf(rgb.transpose(Image.FLIP_TOP_BOTTOM))
                        v4 = tf(rgb.rotate(180))
                    batch = torch.stack([v1, v2, v3, v4], dim=0)
                    out = model(batch).numpy()
                    logits_1.append(out[0])
                    logits_2.append(np.mean(out[:2], axis=0))
                    logits_4.append(np.mean(out, axis=0))
                    labels.append(cls_idx)
        return np.array(logits_1), np.array(logits_2), np.array(logits_4), np.array(labels)

    v_l1, v_l2, v_l4, v_y = collect_logits("val")
    t_l1, t_l2, t_l4, t_y = collect_logits("test")

    t_only = _fit_temperature_val(v_l1, v_y)
    t_hflip = _fit_temperature_val(v_l2, v_y)
    t_4view = _fit_temperature_val(v_l4, v_y)

    candidates = [
        ("Baseline", v_l1, t_l1, 1.0, "none"),
        ("TTA_hflip", v_l2, t_l2, 1.0, "hflip"),
        ("TTA_4view", v_l4, t_l4, 1.0, "4view"),
        ("TempScale_only", v_l1, t_l1, t_only, "none"),
        ("TTA_hflip_TempScale", v_l2, t_l2, t_hflip, "hflip"),
        ("TTA_4view_TempScale", v_l4, t_l4, t_4view, "4view"),
    ]

    results = []
    for name, vl, tl, temp, tta_mode in candidates:
        vp = _softmax_np(vl, temp)
        tp = _softmax_np(tl, temp)
        vm = _eval_cnn_probs(vp, v_y, classes)
        tm = _eval_cnn_probs(tp, t_y, classes)
        results.append({
            "candidate": name,
            "temperature": round(temp, 4),
            "tta_mode": tta_mode,
            "val": vm,
            "test": tm,
        })

    base_val = results[0]["val"]
    eligible = [
        r for r in results[1:]
        if r["val"]["log_loss"] < base_val["log_loss"]
        and r["val"]["ece_15"] < base_val["ece_15"]
        and r["val"]["accuracy"] >= base_val["accuracy"]
    ]
    adopted = min(eligible, key=lambda r: (r["val"]["log_loss"], r["val"]["ece_15"])) if eligible else None

    # Per-class report on test for baseline and adopted
    best_entry = adopted if adopted is not None else results[0]
    best_tl = dict((name, tl) for name, _, tl, _, _ in candidates)[best_entry["candidate"]]
    best_tp = _softmax_np(best_tl, best_entry["temperature"])
    per_class = classification_report(
        t_y, np.argmax(best_tp, axis=1), target_names=classes, output_dict=True, zero_division=0
    )

    return {
        "n_val": int(len(v_y)),
        "n_test": int(len(t_y)),
        "classes": classes,
        "candidates": results,
        "adopted_candidate": adopted["candidate"] if adopted else None,
        "adopted_temperature": adopted["temperature"] if adopted else None,
        "adopted_tta_mode": adopted["tta_mode"] if adopted else None,
        "test_per_class": per_class,
        "caveat": "sandy_soil test support is n=8; single-sample shifts change recall by +/-12.5 percentage points.",
    }


def _paired_diff_ci(base_vals: list[float], cand_vals: list[float]) -> dict[str, Any]:
    diffs = np.asarray(cand_vals, dtype=float) - np.asarray(base_vals, dtype=float)
    mean_d = float(np.mean(diffs))
    if len(diffs) < 2:
        return {"mean_diff": round(mean_d, 4), "ci95_low": round(mean_d, 4), "ci95_high": round(mean_d, 4), "beats_ci": False}
    se = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs)))
    half = 1.96 * se
    lo, hi = mean_d - half, mean_d + half
    return {
        "mean_diff": round(mean_d, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "beats_ci": bool(lo > 0.0),
    }


def _finetune_otsp_predict(
    pre_booster: xgb.Booster,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> np.ndarray:
    uniq = np.unique(y_tr)
    if len(uniq) < 2:
        return np.full(len(X_te), int(uniq[0]), dtype=int)
    dtr = xgb.DMatrix(X_tr, label=y_tr)
    dte = xgb.DMatrix(X_te)
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "max_depth": 2,
        "eta": 0.05,
        "eval_metric": "mlogloss",
        "seed": seed,
    }
    bst = xgb.train(params, dtr, num_boost_round=30, xgb_model=pre_booster)
    probs = bst.predict(dte)
    return np.argmax(probs, axis=1).astype(int)


def _fit_predict_safe(pipe: Any, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> np.ndarray:
    uniq = np.unique(y_tr)
    if len(uniq) < 2:
        return np.full(len(X_te), int(uniq[0]), dtype=int)
    # Remap to contiguous 0..k-1 for XGBClassifier if a class is absent in y_tr
    remap = {int(c): i for i, c in enumerate(uniq)}
    inv_remap = {i: int(c) for c, i in remap.items()}
    y_mapped = np.array([remap[int(v)] for v in y_tr], dtype=int)
    pipe.fit(X_tr, y_mapped)
    preds = pipe.predict(X_te)
    return np.array([inv_remap[int(p)] for p in preds], dtype=int)


def run_experiment_b() -> dict[str, Any]:
    df = pd.read_csv(INDIAN_CSV)
    # Non-leaking features available across Indian SHC cohorts
    feat_cols = [c for c in ("pH", "OC") if c in df.columns]
    groups = (df["dataset"].astype(str) + "_" + (np.arange(len(df)) // 5).astype(str)).to_numpy()

    otsp_df = pd.read_csv(OTSP_CSV) if OTSP_CSV.is_file() else None
    nutrients = [("N", "N_status"), ("P", "P_status"), ("K", "K_status")]
    seeds = [42, 43, 44]

    summary: dict[str, Any] = {"n_total": int(len(df)), "features": feat_cols, "nutrients": {}}

    for nut, target_col in nutrients:
        sub = df.dropna(subset=[target_col]).copy()
        y = sub[target_col].map(CLASS_3_TO_IDX).to_numpy()
        X = sub[feat_cols].to_numpy(dtype=float)
        sub_groups = groups[sub.index]
        sources = sub["dataset"].to_numpy()

        # LORO folds: AgriNet -> Pune, Pune -> AgriNet
        unique_sources = sorted(set(sources))
        loro_results: dict[str, dict[str, float]] = {}

        def make_candidates(seed: int) -> dict[str, Any]:
            cands: dict[str, Any] = {
                "RegLogReg": Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed)),
                ]),
                "ShallowRF": Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("clf", RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=5, class_weight="balanced", random_state=seed)),
                ]),
                "MonotoneXGB": Pipeline([
                    ("imp", SimpleImputer(strategy="median")),
                    ("clf", XGBClassifier(
                        n_estimators=60, max_depth=2, learning_rate=0.05, reg_lambda=5.0,
                        eval_metric="mlogloss", random_state=seed, verbosity=0,
                    )),
                ]),
            }
            return cands

        # Pretrain OTSP XGBoost on shared features (pH_water -> pH, TOC -> OC) if available
        otsp_pre_booster = None
        if otsp_df is not None and target_col in otsp_df.columns and all(c in otsp_df.columns for c in ("pH_water", "TOC")):
            osub = otsp_df.dropna(subset=[target_col]).copy()
            oX = SimpleImputer(strategy="median").fit_transform(osub[["pH_water", "TOC"]].to_numpy(dtype=float))
            oy = osub[target_col].map(CLASS_3_TO_IDX).to_numpy()
            pre = XGBClassifier(n_estimators=40, max_depth=2, learning_rate=0.05, eval_metric="mlogloss", random_state=42, verbosity=0)
            pre.fit(oX, oy)
            otsp_pre_booster = pre

        ph_oc_idx = [feat_cols.index("pH"), feat_cols.index("OC")]

        # 1. LORO evaluation
        for test_src in unique_sources:
            tr_mask = sources != test_src
            te_mask = sources == test_src
            X_tr, y_tr = X[tr_mask], y[tr_mask]
            X_te, y_te = X[te_mask], y[te_mask]

            # Existing OTSP baseline on shared features (no Indian fit)
            if otsp_pre_booster is not None:
                imp_te = SimpleImputer(strategy="median").fit(X_tr[:, ph_oc_idx]).transform(X_te[:, ph_oc_idx])
                pred_base = otsp_pre_booster.predict(imp_te)
                loro_results.setdefault("OTSP_Baseline", {})[f"to_{test_src}"] = round(
                    float(f1_score(y_te, pred_base, average="macro", zero_division=0)), 4
                )

            for cname, pipe in make_candidates(42).items():
                preds = _fit_predict_safe(pipe, X_tr, y_tr, X_te)
                loro_results.setdefault(cname, {})[f"to_{test_src}"] = round(
                    float(f1_score(y_te, preds, average="macro", zero_division=0)), 4
                )

            if otsp_pre_booster is not None:
                imp = SimpleImputer(strategy="median").fit(X_tr[:, ph_oc_idx])
                preds_ft = _finetune_otsp_predict(
                    otsp_pre_booster.get_booster(),
                    imp.transform(X_tr[:, ph_oc_idx]),
                    y_tr,
                    imp.transform(X_te[:, ph_oc_idx]),
                    seed=42,
                )
                loro_results.setdefault("OTSP_Pretrained_Finetuned_XGB", {})[f"to_{test_src}"] = round(
                    float(f1_score(y_te, preds_ft, average="macro", zero_division=0)), 4
                )

        # 2. Repeated StratifiedGroupKFold (5 folds x 3 seeds = 15 folds)
        fold_scores: dict[str, list[float]] = {
            "OTSP_Baseline": [],
            "RegLogReg": [],
            "ShallowRF": [],
            "MonotoneXGB": [],
            "OTSP_Pretrained_Finetuned_XGB": [],
        }
        for seed in seeds:
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for tr_idx, te_idx in sgkf.split(X, y, sub_groups):
                X_tr, y_tr = X[tr_idx], y[tr_idx]
                X_te, y_te = X[te_idx], y[te_idx]

                if otsp_pre_booster is not None:
                    imp_b = SimpleImputer(strategy="median").fit(X_tr[:, ph_oc_idx])
                    pred_b = otsp_pre_booster.predict(imp_b.transform(X_te[:, ph_oc_idx]))
                    fold_scores["OTSP_Baseline"].append(float(f1_score(y_te, pred_b, average="macro", zero_division=0)))

                for cname, pipe in make_candidates(seed).items():
                    preds = _fit_predict_safe(pipe, X_tr, y_tr, X_te)
                    fold_scores[cname].append(float(f1_score(y_te, preds, average="macro", zero_division=0)))

                if otsp_pre_booster is not None:
                    imp_ft = SimpleImputer(strategy="median").fit(X_tr[:, ph_oc_idx])
                    preds_ft = _finetune_otsp_predict(
                        otsp_pre_booster.get_booster(),
                        imp_ft.transform(X_tr[:, ph_oc_idx]),
                        y_tr,
                        imp_ft.transform(X_te[:, ph_oc_idx]),
                        seed=seed,
                    )
                    fold_scores["OTSP_Pretrained_Finetuned_XGB"].append(float(f1_score(y_te, preds_ft, average="macro", zero_division=0)))

        cv_summary = {}
        base_folds = fold_scores["OTSP_Baseline"]
        for cname, vals in fold_scores.items():
            if not vals:
                continue
            entry = {
                "mean_macro_f1": round(float(np.mean(vals)), 4),
                "std_macro_f1": round(float(np.std(vals, ddof=1)), 4),
            }
            if cname != "OTSP_Baseline" and base_folds:
                entry["paired_diff_vs_otsp"] = _paired_diff_ci(base_folds, vals)
            cv_summary[cname] = entry

        summary["nutrients"][nut] = {
            "n_samples": int(len(sub)),
            "loro_macro_f1": loro_results,
            "repeated_grouped_cv_15folds": cv_summary,
        }

    # Check adoption rule: must beat OTSP_Baseline with 95% CI > 0 on ALL 3 nutrients
    adopted_b = None
    for cname in ("RegLogReg", "ShallowRF", "MonotoneXGB", "OTSP_Pretrained_Finetuned_XGB"):
        if all(
            summary["nutrients"][nut]["repeated_grouped_cv_15folds"].get(cname, {}).get("paired_diff_vs_otsp", {}).get("beats_ci", False)
            for nut in ("N", "P", "K")
        ):
            # Also require non-degenerate LORO? Log plainly either way
            adopted_b = cname
            break

    summary["adopted_candidate"] = adopted_b
    return summary


def write_results_markdown(exp_a: dict[str, Any], exp_b: dict[str, Any]) -> None:
    lines = [
        "# Phase 3 Experimental Results",
        "",
        "**Date:** 2026-12-08  ",
        "**Protocol:** `reports/phase_final/PRE_REGISTRATION.md`",
        "",
        "---",
        "",
        "## Experiment A — Soil-Type CNN TTA & Validation-Only Temperature Scaling",
        "",
        f"- **Checkpoint:** `models/soil_classifier/best_model.pth` (weights frozen; `val n={exp_a['n_val']}`, `test n={exp_a['n_test']}`)",
        f"- **Adopted Variant:** `{exp_a['adopted_candidate'] or 'None (kept baseline)'}`"
        + (f" (`T={exp_a['adopted_temperature']}`, `tta_mode={exp_a['adopted_tta_mode']}`)" if exp_a["adopted_candidate"] else ""),
        f"- **Caveat:** {exp_a['caveat']}",
        "",
        "| Candidate | T | TTA | Val Acc | Val Macro-F1 | Val LogLoss | Val ECE | Test Acc | Test Macro-F1 | Test LogLoss | Test ECE |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in exp_a["candidates"]:
        v, t = c["val"], c["test"]
        lines.append(
            f"| {c['candidate']} | {c['temperature']:.4f} | {c['tta_mode']} | "
            f"{v['accuracy']:.4f} | {v['macro_f1']:.4f} | {v['log_loss']:.4f} | {v['ece_15']:.4f} | "
            f"{t['accuracy']:.4f} | {t['macro_f1']:.4f} | {t['log_loss']:.4f} | {t['ece_15']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## Experiment B — Indian NPK Generalisation (`AgriNet` + `Pune SHC`)",
        "",
        f"- **Dataset:** `indian_shc_combined.csv` (`n={exp_b['n_total']}`, features `{exp_b['features']}`)",
        f"- **Adopted Variant:** `{exp_b['adopted_candidate'] or 'None (no variant beat baseline across all 3 nutrients under 95% CI)'}`",
        "",
    ])
    for nut, ndata in exp_b["nutrients"].items():
        lines.append(f"### Nutrient {nut} (`n={ndata['n_samples']}`)")
        lines.append("| Candidate | Mean CV Macro-F1 ± Std | Diff vs OTSP Baseline (95% CI) | LORO Macro-F1 |")
        lines.append("|---|---:|---|---|")
        for cname, cstats in ndata["repeated_grouped_cv_15folds"].items():
            diff = cstats.get("paired_diff_vs_otsp")
            diff_str = f"{diff['mean_diff']:+.4f} [{diff['ci95_low']:+.4f}, {diff['ci95_high']:+.4f}]" if diff else "Baseline"
            loro = ndata["loro_macro_f1"].get(cname, {})
            loro_str = ", ".join(f"{k}={v:.4f}" for k, v in loro.items())
            lines.append(f"| {cname} | {cstats['mean_macro_f1']:.4f} ± {cstats['std_macro_f1']:.4f} | {diff_str} | {loro_str} |")
        lines.append("")

    (OUT_DIR / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exp_a = run_experiment_a()
    exp_b = run_experiment_b()
    payload = {"experiment_a": exp_a, "experiment_b": exp_b}
    (OUT_DIR / "phase3_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_results_markdown(exp_a, exp_b)
    print(json.dumps({"exp_a_adopted": exp_a["adopted_candidate"], "exp_b_adopted": exp_b["adopted_candidate"]}, indent=2))


if __name__ == "__main__":
    main()

