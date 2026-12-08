"""Phase E3 — Controlled NPK Image + Tabular Hybrid Pilot (Zenodo 22485202).

Evaluates:
  - Majority-class baseline (DummyClassifier)
  - A: Image-only (central 50% crop color stats + frozen EfficientNet-B0 embeddings)
  - B: Tabular-only (legitimate non-target-leaking lab NPK + sampling depth)
  - C: Hybrid (Image + Tabular)

All preprocessing (imputation, scaling, PCA, class weighting) is fitted strictly
inside each of the 5 provided outer physical-sample folds (random_state=42).
Saves all outputs under reports/phase_e3_controlled_npk/.
"""
from __future__ import annotations

import io
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from torchvision import transforms
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

BASE_DIR = Path(__file__).resolve().parent.parent
ZIP_PATH = (
    BASE_DIR
    / "data"
    / "external_benchmarks"
    / "controlled_npk_50"
    / "PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results.zip"
)
INNER_BASE = "PONE-D-26-13720_NPK_Dataset_Images_and_Analysis_Code_and_results/"
OUT_DIR = BASE_DIR / "reports" / "phase_e3_controlled_npk"

CLASSES = ["Low", "Medium", "High"]
LABEL_TO_IDX = {"Low": 0, "Medium": 1, "High": 2}
SEED = 42

TARGET_CONFIG: dict[str, dict[str, Any]] = {
    "N": {"target_col": "N_class", "lab_cols": ["lab_PHOSPHORUS", "lab_POTASSIUM", "lab_depth_0_15"]},
    "P": {"target_col": "P_class", "lab_cols": ["lab_NITROGEN", "lab_POTASSIUM", "lab_depth_0_15"]},
    "K": {"target_col": "K_class", "lab_cols": ["lab_NITROGEN", "lab_PHOSPHORUS", "lab_depth_0_15"]},
}


def _parse_xlsx_bytes(xlsx_bytes: bytes) -> pd.DataFrame:
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as xz:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in xz.namelist():
            root = ET.fromstring(xz.read("xl/sharedStrings.xml"))
            for si in root.findall("main:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//main:t", ns)))
        sroot = ET.fromstring(xz.read("xl/worksheets/sheet1.xml"))
        rows: list[list[Any]] = []
        for row in sroot.findall(".//main:row", ns):
            rvals = []
            for c in row.findall("main:c", ns):
                t = c.attrib.get("t")
                v = c.find("main:v", ns)
                if v is None or v.text is None:
                    rvals.append(None)
                elif t == "s":
                    rvals.append(shared[int(v.text)])
                else:
                    try:
                        num = float(v.text)
                        rvals.append(int(num) if num.is_integer() else num)
                    except ValueError:
                        rvals.append(v.text)
            rows.append(rvals)
    df = pd.DataFrame(rows[1:], columns=rows[0]).dropna(how="all").reset_index(drop=True)
    df["SampleID"] = df["Sample Name"].astype(str).str.split("(").str[0].str.strip()
    df["lab_depth_0_15"] = df["Sample Name"].astype(str).str.contains("0-15").astype(float)
    df["lab_NITROGEN"] = df["NITROGEN"].astype(float)
    df["lab_PHOSPHORUS"] = df["PHOSPHORUS"].astype(float)
    df["lab_POTASSIUM"] = df["POTASSIUM"].astype(float)
    return df


def _center_crop_50(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    return rgb[y0:y1, x0:x1]


def _extract_color_stats(rgb_crop: np.ndarray) -> dict[str, float]:
    hsv = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2LAB)
    feats: dict[str, float] = {}
    for prefix, arr, chs in [
        ("img_RGB", rgb_crop, ("R", "G", "B")),
        ("img_HSV", hsv, ("H", "S", "V")),
        ("img_LAB", lab, ("L", "a", "b")),
    ]:
        for idx, ch in enumerate(chs):
            vals = arr[:, :, idx].astype(np.float64)
            feats[f"{prefix}_{ch}_mean"] = float(np.mean(vals))
            feats[f"{prefix}_{ch}_std"] = float(np.std(vals))
    return feats


def load_controlled_npk_dataset() -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Load paired Excel table, fold assignments, and deterministic image features."""
    if not ZIP_PATH.is_file():
        raise FileNotFoundError(f"Missing dataset archive: {ZIP_PATH}")

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
    except Exception:
        backbone = efficientnet_b0(weights=None)
    backbone.classifier = nn.Identity()
    backbone.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    with zipfile.ZipFile(ZIP_PATH) as zf:
        df = _parse_xlsx_bytes(zf.read(INNER_BASE + "Labeled_NPK_Dataset.xlsx"))
        with zf.open(INNER_BASE + "NPK_Final_Nested_ML_Experiment/Final_Physical_Sample_Fold_Assignment.csv") as f:
            folds = pd.read_csv(f)

        img_rows: list[dict[str, Any]] = []
        with zipfile.ZipFile(io.BytesIO(zf.read(INNER_BASE + "Soil Extract dataset.zip"))) as nzf:
            for sid in df["SampleID"]:
                img_bytes = nzf.read(f"Extract dataset/{sid}.jpg")
                with Image.open(io.BytesIO(img_bytes)) as pil_img:
                    rgb = np.asarray(pil_img.convert("RGB"))
                crop = _center_crop_50(rgb)
                cstats = _extract_color_stats(crop)
                tensor = tf(Image.fromarray(crop)).unsqueeze(0).to(device)
                with torch.no_grad():
                    emb = backbone(tensor).cpu().numpy()[0]
                row = {"SampleID": sid, **cstats}
                for j, val in enumerate(emb):
                    row[f"img_emb_{j}"] = float(val)
                img_rows.append(row)

    img_df = pd.DataFrame(img_rows)
    merged = df.merge(img_df, on="SampleID", how="inner")
    assert len(merged) == 50, f"Expected 50 paired samples, got {len(merged)}"

    color_cols = sorted(c for c in img_df.columns if c.startswith(("img_RGB_", "img_HSV_", "img_LAB_")))
    emb_cols = [f"img_emb_{j}" for j in range(1280)]
    return merged, folds, color_cols, emb_cols


def _build_model_pipeline(
    experiment: str,
    estimator_kind: str,
    color_cols: list[str],
    emb_cols: list[str],
    lab_cols: list[str],
) -> Pipeline:
    transformers = []
    if experiment in ("A", "C"):
        transformers.append(("img_color", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), color_cols))
        transformers.append(("img_emb", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("pca", PCA(n_components=8, random_state=SEED))]), emb_cols))
    if experiment in ("B", "C"):
        transformers.append(("lab", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), lab_cols))

    pre = ColumnTransformer(transformers=transformers, remainder="drop")

    if estimator_kind == "majority":
        clf = DummyClassifier(strategy="most_frequent")
    elif estimator_kind == "linear":
        clf = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=SEED)
    elif estimator_kind == "rf":
        clf = RandomForestClassifier(n_estimators=200, max_depth=4, class_weight="balanced", random_state=SEED)
    else:
        raise ValueError(f"Unknown estimator_kind: {estimator_kind}")

    return Pipeline([("pre", pre), ("clf", clf)])


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def _plot_confusion_comparison(
    nutrient: str,
    cms: dict[str, list[list[int]]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (title, cm_list) in zip(axes, cms.items()):
        cm = np.asarray(cm_list)
        im = ax.imshow(cm, cmap=plt.cm.Blues)
        ax.set_title(f"{nutrient} — {title}")
        ax.set_xticks(range(len(CLASSES)))
        ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES)
        ax.set_yticklabels(CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_phase_e3() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, folds, color_cols, emb_cols = load_controlled_npk_dataset()

    models_spec = [
        ("Majority", "B", "majority"),
        ("A_Image_Linear", "A", "linear"),
        ("A_Image_RF", "A", "rf"),
        ("B_Tabular_Linear", "B", "linear"),
        ("B_Tabular_RF", "B", "rf"),
        ("C_Hybrid_Linear", "C", "linear"),
        ("C_Hybrid_RF", "C", "rf"),
    ]

    fold_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    full_json: dict[str, Any] = {
        "experiment": "Phase E3 Controlled NPK Image + Tabular Hybrid Pilot",
        "dataset": "Zenodo 10.5281/zenodo.22485202 (50 soil-extract samples U1..U50)",
        "random_seed": SEED,
        "versions": {
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "targets": {},
    }

    for nutrient, cfg in TARGET_CONFIG.items():
        tcol = cfg["target_col"]
        lab_cols = cfg["lab_cols"]
        # Guard: target-defining lab measurement must NEVER be in lab_cols
        forbidden = {"N": "lab_NITROGEN", "P": "lab_PHOSPHORUS", "K": "lab_POTASSIUM"}[nutrient]
        assert forbidden not in lab_cols, f"Target leakage detected: {forbidden} in {lab_cols}"

        y_all = df[tcol].map(LABEL_TO_IDX).values.astype(int)
        target_results: dict[str, Any] = {"lab_features": lab_cols, "models": {}, "hybrid_feature_groups": {}}

        hybrid_group_imp_folds: list[dict[str, float]] = []

        for model_name, exp_code, est_kind in models_spec:
            oof_preds = np.full(len(df), -1, dtype=int)
            fold_metrics_list: list[dict[str, Any]] = []

            for fold_id in range(1, 6):
                fold_sub = folds[folds["Outer Fold"] == fold_id]
                train_ids = set(fold_sub[fold_sub["Role"] == "Training"]["SampleID"])
                test_ids = set(fold_sub[fold_sub["Role"] == "Testing"]["SampleID"])
                assert not (train_ids & test_ids), f"Sample leakage in fold {fold_id}"

                tr_mask = df["SampleID"].isin(train_ids).values
                te_mask = df["SampleID"].isin(test_ids).values

                pipe = _build_model_pipeline(exp_code, est_kind, color_cols, emb_cols, lab_cols)
                pipe.fit(df.loc[tr_mask], y_all[tr_mask])
                preds = pipe.predict(df.loc[te_mask])
                oof_preds[te_mask] = preds

                fm = _compute_metrics(y_all[te_mask], preds)
                fm["nutrient"] = nutrient
                fm["model"] = model_name
                fm["outer_fold"] = fold_id
                fm["test_n"] = int(te_mask.sum())
                fold_metrics_list.append(fm)
                fold_rows.append(fm)

                for sid, yt, yp in zip(df.loc[te_mask, "SampleID"], y_all[te_mask], preds):
                    oof_rows.append({
                        "nutrient": nutrient,
                        "model": model_name,
                        "outer_fold": fold_id,
                        "SampleID": sid,
                        "true_label": CLASSES[int(yt)],
                        "pred_label": CLASSES[int(yp)],
                    })

                if model_name == "C_Hybrid_RF":
                    X_te_t = pipe.named_steps["pre"].transform(df.loc[te_mask])
                    perm = permutation_importance(
                        pipe.named_steps["clf"], X_te_t, y_all[te_mask],
                        n_repeats=20, random_state=SEED, scoring="f1_macro"
                    )
                    n_img_feats = len(color_cols) + 8
                    img_imp = float(sum(max(0.0, perm.importances_mean[i]) for i in range(n_img_feats)))
                    lab_imp = float(sum(max(0.0, perm.importances_mean[i]) for i in range(n_img_feats, len(perm.importances_mean))))
                    hybrid_group_imp_folds.append({"image_group_imp": img_imp, "lab_group_imp": lab_imp})

            assert (oof_preds >= 0).all(), f"Incomplete OOF predictions for {nutrient}/{model_name}"
            pooled_m = _compute_metrics(y_all, oof_preds)
            rep = classification_report(y_all, oof_preds, target_names=CLASSES, output_dict=True, zero_division=0)
            cm = confusion_matrix(y_all, oof_preds, labels=[0, 1, 2]).tolist()

            mean_std = {
                metric: {
                    "mean": round(float(np.mean([f[metric] for f in fold_metrics_list])), 4),
                    "std": round(float(np.std([f[metric] for f in fold_metrics_list])), 4),
                }
                for metric in ("accuracy", "balanced_accuracy", "macro_f1")
            }

            target_results["models"][model_name] = {
                "pooled_oof": pooled_m,
                "fold_mean_std": mean_std,
                "folds": fold_metrics_list,
                "confusion_matrix": cm,
                "classification_report": rep,
            }
            summary_rows.append({
                "nutrient": nutrient,
                "model": model_name,
                "pooled_accuracy": pooled_m["accuracy"],
                "pooled_balanced_accuracy": pooled_m["balanced_accuracy"],
                "pooled_macro_f1": pooled_m["macro_f1"],
                "fold_acc_mean": mean_std["accuracy"]["mean"],
                "fold_acc_std": mean_std["accuracy"]["std"],
                "fold_macro_f1_mean": mean_std["macro_f1"]["mean"],
                "fold_macro_f1_std": mean_std["macro_f1"]["std"],
            })

        # Plot 3-way confusion matrix comparison (Linear A vs B vs C)
        cm_path = OUT_DIR / f"cm_{nutrient.lower()}_comparison.png"
        _plot_confusion_comparison(
            nutrient,
            {
                "A: Image-Only (Linear)": target_results["models"]["A_Image_Linear"]["confusion_matrix"],
                "B: Tabular-Only (Linear)": target_results["models"]["B_Tabular_Linear"]["confusion_matrix"],
                "C: Hybrid (Linear)": target_results["models"]["C_Hybrid_Linear"]["confusion_matrix"],
            },
            cm_path,
        )

        # Save non-causal hybrid feature-group contribution plot
        img_mean = float(np.mean([x["image_group_imp"] for x in hybrid_group_imp_folds]))
        lab_mean = float(np.mean([x["lab_group_imp"] for x in hybrid_group_imp_folds]))
        target_results["hybrid_feature_groups"] = {
            "image_group_mean_perm_macro_f1": round(img_mean, 4),
            "lab_group_mean_perm_macro_f1": round(lab_mean, 4),
        }
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(["Image Features\n(Color + EfficientNet PCA)", "Structured Lab Features\n(Co-NPK + Depth)"], [img_mean, lab_mean], color=["#2D6A4F", "#3A86FF"])
        ax.set_ylabel("Mean Non-Negative Permutation Importance (Macro-F1)")
        ax.set_title(f"{nutrient} — Hybrid RF Group Contributions (Non-Causal)")
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"feature_contributions_{nutrient.lower()}.png", dpi=150)
        plt.close(fig)

        full_json["targets"][nutrient] = target_results

    (OUT_DIR / "phase_e3_metrics.json").write_text(json.dumps(full_json, indent=2), encoding="utf-8")
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "phase_e3_summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT_DIR / "phase_e3_fold_results.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(OUT_DIR / "phase_e3_oof_predictions.csv", index=False)
    print(f"[PHASE_E3] Completed successfully. Results saved to {OUT_DIR}")
    return full_json


if __name__ == "__main__":
    run_phase_e3()

