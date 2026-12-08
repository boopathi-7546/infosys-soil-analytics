"""Generate publication-grade visualizations from real audited datasets and experiment outputs."""
from __future__ import annotations

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT_DIR = Path("reports/hybrid_indian_soil_pipeline")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Audited Dataset Distribution (Unpaired vs Verified Paired)
    sources = [
        ("Rice NPK (Tabular)", 1999, "#4C72B0"),
        ("Phase D2 Clean (RGB Images)", 1205, "#55A868"),
        ("AgriNet UP (Tabular SHC)", 257, "#4C72B0"),
        ("Pune SHC MH (Tabular SHC)", 130, "#4C72B0"),
        ("soildb Unverified Tests", 32, "#DD8452"),
        ("Verified Paired Indian", 0, "#C44E52"),
    ]
    labels, counts, colors = zip(*sources)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bars = ax.barh(labels[::-1], counts[::-1], color=colors[::-1])
    for bar, val in zip(bars, counts[::-1]):
        ax.text(val + 25, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)
    ax.set_xlabel("Sample Count")
    ax.set_title("Audited Indian Soil Datasets vs. Eligible Paired Samples (n = 0)")
    ax.set_xlim(0, 2300)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "dataset_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Indian SHC Regional Distribution (AgriNet UP vs Pune MH)
    agrinet = pd.read_csv("data/external/npk_verified/agrinet_prepared.csv")
    pune = pd.read_csv("data/external/npk_verified/pune_shc_prepared.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].hist(agrinet["pH"].dropna(), bins=15, alpha=0.7, label="AgriNet (Bareilly UP, n=257)", color="#4C72B0")
    axes[0].hist(pune["pH"].dropna(), bins=15, alpha=0.7, label="Pune SHC (Maharashtra, n=130)", color="#55A868")
    axes[0].set_title("Indian SHC Soil pH Distribution")
    axes[0].set_xlabel("pH")
    axes[0].set_ylabel("Count")
    axes[0].legend(fontsize=8)

    axes[1].hist(agrinet["OC"].dropna(), bins=15, alpha=0.7, label="AgriNet (UP)", color="#4C72B0")
    axes[1].hist(pune["OC"].dropna(), bins=15, alpha=0.7, label="Pune SHC (MH)", color="#55A868")
    axes[1].set_title("Indian SHC Organic Carbon (%) Distribution")
    axes[1].set_xlabel("Organic Carbon (%)")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "indian_shc_location_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Phase E3 3-Way Model Comparison (Controlled NPK-50 Pilot)
    e3_df = pd.read_csv("reports/phase_e3_controlled_npk/phase_e3_summary.csv")
    print(e3_df.to_string(index=False))

    targets = ["N", "P", "K"]
    models = ["A_Image_Linear", "B_Tabular_RF", "C_Hybrid_Linear"]
    x = range(len(targets))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for idx, m in enumerate(models):
        vals = [
            float(e3_df[(e3_df["nutrient"] == t) & (e3_df["model"] == m)]["pooled_macro_f1"].iloc[0])
            for t in targets
        ]
        ax.bar([xi + (idx - 1) * width for xi in x], vals, width=width, label=m)
    ax.set_xticks(list(x))
    ax.set_xticklabels(["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"])
    ax.set_ylabel("Pooled Out-of-Fold Macro-F1")
    ax.set_ylim(0, 0.7)
    ax.set_title("Controlled NPK-50 Pilot (n=50 Liquid Extracts): Image vs Tabular vs Hybrid")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT_DIR / "phase_e3_model_comparison.png", dpi=150)
    plt.close(fig)

    manifest = {
        "generated_plots": [
            str(OUT_DIR / "dataset_distribution.png"),
            str(OUT_DIR / "indian_shc_location_distribution.png"),
            str(OUT_DIR / "phase_e3_model_comparison.png"),
        ]
    }
    (OUT_DIR / "visualization_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
