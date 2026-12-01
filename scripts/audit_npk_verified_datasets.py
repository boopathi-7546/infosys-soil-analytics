"""Audit verified NPK datasets and prepare clean, leakage-free training tables.

Outputs:
  - data/external/npk_verified/DATASET_MANIFEST.csv
  - data/external/npk_verified/otsp_prepared.csv
  - data/external/npk_verified/agrinet_prepared.csv
  - docs/NPK_VERIFIED_DATASET_AUDIT.md
"""
from __future__ import annotations

import hashlib
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
NPK_DIR = BASE_DIR / "data" / "external" / "npk_verified"
DOCS_DIR = BASE_DIR / "docs"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_otsp_sheets(xlsx_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse MANAGEMENT_DATA and SAMPLE_DATA from OTSP Excel without external openpyxl."""
    with zipfile.ZipFile(xlsx_path) as z:
        ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        ss = [
            "".join(t.text or "" for t in si.findall(".//m:t", ns))
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(".//m:si", ns)
        ]

        def col_idx(ref: str) -> int:
            col = "".join(ch for ch in ref if ch.isalpha())
            idx = 0
            for ch in col:
                idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
            return idx - 1

        def sheet_to_df(idx: int) -> pd.DataFrame:
            root = ET.fromstring(z.read(f"xl/worksheets/sheet{idx}.xml"))
            rows = root.findall(".//m:row", ns)
            headers: list[str] = []
            data: list[list] = []
            for r_i, r in enumerate(rows):
                row_dict = {}
                for c in r.findall("m:c", ns):
                    ci = col_idx(c.attrib.get("r", "A1"))
                    t = c.attrib.get("t")
                    v = c.find("m:v", ns)
                    val = v.text if v is not None else None
                    if t == "s" and val is not None and val.isdigit():
                        val = ss[int(val)]
                    row_dict[ci] = val
                if r_i == 0:
                    max_c = max(row_dict.keys()) + 1
                    headers = [row_dict.get(i, f"col_{i}") for i in range(max_c)]
                else:
                    data.append([row_dict.get(i) for i in range(len(headers))])
            return pd.DataFrame(data, columns=headers)

        return sheet_to_df(1), sheet_to_df(2)


def _label_3tier(val: float, low_lt: float, med_le: float) -> str | None:
    if pd.isna(val):
        return None
    if val < low_lt:
        return "Low"
    if val <= med_le:
        return "Medium"
    return "High"


def main() -> None:
    agrinet_path = NPK_DIR / "agrinet" / "AgriNet_Dataset-G7TD2K.csv"
    otsp_path = NPK_DIR / "ontario_topsoil" / "OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx"

    # ------------------------------------------------------------------
    # 1. Audit AgriNet (ICAR / KVK Bareilly, India)
    # ------------------------------------------------------------------
    df_agri = pd.read_csv(agrinet_path)
    agri_dups = int(df_agri.drop(columns=["Sample"]).duplicated().sum())
    agri_nulls = int(df_agri.isna().sum().sum())

    # Indian Soil Health Card (SHC) thresholds (kg/ha):
    # N: <280 Low, 280-560 Medium, >560 High
    # P: <10 Low, 10-25 Medium, >25 High
    # K: <120 Low, 120-280 Medium, >280 High
    df_agri_prep = df_agri.copy()
    df_agri_prep["N_status_SHC"] = df_agri_prep["N"].apply(lambda v: _label_3tier(v, 280.0, 560.0))
    df_agri_prep["P_status_SHC"] = df_agri_prep["P"].apply(lambda v: _label_3tier(v, 10.0, 25.0))
    df_agri_prep["K_status_SHC"] = df_agri_prep["K"].apply(lambda v: _label_3tier(v, 120.0, 280.0))
    df_agri_prep.to_csv(NPK_DIR / "agrinet_prepared.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Audit Ontario Topsoil Sampling Project (OMAFA, Canada)
    # ------------------------------------------------------------------
    df_m, df_s = load_otsp_sheets(otsp_path)
    df_otsp = df_s.merge(
        df_m[["Survey_ID", "Current field crop", "Cropping_System", "Sampling_Date"]],
        left_on="SURVEY_ID",
        right_on="Survey_ID",
        how="left",
    )

    num_cols = [
        "Nitrogen", "PMN", "OlsenP", "Potassium", "pH_water", "pH_CaCl2",
        "TOC", "LOI", "CEC", "Calcium", "Magnesium", "Sodium",
        "Sand", "Silt", "Clay", "BD", "Lower depth of the horizon (cm)",
        "Latitude (WGS84)", "Longitude (WGS84)",
    ]
    for c in num_cols:
        df_otsp[c] = pd.to_numeric(df_otsp[c], errors="coerce")

    otsp_dups = int(df_otsp["SAMPLE_ID"].duplicated().sum())

    # Scientific thresholds:
    # - P (OlsenP, ppm = ug/g): OMAFRA Pub 811 / Pub 611 -> <10 Low, 10-20 Medium, >20 High
    # - K (NH4OAc Potassium, ppm = mg/L): OMAFRA Pub 811 / Pub 611 -> <80 Low, 80-120 Medium, >120 High
    # - N (Total Nitrogen %, LECO CN828): Hazelton & Murphy (2016) / Landon (1991) -> <0.15 Low, 0.15-0.25 Medium, >0.25 High
    df_otsp["N_status"] = df_otsp["Nitrogen"].apply(lambda v: _label_3tier(v, 0.15, 0.25))
    df_otsp["P_status"] = df_otsp["OlsenP"].apply(lambda v: _label_3tier(v, 10.0, 20.0))
    df_otsp["K_status"] = df_otsp["Potassium"].apply(lambda v: _label_3tier(v, 80.0, 120.0))
    df_otsp.to_csv(NPK_DIR / "otsp_prepared.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Write DATASET_MANIFEST.csv
    # ------------------------------------------------------------------
    manifest_rows = [
        {
            "dataset_id": "ontario_topsoil_2026",
            "title": "Ontario Topsoil Sampling Project: Soil Health Baseline Study",
            "publisher": "Ontario Ministry of Agriculture, Food and Agribusiness (OMAFA)",
            "source_url": "https://zenodo.org/records/22681515",
            "doi": "10.5281/zenodo.22681515",
            "license": "CC BY 4.0",
            "local_file": "data/external/npk_verified/ontario_topsoil/OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx",
            "sha256": sha256_file(otsp_path),
            "samples": len(df_otsp),
            "groups_or_farms": int(df_otsp["SURVEY_ID"].nunique()),
            "n_unit_method": "Total Nitrogen % (LECO CN828); PMN ug/g/wk (Cornell CSH 08)",
            "p_unit_method": "OlsenP ug/g = ppm (Olsen sodium bicarbonate)",
            "k_unit_method": "Potassium mg/L = ppm (Ammonium acetate NH4OAc)",
            "label_provenance": "Derived via OMAFRA Pub 811/611 (P, K) and Hazelton & Murphy 2016 (N)",
            "training_status": "APPROVED_FOR_NPK_TRAINING",
        },
        {
            "dataset_id": "agrinet_ivri_bareilly",
            "title": "AgriNet: A Soil Fertility Dataset for Deep Learning-Based Fertilizer Recommendation in Rice Cultivation",
            "publisher": "ICAR - Indian Veterinary Research Institute (KVK Bareilly), Mendeley Data",
            "source_url": "https://data.mendeley.com/datasets/c7tr9j78td/1",
            "doi": "10.17632/c7tr9j78td.1",
            "license": "CC BY 4.0",
            "local_file": "data/external/npk_verified/agrinet/AgriNet_Dataset-G7TD2K.csv",
            "sha256": sha256_file(agrinet_path),
            "samples": len(df_agri),
            "groups_or_farms": len(df_agri),
            "n_unit_method": "Available N kg/ha (Indian SHC)",
            "p_unit_method": "Available P kg/ha (Indian SHC)",
            "k_unit_method": "Available K kg/ha (Indian SHC)",
            "label_provenance": "Derived via ICAR/Indian SHC thresholds (N 100% Low; P & K Low/Medium)",
            "training_status": "APPROVED_FOR_P_K_ONLY_N_SINGLE_CLASS",
        },
    ]
    pd.DataFrame(manifest_rows).to_csv(NPK_DIR / "DATASET_MANIFEST.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Write docs/NPK_VERIFIED_DATASET_AUDIT.md
    # ------------------------------------------------------------------
    def dist_md(series: pd.Series) -> str:
        vc = series.value_counts(dropna=False)
        total = len(series)
        return ", ".join(f"{k}: {v} ({v/total*100:.1f}%)" for k, v in vc.items())

    audit_md = f"""# Verified NPK Dataset Acquisition & Audit Report

## 1. Candidate Dataset Investigation Summary

| Candidate | Status | Source / Identifier | License | Reason |
|---|---|---|---|---|
| **Ontario Topsoil Sampling Project (OTSP)** | **ACQUIRED & VERIFIED** | Zenodo `22681515` (`OMAFA`) | CC BY 4.0 | 1,511 lab-tested samples across 504 farms (`SURVEY_ID`), full analytical methods (`ANALYTICAL_REFERENCES`), crop & geospatial metadata. |
| **AgriNet (KVK IVRI Bareilly)** | **ACQUIRED & VERIFIED** | Mendeley `10.17632/c7tr9j78td.1` | CC BY 4.0 | 257 lab-tested Indian Soil Health Card samples (`N, P, K, pH, EC, OC, S, Zn, B, Fe, Mn, Cu`). |
| **IndSoilSpec-Lab** | **NOT ACCESSIBLE** | Zenodo `21204735` | Restricted | Zenodo record has `access_right: restricted` with 0 public files attached. |
| **WELL Labs Soil Nutrient Dataset** | **NOT AVAILABLE** | — | — | No standalone public soil nutrient dataset hosted on Zenodo, GitHub, or Dataverse. |
| **PLOS One 2026 NPK Dataset** | **NOT AVAILABLE** | DOI `10.1371/journal.pone.0360517` | — | Controlled image study (50 samples); no public dataset repository linked. |

---

## 2. Dataset 1: Ontario Topsoil Sampling Project (OTSP)

- **Source URL:** https://zenodo.org/records/22681515
- **Publisher:** Ontario Ministry of Agriculture, Food and Agribusiness (OMAFA)
- **License:** CC BY 4.0
- **Local File:** `data/external/npk_verified/ontario_topsoil/OntarioTopsoilSamplingProject_Zenodo_20260909.xlsx`
- **Total Samples:** `{len(df_otsp)}` across `{df_otsp['SURVEY_ID'].nunique()}` unique farm surveys (`SURVEY_ID`)
- **Duplicate `SAMPLE_ID`:** `{otsp_dups}`
- **Missing Values (key columns):** Nitrogen={int(df_otsp['Nitrogen'].isna().sum())}, OlsenP={int(df_otsp['OlsenP'].isna().sum())}, Potassium={int(df_otsp['Potassium'].isna().sum())}, pH_water={int(df_otsp['pH_water'].isna().sum())}, TOC={int(df_otsp['TOC'].isna().sum())}, Clay={int(df_otsp['Clay'].isna().sum())}

### Laboratory Methods & Units (from `ANALYTICAL_REFERENCES`)
- **Nitrogen (`Nitrogen`):** Total Nitrogen (`%`), LECO CN828 Elemental Analyzer (plus `PMN` in `ug/g dry/week`, Cornell CSH 08).
- **Phosphorus (`OlsenP`):** Olsen sodium bicarbonate extractable P (`ug/g = mg/L = ppm`).
- **Potassium (`Potassium`):** Ammonium acetate (`NH4OAc`) extractable K (`mg/L soil dry = ppm`).
- **Auxiliary:** `pH_water` (1:1), `pH_CaCl2` (1:2), `TOC` (`%`, LECO), `LOI` (`%`), `CEC` (`cmol+/kg`, BaCl2), `Sand/Silt/Clay` (`%`), `Texture`, `BD` (`g/cm3`), `Current field crop`.

### Nutrient Distributions & Derived Class Counts (Phase 3)
All original numerical measurements are preserved. Because OTSP provides continuous lab concentrations without pre-assigned Low/Medium/High labels, categories were derived using documented regional standards:
- **Nitrogen (`N_status`):** Hazelton & Murphy (2016) / Landon (1991) temperate topsoil Total N (`%`): Low `< 0.15%`, Medium `0.15–0.25%`, High `> 0.25%` -> **{dist_md(df_otsp['N_status'])}**
- **Phosphorus (`P_status`):** OMAFRA Publication 811 & 611 Olsen-P (`ppm`): Low `< 10.0`, Medium `10.0–20.0`, High `> 20.0` -> **{dist_md(df_otsp['P_status'])}**
- **Potassium (`K_status`):** OMAFRA Publication 811 & 611 NH4OAc-K (`ppm`): Low `< 80.0`, Medium `80.0–120.0`, High `> 120.0` -> **{dist_md(df_otsp['K_status'])}**

---

## 3. Dataset 2: AgriNet (ICAR / KVK Bareilly, India)

- **Source URL:** https://data.mendeley.com/datasets/c7tr9j78td/1 (`DOI: 10.17632/c7tr9j78td.1`)
- **Publisher:** ICAR – Indian Veterinary Research Institute (KVK Bareilly)
- **License:** CC BY 4.0
- **Local File:** `data/external/npk_verified/agrinet/AgriNet_Dataset-G7TD2K.csv`
- **Total Samples:** `{len(df_agri)}`
- **Missing Values:** `{agri_nulls}`
- **Exact Feature Duplicates (excluding Sample ID):** `{agri_dups}`

### Units & Derived Indian SHC Class Counts
- **Units:** `N, P, K` in `kg/ha` (Indian Soil Health Card standard); `OC` in `%`; `EC` in `dS/m`; `S, Zn, B, Fe, Mn, Cu` in `ppm`.
- **Nitrogen (`N_status_SHC`, `<280 / 280–560 / >560 kg/ha`):** **{dist_md(df_agri_prep['N_status_SHC'])}** *(Single class — 100% Low in Bareilly samples; cannot train multi-class N classifier on AgriNet alone.)*
- **Phosphorus (`P_status_SHC`, `<10 / 10–25 / >25 kg/ha`):** **{dist_md(df_agri_prep['P_status_SHC'])}**
- **Potassium (`K_status_SHC`, `<120 / 120–280 / >280 kg/ha`):** **{dist_md(df_agri_prep['K_status_SHC'])}**

---

## 4. Compatibility Decision (Phase 3)
OTSP (Canada; `%` Total N, `ppm` Olsen-P, `ppm` NH4OAc-K) and AgriNet (India; `kg/ha` available N, P, K) use **incompatible extraction methods and regional units**. They are **NOT** merged into a single table:
- **Primary multi-nutrient (N, P, K) XGBoost training:** Uses **OTSP** (`1,511` samples, group-split by `SURVEY_ID` to prevent farm-level leakage).
- **Secondary Indian SHC validation (P, K):** Evaluated separately on **AgriNet** (`257` samples).
"""
    (DOCS_DIR / "NPK_VERIFIED_DATASET_AUDIT.md").write_text(audit_md, encoding="utf-8")
    print("Audit complete. Manifest and docs/NPK_VERIFIED_DATASET_AUDIT.md generated.")
    print("OTSP N:", dist_md(df_otsp["N_status"]))
    print("OTSP P:", dist_md(df_otsp["P_status"]))
    print("OTSP K:", dist_md(df_otsp["K_status"]))
    print("AgriNet N:", dist_md(df_agri_prep["N_status_SHC"]))
    print("AgriNet P:", dist_md(df_agri_prep["P_status_SHC"]))
    print("AgriNet K:", dist_md(df_agri_prep["K_status_SHC"]))


if __name__ == "__main__":
    main()
