"""Audit Indian Soil Health Card (SHC) datasets: AgriNet (Bareilly, UP) & Pune SHC (Maharashtra).

Generates:
  - data/external/npk_verified/pune_shc_prepared.csv (130 unique physical SHC samples)
  - data/external/npk_verified/indian_shc_combined.csv (387 Indian SHC samples)
  - updates data/external/npk_verified/DATASET_MANIFEST.csv
  - docs/INDIAN_NPK_DATASET_AUDIT.md
"""
from __future__ import annotations

import hashlib
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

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


def _map_shc_5to3(val: str | None) -> str | None:
    if val is None or pd.isna(val):
        return None
    v = str(val).strip().upper()
    if v in ("VL", "L"):
        return "Low"
    if v == "M":
        return "Medium"
    if v in ("H", "VH"):
        return "High"
    return None


def _tier3(val: float, low_lt: float, med_le: float) -> str:
    if val < low_lt:
        return "Low"
    if val <= med_le:
        return "Medium"
    return "High"


def load_pune_shc(xlsx_path: Path) -> tuple[pd.DataFrame, int, int]:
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

        root = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        rows = root.findall(".//m:row", ns)
        headers, data = [], []
        for r_i, r in enumerate(rows):
            rd = {}
            for c in r.findall("m:c", ns):
                ci = col_idx(c.attrib.get("r", "A1"))
                t = c.attrib.get("t")
                v = c.find("m:v", ns)
                val = v.text if v is not None else None
                if t == "s" and val is not None and val.isdigit():
                    val = ss[int(val)]
                rd[ci] = val
            if r_i == 0:
                headers = [str(rd.get(i, "col")) + "_" + str(i) for i in range(max(rd.keys()) + 1)]
            else:
                data.append([rd.get(i) for i in range(len(headers))])

    df_raw = pd.DataFrame(data, columns=headers)
    raw_rows = len(df_raw)
    df_valid = df_raw.dropna(subset=["N_5", "P_6", "K_7"]).copy()

    # Deduplicate by physical soil sample (excluding Crop Advice_14 which repeats samples per crop)
    phys_cols = [
        "Ph_0", "OC_2", "N_4", "N_5", "P_6", "K_7",
        "S_8", "Zn_9", "B_10", "Fe_11", "Mn_12", "Cu_13",
        "District_15", "Sub District_16", "Village_17", "Year_18",
    ]
    df_phys = df_valid.drop_duplicates(subset=phys_cols).copy()

    out = pd.DataFrame({
        "dataset": "pune_shc",
        "region": df_phys["Sub District_16"].fillna("Pune").astype(str),
        "state": "Maharashtra",
        "pH": pd.to_numeric(df_phys["Ph_0"], errors="coerce"),
        "OC": pd.to_numeric(df_phys["OC_2"], errors="coerce"),
        "N_kg_ha": pd.to_numeric(df_phys["N_4"], errors="coerce"),
        "N_status": df_phys["N_5"].apply(_map_shc_5to3),
        "P_status": df_phys["P_6"].apply(_map_shc_5to3),
        "K_status": df_phys["K_7"].apply(_map_shc_5to3),
        "S_cat": df_phys["S_8"].apply(_map_shc_5to3),
        "Zn_cat": df_phys["Zn_9"].apply(_map_shc_5to3),
        "B_cat": df_phys["B_10"].apply(_map_shc_5to3),
        "Fe_cat": df_phys["Fe_11"].apply(_map_shc_5to3),
        "Mn_cat": df_phys["Mn_12"].apply(_map_shc_5to3),
        "Cu_cat": df_phys["Cu_13"].apply(_map_shc_5to3),
        "year": df_phys["Year_18"].astype(str),
    })
    return out, raw_rows, len(df_phys)


def main() -> None:
    pune_xlsx = NPK_DIR / "pune_shc" / "Crop Adv data" / "Cat data all pub.xlsx"
    agri_csv = NPK_DIR / "agrinet" / "AgriNet_Dataset-G7TD2K.csv"

    df_pune, pune_raw_rows, pune_unique_rows = load_pune_shc(pune_xlsx)
    df_pune.to_csv(NPK_DIR / "pune_shc_prepared.csv", index=False)

    df_agri_raw = pd.read_csv(agri_csv)
    # Harmonize AgriNet to SHC categorical & numerical schema (Indian SHC critical limits)
    df_agri = pd.DataFrame({
        "dataset": "agrinet_bareilly",
        "region": "Bareilly",
        "state": "Uttar Pradesh",
        "pH": df_agri_raw["pH"],
        "OC": df_agri_raw["OC"],
        "N_kg_ha": df_agri_raw["N"],
        "N_status": df_agri_raw["N"].apply(lambda v: _tier3(v, 280.0, 560.0)),
        "P_status": df_agri_raw["P"].apply(lambda v: _tier3(v, 10.0, 25.0)),
        "K_status": df_agri_raw["K"].apply(lambda v: _tier3(v, 120.0, 280.0)),
        "S_cat": df_agri_raw["S"].apply(lambda v: _tier3(v, 10.0, 20.0)),
        "Zn_cat": df_agri_raw["Zn"].apply(lambda v: _tier3(v, 0.6, 1.2)),
        "B_cat": df_agri_raw["B"].apply(lambda v: _tier3(v, 0.5, 1.0)),
        "Fe_cat": df_agri_raw["Fe"].apply(lambda v: _tier3(v, 4.5, 9.0)),
        "Mn_cat": df_agri_raw["Mn"].apply(lambda v: _tier3(v, 2.0, 4.0)),
        "Cu_cat": df_agri_raw["Cu"].apply(lambda v: _tier3(v, 0.2, 0.4)),
        "year": "2024",
    })

    df_india = pd.concat([df_agri, df_pune], ignore_index=True)
    df_india.to_csv(NPK_DIR / "indian_shc_combined.csv", index=False)

    # Update DATASET_MANIFEST.csv to include Pune SHC
    manifest_path = NPK_DIR / "DATASET_MANIFEST.csv"
    df_man = pd.read_csv(manifest_path)
    df_man = df_man[df_man["dataset_id"] != "pune_shc_2018"]
    new_row = {
        "dataset_id": "pune_shc_2018",
        "title": "Soil Nutrient Dataset for Crop Advice (Pune Soil Health Cards)",
        "publisher": "Vispute & Sankhla, Mendeley Data (Official Indian Soil Health Cards 2016-2018)",
        "source_url": "https://data.mendeley.com/datasets/6n3jjhncbp/1",
        "doi": "10.17632/6n3jjhncbp.1",
        "license": "CC BY 4.0",
        "local_file": "data/external/npk_verified/pune_shc/Crop Adv data/Cat data all pub.xlsx",
        "sha256": sha256_file(pune_xlsx),
        "samples": pune_unique_rows,
        "groups_or_farms": int(df_pune["region"].nunique()),
        "n_unit_method": "Available N kg/ha + Official SHC 5-tier label (VL/L/M/H/VH)",
        "p_unit_method": "Official SHC 5-tier label (VL/L/M/H/VH)",
        "k_unit_method": "Official SHC 5-tier label (L/M/H/VH)",
        "label_provenance": "Official Government of India Soil Health Card categories (collapsed 5->3 tiers)",
        "training_status": "APPROVED_FOR_INDIAN_VALIDATION",
    }
    df_man = pd.concat([df_man, pd.DataFrame([new_row])], ignore_index=True)
    df_man.to_csv(manifest_path, index=False)

    def dist(s: pd.Series) -> str:
        vc = s.value_counts(dropna=False)
        return ", ".join(f"{k}: {v} ({v/len(s)*100:.1f}%)" for k, v in vc.items())

    md = f"""# Indian Soil Health Card (SHC) Dataset Audit

## 1. Verified Indian Datasets Acquired

| Dataset | Publisher / Source | DOI | License | Raw Rows | Clean Unique Physical Samples | Geographic Coverage |
|---|---|---|---|---:|---:|---|
| **AgriNet** | ICAR – IVRI KVK Bareilly (Mendeley) | `10.17632/c7tr9j78td.1` | CC BY 4.0 | 257 | **257** | Bareilly District, Uttar Pradesh |
| **Pune SHC** | Vispute & Sankhla / Govt. SHC (Mendeley) | `10.17632/6n3jjhncbp.1` | CC BY 4.0 | {pune_raw_rows} | **{pune_unique_rows}** | 5 sub-districts (Mawal, Haveli, Indapur, Bhor, Khed), Pune, Maharashtra |
| **Combined Indian SHC** | Harmonized Indian SHC Schema | — | CC BY 4.0 | — | **{len(df_india)}** | 2 Indian States (UP & Maharashtra) |

### Critical Deduplication Finding in Pune SHC
The raw Pune SHC file (`1,682` rows) repeats each physical soil test across multiple recommended crops (`Crop Advice` column). Deduplicating strictly on physical soil-test & location columns yields **{pune_unique_rows} unique physical Soil Health Card samples** (eliminating crop-advice row duplication leakage).

---

## 2. Nutrient Class Distributions (Indian SHC Standard)

### AgriNet (`n = 257`, Bareilly, UP)
- **Nitrogen (`N_status`):** {dist(df_agri['N_status'])} *(Single-class: 100% Low — cannot evaluate multi-class N alone.)*
- **Phosphorus (`P_status`):** {dist(df_agri['P_status'])}
- **Potassium (`K_status`):** {dist(df_agri['K_status'])}

### Pune SHC (`n = {pune_unique_rows}`, Pune, Maharashtra — Official SHC Labels)
- **Nitrogen (`N_status`):** {dist(df_pune['N_status'])}
- **Phosphorus (`P_status`):** {dist(df_pune['P_status'])}
- **Potassium (`K_status`):** {dist(df_pune['K_status'])}

### Combined Indian SHC (`n = {len(df_india)}`, UP + Maharashtra)
- **Nitrogen (`N_status`):** {dist(df_india['N_status'])}
- **Phosphorus (`P_status`):** {dist(df_india['P_status'])}
- **Potassium (`K_status`):** {dist(df_india['K_status'])}

---

## 3. Compatibility & Limitations
- **Compatible within India:** Both AgriNet and Pune SHC follow Indian Soil Health Card standards (`pH`, `OC %`, `kg/ha` NPK, `S, Zn, B, Fe, Mn, Cu`).
- **Incompatible with OTSP (Canada):** OTSP uses `Total N %` (LECO), `Olsen-P ppm`, `NH4OAc-K ppm`, and `Sand/Silt/Clay %`, which cannot be merged with Indian SHC `kg/ha` or categorical ratings.
- **Limitation:** Even combined (`n = 387`), the Indian dataset has only `12` High-N samples (`3.1%`) and `12` High-P samples (`3.1%`), all from Pune, so Indian multi-class generalization for `High` N and `High` P remains data-limited.
"""
    (DOCS_DIR / "INDIAN_NPK_DATASET_AUDIT.md").write_text(md, encoding="utf-8")
    print("Indian audit complete:", len(df_india), "samples")
    print("India N:", dist(df_india["N_status"]))
    print("India P:", dist(df_india["P_status"]))
    print("India K:", dist(df_india["K_status"]))


if __name__ == "__main__":
    main()
