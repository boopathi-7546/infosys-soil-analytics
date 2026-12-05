"""Phase D2.1 — Deduplicated Soil Image Dataset Preparation.

Builds a leakage-free 70/15/15 stratified split from data/raw/ under:
  - data/processed/phase_d2_clean/{train,val,test}/{class_name}/
  - reports/phase_d2/

Never modifies data/raw/, existing data/processed/{train,val,test}, or
models/soil_classifier/best_model.pth.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
VALID_CLASSES: tuple[str, ...] = (
    "alluvial_soil",
    "black_soil",
    "clay_soil",
    "laterite_soil",
    "red_soil",
    "sandy_soil",
)
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})


@dataclass
class RawImageRecord:
    rel_path: str
    abs_path: Path
    class_name: str
    width: int
    height: int
    md5: str
    dhash: str
    dhash_224: str


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return hex(int(bits, 2))


def scan_raw_images(raw_dir: Path = Path("data/raw")) -> tuple[list[RawImageRecord], list[dict[str, str]]]:
    records: list[RawImageRecord] = []
    skipped_or_corrupted: list[dict[str, str]] = []

    for cls_name in VALID_CLASSES:
        cls_dir = raw_dir / cls_name
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if not p.is_file():
                continue
            rel = str(p.relative_to(raw_dir)).replace("\\", "/")
            if p.suffix.lower() not in IMAGE_EXTENSIONS:
                skipped_or_corrupted.append({"path": rel, "reason": f"non_image_extension:{p.suffix}"})
                continue
            try:
                raw_bytes = p.read_bytes()
                md5 = hashlib.md5(raw_bytes).hexdigest()
                with Image.open(p) as im:
                    im.load()
                    rgb = im.convert("RGB")
                    w, h = rgb.size
                    dh = compute_dhash(rgb)
                    buf = io.BytesIO()
                    rgb.resize((224, 224), Image.Resampling.BILINEAR).save(buf, format="JPEG", quality=95)
                    buf.seek(0)
                    with Image.open(buf) as jpg_im:
                        dh_224 = compute_dhash(jpg_im)
                records.append(RawImageRecord(
                    rel_path=rel,
                    abs_path=p,
                    class_name=cls_name,
                    width=w,
                    height=h,
                    md5=md5,
                    dhash=dh,
                    dhash_224=dh_224,
                ))
            except Exception as exc:
                skipped_or_corrupted.append({"path": rel, "reason": f"corrupted:{exc}"})
    return records, skipped_or_corrupted


def build_duplicate_components(records: list[RawImageRecord]) -> list[list[RawImageRecord]]:
    """Group exact MD5 and perceptual dHash matches via connected components."""
    n = len(records)
    adj: list[set[int]] = [set() for _ in range(n)]
    by_md5: dict[str, list[int]] = defaultdict(list)
    by_dhash: dict[str, list[int]] = defaultdict(list)
    by_dhash_224: dict[str, list[int]] = defaultdict(list)

    for idx, rec in enumerate(records):
        by_md5[rec.md5].append(idx)
        by_dhash[rec.dhash].append(idx)
        by_dhash_224[rec.dhash_224].append(idx)

    for bucket_map in (by_md5, by_dhash, by_dhash_224):
        for idxs in bucket_map.values():
            if len(idxs) > 1:
                head = idxs[0]
                for other in idxs[1:]:
                    adj[head].add(other)
                    adj[other].add(head)

    visited = [False] * n
    components: list[list[RawImageRecord]] = []
    for i in range(n):
        if visited[i]:
            continue
        comp: list[RawImageRecord] = []
        q = deque([i])
        visited[i] = True
        while q:
            cur = q.popleft()
            comp.append(records[cur])
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    q.append(nxt)
        comp.sort(key=lambda r: (-(r.width * r.height), r.rel_path))
        components.append(comp)
    return components


def prepare_clean_dataset(
    raw_dir: Path = Path("data/raw"),
    out_dir: Path = Path("data/processed/phase_d2_clean"),
    reports_dir: Path = Path("reports/phase_d2"),
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    records, skipped = scan_raw_images(raw_dir)
    original_counts = Counter(r.class_name for r in records)
    components = build_duplicate_components(records)

    clean_reps: list[RawImageRecord] = []
    duplicate_groups_log: list[dict[str, Any]] = []
    conflicting_groups: list[dict[str, Any]] = []
    removed_exact_md5 = 0
    removed_near_dhash = 0

    for comp_id, comp in enumerate(components, start=1):
        labels = sorted({r.class_name for r in comp})
        if len(comp) == 1:
            clean_reps.append(comp[0])
            continue

        md5_set = {r.md5 for r in comp}
        is_conflict = len(labels) > 1
        group_entry = {
            "group_id": comp_id,
            "size": len(comp),
            "labels": labels,
            "has_label_conflict": is_conflict,
            "resolution": "EXCLUDED_CONFLICTING_LABELS" if is_conflict else f"KEPT_REPRESENTATIVE:{comp[0].rel_path}",
            "member_paths": [r.rel_path for r in comp],
            "member_md5s": [r.md5 for r in comp],
            "member_dhashes": [r.dhash for r in comp],
        }
        duplicate_groups_log.append(group_entry)

        if is_conflict:
            conflicting_groups.append(group_entry)
            continue

        # Keep highest-resolution deterministic representative
        rep = comp[0]
        clean_reps.append(rep)
        for dup in comp[1:]:
            if dup.md5 == rep.md5:
                removed_exact_md5 += 1
            else:
                removed_near_dhash += 1

    final_counts = Counter(r.class_name for r in clean_reps)

    # Stratified 70 / 15 / 15 split on clean representatives
    indices = np.arange(len(clean_reps))
    y_labels = [r.class_name for r in clean_reps]

    tr_idx, tmp_idx, _, y_tmp = train_test_split(
        indices, y_labels, test_size=0.30, stratify=y_labels, random_state=seed
    )
    val_idx, te_idx = train_test_split(
        tmp_idx, test_size=0.50, stratify=y_tmp, random_state=seed
    )

    split_map: dict[int, str] = {}
    for i in tr_idx:
        split_map[int(i)] = "train"
    for i in val_idx:
        split_map[int(i)] = "val"
    for i in te_idx:
        split_map[int(i)] = "test"

    # Write clean RGB 224x224 JPEGs into isolated out_dir
    if out_dir.exists():
        for old_f in out_dir.rglob("*.jpg"):
            old_f.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict[str, str]] = []
    split_counts: dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}

    for i, rec in enumerate(clean_reps):
        sp = split_map[i]
        dest_dir = out_dir / sp / rec.class_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_name = f"{Path(rec.rel_path).stem}_{rec.md5[:8]}.jpg"
        dest_path = dest_dir / dest_name
        with Image.open(rec.abs_path) as im:
            rgb = im.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            rgb.save(dest_path, format="JPEG", quality=95)
        split_counts[sp][rec.class_name] += 1
        manifest_rows.append({
            "split": sp,
            "class_name": rec.class_name,
            "clean_path": str(dest_path).replace("\\", "/"),
            "original_raw_path": rec.rel_path,
            "orig_md5": rec.md5,
            "orig_dhash": rec.dhash,
        })

    # Post-write integrity verification on out_dir
    verify_md5: dict[str, list[str]] = defaultdict(list)
    verify_dhash: dict[str, list[str]] = defaultdict(list)
    verify_corrupted = 0
    for sp in ("train", "val", "test"):
        for p in (out_dir / sp).rglob("*.jpg"):
            try:
                b = p.read_bytes()
                verify_md5[hashlib.md5(b).hexdigest()].append(f"{sp}/{p.parent.name}/{p.name}")
                with Image.open(p) as im:
                    im.load()
                    verify_dhash[compute_dhash(im)].append(f"{sp}/{p.parent.name}/{p.name}")
            except Exception:
                verify_corrupted += 1

    cross_md5_leaks = [v for v in verify_md5.values() if len({x.split("/")[0] for x in v}) > 1]
    cross_dhash_leaks = [v for v in verify_dhash.values() if len({x.split("/")[0] for x in v}) > 1]
    within_md5_dups = [v for v in verify_md5.values() if len(v) > 1]
    within_dhash_dups = [v for v in verify_dhash.values() if len(v) > 1]

    # Save reports
    manifest_csv = reports_dir / "clean_split_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "class_name", "clean_path", "original_raw_path", "orig_md5", "orig_dhash"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    dup_json = reports_dir / "duplicate_groups_report.json"
    summary = {
        "raw_valid_images": len(records),
        "raw_non_image_or_corrupted_skipped": skipped,
        "original_class_counts": dict(sorted(original_counts.items())),
        "total_duplicate_groups": len(duplicate_groups_log),
        "conflicting_label_groups_excluded": len(conflicting_groups),
        "conflicting_groups": conflicting_groups,
        "removed_exact_md5": removed_exact_md5,
        "removed_near_dhash": removed_near_dhash,
        "clean_representatives_total": len(clean_reps),
        "final_class_counts": dict(sorted(final_counts.items())),
        "split_counts": {sp: dict(sorted(c.items())) for sp, c in split_counts.items()},
        "integrity_verification": {
            "corrupted_clean_images": verify_corrupted,
            "cross_split_md5_leaks": len(cross_md5_leaks),
            "cross_split_dhash_leaks": len(cross_dhash_leaks),
            "within_split_md5_dups": len(within_md5_dups),
            "within_split_dhash_dups": len(within_dhash_dups),
        },
        "duplicate_groups": duplicate_groups_log,
    }
    dup_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write Markdown report
    rows_md = "\n".join(
        f"| `{cls}` | {original_counts[cls]} | {final_counts[cls]} | {split_counts['train'][cls]} | {split_counts['val'][cls]} | {split_counts['test'][cls]} |"
        for cls in VALID_CLASSES
    )
    conflict_md = (
        "\n".join(f"- Group {g['group_id']} ({g['labels']}): `{g['member_paths']}`" for g in conflicting_groups)
        if conflicting_groups
        else "- None (all duplicate groups had consistent class labels)."
    )
    small_classes = [cls for cls in VALID_CLASSES if split_counts["test"][cls] < 15]
    small_note = (
        f"Classes with `< 15` test samples: `{', '.join(small_classes)}` — interpret per-class metrics cautiously."
        if small_classes
        else "All classes have `>= 15` test samples."
    )

    report_md = (
        "# Phase D2.1 — Clean Deduplicated Soil Image Dataset Report\n\n"
        f"- **Source:** `data/raw/` (`{len(records)}` valid images; `{len(skipped)}` non-image metadata/placeholder files skipped)\n"
        f"- **Output Directory:** `data/processed/phase_d2_clean/` (`seed = {seed}`, `70/15/15` stratified split)\n"
        f"- **Duplicate Groups Found:** `{len(duplicate_groups_log)}` (`{removed_exact_md5}` exact MD5 removed, `{removed_near_dhash}` perceptual dHash removed, `{len(conflicting_groups)}` conflicting-label groups excluded)\n"
        f"- **Final Clean Representatives:** **`{len(clean_reps)}`**\n\n"
        "## Class & Split Distribution\n\n"
        "| Class | Original Raw | Clean Deduplicated | Train (70%) | Val (15%) | Test (15%) |\n"
        "|---|---:|---:|---:|---:|---:|\n"
        f"{rows_md}\n"
        f"| **Total** | **{len(records)}** | **{len(clean_reps)}** | **{sum(split_counts['train'].values())}** | **{sum(split_counts['val'].values())}** | **{sum(split_counts['test'].values())}** |\n\n"
        f"- **Small-Class Stratification Note:** {small_note}\n\n"
        "## Conflicting-Label Duplicate Groups\n\n"
        f"{conflict_md}\n\n"
        "## Post-Split Integrity Verification\n\n"
        f"- Corrupted clean images: `{verify_corrupted}`\n"
        f"- Cross-split MD5 leaks: `{len(cross_md5_leaks)}`\n"
        f"- Cross-split dHash leaks: `{len(cross_dhash_leaks)}`\n"
        f"- Within-split MD5 duplicates: `{len(within_md5_dups)}`\n"
        f"- Within-split dHash duplicates: `{len(within_dhash_dups)}`\n"
    )
    (reports_dir / "PHASE_D2_1_CLEAN_DATASET_REPORT.md").write_text(report_md, encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = prepare_clean_dataset()
    print("Clean dataset prepared:", res["clean_representatives_total"], "images")
    print("Split counts:", res["split_counts"])
    print("Conflicting groups excluded:", res["conflicting_label_groups_excluded"])
    print("Integrity:", res["integrity_verification"])

