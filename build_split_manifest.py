"""
Write the actual train/val/test split lists with SHA-256 checksums (Table 1).

Outputs (in --out-dir, default manifests/):
  train_list.csv, val_list.csv, test_list.csv
      One row per image: subset, image file, label file, ground-truth bacilli
      count, image size in bytes, SHA-256 of the image and of its label file.
  subset_image_lists.csv
      The three lists above in one file (1,438 rows).
  split_summary.csv
      Images and annotations per subset, checked against Table 1.
  SHA256SUMS.txt
      `sha256sum -c` compatible checksums of every image and label file,
      with paths relative to --data-root.

Only the Python standard library is needed. The checksums refer to the raw
images (DATASET_FIX); pass --preprocessed to also hash the preprocessed copies
(e.g. DATASET_FULL_BOOST produced by Preprocessing.py).

Usage:
    python build_split_manifest.py --data-root /path/to/DATASET_FIX --out-dir manifests
    python build_split_manifest.py --data-root /path/to/DATASET_FIX \
        --preprocessed /path/to/DATASET_FULL_BOOST

Verify a copy of the dataset against the release:
    cd /path/to/DATASET_FIX && sha256sum -c /path/to/manifests/SHA256SUMS.txt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Optional

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")

# Table 1: images and annotations per subset
TABLE1 = {"train": (1150, 9177), "val": (144, 1132), "test": (144, 1138)}

FIELDS = ["subset", "image_filename", "label_filename", "gt_bacilli", "class_ids",
          "image_bytes", "image_sha256", "label_sha256"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_label(path: Path) -> List[str]:
    """Class id of every box in a YOLO label file (lines with >= 5 fields)."""
    if not path.exists():
        return []
    return [ln.split()[0] for ln in path.read_text(encoding="utf-8").splitlines() if len(ln.split()) >= 5]


def list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                  key=lambda p: p.name)


def split_rows(data_root: Path, split: str, preprocessed: Optional[Path]) -> List[Dict[str, object]]:
    rows = []
    for img in list_images(data_root / split / "images"):
        lbl = data_root / split / "labels" / f"{img.stem}.txt"
        classes = read_label(lbl)
        row: Dict[str, object] = {
            "subset": split,
            "image_filename": img.name,
            "label_filename": lbl.name if lbl.exists() else "",
            "gt_bacilli": len(classes),
            "class_ids": ";".join(sorted(set(classes))),
            "image_bytes": img.stat().st_size,
            "image_sha256": sha256_file(img),
            "label_sha256": sha256_file(lbl) if lbl.exists() else "",
        }
        if preprocessed is not None:
            pre = preprocessed / split / "images" / img.name
            row["preprocessed_sha256"] = sha256_file(pre) if pre.exists() else ""
        rows.append(row)
    return rows


def write_csv(path: Path, rows: List[Dict[str, object]], fields: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Write split lists and SHA-256 checksums.")
    p.add_argument("--data-root", required=True, type=Path, help="Raw YOLO dataset (DATASET_FIX) with train/val/test.")
    p.add_argument("--preprocessed", type=Path, help="Optional preprocessed copy to hash as well.")
    p.add_argument("--out-dir", default=Path("manifests"), type=Path)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fields = FIELDS + (["preprocessed_sha256"] if args.preprocessed else [])
    all_rows: List[Dict[str, object]] = []
    summary = []
    for split in SPLITS:
        rows = split_rows(args.data_root, split, args.preprocessed)
        write_csv(args.out_dir / f"{split}_list.csv", rows, fields)
        all_rows += rows

        n_img, n_box = len(rows), sum(int(r["gt_bacilli"]) for r in rows)
        exp_img, exp_box = TABLE1[split]
        other = sorted({c for r in rows for c in str(r["class_ids"]).split(";") if c and c != "0"})
        summary.append({"subset": split, "images": n_img, "annotations": n_box,
                        "table1_images": exp_img, "table1_annotations": exp_box,
                        "matches_table1": int(n_img == exp_img and n_box == exp_box),
                        "non_zero_class_ids": ";".join(other)})

    n_img, n_box = len(all_rows), sum(int(r["gt_bacilli"]) for r in all_rows)
    summary.append({"subset": "total", "images": n_img, "annotations": n_box,
                    "table1_images": sum(v[0] for v in TABLE1.values()),
                    "table1_annotations": sum(v[1] for v in TABLE1.values()),
                    "matches_table1": int(all(s["matches_table1"] for s in summary)),
                    "non_zero_class_ids": ""})

    write_csv(args.out_dir / "subset_image_lists.csv", all_rows, fields)
    write_csv(args.out_dir / "split_summary.csv", summary, list(summary[0].keys()))

    with (args.out_dir / "SHA256SUMS.txt").open("w", encoding="utf-8", newline="\n") as f:
        for r in all_rows:
            f.write(f"{r['image_sha256']}  {r['subset']}/images/{r['image_filename']}\n")
            if r["label_sha256"]:
                f.write(f"{r['label_sha256']}  {r['subset']}/labels/{r['label_filename']}\n")

    dup = n_img - len({r["image_sha256"] for r in all_rows})
    for s in summary:
        flag = "OK" if s["matches_table1"] else "MISMATCH"
        print(f"  {s['subset']:5s}: {s['images']:4d} images, {s['annotations']:5d} bacilli "
              f"(Table 1: {s['table1_images']}, {s['table1_annotations']}) {flag}")
        if s["non_zero_class_ids"]:
            print(f"         note: label files with class ids other than 0: {s['non_zero_class_ids']}")
    print(f"  byte-identical duplicate images: {dup}")
    print(f"Saved to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
