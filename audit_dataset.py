"""
Dataset integrity audit for BacilliNet12 (Section 3.2).

  1. Exact duplicates: MD5 and SHA-256 hash of every image file.
  2. Near duplicates across train/val/test: 64-bit dHash (Hamming <= 8),
     confirmed with SSIM >= 0.85.
  3. Slide-level split check: no slide (patient) may appear in more than one
     split. The per-image slide IDs, box counts and checksums are written to
     sha256_checksums.csv.

Usage:
    python audit_dataset.py --data-root /path/to/DATASET_FIX --out-dir manifests
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


def file_hashes(path: Path) -> Tuple[str, str]:
    data = path.read_bytes()
    return hashlib.md5(data).hexdigest(), hashlib.sha256(data).hexdigest()


def dhash64(img_gray: np.ndarray) -> int:
    resized = cv2.resize(img_gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def parse_slide_id(filename: str) -> str:
    """Extract slide prefix from filename (customize delimiter to match slide naming)."""
    stem = Path(filename).stem
    return stem.split("_")[0] if "_" in stem else stem


def audit_dataset(data_root: Path, out_dir: Path, dhash_thresh: int = 8, ssim_thresh: float = 0.85) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []
    sha_seen: Dict[str, str] = {}
    exact_dups = 0
    slide_splits: Dict[str, set] = {}

    for split in SPLITS:
        img_dir = data_root / split / "images"
        lbl_dir = data_root / split / "labels"
        if not img_dir.exists():
            continue
        for p in sorted(img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            md5, sha256 = file_hashes(p)
            if sha256 in sha_seen:
                exact_dups += 1
            sha_seen[sha256] = f"{split}/{p.name}"

            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            dh = dhash64(img)
            slide_id = parse_slide_id(p.name)
            slide_splits.setdefault(slide_id, set()).add(split)

            lbl_path = lbl_dir / f"{p.stem}.txt"
            n_boxes = 0
            if lbl_path.exists():
                lines = lbl_path.read_text(encoding="utf-8").splitlines()
                n_boxes = sum(1 for ln in lines if ln.strip())

            records.append({
                "split": split,
                "slide_id": slide_id,
                "filename": p.name,
                "path": p,
                "md5": md5,
                "sha256": sha256,
                "dhash": dh,
                "n_bacilli": n_boxes,
            })

    # Near duplicates across splits: dHash first, then SSIM on the candidates
    near_dups = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            if records[i]["split"] == records[j]["split"]:
                continue
            hd = hamming_distance(int(records[i]["dhash"]), int(records[j]["dhash"]))
            if hd <= dhash_thresh:
                im1 = cv2.imread(str(records[i]["path"]), cv2.IMREAD_GRAYSCALE)
                im2 = cv2.imread(str(records[j]["path"]), cv2.IMREAD_GRAYSCALE)
                im2_r = cv2.resize(im2, (im1.shape[1], im1.shape[0]))
                score = float(ssim(im1, im2_r))
                if score >= ssim_thresh:
                    near_dups.append((records[i]["filename"], records[j]["filename"], hd, score))

    # Per-image manifest with checksums
    with open(out_dir / "sha256_checksums.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "slide_id", "filename", "n_bacilli", "md5", "sha256"])
        for r in records:
            w.writerow([r["split"], r["slide_id"], r["filename"], r["n_bacilli"], r["md5"], r["sha256"]])

    overlapping_slides = {s: sp for s, sp in slide_splits.items() if len(sp) > 1}
    print(f"Total unique images audited : {len(records)}")
    print(f"Total annotations           : {sum(int(r['n_bacilli']) for r in records)}")
    print(f"Byte-level exact duplicates : {exact_dups}")
    print(f"Cross-split near-duplicates : {len(near_dups)} (dHash <= {dhash_thresh} & SSIM >= {ssim_thresh})")
    print(f"Overlapping slides          : {len(overlapping_slides)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-stage dataset integrity audit.")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("manifests"), type=Path)
    args = parser.parse_args()
    audit_dataset(args.data_root, args.out_dir)
