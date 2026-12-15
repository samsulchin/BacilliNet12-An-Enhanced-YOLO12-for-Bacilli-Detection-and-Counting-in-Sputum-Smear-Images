"""
Two-stage dataset integrity audit for BacilliNet12 (Section 3.2):
  1. Cryptographic hashing (MD5 & SHA-256) -> verify zero byte-level duplicates.
  2. Visual similarity screening -> 64-bit dHash (Hamming <= 8) + SSIM (>= 0.85)
     across train/val/test partitions to verify zero overlapping FoVs.
  3. Export image-level partition lists and SHA-256 checksums.

Note: Original slide-to-FoV mapping records were lost due to a hardware failure.
Consequently, this two-stage hash and SSIM audit verifies only image-level
uniqueness and the absence of duplicate or overlapping FoVs across partitions;
it does not independently prove zero slide or patient overlap.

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


def audit_dataset(data_root: Path, out_dir: Path, dhash_thresh: int = 8, ssim_thresh: float = 0.85) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, object]] = []
    sha_seen: Dict[str, str] = {}
    exact_dups = 0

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
            lbl_path = lbl_dir / f"{p.stem}.txt"
            n_boxes = len([ln for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]) if lbl_path.exists() else 0

            records.append({
                "split": split,
                "filename": p.name,
                "path": p,
                "md5": md5,
                "sha256": sha256,
                "dhash": dh,
                "n_bacilli": n_boxes,
            })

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

    with open(out_dir / "sha256_checksums.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "filename", "n_bacilli", "md5", "sha256"])
        for r in records:
            w.writerow([r["split"], r["filename"], r["n_bacilli"], r["md5"], r["sha256"]])

    print(f"Total unique images audited : {len(records)}")
    print(f"Total annotations           : {sum(int(r['n_bacilli']) for r in records)}")
    print(f"Byte-level exact duplicates : {exact_dups}")
    print(f"Cross-split near-duplicates : {len(near_dups)} (dHash <= {dhash_thresh} & SSIM >= {ssim_thresh})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-stage dataset integrity audit (MD5/SHA-256 + dHash/SSIM).")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("manifests"), type=Path)
    args = parser.parse_args()
    audit_dataset(args.data_root, args.out_dir)
