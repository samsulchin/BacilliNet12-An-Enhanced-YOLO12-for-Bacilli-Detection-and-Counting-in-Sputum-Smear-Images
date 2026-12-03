"""
Multi-stage image preprocessing for BacilliNet12 (Section 3.3, Eqs. 1–6).

Pipeline (applied sequentially):
    1. Median filter (3x3)     - Eq. (1): suppresses impulsive noise while preserving edges.
    2. CLAHE on L* channel     - Eq. (2): clipLimit=2.0, tileGridSize=(8, 8) in CIELAB.
    3. CIELAB color boost      - Eqs. (3)-(6): signed float subtraction max(a* - 128, 0),
                                 3x3 Gaussian smoothing, Otsu binary mask M(x, y),
                                 min-max normalization E(x, y) (0 when empty mask), and
                                 clipped signed update R'=R+E, B'=B+E, G'=G-50*M.

Usage:
    python Preprocessing.py --src DATASET_FIX --out-root .
    python Preprocessing.py --src DATASET_FIX --out-root . --scenarios DATASET_FULL_BOOST
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Dict, Iterable, List

import cv2
import numpy as np
from tqdm import tqdm

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")

SCENARIOS: Dict[str, Dict[str, object]] = {
    "DATASET_MEDIAN":           {"median": True,  "clahe": False, "color": False, "mode": "none"},
    "DATASET_CLAHE":            {"median": False, "clahe": True,  "color": False, "mode": "none"},
    "DATASET_CIELAB_TRANSFORM": {"median": False, "clahe": False, "color": True,  "mode": "boost"},
    "DATASET_MEDIAN_CLAHE":     {"median": True,  "clahe": True,  "color": False, "mode": "none"},
    "DATASET_FULL_BOOST":       {"median": True,  "clahe": True,  "color": True,  "mode": "boost"},
}


def ensure_odd_kernel(value: int) -> int:
    """Return a valid odd kernel size for the median filter (minimum 3)."""
    value = int(value)
    if value < 3:
        return 3
    return value if value % 2 == 1 else value + 1


def preprocess_bacilli_image(
    img_bgr: np.ndarray,
    median_kernel: int = 3,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
    mode: str = "boost",
    use_median: bool = True,
    use_clahe: bool = True,
    use_color_synthesis: bool = True,
) -> np.ndarray:
    """Apply the multi-stage preprocessing pipeline to a single BGR uint8 image."""
    current_img = img_bgr.copy()

    # Stage 1: Median filter (Eq. 1)
    if use_median:
        current_img = cv2.medianBlur(current_img, ensure_odd_kernel(median_kernel))

    # Stage 2: CLAHE on 8-bit L* channel (Eq. 2)
    if use_clahe:
        lab = cv2.cvtColor(current_img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=float(clip_limit),
            tileGridSize=(int(tile_grid_size), int(tile_grid_size)),
        )
        l_clahe = clahe.apply(l_ch)
        current_img = cv2.cvtColor(cv2.merge((l_clahe, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # Stage 3: CIELAB color space transformation (Eqs. 3–6)
    if use_color_synthesis:
        final_lab = cv2.cvtColor(current_img, cv2.COLOR_BGR2LAB)
        _, final_a, _ = cv2.split(final_lab)

        # Signed float subtraction so values < 128 become 0 without uint8 wrap-around
        red_float = np.maximum(final_a.astype(np.float32) - 128.0, 0.0)

        # 3x3 Gaussian smoothing + Otsu thresholding on 8-bit map -> binary mask M(x, y)
        smoothed_red = cv2.GaussianBlur(red_float, (3, 3), 0)
        smoothed_u8 = np.clip(np.rint(smoothed_red), 0, 255).astype(np.uint8)
        _, mask_u8 = cv2.threshold(
            smoothed_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        mask = (mask_u8 > 0).astype(np.float32)

        # Masked red intensity -> min-max normalization to [0, 255]; 0 if zero dynamic range (Eq. 5)
        masked_red = red_float * mask
        r_min = float(masked_red.min())
        r_max = float(masked_red.max())
        if r_max > r_min:
            e_map = (masked_red - r_min) * (255.0 / (r_max - r_min))
        else:
            e_map = np.zeros_like(masked_red, dtype=np.float32)

        b_ch, g_ch, r_ch = cv2.split(current_img)
        if mode == "boost":
            # Eq. (6): signed arithmetic + clipping to [0, 255] before uint8 rounding
            r_out = np.clip(np.rint(r_ch.astype(np.float32) + e_map), 0, 255).astype(np.uint8)
            b_out = np.clip(np.rint(b_ch.astype(np.float32) + e_map), 0, 255).astype(np.uint8)
            g_out = np.clip(np.rint(g_ch.astype(np.float32) - 50.0 * mask), 0, 255).astype(np.uint8)
            current_img = cv2.merge((b_out, g_out, r_out))
        elif mode == "paper":
            e_u8 = np.clip(np.rint(e_map), 0, 255).astype(np.uint8)
            synthetic_b = np.where(mask_u8 > 0, e_u8, b_ch)
            current_img = cv2.merge((synthetic_b, g_ch, r_ch))

    return current_img


def iter_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def create_data_yaml(output_dir: Path) -> None:
    yaml_text = (
        f'path: "{output_dir.resolve().as_posix()}"\n'
        "train: train/images\n"
        "val: val/images\n"
        "test: test/images\n\n"
        "nc: 1\n"
        "names:\n"
        "  0: bacilli\n"
    )
    (output_dir / "data_preprocessed.yaml").write_text(yaml_text, encoding="utf-8")


def process_scenario(input_dir: Path, out_dir: Path, config: Dict[str, object]) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    total_processed = 0
    for split in SPLITS:
        src_img_dir = input_dir / split / "images"
        src_lbl_dir = input_dir / split / "labels"
        if not src_img_dir.exists():
            continue
        dst_img_dir = out_dir / split / "images"
        dst_lbl_dir = out_dir / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        images = iter_images(src_img_dir)
        for img_path in tqdm(images, desc=f"{out_dir.name}/{split}", leave=False):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            proc = preprocess_bacilli_image(
                img,
                mode=str(config["mode"]),
                use_median=bool(config["median"]),
                use_clahe=bool(config["clahe"]),
                use_color_synthesis=bool(config["color"]),
            )
            cv2.imwrite(str(dst_img_dir / img_path.name), proc)
            lbl_src = src_lbl_dir / f"{img_path.stem}.txt"
            if lbl_src.exists():
                shutil.copy2(lbl_src, dst_lbl_dir / lbl_src.name)
            total_processed += 1

    create_data_yaml(out_dir)
    return total_processed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate preprocessed dataset variants for BacilliNet12.")
    p.add_argument("--src", required=True, type=Path, help="Path to raw YOLO dataset (DATASET_FIX).")
    p.add_argument("--out-root", default=Path("."), type=Path, help="Output root directory.")
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS.keys()), choices=list(SCENARIOS.keys()))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    for name in args.scenarios:
        n = process_scenario(args.src, args.out_root / name, SCENARIOS[name])
        print(f"Finished {name}: {n} images processed.")


if __name__ == "__main__":
    main()
