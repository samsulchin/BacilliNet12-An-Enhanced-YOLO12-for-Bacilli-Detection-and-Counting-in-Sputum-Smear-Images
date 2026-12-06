"""
Matched-recall precision and stratified recall on the test split (Table 7).

For S6, S12, S18 and S24:
  - P @ R = 85% and P @ R = 90%, interpolated from the Ultralytics test PR curve
    (NMS IoU 0.70, max_det 300), the same curve as Fig. 8.
  - Recall at tau*_val (match IoU >= 0.50) for subsets of the ground-truth boxes:
      size      tertiles of the ground-truth box area in pixels^2 (small / medium / large)
      crowding  clustered = IoU > 0 with at least one other ground-truth box in the
                same image, isolated = all others
      contrast  low-contrast = bottom quartile of local L* contrast, defined as
                |mean L* inside the box - mean L* in the surrounding ring|, where
                the ring is the box enlarged by half its size on every side

The tertile cut-offs, quartile cut-off and stratum sizes are printed so they can
be checked against the note of Table 7. Local contrast is measured on the images
in --contrast-dir (default: the evaluated test images); pass the raw test images
to measure it before preprocessing.

Usage:
    python stratified_recall.py --data-dir /path/to/DATASET_FULL_BOOST --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from evaluate_frozen import IMAGE_EXTS, box_iou_matrix, find_data_yaml, greedy_match, read_gt_boxes

# (name, weights relative to the repo root, tau*_val from Table 4, label in Table 7)
MODELS = [
    ("S6", "weights/yolo12n_standard.pt", 0.38, "S6 (Standard YOLO12n)"),
    ("S12", "weights/yolo12n-spd_full_best.pt", 0.46, "S12 (+ SPD-Conv)"),
    ("S18", "weights/yolo12n-p2_full_best.pt", 0.35, "S18 (+ P2 head)"),
    ("S24", "weights/bacillinet12_best.pt", 0.37, "S24 (BacilliNet12)"),
]


def local_contrast(lightness: np.ndarray, box: np.ndarray) -> float:
    h, w = lightness.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    inner = (slice(max(int(y1), 0), min(int(np.ceil(y2)), h)), slice(max(int(x1), 0), min(int(np.ceil(x2)), w)))
    ox1, oy1 = max(int(x1 - bw / 2), 0), max(int(y1 - bh / 2), 0)
    ox2, oy2 = min(int(np.ceil(x2 + bw / 2)), w), min(int(np.ceil(y2 + bh / 2)), h)
    outer = lightness[oy1:oy2, ox1:ox2].astype(np.float64)
    inside = lightness[inner].astype(np.float64)
    ring_sum, ring_n = outer.sum() - inside.sum(), outer.size - inside.size
    if inside.size == 0 or ring_n <= 0:
        return 0.0
    return abs(inside.mean() - ring_sum / ring_n)


def ground_truth_table(img_dir: Path, lbl_dir: Path, contrast_dir: Path) -> pd.DataFrame:
    """One row per ground-truth box with its area, crowding flag and local contrast."""
    rows = []
    for p in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        img = cv2.imread(str(contrast_dir / p.name)) if (contrast_dir / p.name).exists() else cv2.imread(str(p))
        h, w = img.shape[:2]
        lightness = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 0]
        gt = read_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)
        iou = box_iou_matrix(gt, gt)
        if len(gt):
            np.fill_diagonal(iou, 0.0)
        for k, box in enumerate(gt):
            rows.append({
                "image": p.name, "k": k,
                "area": float((box[2] - box[0]) * (box[3] - box[1])),
                "clustered": bool(len(gt) > 1 and iou[k].max() > 0),
                "contrast": local_contrast(lightness, box),
            })
    return pd.DataFrame(rows)


def matched_flags(model: YOLO, img_dir: Path, lbl_dir: Path, tau: float, device: str) -> Dict[str, np.ndarray]:
    hits = {}
    for p in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        res = model.predict(str(p), conf=tau, iou=0.70, max_det=300, device=device, verbose=False)[0]
        h, w = res.orig_shape
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        scores = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))
        hits[p.name] = greedy_match(boxes, scores, read_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h), 0.50)[2]
    return hits


def precision_at_recall(model: YOLO, data_yaml: Path, device: str, recalls=(0.85, 0.90)) -> List[float]:
    m = model.val(data=str(data_yaml), split="test", iou=0.70, max_det=300, device=device, plots=False, verbose=False)
    recall, precision = np.asarray(m.curves_results[0][0]), np.atleast_2d(m.curves_results[0][1])[0]
    return [float(np.interp(r, recall, precision)) * 100 for r in recalls]


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Matched-recall precision and stratified recall (Table 7).")
    p.add_argument("--data-dir", required=True, type=Path, help="DATASET_FULL_BOOST with a test/ folder.")
    p.add_argument("--data-yaml", type=Path)
    p.add_argument("--contrast-dir", type=Path, help="Images used for local contrast (default: evaluated test images).")
    p.add_argument("--weights", nargs=4, type=Path, metavar=("S6", "S12", "S18", "S24"),
                   default=[root / m[1] for m in MODELS])
    p.add_argument("--tau", nargs=4, type=float, metavar=("S6", "S12", "S18", "S24"),
                   default=[m[2] for m in MODELS])
    p.add_argument("--device", default="0")
    p.add_argument("--out", type=Path, default=Path("table7_stratified_recall.csv"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    img_dir, lbl_dir = args.data_dir / "test/images", args.data_dir / "test/labels"
    data_yaml = args.data_yaml or find_data_yaml(args.data_dir)

    gt = ground_truth_table(img_dir, lbl_dir, args.contrast_dir or img_dir)
    q1, q2 = np.quantile(gt["area"], [1 / 3, 2 / 3])
    c25 = np.quantile(gt["contrast"], 0.25)
    strata = {
        "Small Box Recall (%)": gt["area"] < q1,
        "Medium Box Recall (%)": (gt["area"] >= q1) & (gt["area"] <= q2),
        "Large Box Recall (%)": gt["area"] > q2,
        "Isolated Recall (%)": ~gt["clustered"],
        "Clustered/Overlap R (%)": gt["clustered"],
        "Low-Contrast Recall (%)": gt["contrast"] <= c25,
    }
    print(f"{len(gt)} ground-truth boxes")
    print(f"area tertiles: < {q1:.0f} px2 / {q1:.0f}-{q2:.0f} px2 / > {q2:.0f} px2")
    print(f"low-contrast cut-off (25th percentile): {c25:.2f}")
    print("stratum sizes: " + ", ".join(f"{k.split(' R')[0]} n={int(v.sum())}" for k, v in strata.items()))

    rows = []
    for (name, _, _, label), w, tau in zip(MODELS, args.weights, args.tau):
        print(f"[{name}] {w} (tau*_val = {tau:.2f})")
        model = YOLO(str(w))
        hits = matched_flags(model, img_dir, lbl_dir, tau, args.device)
        hit = np.array([hits[r.image][r.k] for r in gt.itertuples()])
        row = {"Model (Full)": label}
        if data_yaml is not None:
            p85, p90 = precision_at_recall(model, data_yaml, args.device)
            row.update({"P @ R=85% (%)": round(p85, 2), "P @ R=90% (%)": round(p90, 2)})
        for col, mask in strata.items():
            row[col] = round(float(hit[mask.to_numpy()].mean() * 100), 2)
        rows.append(row)

    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    print(f"\nSaved to {args.out.resolve()}")


if __name__ == "__main__":
    main()
