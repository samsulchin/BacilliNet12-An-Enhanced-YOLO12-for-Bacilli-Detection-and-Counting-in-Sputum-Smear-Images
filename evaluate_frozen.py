"""
Validation-frozen threshold selection and test-set detection/counting
evaluation (Tables 4, 5 and 13).

Protocol:
  - Fixed NMS IoU = 0.70, max_det = 300, match IoU >= 0.50.
  - The confidence threshold tau*_val is selected on the validation split only
    (maximizing F1 over 0.15-0.70 in steps of 0.01) and frozen before the test
    set is evaluated.
  - Reports TP, FP, FN, sum(e_i) = FP - FN, MAE, median |e_i| (IQR), RMSE,
    max |e_i| and the exact-count rate at tau*_val and at tau = 0.25, 0.40, 0.50.
  - Reports the Table 4 row: tau*_val, validation mAP50, P/R/F1 at tau*_val,
    and test mAP50 / mAP50-95.

Note: FoV-level bootstrap helpers retained below are kept for reference only;
in the revised manuscript, inferential FoV-level CIs and p-values were omitted
from Table 11 because slide-to-FoV mapping records are unavailable.

Usage:
    python evaluate_frozen.py --weights weights/bacillinet12_best.pt \
        --data-dir /path/to/DATASET_FULL_BOOST --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from ultralytics import YOLO

from spdconv_register import register_spdconv

register_spdconv()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TAU_GRID = np.round(np.arange(0.15, 0.71, 0.01), 2)


def box_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, boxes1[:, 2] - boxes1[:, 0]) * np.maximum(0.0, boxes1[:, 3] - boxes1[:, 1])
    area2 = np.maximum(0.0, boxes2[:, 2] - boxes2[:, 0]) * np.maximum(0.0, boxes2[:, 3] - boxes2[:, 1])
    return inter / np.maximum(area1[:, None] + area2[None, :] - inter, 1e-9)


def greedy_match(pred_xyxy: np.ndarray, pred_conf: np.ndarray, gt_xyxy: np.ndarray,
                 iou_thresh: float = 0.50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy one-to-one matching in descending confidence order.

    Returns, in the original order, whether each prediction is a TP, the IoU of
    each prediction with its best ground-truth box, and whether each
    ground-truth box was matched.
    """
    is_tp = np.zeros(len(pred_xyxy), dtype=bool)
    best_iou = np.zeros(len(pred_xyxy), dtype=np.float32)
    gt_hit = np.zeros(len(gt_xyxy), dtype=bool)
    if len(pred_xyxy) == 0 or len(gt_xyxy) == 0:
        return is_tp, best_iou, gt_hit
    iou = box_iou_matrix(pred_xyxy, gt_xyxy)
    for i in np.argsort(-pred_conf):
        best_j = int(np.argmax(iou[i]))
        best_iou[i] = iou[i, best_j]
        if iou[i, best_j] >= iou_thresh and not gt_hit[best_j]:
            gt_hit[best_j] = True
            is_tp[i] = True
    return is_tp, best_iou, gt_hit


def match_flags(pred_xyxy: np.ndarray, pred_conf: np.ndarray, gt_xyxy: np.ndarray,
                iou_thresh: float = 0.50) -> Tuple[np.ndarray, np.ndarray]:
    """TP flag and best IoU per prediction (see greedy_match)."""
    return greedy_match(pred_xyxy, pred_conf, gt_xyxy, iou_thresh)[:2]


def match_detections(pred_xyxy: np.ndarray, pred_conf: np.ndarray, gt_xyxy: np.ndarray, iou_thresh: float = 0.50) -> Tuple[int, int, int]:
    """TP, FP and FN at IoU >= iou_thresh (see match_flags)."""
    tp = int(match_flags(pred_xyxy, pred_conf, gt_xyxy, iou_thresh)[0].sum())
    return tp, len(pred_xyxy) - tp, len(gt_xyxy) - tp


def fov_paired_bootstrap_ci(fov_diffs: np.ndarray, n_boot: int = 10000, seed: int = 2026) -> Tuple[float, float, float]:
    """Compute point mean and 95% percentile CI via FoV-level paired bootstrap (144 test FoVs)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(fov_diffs), size=(n_boot, len(fov_diffs)))
    boot_means = fov_diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return float(fov_diffs.mean()), float(lo), float(hi)


def holm_bonferroni(p_values: List[float]) -> List[float]:
    """Apply Holm-Bonferroni step-down adjustment to a list of p-values."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def read_gt_boxes(lbl_path: Path, w: int, h: int) -> np.ndarray:
    """Read a YOLO label file and return the boxes as pixel xyxy."""
    boxes = []
    if lbl_path.exists():
        for ln in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) >= 5:
                cx, cy, bw, bh = map(float, parts[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                              (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.array(boxes, dtype=np.float32) if boxes else np.empty((0, 4))


def per_image_results(model: YOLO, img_dir: Path, lbl_dir: Path, conf: float, iou_nms: float = 0.70,
                      max_det: int = 300, device: str = "0") -> List[Dict[str, object]]:
    """Predict every image at a fixed threshold and return GT/predicted counts and TP/FP/FN per image."""
    records = []
    for p in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        res = model.predict(str(p), conf=conf, iou=iou_nms, max_det=max_det, device=device, verbose=False)[0]
        h, w = res.orig_shape
        pred_xyxy = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        pred_conf = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))
        gt_xyxy = read_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)

        tp, fp, fn = match_detections(pred_xyxy, pred_conf, gt_xyxy, iou_thresh=0.50)
        records.append({"image": p.name, "gt": len(gt_xyxy), "pred": len(pred_xyxy),
                        "TP": tp, "FP": fp, "FN": fn})
    return records


def summarize(records: List[Dict[str, object]], conf: float) -> Dict[str, float]:
    """Detection and counting metrics from per-image results."""
    tp_tot = sum(int(r["TP"]) for r in records)
    fp_tot = sum(int(r["FP"]) for r in records)
    fn_tot = sum(int(r["FN"]) for r in records)
    e = np.array([int(r["FP"]) - int(r["FN"]) for r in records], dtype=int)
    ae = np.abs(e)
    prec = tp_tot / max(1, tp_tot + fp_tot) * 100.0
    rec = tp_tot / max(1, tp_tot + fn_tot) * 100.0
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    q1, q3 = np.percentile(ae, [25, 75], method="midpoint")
    return {
        "conf": conf, "P": round(prec, 2), "R": round(rec, 2), "F1": round(f1, 2),
        "TP": tp_tot, "FP": fp_tot, "FN": fn_tot, "sum_ei": int(e.sum()),
        "MAE": round(float(ae.mean()), 2), "Med": float(np.median(ae)),
        "Q1": float(q1), "Q3": float(q3),
        "RMSE": round(float(np.sqrt(np.mean(e ** 2))), 2),
        "Max_abs_ei": int(ae.max()) if len(ae) else 0,
        "Exact_pct": round(float((ae == 0).mean() * 100.0), 1),
    }


def evaluate_split(model: YOLO, img_dir: Path, lbl_dir: Path, conf: float, iou_nms: float = 0.70,
                   max_det: int = 300, device: str = "0") -> Dict[str, float]:
    """Evaluate TP/FP/FN and counting dispersion at a fixed threshold."""
    return summarize(per_image_results(model, img_dir, lbl_dir, conf, iou_nms, max_det, device), conf)


def select_tau_val(model: YOLO, data_dir: Path, device: str = "0") -> Tuple[float, float]:
    """Pick the confidence threshold that maximizes F1 on the validation split."""
    best_tau, best_f1 = 0.25, -1.0
    for tau in TAU_GRID:
        m = evaluate_split(model, data_dir / "val/images", data_dir / "val/labels", conf=float(tau), device=device)
        if m["F1"] > best_f1:
            best_f1, best_tau = m["F1"], float(tau)
    return best_tau, best_f1


def find_data_yaml(data_dir: Path) -> Path | None:
    for name in ("data_preprocessed.yaml", "data.yaml"):
        if (data_dir / name).exists():
            return data_dir / name
    return None


def main() -> None:
    p = argparse.ArgumentParser(description="Validation-frozen evaluation protocol for BacilliNet12.")
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--data-dir", required=True, type=Path, help="Dataset root containing val/ and test/ folders.")
    p.add_argument("--data-yaml", type=Path,
                   help="Dataset YAML for the mAP columns (default: data_preprocessed.yaml or data.yaml in --data-dir).")
    p.add_argument("--device", default="0")
    args = p.parse_args()

    model = YOLO(str(args.weights))

    # Select tau*_val on the validation split only
    best_tau, best_f1 = select_tau_val(model, args.data_dir, args.device)
    print(f"Selected tau*_val = {best_tau:.2f} (Val F1 = {best_f1:.2f}%)")

    # Table 5: test split at the prespecified and the frozen thresholds
    rows = []
    for tau in sorted({0.25, best_tau, 0.40, 0.50}):
        res = evaluate_split(model, args.data_dir / "test/images", args.data_dir / "test/labels", conf=tau, device=args.device)
        res["Rule"] = "Val-frozen" if abs(tau - best_tau) < 1e-6 else "Prespecified"
        rows.append(res)
    df = pd.DataFrame(rows)
    print("\nThreshold sensitivity on the test split (Table 5; frozen row also gives Table 13):")
    print(df.to_string(index=False))

    # Table 4 row: validation mAP50 for model selection, test mAP from Ultralytics validation
    data_yaml = args.data_yaml or find_data_yaml(args.data_dir)
    if data_yaml is None:
        print("\nNo dataset YAML found; skipping the mAP columns of Table 4.")
        return
    val_kw = dict(data=str(data_yaml), iou=0.70, max_det=300, device=args.device, plots=False, verbose=False)
    val_map = model.val(split="val", **val_kw).box
    test_map = model.val(split="test", **val_kw).box
    frozen = df[df["Rule"] == "Val-frozen"].iloc[0]
    table4 = pd.DataFrame([{
        "tau*_val": best_tau, "Val mAP50 (%)": round(val_map.map50 * 100, 2),
        "P (%)": frozen["P"], "R (%)": frozen["R"], "F1 (%)": frozen["F1"],
        "Test mAP50 (%)": round(test_map.map50 * 100, 2), "Test mAP50-95 (%)": round(test_map.map * 100, 2),
    }])
    print("\nTable 4 row (P, R and F1 from the discrete TP/FP/FN at tau*_val):")
    print(table4.to_string(index=False))


if __name__ == "__main__":
    main()
