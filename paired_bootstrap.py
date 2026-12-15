"""
Archived FoV-level bootstrap helper (NOT used for the revised Table 11).

Note: In the revised manuscript, FoV-level bootstrap CIs and Wilcoxon p-values
were removed from Table 11 because slide-to-FoV mapping records were lost,
preventing cluster-adjusted uncertainty estimation. Table 11 now reports
descriptive multi-seed differences directly from Table 10.

Each model predicts every test FoV once (conf = 0.001, NMS IoU = 0.70,
max_det = 300). A bootstrap resample draws the 144 test FoVs with replacement,
and the same draw is used for all four models, so the differences are paired.
For every resample the script recomputes

  - mAP50 and mAP50-95 from all predictions (101-point interpolated AP),
  - F1 and MAE at each model's frozen threshold tau*_val,

and reports S24 minus the baseline with a 95% percentile interval
(10,000 resamples by default). The MAE p-value is a two-sided Wilcoxon
signed-rank test on the per-FoV absolute errors, Holm-Bonferroni adjusted over
the three comparisons.

Box matching follows evaluate_frozen.py (greedy, descending confidence), so the
AP point estimates can differ slightly from the Ultralytics values in Table 4.

Usage:
    python paired_bootstrap.py --data-dir /path/to/DATASET_FULL_BOOST --device 0
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from ultralytics import YOLO

from evaluate_frozen import IMAGE_EXTS, holm_bonferroni, match_flags, read_gt_boxes

IOU_THRESHOLDS = np.round(np.arange(0.50, 0.96, 0.05), 2)
METRICS = ["mAP50", "mAP50-95", "F1", "MAE"]

# (name, weights relative to the repo root, tau*_val from Table 4, label in Table 11)
MODELS = [
    ("S6", "weights/yolo12n_standard.pt", 0.38, "YOLO12n"),
    ("S12", "weights/yolo12n-spd_full_best.pt", 0.46, "+SPD-Conv"),
    ("S18", "weights/yolo12n-p2_full_best.pt", 0.35, "+P2 head"),
    ("S24", "weights/bacillinet12_best.pt", 0.37, "BacilliNet12"),
]


def collect_predictions(model: YOLO, img_dir: Path, lbl_dir: Path, tau: float, device: str) -> Dict[str, np.ndarray]:
    """Predict all FoVs once and keep what the bootstrap needs."""
    paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    img_idx, conf, flags, n_gt = [], [], [], []
    for k, p in enumerate(paths):
        res = model.predict(str(p), conf=0.001, iou=0.70, max_det=300, device=device, verbose=False)[0]
        h, w = res.orig_shape
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        scores = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))
        gt = read_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)

        tp = np.zeros((len(boxes), len(IOU_THRESHOLDS)), dtype=bool)
        for j, t in enumerate(IOU_THRESHOLDS):
            tp[:, j] = match_flags(boxes, scores, gt, t)[0]

        img_idx.append(np.full(len(boxes), k))
        conf.append(scores)
        flags.append(tp)
        n_gt.append(len(gt))

    img_idx = np.concatenate(img_idx)
    conf = np.concatenate(conf)
    flags = np.concatenate(flags)
    n_gt = np.array(n_gt)
    n_img = len(paths)

    # Predictions above tau*_val give the counting and F1 numbers. Because the
    # matching runs in descending confidence, the TP flags of this subset are
    # the same as when predicting at conf = tau*_val directly.
    keep = conf >= tau
    pred_k = np.bincount(img_idx[keep], minlength=n_img)
    tp_k = np.bincount(img_idx[keep], weights=flags[keep, 0], minlength=n_img)

    order = np.argsort(-conf, kind="stable")
    return {"img": img_idx[order], "tp": flags[order], "n_gt": n_gt,
            "pred_k": pred_k, "tp_k": tp_k, "n_img": n_img, "files": [p.name for p in paths]}


def interpolated_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """101-point interpolated AP (same formula as Ultralytics compute_ap)."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    y = np.interp(x, mrec, mpre)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


def metrics_for(d: Dict[str, np.ndarray], weights: np.ndarray) -> np.ndarray:
    """mAP50 (%), mAP50-95 (%), F1 (%) and MAE for FoVs weighted by how often they were drawn."""
    w = weights[d["img"]][:, None]
    tpc = np.cumsum(d["tp"] * w, axis=0)
    fpc = np.cumsum(~d["tp"] * w, axis=0)
    total_gt = float((d["n_gt"] * weights).sum())
    recall = tpc / max(total_gt, 1e-9)
    precision = tpc / np.maximum(tpc + fpc, 1e-9)
    aps = [interpolated_ap(recall[:, j], precision[:, j]) for j in range(len(IOU_THRESHOLDS))]

    tp = float((d["tp_k"] * weights).sum())
    fp = float(((d["pred_k"] - d["tp_k"]) * weights).sum())
    fn = float(((d["n_gt"] - d["tp_k"]) * weights).sum())
    f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
    mae = float((np.abs(d["pred_k"] - d["n_gt"]) * weights).sum() / weights.sum())
    return np.array([aps[0] * 100, np.mean(aps) * 100, f1 * 100, mae])


def fmt_ci(point: float, lo: float, hi: float) -> str:
    return f"{point:+.2f} ({lo:+.2f}, {hi:+.2f})"


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Paired FoV-level bootstrap for Table 11.")
    p.add_argument("--data-dir", required=True, type=Path,
                   help="Preprocessed dataset (DATASET_FULL_BOOST) with a test/ folder.")
    p.add_argument("--weights", nargs=4, type=Path, metavar=("S6", "S12", "S18", "S24"),
                   default=[root / m[1] for m in MODELS])
    p.add_argument("--tau", nargs=4, type=float, metavar=("S6", "S12", "S18", "S24"),
                   default=[m[2] for m in MODELS])
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", default="0")
    p.add_argument("--out-dir", default=Path("bootstrap"), type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir, lbl_dir = args.data_dir / "test/images", args.data_dir / "test/labels"

    data = []
    for (name, *_), w, tau in zip(MODELS, args.weights, args.tau):
        print(f"[{name}] predicting test FoVs with {w} (tau*_val = {tau:.2f})")
        data.append(collect_predictions(YOLO(str(w)), img_dir, lbl_dir, tau, args.device))
    n_img = data[0]["n_img"]

    point = np.array([metrics_for(d, np.ones(n_img)) for d in data])
    pd.DataFrame(
        [{"Model": m[0], "tau_val": t, **dict(zip(METRICS, np.round(v, 2)))}
         for m, t, v in zip(MODELS, args.tau, point)]
    ).to_csv(args.out_dir / "point_estimates.csv", index=False)

    rng = np.random.default_rng(args.seed)
    boot = np.empty((args.n_boot, len(MODELS), len(METRICS)))
    for b in range(args.n_boot):
        weights = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img).astype(float)
        boot[b] = [metrics_for(d, weights) for d in data]
        if (b + 1) % 1000 == 0:
            print(f"  bootstrap {b + 1}/{args.n_boot}")

    s24 = len(MODELS) - 1
    abs_err = [np.abs(d["pred_k"] - d["n_gt"]) for d in data]
    p_raw = []
    for k in range(s24):
        diff = abs_err[s24] - abs_err[k]
        p_raw.append(1.0 if not diff.any() else float(wilcoxon(abs_err[s24], abs_err[k]).pvalue))
    p_adj = holm_bonferroni(p_raw)

    rows: List[Dict[str, str]] = []
    for k in range(s24):
        delta = point[s24] - point[k]
        lo, hi = np.percentile(boot[:, s24] - boot[:, k], [2.5, 97.5], axis=0)
        rows.append({
            "Comparison": f"S24 vs. {MODELS[k][0]} ({MODELS[k][3]})",
            "Delta mAP50 (%) [95% CI]": fmt_ci(delta[0], lo[0], hi[0]),
            "Delta mAP50-95 (%) [95% CI]": fmt_ci(delta[1], lo[1], hi[1]),
            "Delta F1 (%) [95% CI]": fmt_ci(delta[2], lo[2], hi[2]),
            "Delta MAE [95% CI]": fmt_ci(delta[3], lo[3], hi[3]),
            "Paired p-value (MAE)": fmt_p(p_adj[k]),
        })
    table = pd.DataFrame(rows)
    table.to_csv(args.out_dir / "table11_paired_bootstrap_ci.csv", index=False)

    per_fov = pd.DataFrame({"image_filename": data[0]["files"], "gt_count": data[0]["n_gt"]})
    for (name, *_), d in zip(MODELS, data):
        per_fov[f"{name}_pred"] = d["pred_k"]
        per_fov[f"{name}_abs_ei"] = np.abs(d["pred_k"] - d["n_gt"])
    per_fov.to_csv(args.out_dir / "per_fov_counts.csv", index=False)

    print("\nPoint estimates (compare with Tables 4 and 5):")
    print(pd.read_csv(args.out_dir / "point_estimates.csv").to_string(index=False))
    print("\nTable 11:")
    print(table.to_string(index=False))
    print(f"\nSaved to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
