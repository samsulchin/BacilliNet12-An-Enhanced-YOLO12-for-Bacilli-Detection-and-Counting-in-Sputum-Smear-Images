"""
Export the per-image test results that accompany the release (144 test FoVs).

  manifests/test_per_image_counts.csv
      Per test FoV: image SHA-256, ground-truth count and, for S6, S12, S18 and
      S24 at their validation-frozen thresholds, the predicted count, e_i,
      |e_i|, TP, FP and FN.
  manifests/test_per_image_predictions.csv
      Every predicted box (x1, y1, x2, y2 in pixels, confidence, best IoU with a
      ground-truth box, TP flag).
  manifests/test_summary_verification.csv
      Totals per model next to the values reported in Table 13, with a flag
      that says whether they match.
  manifests/table14_density_stratified_counting.csv
      S6 and S24 counting accuracy by bacilli density per FoV (Table 14).

The split lists and SHA-256 checksums of all 1,438 images are written by
build_split_manifest.py; pass --raw-dataset to run it from here as well.

Protocol: NMS IoU 0.70, max_det 300, match IoU 0.50 (same as evaluate_frozen.py).
The test images must be the preprocessed ones (DATASET_FULL_BOOST), produced by
    python Preprocessing.py --src /path/to/DATASET_FIX --out-root /path/to --scenarios DATASET_FULL_BOOST

Usage (from the repository root):
    python export_reviewer_artifacts.py --dataset /path/to/DATASET_FULL_BOOST \
        --raw-dataset /path/to/DATASET_FIX --weights-dir weights --out-dir manifests --device 0

Options:
    --auto-val-tau   select tau*_val on val/ instead of using the Table 4 values
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from ultralytics import YOLO

from evaluate_frozen import IMAGE_EXTS, match_flags, read_gt_boxes, select_tau_val, summarize

NMS_IOU = 0.70
MAX_DET = 300
REPO = Path(__file__).resolve().parent

# (model, weights file, tau*_val from Table 4)
DEFAULT_MODELS = [
    ("S6", "yolo12n_standard.pt", 0.38),
    ("S12", "yolo12n-spd_full_best.pt", 0.46),
    ("S18", "yolo12n-p2_full_best.pt", 0.35),
    ("S24", "bacillinet12_best.pt", 0.37),
]
CHECK_COLUMNS = ("TP", "FP", "FN", "sum_ei", "MAE")


def list_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                  key=lambda p: p.name)


def table13_reference() -> Dict[str, Dict[str, float]]:
    """Reported TP, FP, FN, sum(e_i) and MAE per model (results/table13_counting_144_test_images.csv)."""
    path = REPO / "results" / "table13_counting_144_test_images.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    return {str(r["No"]): {c: r[c] for c in CHECK_COLUMNS} for _, r in df.iterrows()}


def density_table(per_image: pd.DataFrame, base: str = "S6", proposed: str = "S24") -> pd.DataFrame:
    """Counting accuracy by ground-truth density per FoV (Table 14)."""
    strata = [("Low (1-4 bacilli/FoV)", 1, 4), ("Medium (5-9 bacilli/FoV)", 5, 9),
              ("High (>=10 bacilli/FoV)", 10, None), (f"All {len(per_image)} test FoVs", None, None)]
    rows = []
    for name, lo, hi in strata:
        sel = per_image
        if lo is not None:
            sel = sel[sel["gt_count"] >= lo]
        if hi is not None:
            sel = sel[sel["gt_count"] <= hi]
        gt = int(sel["gt_count"].sum())
        row = {"Stratum": name, "FoVs (M)": len(sel), "GT Bacilli": gt}
        for sid in (base, proposed):
            pred = int(sel[f"{sid}_pred"].sum())
            row[f"{sid} Pred"] = pred
            row[f"{sid} Err"] = pred - gt
            row[f"{sid} MAE"] = round(float(sel[f"{sid}_abs_ei"].mean()), 2)
        err = row[f"{proposed} Err"]
        row[f"{proposed} Rel. Err (%)"] = round(100 * abs(err) / max(gt, 1), 1)
        row[f"{proposed} Bias"] = round(err / max(len(sel), 1), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def export_test_results(dataset_dir: Path, weights_dir: Path, out_dir: Path, device: str, auto_val_tau: bool) -> None:
    img_dir, lbl_dir = dataset_dir / "test" / "images", dataset_dir / "test" / "labels"
    test_imgs = list_images(img_dir)
    if not test_imgs:
        raise SystemExit(f"No test images found in {img_dir}")
    per_image: Dict[str, Dict[str, object]] = {
        p.name: {"image_filename": p.name, "image_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in test_imgs
    }
    box_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    reference = table13_reference()

    for sid, wfile, table_tau in DEFAULT_MODELS:
        wpath = weights_dir / wfile
        if not wpath.exists():
            print(f"  [skip] {sid}: {wpath} not found")
            continue
        model = YOLO(str(wpath))
        tau = select_tau_val(model, dataset_dir, device)[0] if auto_val_tau else table_tau

        records = []
        for p in test_imgs:
            res = model.predict(str(p), conf=tau, iou=NMS_IOU, max_det=MAX_DET, device=device, verbose=False)[0]
            h, w = res.orig_shape
            gt = read_gt_boxes(lbl_dir / f"{p.stem}.txt", w, h)
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
            scores = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))
            is_tp, best_iou = match_flags(boxes, scores, gt, 0.50)

            tp = int(is_tp.sum())
            fp, fn = len(boxes) - tp, len(gt) - tp
            records.append({"TP": tp, "FP": fp, "FN": fn})
            row = per_image[p.name]
            row["gt_count"] = len(gt)
            row[f"{sid}_pred"] = len(boxes)
            row[f"{sid}_ei"] = len(boxes) - len(gt)
            row[f"{sid}_abs_ei"] = abs(len(boxes) - len(gt))
            row[f"{sid}_TP"], row[f"{sid}_FP"], row[f"{sid}_FN"] = tp, fp, fn

            for k in np.argsort(-scores, kind="stable"):
                x1, y1, x2, y2 = (round(float(v), 2) for v in boxes[k])
                box_rows.append({
                    "model": sid, "tau_val": tau, "image_filename": p.name,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "confidence": round(float(scores[k]), 4),
                    "matched_iou": round(float(best_iou[k]), 4),
                    "is_tp": int(is_tp[k]),
                })

        s = summarize(records, tau)
        row = {"Model": sid, "tau_val": tau, "n_images": len(records),
               "GT": sum(r["TP"] + r["FN"] for r in records),
               "Pred": sum(r["TP"] + r["FP"] for r in records),
               **{k: v for k, v in s.items() if k != "conf"}}
        ref = reference.get(sid)
        if ref is not None:
            for c in CHECK_COLUMNS:
                row[f"table13_{c}"] = ref[c]
            row["matches_table13"] = int(all(abs(float(row[c]) - float(ref[c])) < 1e-6 for c in CHECK_COLUMNS))
        summary_rows.append(row)
        print(f"  {sid}: tau={tau:.2f} TP={s['TP']} FP={s['FP']} FN={s['FN']} MAE={s['MAE']}"
              + ("" if ref is None else f"  (Table 13: {ref['TP']}/{ref['FP']}/{ref['FN']}/{ref['MAE']})"))

    per_image_df = pd.DataFrame(list(per_image.values()))
    per_image_df.to_csv(out_dir / "test_per_image_counts.csv", index=False, lineterminator="\n")
    if {"S6_pred", "S24_pred"} <= set(per_image_df.columns):
        table14 = density_table(per_image_df)
        table14.to_csv(out_dir / "table14_density_stratified_counting.csv", index=False, lineterminator="\n")
        print("\nDensity-stratified counting (Table 14):")
        print(table14.to_string(index=False))
    pd.DataFrame(box_rows).to_csv(out_dir / "test_per_image_predictions.csv", index=False, lineterminator="\n")
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "test_summary_verification.csv", index=False, lineterminator="\n")

    print("\nTest-set totals (compare with Tables 5 and 13):")
    print(summary.to_string(index=False))
    print(f"\nSaved to {out_dir.resolve()}")


def main() -> None:
    p = argparse.ArgumentParser(description="Export per-image test results (and optionally the split lists).")
    p.add_argument("--dataset", required=True, type=Path, help="Preprocessed DATASET_FULL_BOOST with val/ and test/.")
    p.add_argument("--raw-dataset", type=Path, help="Raw DATASET_FIX: also write the split lists and SHA-256 checksums.")
    p.add_argument("--weights-dir", default=Path("weights"), type=Path)
    p.add_argument("--out-dir", default=Path("manifests"), type=Path)
    p.add_argument("--device", default="0")
    p.add_argument("--auto-val-tau", action="store_true", help="Select tau*_val on val/ instead of using Table 4.")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.raw_dataset:
        import subprocess
        import sys
        print("Split lists and SHA-256 checksums")
        subprocess.run([sys.executable, str(REPO / "build_split_manifest.py"), "--data-root", str(args.raw_dataset),
                        "--preprocessed", str(args.dataset), "--out-dir", str(args.out_dir)], check=True)
        print()
    print("Per-image test results")
    export_test_results(args.dataset, args.weights_dir, args.out_dir, args.device, args.auto_val_tau)


if __name__ == "__main__":
    main()
