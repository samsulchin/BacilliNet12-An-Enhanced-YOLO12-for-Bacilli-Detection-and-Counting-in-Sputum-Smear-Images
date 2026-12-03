"""
Multi-seed stability test for BacilliNet12 and baselines (Tables 9 and 10).

Supports:
  --protocol unified  : Strictly identical Table 2 hyperparameters (mosaic=1.0,
                        mixup=0.3, hsv=0) across all 5 seeds and architectures (Table 10).
  --protocol original : Reproduces the original Table 9 seed script defaults.

Usage:
    python stability_seeds.py --data /path/to/DATASET_FULL_BOOST/data_preprocessed.yaml \
        --cfg Configs/bacillinet12.yaml --protocol unified --seeds 0 42 128 512 1024
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
from ultralytics import YOLO

from spdconv_register import register_spdconv

register_spdconv()

UNIFIED_TRAIN_ARGS = dict(
    epochs=300, patience=40, imgsz=640, batch=8, workers=4,
    mosaic=1.0, mixup=0.3, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    deterministic=True, pretrained=False,
)

ORIGINAL_TRAIN_ARGS = dict(
    epochs=150, patience=40, imgsz=640, batch=8, workers=4,
    deterministic=True, pretrained=False,
)


def run_stability(args: argparse.Namespace) -> None:
    train_args = UNIFIED_TRAIN_ARGS if args.protocol == "unified" else ORIGINAL_TRAIN_ARGS
    rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        run_name = f"{args.name_prefix}_seed{seed}"
        model = YOLO(str(args.cfg))
        model.train(data=str(args.data), seed=seed, device=args.device,
                    project=str(args.project), name=run_name, **train_args)
        best_pt = Path(args.project) / run_name / "weights" / "best.pt"
        m = YOLO(str(best_pt)).val(data=str(args.data), split="test", batch=1, iou=0.70, max_det=300, device=args.device, verbose=False)
        d = m.results_dict
        p = float(d["metrics/precision(B)"]) * 100.0
        r = float(d["metrics/recall(B)"]) * 100.0
        f1 = 2 * p * r / max(1e-9, p + r)
        rows.append({
            "Seed": seed, "P (%)": round(p, 2), "R (%)": round(r, 2), "F1 (%)": round(f1, 2),
            "mAP50 (%)": round(float(d["metrics/mAP50(B)"]) * 100.0, 2),
            "mAP50-95 (%)": round(float(d["metrics/mAP50-95(B)"]) * 100.0, 2),
        })
    df = pd.DataFrame(rows)
    out_csv = Path(args.project) / f"{args.name_prefix}_stability_summary.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    for col in ["P (%)", "R (%)", "F1 (%)", "mAP50 (%)", "mAP50-95 (%)"]:
        print(f"  {col:<14}: {df[col].mean():.2f} +/- {df[col].std(ddof=1):.2f}")


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-seed stability test (Tables 9–10).")
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--cfg", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 128, 512, 1024])
    p.add_argument("--protocol", choices=["unified", "original"], default="unified")
    p.add_argument("--project", default="runs_stability")
    p.add_argument("--name-prefix", default="bacillinet12")
    p.add_argument("--device", default="0")
    run_stability(p.parse_args())


if __name__ == "__main__":
    main()
