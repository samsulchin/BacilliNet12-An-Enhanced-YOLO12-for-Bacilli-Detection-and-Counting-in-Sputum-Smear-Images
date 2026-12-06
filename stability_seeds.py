"""
Multi-seed stability test (Tables 9 and 10).

Protocols:
  --protocol unified  : the training configuration of Training.py (Table 2 and
                        Section 3.5) for every seed and architecture (Table 10).
  --protocol original : the settings of the original seed runs in Table 9
                        (150 epochs, Ultralytics default augmentation, i.e.
                        MixUp off and HSV on).

Each trained model is evaluated like the main results: tau*_val is selected on
the validation split, P, R, F1 and MAE are computed on the test split at that
threshold, and mAP50 / mAP50-95 come from Ultralytics validation on the test
split (NMS IoU 0.70, max_det 300).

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

from evaluate_frozen import evaluate_split, select_tau_val
from spdconv_register import register_spdconv
from Training import TRAIN_ARGS

register_spdconv()

# Table 10: exactly the configuration of the 24 scenarios (Table 2, Section 3.5).
UNIFIED_TRAIN_ARGS = dict(TRAIN_ARGS)

# Table 9, seeds 42-1024 (Section 4.4): 150 epochs, Ultralytics default
# augmentation (MixUp off, HSV on) and automatic optimizer selection.
ORIGINAL_TRAIN_ARGS = dict(
    imgsz=640, epochs=150, batch=8, patience=40, workers=4,
    mosaic=1.0, mixup=0.0, hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
    optimizer="auto", deterministic=True, pretrained=False,
)

COLUMNS = ["P (%)", "R (%)", "F1 (%)", "mAP50 (%)", "mAP50-95 (%)", "MAE"]


def evaluate_seed(weights: Path, data_yaml: Path, device: str) -> Dict[str, float]:
    data_dir = data_yaml.parent
    model = YOLO(str(weights))
    box = model.val(data=str(data_yaml), split="test", batch=1, iou=0.70, max_det=300,
                    device=device, plots=False, verbose=False).box
    tau, _ = select_tau_val(model, data_dir, device)
    s = evaluate_split(model, data_dir / "test/images", data_dir / "test/labels", conf=tau, device=device)
    return {"tau_val": tau, "P (%)": s["P"], "R (%)": s["R"], "F1 (%)": s["F1"],
            "mAP50 (%)": round(box.map50 * 100, 2), "mAP50-95 (%)": round(box.map * 100, 2),
            "MAE": s["MAE"]}


def run_stability(args: argparse.Namespace) -> None:
    train_args = UNIFIED_TRAIN_ARGS if args.protocol == "unified" else ORIGINAL_TRAIN_ARGS
    rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        run_name = f"{args.name_prefix}_seed{seed}"
        best_pt = Path(args.project) / run_name / "weights" / "best.pt"
        if not best_pt.exists():
            YOLO(str(args.cfg)).train(data=str(args.data), seed=seed, device=args.device,
                                      project=str(args.project), name=run_name, **train_args)
        rows.append({"Seed": seed, **evaluate_seed(best_pt, args.data, args.device)})

    df = pd.DataFrame(rows)
    out_csv = Path(args.project) / f"{args.name_prefix}_{args.protocol}_stability.csv"
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    for col in COLUMNS:
        print(f"  {col:<14}: {df[col].mean():.2f} +/- {df[col].std(ddof=1):.2f}")
    print(f"\nSaved to {out_csv}")


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-seed stability test (Tables 9-10).")
    p.add_argument("--data", required=True, type=Path,
                   help="data_preprocessed.yaml; its folder must contain val/ and test/.")
    p.add_argument("--cfg", required=True, type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 42, 128, 512, 1024])
    p.add_argument("--protocol", choices=["unified", "original"], default="unified")
    p.add_argument("--project", default="runs_stability")
    p.add_argument("--name-prefix", default="bacillinet12")
    p.add_argument("--device", default="0")
    run_stability(p.parse_args())


if __name__ == "__main__":
    main()
