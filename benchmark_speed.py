"""
Model-only and end-to-end latency benchmark (Table 8, Section 4.3).

Measures:
  1. CPU preprocessing time per image (mean +/- SD over 5 passes on the
     144 test images, after 10 warm-up iterations).
  2. GPU model-only latency (pre, inference, post, total, FPS) with batch=1,
     after 10 warm-up iterations. The times are the per-image speeds reported
     by Ultralytics validation, which synchronizes CUDA around each stage.
  3. End-to-end latency = preprocessing + model total, and E2E FPS = 1000 / E2E ms.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
import yaml
from ultralytics import YOLO

from Preprocessing import SCENARIOS as PREP_CONFIGS, iter_images, preprocess_bacilli_image
from spdconv_register import register_spdconv

register_spdconv()

ARCHS = ["YOLO12n", "SPD", "P2", "BacilliNet12"]
INPUTS = ["Raw", "Median", "CLAHE", "CIELAB", "MedianCLAHE", "Full"]
PREP_KEY_MAP = {
    "Raw": None,
    "Median": "DATASET_MEDIAN",
    "CLAHE": "DATASET_CLAHE",
    "CIELAB": "DATASET_CIELAB_TRANSFORM",
    "MedianCLAHE": "DATASET_MEDIAN_CLAHE",
    "Full": "DATASET_FULL_BOOST",
}


def benchmark_offline_prep(img_dir: Path, prep_key: str | None, passes: int = 5) -> tuple[float, float]:
    """Measure per-image CPU preprocessing time (ms, mean +/- SD) across repeated passes."""
    if prep_key is None:
        return 0.0, 0.0
    cfg = PREP_CONFIGS[prep_key]
    kwargs = dict(mode=str(cfg["mode"]), use_median=bool(cfg["median"]),
                  use_clahe=bool(cfg["clahe"]), use_color_synthesis=bool(cfg["color"]))
    imgs = [cv2.imread(str(p)) for p in iter_images(img_dir)]
    imgs = [im for im in imgs if im is not None]

    for im in imgs[:10]:  # warm-up
        preprocess_bacilli_image(im, **kwargs)

    per_pass_ms: List[float] = []
    for _ in range(passes):
        t0 = time.perf_counter()
        for im in imgs:
            preprocess_bacilli_image(im, **kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(imgs))
        per_pass_ms.append(elapsed_ms)
    return float(np.mean(per_pass_ms)), float(np.std(per_pass_ms, ddof=1))


def test_images(data_yaml: str) -> List[Path]:
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or Path(data_yaml).parent)
    return iter_images(root / cfg["test"])


def benchmark_model_only(weights: Path, data: str, imgsz: int, device: str, passes: int = 5) -> Dict[str, float]:
    """Measure GPU model-only latency across repeated passes (batch size = 1)."""
    model = YOLO(str(weights))
    for p in test_images(data)[:10]:  # warm-up
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)

    pre_l, inf_l, post_l, tot_l = [], [], [], []
    for _ in range(passes):
        m = model.val(data=data, split="test", batch=1, imgsz=imgsz, device=device, verbose=False)
        pre = m.speed.get("preprocess", 0.0)
        inf = m.speed.get("inference", 0.0)
        post = m.speed.get("postprocess", 0.0)
        pre_l.append(pre)
        inf_l.append(inf)
        post_l.append(post)
        tot_l.append(pre + inf + post)
    tot_mean = float(np.mean(tot_l))
    tot_sd = float(np.std(tot_l, ddof=1)) if passes > 1 else 0.0
    return {
        "Pre (ms)": round(float(np.mean(pre_l)), 2),
        "Infer (ms)": round(float(np.mean(inf_l)), 2),
        "Post (ms)": round(float(np.mean(post_l)), 2),
        "Model Tot (ms)": round(tot_mean, 2),
        "Model SD (ms)": round(tot_sd, 2),
        "Model FPS": round(1000.0 / tot_mean, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark model-only and end-to-end latency (Table 8).")
    p.add_argument("--data", required=True, help="Path to data_preprocessed.yaml")
    p.add_argument("--raw-test-images", type=Path, help="Path to raw test/images for CPU offline prep timing")
    p.add_argument("--weights-map", required=True, type=Path)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--passes", type=int, default=5)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default=Path("results/benchmark_speed_measured.csv"), type=Path)
    args = p.parse_args()

    wmap = yaml.safe_load(args.weights_map.read_text(encoding="utf-8"))
    prep_cache = {}
    if args.raw_test_images:
        for inp, pkey in PREP_KEY_MAP.items():
            prep_cache[inp] = benchmark_offline_prep(args.raw_test_images, pkey, passes=args.passes)

    rows = []
    for i, arch in enumerate(ARCHS):
        for j, inp in enumerate(INPUTS):
            sid = f"S{i * 6 + j + 1}"
            wpath = Path(wmap[sid])
            if not wpath.exists():
                continue
            m = benchmark_model_only(wpath, args.data, args.imgsz, args.device, passes=args.passes)
            op_m, op_sd = prep_cache.get(inp, (0.0, 0.0))
            e2e_m = round(op_m + m["Model Tot (ms)"], 2)
            e2e_sd = round(math.sqrt(op_sd ** 2 + m["Model SD (ms)"] ** 2), 2)
            rows.append({
                "No": sid, "Architecture": arch, "Preprocessing": inp,
                "Offline Prep (ms)": round(op_m, 2), "Offline SD (ms)": round(op_sd, 2),
                **m, "End-to-End (ms)": e2e_m, "E2E SD (ms)": e2e_sd,
                "E2E FPS": round(1000.0 / e2e_m, 2),
            })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"Saved measured latency benchmark to {args.out}")


if __name__ == "__main__":
    main()
