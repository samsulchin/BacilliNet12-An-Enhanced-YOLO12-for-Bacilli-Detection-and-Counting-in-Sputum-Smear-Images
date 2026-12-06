"""
Figures 7, 8 and 9 of the paper. Figures 8 and 9 are computed from the trained
models on the test split; Fig. 7 is plotted from results/table6_mAP50_contribution.csv.

  Fig. 7      Seed-0 mAP50 on raw and fully preprocessed data per architecture.
  Fig. 8a/8b  Precision-recall curves (Ultralytics validation, NMS IoU 0.70,
              max_det 300) with each model's operating point at tau*_val.
  Fig. 9a     Bland-Altman plot of per-image bacilli counts for S24 at tau*_val.
  Fig. 9b     Per-image absolute counting error, S6 vs S24, at tau*_val.

tau*_val is selected on the validation split with the same procedure as
evaluate_frozen.py, unless it is given with --tau. The numbers behind every
figure are also saved as CSV files in --out-dir.

Usage:
    python scripts/plot_results.py --data-dir /path/to/DATASET_FULL_BOOST --device 0

    # tau*_val already known (order: S6 S12 S18 S24)
    python scripts/plot_results.py --data-dir /path/to/DATASET_FULL_BOOST --tau 0.38 0.46 0.35 0.37
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluate_frozen import per_image_results, select_tau_val, summarize  # noqa: E402
from spdconv_register import register_spdconv  # noqa: E402

register_spdconv()

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.8,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#333333",
    "figure.dpi": 300,
})

BLUE_LIGHT = "#9ECAE1"
BLUE_MID2 = "#6BAED6"
BLUE_MED = "#4292C6"
BLUE_STRONG = "#2171B5"
BLUE_DEEP = "#08306B"
GRID = dict(linestyle=":", linewidth=0.6, alpha=0.6, color="#CCCCCC")
LEGEND = dict(frameon=True, facecolor="white", edgecolor="#CCCCCC")

# (label, weights relative to the repo root, color, line style, marker)
MODELS = [
    ("S6: YOLO12n", "weights/yolo12n_standard.pt", BLUE_LIGHT, "--", "s"),
    ("S12: + SPD-Conv", "weights/yolo12n-spd_full_best.pt", BLUE_MED, "-.", "^"),
    ("S18: + P2 head", "weights/yolo12n-p2_full_best.pt", BLUE_STRONG, ":", "D"),
    ("S24: BacilliNet12", "weights/bacillinet12_best.pt", BLUE_DEEP, "-", "o"),
]

# Density strata by ground-truth count per FoV: (label, min, max, color, marker)
STRATA = [
    ("Low (1-4 bacilli/FoV)", 0, 4, BLUE_MID2, "o"),
    ("Medium (5-9 bacilli/FoV)", 5, 9, BLUE_STRONG, "s"),
    ("High (≥ 10 bacilli/FoV)", 10, 10**9, BLUE_DEEP, "^"),
]


def pr_curve(model: YOLO, data_yaml: Path, device: str):
    """Recall grid, precision curve and AP50 (%) on the test split."""
    m = model.val(data=str(data_yaml), split="test", iou=0.70, max_det=300,
                  device=device, plots=False, verbose=False)
    recall, precision = m.curves_results[0][0], m.curves_results[0][1]
    return np.asarray(recall), np.atleast_2d(precision)[0], float(m.box.map50) * 100.0


def evaluate_model(label: str, weights: Path, data_dir: Path, data_yaml: Path,
                   device: str, tau: float | None) -> Dict[str, object]:
    print(f"\n[{label}] {weights}")
    model = YOLO(str(weights))
    if tau is None:
        tau, val_f1 = select_tau_val(model, data_dir, device)
        print(f"  tau*_val = {tau:.2f} (val F1 = {val_f1:.2f}%)")
    recall, precision, ap50 = pr_curve(model, data_yaml, device)
    records = per_image_results(model, data_dir / "test/images", data_dir / "test/labels",
                                conf=tau, device=device)
    summary = summarize(records, tau)
    print(f"  test AP50 = {ap50:.2f}%  P = {summary['P']}%  R = {summary['R']}%  MAE = {summary['MAE']}")
    return {"label": label, "tau": tau, "recall": recall, "precision": precision,
            "ap50": ap50, "records": records, "summary": summary}


def save_tables(results: List[Dict[str, object]], out_dir: Path) -> None:
    pd.concat([
        pd.DataFrame({"Model": r["label"], "Recall": r["recall"], "Precision": r["precision"]})
        for r in results
    ]).to_csv(out_dir / "pr_curves.csv", index=False)

    pd.DataFrame([
        {"Model": r["label"], "tau_val": r["tau"], "AP50": round(r["ap50"], 2), **r["summary"]}
        for r in results
    ]).to_csv(out_dir / "operating_points.csv", index=False)

    pd.concat([
        pd.DataFrame(r["records"]).assign(Model=r["label"]) for r in results
    ]).to_csv(out_dir / "per_image_counts.csv", index=False)


def plot_pr(results: List[Dict[str, object]], styles: List[tuple], save_path: Path, zoom: bool) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    for r, (_, _, color, ls, mk) in zip(results, styles):
        s = r["summary"]
        lw = 2.1 if r["label"].startswith("S24") else 1.6
        if zoom:
            p90 = float(np.interp(0.90, r["recall"], r["precision"])) * 100
            legend = f"{r['label']} ($\\tau^*_{{val}}$ = {r['tau']:.2f}, P@90 = {p90:.2f}%)"
        else:
            legend = f"{r['label']} (AP50 = {r['ap50']:.2f}%)"
        ax.plot(r["recall"] * 100, r["precision"] * 100, color=color, linestyle=ls, linewidth=lw, label=legend)
        ax.plot(s["R"], s["P"], marker=mk, color=color, markersize=6.2 if zoom else 5.5,
                markeredgecolor="white", markeredgewidth=0.7, zorder=5)

    for x in (85, 90):
        ax.axvline(x, color="#888888", linestyle="--", linewidth=0.8)

    if zoom:
        ax.set_xlim(75, 100)
        ax.set_ylim(65, 101)
        ax.set_title("High-Recall Precision-Recall Comparison (R ≥ 75%)")
    else:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 102)
        ax.set_title("Precision-Recall Curves (Full Preprocessing)")

    y_text = 80 if zoom else 8  # above the legend box
    for x in (85, 90):
        ax.text(x - 0.6, y_text, f"R = {x}%", rotation=90, color="#555555", fontsize=8.5, ha="right")

    ax.set_xlabel("Recall (%)")
    ax.set_ylabel("Precision (%)")
    ax.grid(True, **GRID)
    ax.legend(loc="lower left", fontsize=7.8 if zoom else 8.8, **LEGEND)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_map50_contribution(table6: Path, save_path: Path) -> None:
    """Fig. 7: seed-0 mAP50 on raw and fully preprocessed data, from results/table6."""
    df = pd.read_csv(table6)
    x = np.arange(len(df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    bars_raw = ax.bar(x - w / 2, df["Raw (Seed 0)"], width=w, color="#8C8C8C", label="Raw images")
    bars_full = ax.bar(x + w / 2, df["Full (Seed 0)"], width=w, color=BLUE_MED, label="Full multi-stage preprocessing")
    for bars in (bars_raw, bars_full):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15, f"{bar.get_height():.2f}%",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["YOLO12n", "+ P2 head", "+ SPD-Conv", "BacilliNet12\n(SPD-Conv + P2)"])
    low = float(df[["Raw (Seed 0)", "Full (Seed 0)"]].min().min())
    ax.set_ylim(np.floor(low) - 4, 96)
    ax.set_ylabel("mAP50 (%)")
    ax.set_title("mAP50 by Architectural Modification")
    ax.grid(True, axis="y", **GRID)
    ax.legend(loc="upper left", **LEGEND)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_bland_altman(r: Dict[str, object], save_path: Path) -> None:
    gt = np.array([rec["gt"] for rec in r["records"]])
    pred = np.array([rec["pred"] for rec in r["records"]])
    e = pred - gt
    mean_cnt = (gt + pred) / 2.0
    bias = e.mean()
    sd = e.std(ddof=1)
    loa_lo, loa_hi = bias - 1.96 * sd, bias + 1.96 * sd

    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    ax.axhline(0, color="#BBBBBB", linestyle=":", linewidth=0.9)
    ax.axhline(bias, color=BLUE_DEEP, linestyle="-", linewidth=1.4, label=f"Mean bias = {bias:+.2f}")
    ax.axhline(loa_hi, color=BLUE_MED, linestyle="--", linewidth=1.2,
               label=f"95% LoA = [{loa_lo:+.2f}, {loa_hi:+.2f}]")
    ax.axhline(loa_lo, color=BLUE_MED, linestyle="--", linewidth=1.2)

    for name, lo, hi, color, mk in STRATA:
        sel = (gt >= lo) & (gt <= hi)
        ax.scatter(mean_cnt[sel], e[sel], color=color, marker=mk, s=30, alpha=0.6,
                   edgecolor="white", lw=0.4, label=f"{name}, n = {sel.sum()}")

    x_max = mean_cnt.max() + 1.5
    y_lim = max(np.abs(e).max(), abs(loa_lo), abs(loa_hi)) + 1.0
    ax.text(x_max - 0.3, loa_hi + 0.18, f"+1.96 SD ({loa_hi:+.2f})", color=BLUE_STRONG, fontsize=8.5, ha="right")
    ax.text(x_max - 0.3, bias + 0.18, f"Bias ({bias:+.2f})", color=BLUE_DEEP, fontsize=8.5, ha="right")
    ax.text(x_max - 0.3, loa_lo - 0.42, f"−1.96 SD ({loa_lo:+.2f})", color=BLUE_STRONG, fontsize=8.5, ha="right")

    ax.set_xlim(0, x_max)
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel("Mean Count, (Pred + GT) / 2")
    ax.set_ylabel("Signed Error, Pred − GT (bacilli/FoV)")
    ax.set_title(f"Bland-Altman Agreement Plot ({r['label'].replace(':', '')})")
    ax.grid(True, **GRID)
    # legend below the axes so it never covers data points
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.0, **LEGEND)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def error_bins(r: Dict[str, object]) -> np.ndarray:
    """Share of images (%) with |e_i| = 0, 1, 2, 3, 4 and >= 5."""
    ae = np.abs([rec["pred"] - rec["gt"] for rec in r["records"]])
    counts = [np.sum(ae == k) for k in range(5)] + [np.sum(ae >= 5)]
    return np.array(counts) / len(ae) * 100.0


def plot_error_distribution(base: Dict[str, object], proposed: Dict[str, object], save_path: Path) -> None:
    labels = ["0\n(Exact)", "1", "2", "3", "4", "≥ 5"]
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 4.5))

    bars = []
    for r, offset, face, edge in ((base, -w / 2, BLUE_LIGHT, BLUE_STRONG), (proposed, w / 2, BLUE_DEEP, BLUE_DEEP)):
        s = r["summary"]
        bars.append(ax.bar(x + offset, error_bins(r), width=w, color=face, edgecolor=edge, linewidth=0.7,
                           label=f"{r['label']} (MAE = {s['MAE']:.2f}, RMSE = {s['RMSE']:.2f})"))

    for group in bars:
        for bar in group:
            h = bar.get_height()
            if h >= 0.5:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.9, f"{h:.1f}%",
                        ha="center", va="bottom", fontsize=8.2, color="#222222")

    top = max(b.get_height() for group in bars for b in group)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, top * 1.18)
    ax.set_xlabel("Absolute Counting Error, |e_i| (bacilli/FoV)")
    ax.set_ylabel("Proportion of Test FoVs (%)")
    ax.set_title("Per-Image Counting Error Distribution (Full Preprocessing)")
    ax.grid(True, axis="y", **GRID)
    ax.legend(loc="upper right", **LEGEND)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot Figures 8 and 9 from the trained models.")
    p.add_argument("--data-dir", required=True, type=Path,
                   help="Preprocessed dataset (DATASET_FULL_BOOST) with val/ and test/ folders.")
    p.add_argument("--data-yaml", type=Path, help="Dataset YAML (default: <data-dir>/data_preprocessed.yaml).")
    p.add_argument("--weights", nargs=4, type=Path, metavar=("S6", "S12", "S18", "S24"),
                   default=[ROOT / m[1] for m in MODELS])
    p.add_argument("--tau", nargs=4, type=float, metavar=("S6", "S12", "S18", "S24"),
                   help="Use these thresholds instead of selecting tau*_val on the validation split.")
    p.add_argument("--device", default="0")
    p.add_argument("--out-dir", default=Path("figures"), type=Path)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_yaml = args.data_yaml or args.data_dir / "data_preprocessed.yaml"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_map50_contribution(ROOT / "results/table6_mAP50_contribution.csv", args.out_dir / "Fig7_mAP50_Contribution.png")

    taus = args.tau or [None] * len(MODELS)
    results = [
        evaluate_model(label, w, args.data_dir, data_yaml, args.device, tau)
        for (label, *_), w, tau in zip(MODELS, args.weights, taus)
    ]

    save_tables(results, args.out_dir)
    plot_pr(results, MODELS, args.out_dir / "Fig8a_PR_Curves_Full.png", zoom=False)
    plot_pr(results, MODELS, args.out_dir / "Fig8b_PR_Curves_Zoom.png", zoom=True)
    plot_bland_altman(results[3], args.out_dir / "Fig9a_Bland_Altman_S24.png")
    plot_error_distribution(results[0], results[3], args.out_dir / "Fig9b_Error_Distribution_S24_vs_S6.png")
    print(f"\nFigures and CSV files saved to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
