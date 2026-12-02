"""Bar chart of precision / recall / F1 per evaluation dataset.

With ``--csv`` it plots the output of scripts/evaluate.py. Without it, it
reproduces the chart of the original M.Tech results (images/performance_metrics_by_variant.png).
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Results reported in the M.Tech project (VGG16 transfer model, Nov 2024).
ORIGINAL_RESULTS = pd.DataFrame({
    "dataset": [f"Variant {i}" for i in range(1, 7)],
    "precision": [1.00, 0.88, 0.50, 0.60, 0.86, 0.66],
    "recall": [0.85, 0.88, 0.78, 0.77, 0.75, 0.73],
    "f1": [0.92, 0.88, 0.61, 0.67, 0.80, 0.69],
    "images": [5216, 16, 561, 662, 164, 622],
})


def plot(df: pd.DataFrame, out: Path):
    x = np.arange(len(df))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 6))
    for offset, metric in zip((-width, 0, width), ("precision", "recall", "f1")):
        bars = ax.bar(x + offset, df[metric], width, label=metric.capitalize())
        ax.bar_label(bars, fmt="%.2f", fontsize=9)
    ax.set_xticks(x, [f"{d}\n({n} images)" for d, n in zip(df["dataset"], df["images"])])
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Performance metrics by dataset")
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, help="output of scripts/evaluate.py")
    p.add_argument("--out", type=Path, default=Path("images/performance_metrics_by_variant.png"))
    args = p.parse_args()
    df = pd.read_csv(args.csv).assign(dataset=lambda d: d["dataset"].map(lambda s: Path(s).name)) \
        if args.csv else ORIGINAL_RESULTS
    plot(df, args.out)


if __name__ == "__main__":
    main()
