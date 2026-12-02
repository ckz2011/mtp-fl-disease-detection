"""Latency and energy per prediction for the CNN and VGG16 models.

    python scripts/measure_inference_energy.py --runs 100 --batch-sizes 1 8 32

Writes results/inference_energy.csv. On Linux with readable RAPL counters the
energy figures are hardware measurements of the CPU package; otherwise they
are CodeCarbon estimates, or omitted. See fl_disease/energy.py.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

from fl_disease.energy import measure
from fl_disease.model import build_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=int, default=50)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    p.add_argument("--archs", nargs="+", default=["cnn", "vgg16"])
    p.add_argument("--out", type=Path, default=Path("results/inference_energy.csv"))
    args = p.parse_args()

    rows = []
    for arch in args.archs:
        model = build_model(arch, pretrained=False)  # weights do not affect compute cost
        for bs in args.batch_sizes:
            x = np.random.rand(bs, 224, 224, 3).astype("float32")
            m = measure(lambda: model.predict(x, verbose=0), runs=args.runs)
            per_image_mj = None if m.joules_per_run is None else 1000 * m.joules_per_run / bs
            rows.append({
                "architecture": arch, "batch_size": bs, "runs": m.runs,
                "latency_ms_per_batch": round(m.latency_ms, 2),
                "energy_mj_per_image": None if per_image_mj is None else round(per_image_mj, 2),
                "source": m.source,
            })
            print(rows[-1])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
