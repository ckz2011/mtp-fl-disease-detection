"""Example federated client: download global weights, train locally, send an update.

    python scripts/fl_client.py --server http://localhost:5002 --data data/hospital_a --epochs 1
"""
import argparse
import io

import numpy as np
import requests

from fl_disease.config import Config
from fl_disease.data import load_dataset
from fl_disease.model import build_model


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="http://localhost:5002")
    p.add_argument("--data", required=True, help="client training folder with class sub-folders")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--client-id", default="client")
    args = p.parse_args()

    model = build_model(cfg.architecture, cfg.input_shape, cfg.pretrained, cfg.learning_rate)
    resp = requests.get(f"{args.server}/federated/weights", timeout=120)
    resp.raise_for_status()
    with np.load(io.BytesIO(resp.content)) as data:
        model.set_weights([data[k] for k in sorted(data.files, key=lambda k: int(k.split("_")[-1]))])

    train_ds, num_samples = load_dataset(args.data, cfg.image_size, cfg.batch_size,
                                         shuffle=True, augment=True)
    model.fit(train_ds, epochs=args.epochs)

    buf = io.BytesIO()
    np.savez(buf, **{f"w_{i}": w for i, w in enumerate(model.get_weights())})
    buf.seek(0)
    resp = requests.post(f"{args.server}/federated/update",
                         files={"weights": ("update.npz", buf)},
                         data={"num_samples": num_samples, "client_id": args.client_id},
                         timeout=300)
    print(resp.status_code, resp.json())


if __name__ == "__main__":
    main()
