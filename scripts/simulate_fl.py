"""Simulate federated training across several clients on one machine.

The training folder is split across ``--clients`` simulated hospitals (IID or
label-skewed). In every round each client trains a copy of the global model on
its own share for ``--local-epochs``, and the server combines the results with
FedAvg. Validation metrics are printed after every round and written to CSV.

Usage:
    FL_TRAIN_DIR=data/chest_xray/train FL_VAL_DIR=data/chest_xray/val \
        python scripts/simulate_fl.py --clients 4 --rounds 5 --non-iid
"""
import argparse
import csv
from pathlib import Path

import keras
import numpy as np

from fl_disease.config import Config
from fl_disease.data import make_generators
from fl_disease.federated import ClientUpdate, fedavg, partition_indices
from fl_disease.model import build_model


def load_arrays(generator):
    """Materialise a directory generator into arrays (fine for the chest X-ray
    dataset size; use tf.data for much larger datasets)."""
    xs, ys = [], []
    generator.reset()
    for _ in range(len(generator)):
        x, y = next(generator)
        xs.append(x)
        ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def main():
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--clients", type=int, default=4)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--non-iid", action="store_true")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/fl_rounds.csv"))
    args = p.parse_args()

    if not (cfg.train_dir and cfg.val_dir):
        raise SystemExit("Set FL_TRAIN_DIR and FL_VAL_DIR to the dataset folders.")

    train_gen, val_gen = make_generators(cfg.train_dir, cfg.val_dir, cfg.image_size, cfg.batch_size)
    x_train, y_train = load_arrays(train_gen)
    parts = partition_indices(y_train, args.clients, iid=not args.non_iid,
                              alpha=args.alpha, seed=args.seed)
    for i, idx in enumerate(parts):
        print(f"client {i}: {len(idx)} images, {int(y_train[idx].sum())} pneumonia")

    global_model = build_model(cfg.architecture, cfg.input_shape, cfg.pretrained, cfg.learning_rate)
    local_model = keras.models.clone_model(global_model)
    local_model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate),
                        loss="binary_crossentropy", metrics=["accuracy"])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "val_loss", "val_accuracy"])
        for rnd in range(1, args.rounds + 1):
            updates = []
            for cid, idx in enumerate(parts):
                if len(idx) == 0:
                    continue
                local_model.set_weights(global_model.get_weights())
                local_model.fit(x_train[idx], y_train[idx], epochs=args.local_epochs,
                                batch_size=cfg.batch_size, verbose=0)
                updates.append(ClientUpdate(local_model.get_weights(), len(idx), str(cid)))
            global_model.set_weights(fedavg(updates))
            loss, acc = global_model.evaluate(val_gen, verbose=0)
            writer.writerow([rnd, f"{loss:.4f}", f"{acc:.4f}"])
            print(f"round {rnd}: val_loss={loss:.4f} val_accuracy={acc:.4f}")

    cfg.model_path.parent.mkdir(parents=True, exist_ok=True)
    global_model.save(cfg.model_path)
    print(f"Saved global model to {cfg.model_path}; per-round metrics in {args.out}")


if __name__ == "__main__":
    main()
