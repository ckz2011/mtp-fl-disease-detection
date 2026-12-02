"""Centralised (non-federated) training baseline.

Usage:
    FL_TRAIN_DIR=data/chest_xray/train FL_VAL_DIR=data/chest_xray/val \
        python scripts/train_central.py --epochs 5
"""
import argparse
from pathlib import Path

from fl_disease.config import Config
from fl_disease.data import make_generators
from fl_disease.model import build_model


def main():
    cfg = Config()
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--out", type=Path, default=cfg.model_path)
    args = parser.parse_args()

    if not (cfg.train_dir and cfg.val_dir):
        raise SystemExit("Set FL_TRAIN_DIR and FL_VAL_DIR to the dataset folders.")

    train_gen, val_gen = make_generators(cfg.train_dir, cfg.val_dir, cfg.image_size, cfg.batch_size)
    model = build_model(cfg.architecture, cfg.input_shape, cfg.pretrained, cfg.learning_rate)
    model.fit(train_gen, validation_data=val_gen, epochs=args.epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
