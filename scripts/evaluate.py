"""Evaluate a saved model on one or more datasets (precision, recall, F1).

Each dataset folder must contain class sub-folders (e.g. NORMAL/ and PNEUMONIA/).

    python scripts/evaluate.py --model models/pneumonia_model.keras \
        data/chest_xray/test data/dataset2 data/dataset3 --out results/evaluation.csv
"""
import argparse
from pathlib import Path

import keras
import numpy as np
import pandas as pd
from keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def evaluate_dir(model, directory: Path, image_size=(224, 224), batch_size=32, threshold=0.5) -> dict:
    gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        str(directory), target_size=image_size, batch_size=batch_size,
        class_mode="binary", shuffle=False)
    probabilities = model.predict(gen, verbose=0).ravel()[: gen.samples]
    y_true = gen.classes
    y_pred = (probabilities > threshold).astype(int)
    return {
        "dataset": str(directory),
        "images": int(gen.samples),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/pneumonia_model.keras"))
    p.add_argument("--out", type=Path, default=Path("results/evaluation.csv"))
    args = p.parse_args()

    model = keras.models.load_model(args.model)
    results = pd.DataFrame([evaluate_dir(model, d) for d in args.datasets])
    print(results.to_string(index=False, float_format="%.3f"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
