"""Save a diagram of the model architecture (needs pydot and graphviz)."""
import argparse
from pathlib import Path

import keras


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/pneumonia_model.keras"))
    p.add_argument("--out", type=Path, default=Path("images/model_architecture.png"))
    args = p.parse_args()
    model = keras.models.load_model(args.model)
    keras.utils.plot_model(model, to_file=str(args.out), show_shapes=True, show_layer_names=True)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
