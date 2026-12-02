"""Model definitions for binary pneumonia classification."""
from __future__ import annotations

from pathlib import Path

import keras
from keras import layers


def create_cnn(input_shape=(224, 224, 3)) -> keras.Model:
    """Small CNN trained from scratch (baseline)."""
    return keras.Sequential([
        keras.Input(shape=input_shape),
        layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu"), layers.MaxPooling2D(),
        layers.Flatten(), layers.Dropout(0.5),
        layers.Dense(512, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ], name="cnn")


def create_transfer_model(input_shape=(224, 224, 3), pretrained: bool = True) -> keras.Model:
    """VGG16 backbone (frozen) with a small classification head."""
    base = keras.applications.VGG16(
        weights="imagenet" if pretrained else None, include_top=False, input_shape=input_shape)
    base.trainable = False
    return keras.Sequential([
        keras.Input(shape=input_shape),
        base,
        layers.Flatten(),
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="vgg16_transfer")


def build_model(architecture: str = "vgg16", input_shape=(224, 224, 3),
                pretrained: bool = True, learning_rate: float = 1e-4) -> keras.Model:
    if architecture == "vgg16":
        model = create_transfer_model(input_shape, pretrained)
    elif architecture == "cnn":
        model = create_cnn(input_shape)
    else:
        raise ValueError(f"Unknown architecture: {architecture!r}")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def load_or_build(path: Path, **kwargs) -> keras.Model:
    """Load a saved model if it exists, otherwise build an untrained one."""
    if path and Path(path).exists():
        return keras.models.load_model(path)
    return build_model(**kwargs)
