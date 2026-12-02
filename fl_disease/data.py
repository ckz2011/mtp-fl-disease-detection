"""Image loading and preprocessing."""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(source: str | Path | BinaryIO, image_size=(224, 224)) -> np.ndarray:
    """Load an image and return a (1, H, W, 3) float32 array scaled to [0, 1].

    Grayscale and RGBA X-rays are converted to 3-channel RGB so they match the
    model input.
    """
    with Image.open(source) as img:
        img = img.convert("RGB").resize(image_size)
        array = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def make_generators(train_dir: Path, val_dir: Path, image_size=(224, 224), batch_size=32):
    """Training (augmented) and validation generators from class sub-folders,
    e.g. ``train/NORMAL`` and ``train/PNEUMONIA``."""
    from keras.preprocessing.image import ImageDataGenerator

    train_gen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
    ).flow_from_directory(str(train_dir), target_size=image_size,
                          batch_size=batch_size, class_mode="binary")
    val_gen = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        str(val_dir), target_size=image_size, batch_size=batch_size,
        class_mode="binary", shuffle=False)
    return train_gen, val_gen
