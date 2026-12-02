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


def _augmenter():
    import keras
    from keras import layers
    return keras.Sequential([
        layers.RandomRotation(20 / 360, fill_mode="nearest"),
        layers.RandomTranslation(0.2, 0.2, fill_mode="nearest"),
        layers.RandomZoom(0.2, fill_mode="nearest"),
        layers.RandomFlip("horizontal"),
    ], name="augmentation")


def load_dataset(directory: Path, image_size=(224, 224), batch_size=32,
                 shuffle: bool = False, augment: bool = False, seed: int = 0):
    """tf.data pipeline of (images scaled to [0, 1], binary labels) from class
    sub-folders, e.g. ``train/NORMAL`` and ``train/PNEUMONIA`` (alphabetical
    order gives NORMAL=0, PNEUMONIA=1)."""
    import keras
    import tensorflow as tf

    ds = keras.utils.image_dataset_from_directory(
        str(directory), labels="inferred", label_mode="binary", color_mode="rgb",
        image_size=image_size, batch_size=batch_size, shuffle=shuffle, seed=seed)
    num_samples = len(ds.file_paths)
    ds = ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        aug = _augmenter()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE), num_samples


def make_datasets(train_dir: Path, val_dir: Path, image_size=(224, 224), batch_size=32):
    """Augmented, shuffled training set and plain validation set."""
    train_ds, _ = load_dataset(train_dir, image_size, batch_size, shuffle=True, augment=True)
    val_ds, _ = load_dataset(val_dir, image_size, batch_size)
    return train_ds, val_ds


def to_arrays(ds):
    """Materialise a dataset into numpy arrays (fine for chest X-ray dataset sizes)."""
    import numpy as np
    xs, ys = zip(*[(x.numpy(), y.numpy()) for x, y in ds])
    return np.concatenate(xs), np.concatenate(ys).ravel()
