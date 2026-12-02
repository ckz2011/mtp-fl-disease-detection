"""Runtime configuration.

All machine-specific paths come from environment variables (or a local ``.env``
file loaded by the caller), so the code runs unchanged on any machine.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_path(name: str, default: str | None = None) -> Path | None:
    value = os.environ.get(name, default)
    return Path(value).expanduser() if value else None


@dataclass(frozen=True)
class Config:
    # Data
    train_dir: Path | None = field(default_factory=lambda: _env_path("FL_TRAIN_DIR"))
    val_dir: Path | None = field(default_factory=lambda: _env_path("FL_VAL_DIR"))
    image_size: tuple[int, int] = (224, 224)
    batch_size: int = int(os.environ.get("FL_BATCH_SIZE", "32"))

    # Model
    architecture: str = os.environ.get("FL_ARCH", "vgg16")  # "vgg16" or "cnn"
    model_path: Path = field(
        default_factory=lambda: _env_path("FL_MODEL_PATH", "models/pneumonia_model.keras")
    )
    pretrained: bool = os.environ.get("FL_PRETRAINED", "1") == "1"
    learning_rate: float = float(os.environ.get("FL_LR", "1e-4"))

    # Federated server
    min_clients_per_round: int = int(os.environ.get("FL_MIN_CLIENTS", "2"))

    # API
    host: str = os.environ.get("FL_HOST", "0.0.0.0")
    port: int = int(os.environ.get("FL_PORT", "5002"))

    @property
    def input_shape(self) -> tuple[int, int, int]:
        return (*self.image_size, 3)
