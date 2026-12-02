"""Federated Averaging (FedAvg, McMahan et al., 2017).

Each client (e.g. a hospital) trains the shared model on its own images and
sends back only the updated weights and its number of training samples. The
server combines them into a new global model with a sample-weighted average.
Raw images never leave the client.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

Weights = list[np.ndarray]


@dataclass
class ClientUpdate:
    weights: Weights
    num_samples: int
    client_id: str = "anonymous"


def check_compatible(reference: Weights, candidate: Weights) -> None:
    """Raise ValueError unless ``candidate`` has the same tensor shapes as ``reference``."""
    if len(reference) != len(candidate):
        raise ValueError(f"expected {len(reference)} weight tensors, got {len(candidate)}")
    for i, (ref, cand) in enumerate(zip(reference, candidate)):
        if ref.shape != np.shape(cand):
            raise ValueError(f"tensor {i}: expected shape {ref.shape}, got {np.shape(cand)}")


def fedavg(updates: Sequence[ClientUpdate]) -> Weights:
    """Sample-weighted average of client weights."""
    if not updates:
        raise ValueError("no client updates to aggregate")
    total = sum(u.num_samples for u in updates)
    if total <= 0:
        raise ValueError("total number of samples must be positive")
    reference = updates[0].weights
    for u in updates[1:]:
        check_compatible(reference, u.weights)
    return [
        sum(np.asarray(u.weights[i], dtype=np.float64) * (u.num_samples / total) for u in updates)
        .astype(reference[i].dtype)
        for i in range(len(reference))
    ]


def partition_indices(labels: np.ndarray, num_clients: int, iid: bool = True,
                      alpha: float = 0.5, seed: int = 0) -> list[np.ndarray]:
    """Split sample indices across simulated clients.

    ``iid=True`` shuffles and splits evenly. ``iid=False`` draws each client's
    share of every class from a Dirichlet(alpha) distribution, giving the
    label skew typical of real hospitals (smaller alpha = more skew).
    """
    if num_clients < 1:
        raise ValueError("num_clients must be at least 1")
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    if iid:
        return [np.sort(part) for part in np.array_split(rng.permutation(len(labels)), num_clients)]

    parts: list[list[int]] = [[] for _ in range(num_clients)]
    for cls in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == cls))
        shares = rng.dirichlet([alpha] * num_clients)
        cuts = (np.cumsum(shares)[:-1] * len(idx)).astype(int)
        for client, chunk in enumerate(np.split(idx, cuts)):
            parts[client].extend(chunk.tolist())
    return [np.sort(np.array(p, dtype=int)) for p in parts]
