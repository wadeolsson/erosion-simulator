"""
Grid helpers for flattened 2D arrays and neighbor lookups.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np

Neighbor = Tuple[int, int]


def index(x: int, y: int, width: int) -> int:
    return y * width + x


def flatten_coords(width: int, height: int) -> np.ndarray:
    xs = np.repeat(np.arange(width), height)
    ys = np.tile(np.arange(height), width)
    return np.stack([xs, ys], axis=1)


def neighbor_offsets(mode: str = "4") -> List[Neighbor]:
    if mode == "4":
        return [(0, -1), (0, 1), (-1, 0), (1, 0)]
    if mode == "8":
        return [
            (0, -1),
            (0, 1),
            (-1, 0),
            (1, 0),
            (-1, -1),
            (1, -1),
            (-1, 1),
            (1, 1),
        ]
    raise ValueError(f"Unsupported neighbor mode: {mode}")


def create_field(width: int, height: int, value: float = 0.0, dtype=np.float32) -> np.ndarray:
    return np.full((height, width), value, dtype=dtype)


def create_flow_field(width: int, height: int, neighbors: Sequence[Neighbor], dtype=np.float32) -> np.ndarray:
    return np.zeros((height, width, len(neighbors)), dtype=dtype)

