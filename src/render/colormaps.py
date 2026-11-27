"""
Color map utilities for terrain, sediment, and heatmaps.
"""
from __future__ import annotations

import numpy as np


def lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    return a + (b - a) * t[..., None]


def terrain_lut(size: int = 256) -> np.ndarray:
    """
    Generates RGBA LUT from dark green → light green → tan → brown → gray → white.
    """
    stops = np.array(
        [
            [0.0, 0.2, 0.05],
            [0.3, 0.5, 0.2],
            [0.7, 0.6, 0.35],
            [0.5, 0.35, 0.2],
            [0.5, 0.5, 0.5],
            [0.95, 0.95, 0.95],
        ],
        dtype=np.float32,
    )
    positions = np.linspace(0.0, 1.0, len(stops))
    xs = np.linspace(0.0, 1.0, size)
    rgba = np.zeros((size, 4), dtype=np.float32)
    for i, x in enumerate(xs):
        j = np.searchsorted(positions, x, side="right") - 1
        j = np.clip(j, 0, len(stops) - 2)
        t = (x - positions[j]) / (positions[j + 1] - positions[j])
        rgba[i, :3] = stops[j] * (1 - t) + stops[j + 1] * t
        rgba[i, 3] = 1.0
    return rgba


def sediment_lut(size: int = 256) -> np.ndarray:
    colors = np.array([[1.0, 1.0, 0.2], [1.0, 0.6, 0.0], [0.8, 0.0, 0.0]], dtype=np.float32)
    positions = np.linspace(0.0, 1.0, len(colors))
    xs = np.linspace(0.0, 1.0, size)
    rgba = np.zeros((size, 4), dtype=np.float32)
    for i, x in enumerate(xs):
        j = np.searchsorted(positions, x, side="right") - 1
        j = np.clip(j, 0, len(colors) - 2)
        t = (x - positions[j]) / (positions[j + 1] - positions[j])
        rgba[i, :3] = colors[j] * (1 - t) + colors[j + 1] * t
        rgba[i, 3] = 1.0
    return rgba


def heatmap_lut(size: int = 256) -> np.ndarray:
    colors = np.array([[0.0, 0.2, 0.9], [0.9, 0.0, 0.0]], dtype=np.float32)  # blue → red
    positions = np.linspace(-1.0, 1.0, len(colors))
    xs = np.linspace(-1.0, 1.0, size)
    rgba = np.zeros((size, 4), dtype=np.float32)
    for i, x in enumerate(xs):
        j = np.searchsorted(positions, x, side="right") - 1
        j = np.clip(j, 0, len(colors) - 2)
        t = (x - positions[j]) / (positions[j + 1] - positions[j])
        rgba[i, :3] = colors[j] * (1 - t) + colors[j + 1] * t
        rgba[i, 3] = 0.8
    return rgba


def apply_lut(field: np.ndarray, lut: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    norm = np.clip((field - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    idx = (norm * (len(lut) - 1)).astype(np.int32)
    return lut[idx]

