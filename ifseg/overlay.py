"""QC picture: DAPI blue, marker green, outlines yellow (positive) or grey (negative)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from skimage.segmentation import find_boundaries


def _norm(x: np.ndarray, lo: float = 1, hi: float = 99.5) -> np.ndarray:
    a, b = np.percentile(x, [lo, hi])
    return np.clip((x - a) / (b - a + 1e-9), 0, 1)


def make_overlay(dapi: np.ndarray, marker: np.ndarray, labels: np.ndarray, positive: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*dapi.shape, 3), dtype=np.float32)
    rgb[..., 2] = _norm(dapi) * 0.8
    rgb[..., 1] = _norm(marker)
    pos_ids = np.flatnonzero(np.asarray(positive, dtype=bool)) + 1
    edges = find_boundaries(labels, mode="inner")
    is_pos = np.isin(labels, pos_ids)
    rgb[edges & ~is_pos] = (0.55, 0.55, 0.55)
    rgb[edges & is_pos] = (1.0, 0.85, 0.0)
    return (rgb * 255).astype(np.uint8)


def save_overlay(path: str | Path, dapi, marker, labels, positive) -> None:
    Image.fromarray(make_overlay(dapi, marker, labels, positive)).save(path)
