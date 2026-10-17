"""Synthetic IF images with known tissue, nuclei and positive cells."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from skimage.draw import disk, ellipse


@dataclass
class Synth:
    dapi: np.ndarray
    marker: np.ndarray
    labels: np.ndarray
    tissue: np.ndarray
    positive_ids: set[int]
    pixel_size_um: float


def make_synth(size=800, radius=6, spacing=22, pos_frac=0.3, pos_level=800.0, neg_level=60.0,
               tissue_bg=120.0, marker_bg=40.0, seed=0, pixel_size_um=0.5, all_negative=False) -> Synth:
    rng = np.random.default_rng(seed)
    tissue = np.zeros((size, size), bool)
    rr, cc = ellipse(size // 2, size // 2, size * 0.38, size * 0.30, shape=tissue.shape)
    tissue[rr, cc] = True

    labels = np.zeros((size, size), np.int32)
    lid = 0
    for y in range(spacing, size - spacing, spacing):
        for x in range(spacing, size - spacing, spacing):
            jy, jx = rng.integers(-3, 4, 2)
            cy, cx = y + jy, x + jx
            if not tissue[cy, cx]:
                continue
            r2, c2 = disk((cy, cx), radius, shape=labels.shape)
            if not tissue[r2, c2].all():
                continue
            lid += 1
            labels[r2, c2] = lid
    n = lid
    pos = set() if all_negative else set(
        (rng.choice(np.arange(1, n + 1), int(n * pos_frac), replace=False)).tolist())

    dapi = np.where(tissue, tissue_bg, 5.0) + np.where(labels > 0, 1500.0, 0.0)
    dapi = dapi + rng.normal(0, 10, dapi.shape)
    marker = np.where(tissue, marker_bg, 5.0).astype(float)
    for i in range(1, n + 1):
        marker[labels == i] += pos_level if i in pos else neg_level
    marker = marker + rng.normal(0, 5, marker.shape)
    return Synth(np.clip(dapi, 0, None).astype(np.float32), np.clip(marker, 0, None).astype(np.float32),
                 labels, tissue, pos, pixel_size_um)


def write_ome(path: Path, s: Synth, names=("DAPI", "Ki67")) -> Path:
    data = np.stack([s.dapi, s.marker]).astype(np.uint16)
    tifffile.imwrite(path, data, ome=True, photometric="minisblack",
                     metadata={"axes": "CYX", "Channel": {"Name": list(names)},
                               "PhysicalSizeX": s.pixel_size_um, "PhysicalSizeY": s.pixel_size_um,
                               "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"})
    return path


def oracle_segmenter(labels: np.ndarray):
    """Stand-in for Cellpose that returns the ground-truth nuclei."""
    def seg(dapi, **kw):
        return labels.copy(), []
    return seg
