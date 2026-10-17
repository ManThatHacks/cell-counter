"""Per-cell measurement regions: nucleus, cytoplasm ring, or membrane ring."""
from __future__ import annotations

import numpy as np
from skimage.segmentation import expand_labels


def compartment_labels(nuclei: np.ndarray, compartment: str, cytoplasm_ring_px: int = 6,
                       membrane_ring_px: int = 2) -> np.ndarray:
    """Label image whose value is the cell_id of the region measured for that cell.

    Expansion stops where neighbouring cells meet, so rings never overlap.
    """
    if compartment == "nucleus":
        return nuclei.copy()
    expanded = expand_labels(nuclei, distance=cytoplasm_ring_px)
    if compartment == "cytoplasm":
        return np.where(nuclei == 0, expanded, 0).astype(nuclei.dtype)
    if compartment == "membrane":
        inner = expand_labels(nuclei, distance=max(cytoplasm_ring_px - membrane_ring_px, 0))
        return np.where(inner == 0, expanded, 0).astype(nuclei.dtype)
    raise ValueError(f"Unknown compartment '{compartment}' (use nucleus, cytoplasm or membrane).")


def background_ring(nuclei: np.ndarray, inner_px: int, width_px: int) -> np.ndarray:
    """Ring beyond each cell's measured region, used for local background."""
    inner = expand_labels(nuclei, distance=inner_px)
    outer = expand_labels(nuclei, distance=inner_px + width_px)
    return np.where(inner == 0, outer, 0).astype(nuclei.dtype)
