"""Tissue-vs-background mask from the DAPI channel."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology


def tissue_mask(dapi: np.ndarray, pixel_size_um: float | None, blur_sigma_px: float = 4.0,
                min_object_area_um2: float = 5000.0, fill_holes: bool = True) -> np.ndarray:
    """Blur, Otsu-threshold, close gaps between nuclei, fill holes, drop small specks.

    Blurring at roughly nucleus scale merges neighbouring nuclei into continuous
    tissue, so the mask follows the tissue outline rather than individual cells.
    """
    img = np.log1p(np.clip(dapi, 0, None))
    smooth = filters.gaussian(img, sigma=blur_sigma_px, preserve_range=True)
    if smooth.max() == smooth.min():
        return np.zeros(dapi.shape, dtype=bool)
    mask = smooth > filters.threshold_otsu(smooth)
    mask = ndi.binary_closing(mask, morphology.disk(max(1, int(round(blur_sigma_px)))), border_value=0)
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    px_area_um2 = pixel_size_um ** 2 if pixel_size_um else 1.0
    min_px = int(min_object_area_um2 / px_area_um2) if pixel_size_um else 500
    lab, n = ndi.label(mask)
    if n:
        sizes = np.bincount(lab.ravel())
        keep = sizes >= max(min_px, 1)
        keep[0] = False
        mask = keep[lab]
    return mask


def tissue_area_mm2(mask: np.ndarray, pixel_size_um: float | None) -> float | None:
    if not pixel_size_um:
        return None
    return float(mask.sum()) * pixel_size_um ** 2 / 1e6
