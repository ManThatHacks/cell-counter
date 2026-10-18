"""Tissue-vs-background mask, from the nuclei (default) or from DAPI brightness."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology


def _drop_small(mask: np.ndarray, pixel_size_um: float | None, min_object_area_um2: float) -> np.ndarray:
    min_px = int(min_object_area_um2 / pixel_size_um ** 2) if pixel_size_um else 500
    lab, n = ndi.label(mask)
    if not n:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= max(min_px, 1)
    keep[0] = False
    return keep[lab]


def tissue_from_nuclei(labels: np.ndarray, pixel_size_um: float | None, gap_um: float = 30.0,
                       margin_um: float = 5.0, min_object_area_um2: float = 5000.0,
                       fill_holes: bool = True) -> np.ndarray:
    """Tissue = nuclei joined across gaps up to `gap_um`, plus a `margin_um` rim.

    Needs no brightness threshold, so sparse stroma counts as tissue while bare
    glass (no nuclei) does not. Isolated specks below the minimum area are dropped.
    """
    px = pixel_size_um or 0.5
    nuc = labels > 0
    if not nuc.any():
        return np.zeros(labels.shape, bool)
    r = gap_um / 2 / px
    grown = ndi.distance_transform_edt(~nuc) <= r                 # dilate by r
    closed = ndi.distance_transform_edt(np.pad(grown, 1)) [1:-1, 1:-1] > r  # erode back by r
    mask = closed | nuc
    if margin_um > 0:
        mask = ndi.distance_transform_edt(~mask) <= margin_um / px
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    return _drop_small(mask, pixel_size_um, min_object_area_um2)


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
    return _drop_small(mask, pixel_size_um, min_object_area_um2)


def tissue_area_mm2(mask: np.ndarray, pixel_size_um: float | None) -> float | None:
    if not pixel_size_um:
        return None
    return float(mask.sum()) * pixel_size_um ** 2 / 1e6
