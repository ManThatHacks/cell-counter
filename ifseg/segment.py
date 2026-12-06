"""Nucleus segmentation with Cellpose-SAM."""
from __future__ import annotations

import numpy as np
from skimage.measure import regionprops
from skimage.segmentation import relabel_sequential

_MODELS: dict[tuple[str, bool], object] = {}


def _get_model(name: str, gpu: bool):
    from cellpose import models

    key = (name, gpu)
    if key not in _MODELS:
        # 16-bit weights halve GPU memory, but most processors have no hardware for bfloat16
        # and emulate it: a 512 px crop took >10 min on a 6-core CPU instead of 47 s in 32-bit.
        _MODELS[key] = models.CellposeModel(gpu=gpu, pretrained_model=name, use_bfloat16=gpu)
    return _MODELS[key]


def segment_nuclei(dapi: np.ndarray, model: str = "cpsam", diameter_px: float | None = None,
                   use_gpu: bool = True, tile_on_oom: bool = True) -> tuple[np.ndarray, list[str]]:
    """Return an int32 label image (0 = background) and any warnings.

    Cellpose already processes the image in 256 px tiles; on GPU out-of-memory we
    retry with fewer tiles per batch, then fall back to CPU.
    """
    import torch

    warnings: list[str] = []
    gpu = use_gpu and torch.cuda.is_available()
    if use_gpu and not gpu:
        warnings.append("No usable GPU found; segmentation ran on CPU (slower).")

    batch_sizes = [8, 2, 1] if tile_on_oom else [8]
    masks = None
    for bs in batch_sizes:
        try:
            m = _get_model(model, gpu)
            masks, _, _ = m.eval(dapi, diameter=diameter_px, batch_size=bs)
            if bs != batch_sizes[0]:
                warnings.append(f"GPU memory was tight; reran with smaller tile batches ({bs}).")
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
    if masks is None:
        warnings.append("GPU ran out of memory; segmentation ran on CPU (slower).")
        masks, _, _ = _get_model(model, False).eval(dapi, diameter=diameter_px, batch_size=8)
    return np.asarray(masks, dtype=np.int32), warnings


def restrict_to_tissue(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Drop nuclei whose centroid falls outside the tissue mask; renumber 1..N."""
    out = labels.copy()
    h, w = mask.shape
    for rp in regionprops(labels):
        r, c = (int(round(v)) for v in rp.centroid)
        if not mask[min(r, h - 1), min(c, w - 1)]:
            out[out == rp.label] = 0
    out, _, _ = relabel_sequential(out)
    return out.astype(np.int32)
