"""Per-cell marker measurements with background subtraction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .compartments import background_ring


def _grouped_stats(values: np.ndarray, labels: np.ndarray, n: int) -> pd.DataFrame:
    """mean, median, p90, p99, std and pixel count of `values` for labels 1..n."""
    sel = labels > 0
    lab = labels[sel]
    val = values[sel]
    order = np.lexsort((val, lab))
    lab, val = lab[order], val[order]
    ids = np.arange(1, n + 1)
    starts = np.searchsorted(lab, ids, side="left")
    ends = np.searchsorted(lab, ids, side="right")
    counts = ends - starts
    mean = np.full(n, np.nan)
    med = np.full(n, np.nan)
    p90 = np.full(n, np.nan)
    p99 = np.full(n, np.nan)
    std = np.full(n, np.nan)
    for i, (s, e) in enumerate(zip(starts, ends)):
        if e > s:
            seg = val[s:e]  # already sorted
            mean[i] = seg.mean()
            std[i] = seg.std()
            med[i] = seg[(e - s) // 2] if (e - s) % 2 else 0.5 * (seg[(e - s) // 2 - 1] + seg[(e - s) // 2])
            p90[i] = np.percentile(seg, 90)
            p99[i] = np.percentile(seg, 99)
    return pd.DataFrame({"mean": mean, "median": med, "p90": p90, "p99": p99, "std": std, "n_px": counts},
                        index=ids)


def measure_cells(nuclei: np.ndarray, comp: np.ndarray, marker: np.ndarray, tissue: np.ndarray,
                  pixel_size_um: float | None, background: str = "local_ring",
                  background_ring_px: int = 10, region_reach_px: int = 0,
                  dapi: np.ndarray | None = None) -> tuple[pd.DataFrame, list[str]]:
    """One row per nucleus label. Intensities are background-subtracted.

    `region_reach_px` is how far the measured compartment extends past the nucleus,
    so the local background ring starts outside it.
    """
    warnings: list[str] = []
    n = int(nuclei.max())
    cols = ["cell_id", "x_um", "y_um", "area_um2", "mean", "median", "p90", "p99", "std", "integrated",
            "background", "dapi_mean"]
    if n == 0:
        return pd.DataFrame(columns=cols), warnings

    ids = np.arange(1, n + 1)
    px = pixel_size_um or 1.0
    area_px = ndi.sum_labels(np.ones_like(nuclei), nuclei, ids)
    cy, cx = np.array(ndi.center_of_mass(np.ones_like(nuclei), nuclei, ids)).T

    stats = _grouped_stats(marker, comp, n)

    any_cell = nuclei > 0
    tissue_bg = float(np.median(marker[tissue & ~any_cell])) if (tissue & ~any_cell).any() else 0.0
    if background == "none":
        bg = np.zeros(n)
    elif background == "tissue_median":
        bg = np.full(n, tissue_bg)
    else:
        ring = background_ring(nuclei, region_reach_px + 1, background_ring_px)
        ring[~tissue] = 0
        bg = _grouped_stats(marker, ring, n)["median"].to_numpy().copy()
        missing = np.isnan(bg)
        if missing.any():
            bg[missing] = tissue_bg
            if missing.mean() > 0.2:
                warnings.append(f"{missing.mean():.0%} of cells had no free space for a local background "
                                "ring (crowded tissue); used the tissue median for those.")

    df = pd.DataFrame({
        "cell_id": ids,
        "x_um": cx * px,
        "y_um": cy * px,
        "area_um2": area_px * px * px,
        "mean": stats["mean"].to_numpy() - bg,
        "median": stats["median"].to_numpy() - bg,
        "p90": stats["p90"].to_numpy() - bg,
        "p99": stats["p99"].to_numpy() - bg,
        "std": stats["std"].to_numpy(),
        "background": bg,
        "dapi_mean": ndi.mean(dapi, nuclei, ids) if dapi is not None else np.nan,
    })
    df["integrated"] = df["mean"] * stats["n_px"].to_numpy()
    empty = stats["n_px"].to_numpy() == 0
    if empty.any():
        warnings.append(f"{int(empty.sum())} cells had an empty measurement region (rings squeezed out "
                        "by neighbours); they are left unmeasured.")
    return df[cols], warnings
