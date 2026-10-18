"""Positive/negative calls. Every caller fills the same slot, so a trained
classifier (piece 2) can replace a threshold without other changes."""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd


class Caller(Protocol):
    name: str
    cutoff: float | None

    def predict(self, features: pd.DataFrame) -> pd.DataFrame: ...


def _score(x: np.ndarray, cutoff: float, scale: float) -> np.ndarray:
    z = np.clip((x - cutoff) / scale, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))


def _robust_scale(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 1.0
    mad = np.median(np.abs(x - np.median(x))) * 1.4826
    return float(mad) if mad > 0 else float(np.std(x) or 1.0)


class _Threshold:
    name = "threshold"

    def __init__(self, feature: str = "mean", cutoff: float | None = None):
        self.feature = feature
        self.cutoff = cutoff
        self.warnings: list[str] = []

    def predict(self, features: pd.DataFrame) -> pd.DataFrame:
        if self.cutoff is None:
            raise RuntimeError(f"{self.name}: cutoff is not set; fit the caller first.")
        x = features[self.feature].to_numpy(dtype=float)
        pos = np.nan_to_num(x, nan=-np.inf) >= self.cutoff
        score = np.where(np.isfinite(x), _score(x, self.cutoff, _robust_scale(x)), 0.0)
        return pd.DataFrame({"positive": pos, "score": score, "call_method": self.name}, index=features.index)


class FixedThreshold(_Threshold):
    name = "fixed"

    def __init__(self, feature: str, cutoff: float):
        super().__init__(feature, cutoff)


class ControlThreshold(_Threshold):
    """Cutoff = a percentile of cell intensities in negative-control images."""
    name = "control"

    def __init__(self, feature: str = "mean", percentile: float = 99.0):
        super().__init__(feature)
        self.percentile = percentile

    def fit(self, control_features: pd.DataFrame) -> "ControlThreshold":
        x = control_features[self.feature].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size == 0:
            raise ValueError("The negative-control images contain no measurable cells.")
        if x.size < 200:
            self.warnings.append(f"Only {x.size} control cells; the {self.percentile:g}th-percentile "
                                 "cutoff may be unstable.")
        self.cutoff = float(np.percentile(x, self.percentile))
        return self


class AutoThreshold(_Threshold):
    """Per-image cutoff from the signal-free cells alone.

    Marker-negative nuclei form a tight peak near zero; positives spread above it,
    often without a second peak (e.g. Ki67). The cutoff is the lowest peak plus
    `k` robust widths, the width measured on the peak's lower side, which positive
    cells cannot reach. Works for any positive fraction, including none.
    """
    name = "auto"

    def __init__(self, feature: str = "mean", k: float = 3.0):
        super().__init__(feature)
        self.k = k

    def fit(self, features: pd.DataFrame) -> "AutoThreshold":
        x = features[self.feature].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size < 10:
            raise ValueError("Too few cells to set an automatic threshold.")
        mode, width, frac_below = negative_peak(x)
        if width == 0:
            self.cutoff = float(np.max(x)) + 1.0
            self.warnings.append("All cells have the same marker intensity; no cells called positive.")
            return self
        if frac_below < 0.05:
            self.warnings.append("Very few signal-free cells in this image, so the automatic threshold may "
                                 "undercount. Use a negative control for reliable calls.")
        self.cutoff = mode + self.k * width
        return self


def negative_peak(x: np.ndarray) -> tuple[float, float, float]:
    """(position, robust width, fraction of cells at or below) of the signal-free peak.

    The width is measured on the peak's lower side, which positive cells cannot reach.
    Width 0 means the values carry no spread to measure.
    """
    from scipy.signal import find_peaks
    from scipy.stats import gaussian_kde

    x = x[np.isfinite(x)]
    lo, hi = np.percentile(x, [0.5, 99.5])
    core = x[(x >= lo) & (x <= hi)]
    if hi <= lo or np.ptp(core) == 0:
        return float(np.median(x)), 0.0, 1.0
    grid = np.linspace(lo, hi, 1024)
    dens = gaussian_kde(core)(grid)
    peaks, _ = find_peaks(dens, prominence=0.05 * dens.max())
    mode = float(grid[peaks[0]] if len(peaks) else grid[np.argmax(dens)])
    below = x[x <= mode]
    width = 1.4826 * float(np.median(mode - below)) if below.size else 0.0
    if width <= 0:
        width = _robust_scale(x)
    return mode, width, below.size / x.size


def make_caller(method: str, feature: str, percentile: float = 99.0, cutoff: float | None = None):
    if method == "fixed":
        if cutoff is None:
            raise ValueError("Fixed threshold needs a cutoff value in the settings.")
        return FixedThreshold(feature, cutoff)
    if method == "control":
        return ControlThreshold(feature, percentile)
    if method == "auto":
        return AutoThreshold(feature)
    raise ValueError(f"Unknown call method '{method}'.")
