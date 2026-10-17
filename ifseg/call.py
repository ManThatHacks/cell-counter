"""Positive/negative calls. Every caller fills the same slot, so a trained
classifier (piece 2) can replace a threshold without other changes."""
from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu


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
    """Per-image split between a dim and a bright population."""
    name = "auto"

    def fit(self, features: pd.DataFrame) -> "AutoThreshold":
        from sklearn.mixture import GaussianMixture

        x = features[self.feature].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size < 10:
            raise ValueError("Too few cells to set an automatic threshold.")
        shift = min(0.0, x.min()) - 1.0
        lx = np.log(x - shift).reshape(-1, 1)
        gm = GaussianMixture(2, random_state=0).fit(lx)
        one = GaussianMixture(1, random_state=0).fit(lx)
        means = gm.means_.ravel()
        sds = np.sqrt(gm.covariances_.ravel())
        hi = int(np.argmax(means))
        # Two populations only if they fit clearly better than one (BIC margin) and are well apart.
        separated = (gm.bic(lx) < one.bic(lx) - 10
                     and abs(means[0] - means[1]) > 2.0 * sds.mean()
                     and gm.weights_.min() > 0.01)
        cut = None
        if separated:
            grid = np.linspace(means.min(), means.max(), 2000).reshape(-1, 1)
            post = gm.predict_proba(grid)[:, hi]
            above = np.nonzero(post >= 0.5)[0]
            if above.size:
                cut = float(grid[above[0], 0])
        if cut is None:
            self.warnings.append("No clear dim/bright split in this image; used Otsu's threshold instead.")
            cut = float(threshold_otsu(lx.ravel()))
        self.cutoff = float(np.exp(cut) + shift)
        return self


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
