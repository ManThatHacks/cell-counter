"""Synthetic brightfield well photos with known organoids, renderable at any resolution."""
from __future__ import annotations

import numpy as np

WELL_DIAMETER_MM = 6.4


def make_scene(seed: int = 0, n: int = 60, dense: bool = False):
    """Organoids in well-radius units: list of (x, y, r) with the well centred at 0,0, radius 1."""
    rng = np.random.default_rng(seed)
    out = []
    tries = 0
    while len(out) < n and tries < 20000:
        tries += 1
        r = float(np.exp(rng.uniform(np.log(0.012), np.log(0.06))))       # ~12-60 px at the tuned size
        rho, th = 0.85 * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
        x, y = rho * np.cos(th), rho * np.sin(th)
        gap = 1.15 if dense else 1.6
        if all(np.hypot(x - a, y - b) > gap * (r + c) for a, b, c in out):
            out.append((x, y, r))
    return out


def render(scene, well_r_px: float, seed: int = 0, noise: float = 2.5, rim_depth: float = 35.0):
    """Grey photo: plate, dark well wall, bright floor, organoids with dark rims. Returns uint8 image."""
    rng = np.random.default_rng(seed + 1000)
    size = int(round(well_r_px * 2.5))
    c = size / 2
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    rr = np.hypot(xx - c, yy - c) / well_r_px
    img = np.full((size, size), 95.0, np.float32)                              # plate
    img[rr <= 1.0] = 175.0 - 15.0 * rr[rr <= 1.0] ** 2                          # floor, mild vignetting
    wall = np.exp(-((rr - 1.02) / 0.02) ** 2)                                   # dark wall ring
    img -= 110.0 * wall
    for x, y, r in scene:
        cx, cy, rp = c + x * well_r_px, c + y * well_r_px, r * well_r_px
        d = np.hypot(xx - cx, yy - cy) / rp
        sel = d < 1.6
        img[sel] -= rim_depth * np.exp(-((d[sel] - 1.0) / 0.12) ** 2)        # dark rim at the edge
        img[sel & (d < 0.85)] += 6.0                                            # slightly brighter inside
    img += rng.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)
