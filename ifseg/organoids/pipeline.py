"""Analyse one brightfield well photo and write a results folder the app understands.

Same layout as the fluorescence engine (labels.tif, cells.parquet, summary.json,
settings.yaml), so the viewer, review mode, corrections and learning work unchanged.
Here a "positive" object is a counted organoid; "negative" means rejected (a speck, debris).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import tifffile
import yaml
from pydantic import BaseModel

import shutil

from .. import __version__
from ..corrections import read_corrections, remap_corrections
from .edit import finish_rows, read_edits, replay, smoothed, update_rows
from .quant import segment

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# Approximate well-floor diameters (mm) of common flat-bottom plates. They differ between
# makers by a few percent, so the app says to check the plate's datasheet.
PLATES = {"6-well": 34.8, "12-well": 22.1, "24-well": 15.6, "48-well": 11.0, "96-well": 6.4}


class OrganoidSettings(BaseModel):
    kind: Literal["organoid"] = "organoid"
    plate: str | None = None              # a PLATES key, "custom", or None (pixels only)
    well_diameter_mm: float | None = None
    roi: Literal["auto", "well", "field"] = "auto"

    @classmethod
    def load(cls, path: str | Path) -> "OrganoidSettings":
        return cls.model_validate(yaml.safe_load(Path(path).read_text()) or {})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(), sort_keys=False))

    def hash(self) -> str:
        return hashlib.sha256(yaml.safe_dump(self.model_dump(), sort_keys=True).encode()).hexdigest()[:12]

    def diameter(self) -> float | None:
        if self.plate in PLATES:
            return PLATES[self.plate]
        return self.well_diameter_mm


def read_gray(path: str | Path) -> np.ndarray:
    """Any supported photo as 8-bit grey; handles accented paths and 16-bit TIFFs."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        a = tifffile.imread(path)
        a = np.squeeze(a)
        if a.ndim == 3:
            a = a[..., :3] if a.shape[-1] in (3, 4) else np.moveaxis(a, 0, -1)[..., :3]
            a = cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2GRAY) if a.shape[-1] == 3 else a[..., 0]
    else:
        a = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        if a is None:
            raise ValueError(f"Could not read '{path.name}' as an image.")
    if a.dtype != np.uint8:
        lo, hi = np.percentile(a, [0.1, 99.9])
        a = (np.clip((a.astype(np.float32) - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)
    return a


def analyze_organoids(image_path: str | Path, s: OrganoidSettings, out_root: str | Path) -> Path:
    image_path = Path(image_path)
    g = read_gray(image_path)
    lab, table, summ = segment(g, roi=s.roi, well_diameter_mm=s.diameter())
    um = summ.get("um_per_px")
    unit = um or 1.0
    out = Path(out_root) / image_path.stem
    out.mkdir(parents=True, exist_ok=True)

    cells = finish_rows(table, unit) if len(table) else finish_rows(
        table.reindex(columns=["id", "centroid_x", "centroid_y", "area_px2", "eq_diameter_px", "circularity",
                               "solidity", "aspect_ratio", "rim_depth_gray", "rim_coverage"]), unit)
    cells["drawn"] = False

    # outlines the user drew or fixed are replayed onto the new detection
    edits = read_edits(out)
    lost_edits = 0
    if edits:
        lab, drawn, removed, lost_edits = replay(lab.astype(np.int32), edits)
        cells = update_rows(cells, lab, smoothed(g), drawn, removed - drawn, um)
    n = len(cells)

    # clicks made on the old outlines move to the object that overlaps them now
    lost_clicks = 0
    if (out / "labels.tif").exists() and (out / "corrections.jsonl").exists():
        remapped = remap_corrections(tifffile.imread(out / "labels.tif"), lab.astype(np.int32), read_corrections(out))
        (out / "corrections.jsonl").write_text("".join(json.dumps(c) + "\n" for c in remapped))
        lost_clicks = sum(c.get("status") == "unmatched" for c in remapped)
    shutil.rmtree(out / "_undo", ignore_errors=True)       # undo steps refer to the old outlines

    cells.to_parquet(out / "cells.parquet", index=False)
    tifffile.imwrite(out / "labels.tif", lab.astype(np.int32), compression="zlib")
    s.save(out / "settings.yaml")

    warnings = []
    if lost_edits:
        warnings.append(f"{lost_edits} of your drawn outline changes no longer fit the new detection and were skipped.")
    if lost_clicks:
        warnings.append(f"{lost_clicks} earlier clicks no longer match an organoid after re-analysis.")
    if not um:
        warnings.append("No well diameter set, so sizes are in pixels and there is no count per mm². "
                        "Choose the plate type to fix this.")
    if summ["analysed_at_scale"] != 1.0:
        warnings.append(f"Photo analysed at {summ['analysed_at_scale']:.2f}x to match the detector's tuned "
                        "well size; outlines and measurements are in the photo's own pixels.")
    summary = dict(summ, image=image_path.name, n_cells=n, n_positive=n, cutoff=0.0, call_feature="diameter",
                   call_method="keep_all", compartment="organoid", tissue_area_mm2=summ.get("analysed_area_mm2"),
                   settings_hash=s.hash(), engine_version=__version__, warnings=warnings, status="ok")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return out
