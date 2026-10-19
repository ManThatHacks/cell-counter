"""Run the steps in order and write the results folder."""
from __future__ import annotations

import json
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import __version__
from .call import ControlThreshold, make_caller
from .compartments import compartment_labels
from .corrections import read_corrections, remap_corrections
from .io import load_image
from .measure import measure_cells
from .overlay import save_overlay
from .segment import restrict_to_tissue, segment_nuclei
from .settings import Settings
from .tissue import tissue_area_mm2, tissue_from_nuclei, tissue_mask

IMAGE_SUFFIXES = (".tif", ".tiff")


class AnalysisError(ValueError):
    pass


@dataclass
class Measured:
    """Everything up to (not including) the positive/negative call."""
    name: str
    dapi: np.ndarray
    marker: np.ndarray
    tissue: np.ndarray
    labels: np.ndarray
    cells: pd.DataFrame
    pixel_size_um: float | None
    warnings: list[str] = field(default_factory=list)


def unimaged_area(dapi: np.ndarray, marker: np.ndarray, pixel_size_um: float | None,
                  min_area_um2: float = 1000.0) -> np.ndarray | None:
    """Large regions that are exactly zero in both channels: padding around a stitched image."""
    from scipy import ndimage as ndi

    zero = (dapi == 0) & (marker == 0)
    if not zero.any():
        return None
    lab, n = ndi.label(zero)
    sizes = np.bincount(lab.ravel()) * (pixel_size_um or 1.0) ** 2
    keep = sizes >= min_area_um2
    keep[0] = False
    return keep[lab] if keep.any() else None


def measure_image(image_path: str | Path, s: Settings, segmenter=segment_nuclei) -> Measured:
    img = load_image(image_path, s.dapi_channel, s.marker_channel, s.pixel_size_um)
    warnings: list[str] = list(img.warnings)
    if img.pixel_size_um is None:
        warnings.append("No pixel size in the file; areas are in pixels and densities per mm² are omitted. "
                        "Set pixel_size_um to fix this.")

    no_tissue = AnalysisError(f"No tissue found in '{img.name}'. Check that the DAPI channel is correct "
                              "and the image is not blank.")
    if np.ptp(img.dapi) == 0:
        raise no_tissue
    t = s.tissue
    if t.method == "intensity":
        tissue = tissue_mask(img.dapi, img.pixel_size_um, t.blur_sigma_px, t.min_object_area_um2, t.fill_holes)
        if not tissue.any():
            raise no_tissue

    seg = s.segmentation
    labels, seg_warn = segmenter(img.dapi, model=seg.model, diameter_px=seg.diameter_px,
                                 use_gpu=seg.use_gpu, tile_on_oom=seg.tile_on_oom)
    warnings += seg_warn
    if t.method == "nuclei":
        tissue = tissue_from_nuclei(labels, img.pixel_size_um, t.gap_um, t.margin_um,
                                    t.min_object_area_um2, t.fill_holes)
        if not tissue.any():
            raise no_tissue
    labels = restrict_to_tissue(labels, tissue)

    sat = img.marker[tissue] >= img.marker_dtype_max
    if sat.mean() > 0.01:
        warnings.append(f"{sat.mean():.1%} of marker pixels in tissue are saturated; bright cells may be "
                        "underestimated. Lower the exposure next time.")
    n = int(labels.max())
    if n < 50:
        warnings.append(f"Only {n} cells found; check the image and the DAPI channel.")

    comp = compartment_labels(labels, s.compartment, s.cytoplasm_ring_px, s.membrane_ring_px)
    reach = 0 if s.compartment == "nucleus" else s.cytoplasm_ring_px
    cells, m_warn = measure_cells(labels, comp, img.marker, tissue, img.pixel_size_um,
                                  s.measure.background, s.measure.background_ring_px, reach, dapi=img.dapi,
                                  unimaged=unimaged_area(img.dapi, img.marker, img.pixel_size_um),
                                  edge_exclusion_um=s.measure.edge_exclusion_um,
                                  neighbourhood_um=s.measure.neighbourhood_um)
    warnings += m_warn
    return Measured(img.name, img.dapi, img.marker, tissue, labels, cells, img.pixel_size_um, warnings)


def write_results(m: Measured, caller, s: Settings, out_root: str | Path, extra_warnings=()) -> Path:
    out = Path(out_root) / m.name
    out.mkdir(parents=True, exist_ok=True)
    warnings = list(m.warnings) + list(extra_warnings) + list(getattr(caller, "warnings", []))

    calls = caller.predict(m.cells)
    cells = pd.concat([m.cells, calls], axis=1)

    old_labels_path = out / "labels.tif"
    if old_labels_path.exists() and (out / "corrections.jsonl").exists():
        old = tifffile.imread(old_labels_path)
        remapped = remap_corrections(old, m.labels, read_corrections(out))
        (out / "corrections.jsonl").write_text("".join(json.dumps(c) + "\n" for c in remapped))
        lost = sum(c.get("status") == "unmatched" for c in remapped)
        if lost:
            warnings.append(f"{lost} earlier corrections no longer match a cell after re-analysis; "
                            "they are kept and flagged for review.")

    tifffile.imwrite(out / "labels.tif", m.labels, compression="zlib")
    tifffile.imwrite(out / "tissue_mask.tif", m.tissue.astype(np.uint8), compression="zlib")
    cells.to_parquet(out / "cells.parquet", index=False)
    s.save(out / "settings.yaml")
    save_overlay(out / "overlay.png", m.dapi, m.marker, m.labels, cells["positive"].to_numpy())

    try:
        from cellpose import version as cellpose_version
    except ImportError:
        cellpose_version = "unknown"
    area = tissue_area_mm2(m.tissue, m.pixel_size_um)
    n, npos = len(cells), int(cells["positive"].sum())
    summary = {
        "image": m.name,
        "n_cells": n,
        "n_positive": npos,
        "pct_positive": round(100 * npos / n, 2) if n else None,
        "tissue_area_mm2": round(area, 4) if area is not None else None,
        "positive_per_mm2": round(npos / area, 1) if area else None,
        "cutoff": caller.cutoff,
        "call_method": caller.name,
        "call_feature": s.call.feature,
        "compartment": s.compartment,
        "settings_hash": s.hash(),
        "engine_version": __version__,
        "cellpose_version": str(cellpose_version),
        "model_name": s.segmentation.model,
        "warnings": warnings,
        "status": "ok",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return out


def analyze(image_path: str | Path, settings: Settings | None = None, out_root: str | Path = "results",
            caller=None, segmenter=segment_nuclei) -> Path:
    """Analyze one image. With method 'control', pass a fitted caller or use analyze_batch."""
    s = settings or Settings()
    if caller is None and s.call.method == "control":
        raise AnalysisError("Control-based thresholds need negative-control images. Use analyze_batch "
                            "with control_images set, or choose the 'auto' or 'fixed' method.")
    m = measure_image(image_path, s, segmenter)
    if caller is None:
        caller = make_caller(s.call.method, s.call.feature, s.call.percentile, s.call.cutoff)
        if hasattr(caller, "fit"):
            caller.fit(m.cells)
    return write_results(m, caller, s, out_root)


def analyze_batch(folder: str | Path, settings: Settings | None = None, out_root: str | Path = "results",
                  segmenter=segment_nuclei) -> Path:
    """Analyze every TIFF in a folder; one bad image does not stop the rest."""
    s = settings or Settings()
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise AnalysisError(f"No TIFF images found in '{folder}'.")
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    measured: dict[str, Measured] = {}
    rows: list[dict] = []
    for p in paths:
        try:
            measured[p.name] = measure_image(p, s, segmenter)
        except Exception as e:  # noqa: BLE001 - recorded per image
            rows.append({"image": p.stem, "status": "failed", "error": str(e) or traceback.format_exc(limit=1)})

    path = out_root / "batch_summary.csv"
    shared = None
    if s.call.method == "control":
        controls = [n for n in s.control_images if n in measured]
        if not controls:
            pd.DataFrame(rows).to_csv(path, index=False)
            if not s.control_images:
                raise AnalysisError("No control images listed; set control_images in the settings.")
            errors = {r["image"]: r.get("error", "") for r in rows}
            detail = "; ".join(f"{n}: {errors.get(Path(n).stem.removesuffix('.ome'), 'file not found')}"
                               for n in s.control_images)
            raise AnalysisError(f"None of the control images could be analyzed. {detail}")
        shared = ControlThreshold(s.call.feature, s.call.percentile).fit(
            pd.concat([measured[n].cells for n in controls], ignore_index=True))
    elif s.call.method == "fixed":
        shared = make_caller("fixed", s.call.feature, cutoff=s.call.cutoff)

    for name, m in measured.items():
        try:
            caller = shared
            if caller is None:
                caller = make_caller(s.call.method, s.call.feature, s.call.percentile, s.call.cutoff)
                caller.fit(m.cells)
            out = write_results(m, caller, s, out_root)
            summ = json.loads((out / "summary.json").read_text())
            summ["is_control"] = name in s.control_images
            summ["warnings"] = " | ".join(summ["warnings"])
            rows.append(summ)
        except Exception as e:  # noqa: BLE001
            rows.append({"image": m.name, "status": "failed", "error": str(e)})

    pd.DataFrame(rows).to_csv(path, index=False)
    return path
