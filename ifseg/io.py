"""Load multichannel TIFF / OME-TIFF images and pick DAPI + marker channels."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile

from .settings import Channel


class ImageLoadError(ValueError):
    """Raised with a message a bench user can act on."""


@dataclass
class LoadedImage:
    dapi: np.ndarray
    marker: np.ndarray
    pixel_size_um: float | None
    channel_names: list[str]
    name: str
    marker_dtype_max: float
    warnings: list[str]


def _ome_metadata(tif: tifffile.TiffFile) -> tuple[list[str], float | None]:
    xml = tif.ome_metadata
    if not xml:
        return [], None
    root = ET.fromstring(xml)
    ns = {"ome": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {}
    pixels = root.find(".//ome:Pixels", ns) if ns else root.find(".//Pixels")
    if pixels is None:
        return [], None
    names = [c.get("Name") or "" for c in pixels.findall("ome:Channel" if ns else "Channel", ns)]
    size = pixels.get("PhysicalSizeX")
    unit = pixels.get("PhysicalSizeXUnit", "µm")
    px = float(size) if size else None
    if px is not None and unit in ("nm",):
        px /= 1000.0
    elif px is not None and unit in ("mm",):
        px *= 1000.0
    return names, px


def _imagej_metadata(tif: tifffile.TiffFile) -> tuple[list[str], float | None]:
    names: list[str] = []
    ij = tif.imagej_metadata or {}
    labels = ij.get("Labels")
    if isinstance(labels, (list, tuple)):
        names = [str(x) for x in labels]
    px = None
    page = tif.pages[0]
    tag = page.tags.get("XResolution")
    if tag is not None:
        num, den = tag.value
        if num:
            res = num / den  # pixels per unit
            unit = ij.get("unit", "")
            if unit in ("micron", "um", "µm", "\\u00B5m"):
                px = 1.0 / res
    return names, px


def _to_channels_first(arr: np.ndarray, axes: str) -> np.ndarray:
    """Reduce to (C, Y, X), max-projecting Z and taking the first T."""
    axes = axes.upper()
    for ax in ("T",):
        if ax in axes:
            arr = np.take(arr, 0, axis=axes.index(ax))
            axes = axes.replace(ax, "")
    if "Z" in axes:
        arr = arr.max(axis=axes.index("Z"))
        axes = axes.replace("Z", "")
    if "S" in axes and "C" not in axes:
        axes = axes.replace("S", "C")
    if "C" not in axes:
        raise ImageLoadError(
            "This file has only one channel. The engine needs DAPI plus a marker "
            "in the same multichannel TIFF."
        )
    keep = [axes.index(a) for a in ("C", "Y", "X")]
    drop = [i for i in range(arr.ndim) if i not in keep]
    for i in sorted(drop, reverse=True):
        arr = np.take(arr, 0, axis=i)
        keep = [k - 1 if k > i else k for k in keep]
    return np.moveaxis(arr, keep, [0, 1, 2])


def _resolve(channel: Channel, names: list[str], n: int, role: str) -> int:
    if isinstance(channel, int) or (isinstance(channel, str) and channel.isdigit()):
        idx = int(channel)
        if not 0 <= idx < n:
            raise ImageLoadError(f"{role} channel {idx} does not exist; this file has {n} channels (0–{n - 1}).")
        return idx
    want = channel.strip().lower()
    for i, nm in enumerate(names):
        if nm.strip().lower() == want:
            return i
    shown = ", ".join(f"{i}: {nm or '(unnamed)'}" for i, nm in enumerate(names)) or f"{n} unnamed channels"
    raise ImageLoadError(f"No channel called '{channel}' for {role}. This file has: {shown}.")


def load_image(path: str | Path, dapi_channel: Channel, marker_channel: Channel,
               pixel_size_um: float | None = None) -> LoadedImage:
    path = Path(path)
    try:
        with tifffile.TiffFile(path) as tif:
            n_series = len(tif.series)
            series = tif.series[0]
            arr = series.asarray()
            axes = series.axes
            names, px = _ome_metadata(tif)
            if not names and px is None:
                names, px = _imagej_metadata(tif)
    except (tifffile.TiffFileError, OSError) as e:
        raise ImageLoadError(f"Could not read '{path.name}' as a TIFF image: {e}") from e

    data = _to_channels_first(arr, axes)
    n = data.shape[0]
    if len(names) != n:
        names = (names + [""] * n)[:n]
    d = _resolve(dapi_channel, names, n, "DAPI")
    m = _resolve(marker_channel, names, n, "marker")
    if d == m:
        raise ImageLoadError("DAPI and marker point to the same channel.")
    dtype_max = float(np.iinfo(data.dtype).max) if np.issubdtype(data.dtype, np.integer) else float(data[m].max())
    return LoadedImage(
        dapi=data[d].astype(np.float32),
        marker=data[m].astype(np.float32),
        pixel_size_um=pixel_size_um if pixel_size_um is not None else px,
        channel_names=names,
        name=path.stem.removesuffix(".ome"),
        marker_dtype_max=dtype_max,
        warnings=[f"This file holds {n_series} separate images (fields/positions); only the first was "
                  "analyzed. Export each field as its own file."] if n_series > 1 else [],
    )
