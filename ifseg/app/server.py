"""Local web app with two tools: fluorescence cell counting and brightfield organoid counting.

Each tool has its own workspace folder (images, results, models). Every API call names the
tool with ?ws=cells (default) or ?ws=organoids. The viewer, review, corrections, learning
and export are shared; what differs (settings, file types, analysis, display, measurements
for the slider) lives in the two Tool classes below.

Run:  python -m ifseg.app  [--workspace PATH] [--organoids PATH] [--port 8000]
"""
from __future__ import annotations

import io
import json
import os
import queue
import threading
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from ..corrections import add_correction
from ..io import ImageLoadError, load_image
from ..learn import active_model, model_info, model_key, set_model_enabled, train
from ..organoids.pipeline import IMAGE_SUFFIXES as ORGANOID_SUFFIXES
from ..organoids.edit import OPS as EDIT_OPS
from ..organoids.edit import EditError, edit_results, snapshot, undo_last
from ..organoids.pipeline import PLATES, OrganoidSettings, analyze_organoids, read_gray
from ..pipeline import IMAGE_SUFFIXES, analyze
from ..review import final_calls, read_review, write_review
from ..settings import Settings

STATIC = Path(__file__).parent / "static"
TILE = 512


def image_name(file: str) -> str:
    return Path(file).stem.removesuffix(".ome")


def _to8(ch: np.ndarray) -> np.ndarray:
    if ch.dtype == np.uint8:
        return np.ascontiguousarray(ch)  # 8-bit: show values as stored
    lo, hi = np.percentile(ch[::4, ::4], [0.5, 99.8])
    return (np.clip((ch.astype(np.float32) - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)


# ================================================================= tools
class CellsTool:
    """Fluorescence: nuclei + one marker, positive/negative calls."""
    kind = "cells"
    suffixes = IMAGE_SUFFIXES
    file_kind = "a multichannel TIFF"

    def default_settings(self) -> Settings:
        s = Settings(dapi_channel=0, marker_channel=1)
        s.call.method = "auto"
        return s

    def load_settings(self, path: Path) -> Settings:
        return Settings.load(path)

    def analyze(self, file: Path, s: Settings, out_root: Path) -> None:
        analyze(file, s, out_root)

    def key(self, s: Settings) -> str:
        return f"{s.marker_channel}-{s.compartment}"

    def layers(self, file: Path, s: Settings) -> tuple[np.ndarray, np.ndarray]:
        from ..io import _imagej_metadata, _ome_metadata, _resolve, _to_channels_first
        with tifffile.TiffFile(file) as t:
            names, _ = _ome_metadata(t)
            if not names:
                names, _ = _imagej_metadata(t)
            data = _to_channels_first(t.series[0].asarray(), t.series[0].axes)
        n = data.shape[0]
        names = (names + [""] * n)[:n]
        return (_to8(data[_resolve(s.marker_channel, names, n, "marker")]),
                _to8(data[_resolve(s.dapi_channel, names, n, "DAPI")]))

    @staticmethod
    def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.stack([a, np.zeros_like(a), b], -1)          # red = marker, blue = nuclei

    def display(self, file: Path, s: Settings) -> dict:
        with tifffile.TiffFile(file) as t:
            red = t.pages[0].photometric.name == "RGB" and str(s.marker_channel) in ("0", "Red")
        return {"mode": "fluorescence", "marker_color": "red" if red else "green"}

    def pixel_size(self, file: Path, s: Settings, eng: dict) -> float | None:
        if s.pixel_size_um:
            return s.pixel_size_um
        from ..io import _imagej_metadata, _ome_metadata
        with tifffile.TiffFile(file) as t:
            _, px = _ome_metadata(t)
            if px is None:
                _, px = _imagej_metadata(t)
        return px

    features = [("mean", "average brightness of the cell"), ("p90", "brightest spots in the cell"),
                ("contrast_p90", "how much the cell stands out from its surroundings")]
    words = {"object": "cell", "objects": "cells", "positive": "positive", "negative": "negative",
             "per_area": "positive / mm²", "slider": "Positive if brighter than",
             "auto": "Suggested automatically from the signal-free cells. Drag to adjust."}
    export_cols = ["cell_id", "x_um", "y_um", "area_um2", "mean", "median", "p90", "positive", "corrected", "source"]


class OrganoidTool:
    """Brightfield: one well per photo, organoids counted; 'negative' = rejected object."""
    kind = "organoids"
    suffixes = ORGANOID_SUFFIXES
    file_kind = "a photo (JPG, PNG, TIFF or BMP)"

    def default_settings(self) -> OrganoidSettings:
        return OrganoidSettings()

    def load_settings(self, path: Path) -> OrganoidSettings:
        return OrganoidSettings.load(path)

    def analyze(self, file: Path, s: OrganoidSettings, out_root: Path) -> None:
        analyze_organoids(file, s, out_root)

    def key(self, s: OrganoidSettings) -> str:
        return "organoids"

    def layers(self, file: Path, s: OrganoidSettings) -> tuple[np.ndarray, np.ndarray]:
        g = read_gray(file)
        return g, g

    @staticmethod
    def compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.stack([a, a, a], -1)                          # grey photo

    def display(self, file: Path, s: OrganoidSettings) -> dict:
        return {"mode": "gray"}

    def pixel_size(self, file: Path, s: OrganoidSettings, eng: dict) -> float | None:
        return eng.get("um_per_px")

    features = [("diameter", "organoid diameter"), ("rim_depth_gray", "how dark the rim is (contrast)")]
    words = {"object": "organoid", "objects": "objects", "positive": "counted", "negative": "not counted",
             "per_area": "organoids / mm² of well", "slider": "Count if larger than",
             "auto": "Every detected organoid is counted. Drag right to drop small specks."}
    export_cols = ["cell_id", "x_um", "y_um", "diameter", "area_um2", "circularity", "solidity", "aspect_ratio",
                   "rim_depth_gray", "positive", "corrected", "drawn", "source"]


# ================================================================= workspace
class Workspace:
    def __init__(self, root: Path, tool):
        self.root = Path(root)
        self.tool = tool
        for sub in ("images", "results", "models"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self.q: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    @property
    def settings_path(self) -> Path:
        return self.root / "settings.yaml"

    def settings(self):
        if self.settings_path.exists():
            return self.tool.load_settings(self.settings_path)
        return self.tool.default_settings()

    def result_settings(self, name: str):
        return self.tool.load_settings(self.results(name) / "settings.yaml")

    def app_state(self) -> dict:
        p = self.root / "app.json"
        st = json.loads(p.read_text()) if p.exists() else {}
        st.setdefault("strictness", 0.5)
        st.setdefault("use_gpu", True)
        return st

    def save_app_state(self, **kw) -> None:
        st = self.app_state()
        st.update(kw)
        (self.root / "app.json").write_text(json.dumps(st))

    def key(self) -> str:
        return self.tool.key(self.settings())

    def image_files(self) -> list[Path]:
        return sorted(p for p in (self.root / "images").iterdir() if p.suffix.lower() in self.tool.suffixes)

    def file_for(self, name: str) -> Path:
        for p in self.image_files():
            if image_name(p.name) == name:
                return p
        raise HTTPException(404, f"No image called {name}")

    def results(self, name: str) -> Path:
        return self.root / "results" / name

    def is_current(self, name: str) -> bool:
        r = self.results(name)
        if not (r / "summary.json").exists():
            return False
        return self.result_settings(name).hash() == self.settings().hash()

    def enqueue(self, name: str) -> None:
        if self.jobs.get(name, {}).get("status") in ("queued", "running"):
            return
        self.jobs[name] = {"status": "queued"}
        self.q.put(name)

    def _worker(self) -> None:
        while True:
            name = self.q.get()
            self.jobs[name] = {"status": "running"}
            try:
                for f in ("view_dapi.png", "view_marker.png", "labels_rgb.png", "contours.bin"):
                    (self.results(name) / f).unlink(missing_ok=True)
                PYR.drop((self.tool.kind, name))
                s = self.settings()
                if hasattr(s, "segmentation"):
                    s.segmentation.use_gpu = bool(self.app_state()["use_gpu"])
                self.tool.analyze(self.file_for(name), s, self.root / "results")
                self.jobs[name] = {"status": "done"}
            except Exception as e:  # noqa: BLE001 - shown to the user
                self.jobs[name] = {"status": "failed", "error": str(e) or traceback.format_exc(limit=1)}

    def model_for(self, name: str):
        if read_review(self.results(name)).get("approved"):
            return None  # an approved image keeps the user's own answer
        return active_model(self.root, model_key(self.results(name)))

    def calls(self, name: str) -> pd.DataFrame:
        return final_calls(self.results(name), self.model_for(name), self.app_state()["strictness"])

    def summary(self, name: str) -> dict:
        r = self.results(name)
        eng = json.loads((r / "summary.json").read_text())
        c = self.calls(name)
        n, npos = len(c), int(c["positive"].sum())
        area = eng.get("tissue_area_mm2")
        out = {"n_cells": n, "n_positive": npos, "pct_positive": round(100 * npos / n, 1) if n else None,
               "positive_per_mm2": round(npos / area, 1) if area else None, "tissue_area_mm2": area,
               "n_corrected": int(c["corrected"].sum()), "source": c["source"].iloc[0] if n else None,
               "warnings": eng.get("warnings", [])}
        if eng.get("well_visible_fraction"):
            out["per_whole_well"] = round(npos / eng["well_visible_fraction"], 1)
            out["well_visible_fraction"] = eng["well_visible_fraction"]
        return out


def _build_workspaces() -> dict[str, Workspace]:
    cells_root = Path(os.environ.get("IFSEG_WORKSPACE", "workspace"))
    org_root = Path(os.environ.get("IFSEG_ORGANOIDS", str(cells_root) + "_organoids"))
    return {"cells": Workspace(cells_root, CellsTool()), "organoids": Workspace(org_root, OrganoidTool())}


WSS = _build_workspaces()
WS = WSS["cells"]          # kept for older scripts and tests


def W(ws: str) -> Workspace:
    if ws not in WSS:
        raise HTTPException(404, f"Unknown tool '{ws}'")
    return WSS[ws]


app = FastAPI(title="Cell Counter")


@app.get("/")
def index():
    """The page, with a version tag on its script and stylesheet so browsers never run stale code."""
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for f in ("app.js", "style.css"):
        v = int((STATIC / f).stat().st_mtime)
        html = html.replace(f'/static/{f}"', f'/static/{f}?v={v}"')
    return Response(html, media_type="text/html", headers={"Cache-Control": "no-cache"})


class _RevalidatedStatic(StaticFiles):
    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"  # always check with the server before reusing
        return resp


app.mount("/static", _RevalidatedStatic(directory=STATIC), name="static")


def _gpu_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def _nvidia_card_without_gpu_build() -> bool:
    """An NVIDIA card is present but the installed PyTorch is the processor-only build."""
    import shutil
    try:
        import torch
        if torch.version.cuda:
            return False
    except Exception:  # noqa: BLE001
        return False
    return bool(shutil.which("nvidia-smi") or Path("C:/Windows/System32/nvidia-smi.exe").exists())


GPU = {"available": None}


@app.get("/api/state")
def state(ws: str = "cells"):
    w = W(ws)
    s = w.settings()
    images = []
    for p in w.image_files():
        name = image_name(p.name)
        job = w.jobs.get(name, {})
        status = job.get("status") if job.get("status") in ("queued", "running", "failed") else None
        if status is None:
            status = "ready" if w.is_current(name) else ("outdated" if (w.results(name) / "summary.json").exists()
                                                         else "new")
        entry = {"name": name, "file": p.name, "status": status, "error": job.get("error")}
        if status in ("ready", "outdated"):
            entry["approved"] = bool(read_review(w.results(name)).get("approved"))
            entry["summary"] = w.summary(name)
        images.append(entry)
    if GPU["available"] is None:
        GPU["available"] = _gpu_available()
        GPU["installable"] = not GPU["available"] and _nvidia_card_without_gpu_build()
    st = w.app_state()
    out = {"tool": w.tool.kind, "images": images, "model": model_info(w.root, w.key()), "key": w.key(),
           "strictness": st["strictness"], "words": w.tool.words, "accept": list(w.tool.suffixes),
           "gpu": {"available": GPU["available"], "installable": GPU.get("installable", False),
                   "use": bool(st["use_gpu"]) and GPU["available"]}}
    if isinstance(s, OrganoidSettings):
        out["settings"] = {"plate": s.plate, "well_diameter_mm": s.well_diameter_mm, "roi": s.roi}
        out["plates"] = PLATES
    else:
        out["settings"] = {"dapi_channel": s.dapi_channel, "marker_channel": s.marker_channel,
                           "compartment": s.compartment}
    return out


@app.get("/api/channels")
def channels(ws: str = "cells"):
    w = W(ws)
    files = w.image_files()
    if w.tool.kind != "cells" or not files:
        return {"channels": []}
    with tifffile.TiffFile(files[0]) as t:
        from ..io import _imagej_metadata, _ome_metadata, _to_channels_first
        names, _ = _ome_metadata(t)
        if not names:
            names, _ = _imagej_metadata(t)
        n = _to_channels_first(np.zeros(t.series[0].shape, np.uint8), t.series[0].axes).shape[0]
        if not any(names) and t.pages[0].photometric.name == "RGB" and n == 3:
            names = ["Red", "Green", "Blue"]  # merged colour image: name channels by colour
    names = (names + [""] * n)[:n]
    return {"channels": [{"index": i, "name": nm or f"Channel {i + 1}"} for i, nm in enumerate(names)]}


class SettingsIn(BaseModel):
    dapi_channel: int | str | None = None
    marker_channel: int | str | None = None
    compartment: str | None = None
    plate: str | None = None
    well_diameter_mm: float | None = None
    roi: str | None = None


@app.put("/api/settings")
def put_settings(body: SettingsIn, ws: str = "cells"):
    w = W(ws)
    s = w.settings()
    if isinstance(s, OrganoidSettings):
        s.plate = body.plate
        s.well_diameter_mm = body.well_diameter_mm if body.plate == "custom" else None
        if body.roi in ("auto", "well", "field"):
            s.roi = body.roi
    else:
        s.dapi_channel, s.marker_channel, s.compartment = body.dapi_channel, body.marker_channel, body.compartment
    s.save(w.settings_path)  # keeps the workspace's calling rule (method, feature, cutoff)
    return state(ws)


class GpuIn(BaseModel):
    use_gpu: bool


@app.put("/api/gpu")
def put_gpu(body: GpuIn):
    for w in WSS.values():
        w.save_app_state(use_gpu=body.use_gpu)
    return {"ok": True, "use_gpu": body.use_gpu}


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...), ws: str = "cells"):
    w = W(ws)
    saved = []
    for f in files:
        if Path(f.filename).suffix.lower() not in w.tool.suffixes:
            raise HTTPException(400, f"'{f.filename}' is not {w.tool.file_kind}.")
        dest = w.root / "images" / Path(f.filename).name
        dest.write_bytes(await f.read())
        saved.append(image_name(dest.name))
    return {"saved": saved}


class Names(BaseModel):
    names: list[str] | None = None


@app.post("/api/analyze")
def analyze_images(body: Names, ws: str = "cells"):
    w = W(ws)
    names = body.names or [image_name(p.name) for p in w.image_files() if not w.is_current(image_name(p.name))]
    for n in names:
        w.enqueue(n)
    return {"queued": names}


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


@app.get("/api/images/{name}/view/{which}.png")
def view(name: str, which: str, ws: str = "cells"):
    w = W(ws)
    if which not in ("dapi", "marker") or w.tool.kind != "cells":
        raise HTTPException(404)
    cache = w.results(name) / f"view_{which}.png"
    if not cache.exists():
        s = w.result_settings(name)
        try:
            img = load_image(w.file_for(name), s.dapi_channel, s.marker_channel, s.pixel_size_um)
        except ImageLoadError as e:
            raise HTTPException(400, str(e)) from e
        a = img.dapi if which == "dapi" else img.marker
        if img.marker_dtype_max == 255:
            lo, hi = 0.0, 255.0  # 8-bit: show values as stored, no stretch
        else:
            lo, hi = np.percentile(a, [0.5, 99.8])
        cache.write_bytes(_png((np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)))
    return Response(cache.read_bytes(), media_type="image/png", headers={"Cache-Control": "no-cache"})


@app.get("/api/images/{name}/labels.png")
def labels_png(name: str, ws: str = "cells"):
    """Cell ids packed into RGB (id = R + 256 G + 65536 B)."""
    w = W(ws)
    cache = w.results(name) / "labels_rgb.png"
    if not cache.exists():
        lab = tifffile.imread(w.results(name) / "labels.tif").astype(np.uint32)
        rgb = np.stack([lab & 255, (lab >> 8) & 255, (lab >> 16) & 255], -1).astype(np.uint8)
        cache.write_bytes(_png(rgb))
    return Response(cache.read_bytes(), media_type="image/png", headers={"Cache-Control": "no-cache"})


class Pyramid:
    """8-bit display layers at halving resolutions, kept for the two latest images."""

    def __init__(self, keep: int = 2):
        self.keep = keep
        self.items: dict[tuple, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.lock = threading.Lock()

    def get(self, w: Workspace, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
        key = (w.tool.kind, name)
        with self.lock:
            if key in self.items:
                self.items[key] = self.items.pop(key)  # most recent last
                return self.items[key]
        levels = self._build(w, name)
        with self.lock:
            self.items[key] = levels
            while len(self.items) > self.keep:
                self.items.pop(next(iter(self.items)))
        return levels

    def drop(self, key: tuple) -> None:
        with self.lock:
            self.items.pop(key, None)

    @staticmethod
    def _build(w: Workspace, name: str):
        import cv2
        a, b = w.tool.layers(w.file_for(name), w.result_settings(name))
        levels = [(a, b)]
        while max(levels[-1][0].shape) > TILE:
            pa, pb = levels[-1]
            size = (max(pa.shape[1] // 2, 1), max(pa.shape[0] // 2, 1))
            na = cv2.resize(pa, size, interpolation=cv2.INTER_AREA)
            nb = na if pb is pa else cv2.resize(pb, size, interpolation=cv2.INTER_AREA)
            levels.append((na, nb))
        return levels


PYR = Pyramid()


@app.get("/api/images/{name}/tile/{z}/{tx}/{ty}.png")
def tile(name: str, z: int, tx: int, ty: int, ws: str = "cells"):
    """One 512-px tile at zoom level z (each level halves). Cells: red = marker, blue = nuclei."""
    w = W(ws)
    levels = PYR.get(w, name)
    if not 0 <= z < len(levels):
        raise HTTPException(404)
    a, b = levels[z]
    ys, xs = slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE)
    at, bt = a[ys, xs], b[ys, xs]
    if at.size == 0:
        raise HTTPException(404)
    return Response(_png(w.tool.compose(at, bt)), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/images/{name}/contours.bin")
def contours_bin(name: str, ws: str = "cells"):
    """Smooth outlines for sharp drawing when zoomed in.

    Binary, little-endian: uint32 n | int32 ids[n] | uint32 start[n+1] | uint16 xy[2*start[n]]
    (points along each outline, in image pixels).
    """
    w = W(ws)
    cache = w.results(name) / "contours.bin"
    if not cache.exists():
        import cv2
        from scipy import ndimage as ndi

        lab = tifffile.imread(w.results(name) / "labels.tif")
        ids, starts, pts = [], [0], []
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            if sl is None:
                continue
            m = np.pad((lab[sl] == i).astype(np.uint8), 1)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 0.6, True).reshape(-1, 2)
            c = c + np.array([sl[1].start - 1, sl[0].start - 1])
            ids.append(i)
            pts.append(c.astype(np.uint16))
            starts.append(starts[-1] + len(c))
        xy = np.concatenate(pts) if pts else np.zeros((0, 2), np.uint16)
        blob = (np.array([len(ids)], "<u4").tobytes() + np.array(ids, "<i4").tobytes()
                + np.array(starts, "<u4").tobytes() + xy.astype("<u2").tobytes())
        cache.write_bytes(blob)
    return Response(cache.read_bytes(), media_type="application/octet-stream",
                    headers={"Cache-Control": "no-cache"})


def _n_levels(shape) -> int:
    """Number of zoom levels the Pyramid builds for an image of this shape."""
    h, w = shape[:2]
    n = 1
    while max(h, w) > TILE:
        h, w, n = max(h // 2, 1), max(w // 2, 1), n + 1
    return n


def _arr(c: pd.DataFrame, col: str) -> list:
    return (c[col] if col in c else pd.Series(0.0, index=c.index)).astype(float).round(2).fillna(-1e9).tolist()


@app.get("/api/images/{name}/cells")
def cells(name: str, ws: str = "cells"):
    w = W(ws)
    r = w.results(name)
    c = w.calls(name)
    eng = json.loads((r / "summary.json").read_text())
    s = w.result_settings(name)
    with tifffile.TiffFile(r / "labels.tif") as t:
        lab_shape = t.pages[0].shape
    px = w.tool.pixel_size(w.file_for(name), s, eng)
    rev = read_review(r)
    out = {
        "name": name, "tool": w.tool.kind,
        "shape": list(lab_shape), "tile": TILE, "levels": _n_levels(lab_shape),
        "pixel_size_um": px,
        "cell_id": c["cell_id"].tolist(),
        "x": (c["x_um"] / (px or 1.0)).round(1).tolist(),
        "y": (c["y_um"] / (px or 1.0)).round(1).tolist(),
        "positive": c["positive"].tolist(),
        "base_positive": c["base_positive"].tolist(),
        "corrected": c["corrected"].tolist(),
        "drawn": (c["drawn"].fillna(False).astype(bool) if "drawn" in c else pd.Series(False, index=c.index)).tolist(),
        "score": c["score"].round(4).tolist(),
        "features": [{"key": k, "label": lbl} for k, lbl in w.tool.features],
        "source": c["source"].iloc[0] if len(c) else "engine",
        "auto": {"feature": eng["call_feature"], "cutoff": eng["cutoff"]},
        "threshold": rev.get("threshold"),
        "approved": bool(rev.get("approved")),
        "words": w.tool.words,
        "summary": w.summary(name),
        **w.tool.display(w.file_for(name), s),
    }
    for k, _ in w.tool.features:
        out[k] = _arr(c, k)
    if w.tool.kind == "organoids":
        out["diameter_unit"] = "µm" if eng.get("um_per_px") else "px"
        out["well"] = eng.get("well")
    return out


class ThresholdIn(BaseModel):
    feature: str
    cutoff: float | None


@app.post("/api/images/{name}/threshold")
def set_threshold(name: str, body: ThresholdIn, ws: str = "cells"):
    w = W(ws)
    th = None if body.cutoff is None else {"feature": body.feature, "cutoff": body.cutoff}
    write_review(w.results(name), threshold=th)
    return {"ok": True, "summary": w.summary(name)}


class FlipIn(BaseModel):
    cell_id: int
    positive: bool | None  # None = back to the automatic/threshold call


@app.post("/api/images/{name}/flip")
def flip(name: str, body: FlipIn, ws: str = "cells"):
    w = W(ws)
    action = "clear" if body.positive is None else ("set_positive" if body.positive else "set_negative")
    add_correction(w.results(name), body.cell_id, action, user="app")
    return {"ok": True, "summary": w.summary(name)}


class EditIn(BaseModel):
    op: str                                   # add | redraw | split | join | erase
    points: list[list[float]] | None = None   # image pixels: an outline (add, redraw) or a line (split, join)
    width: float = 3.0                        # line thickness in image pixels (split, join)
    cell_id: int | None = None                # erase


def _drop_derived(w, name: str) -> None:
    for f in ("contours.bin", "labels_rgb.png"):
        (w.results(name) / f).unlink(missing_ok=True)


@app.post("/api/images/{name}/edit")
def edit(name: str, body: EditIn, ws: str = "cells"):
    """Change outlines by hand (organoids). Erase hides an object and keeps it as a 'not an organoid' example."""
    w = W(ws)
    if w.tool.kind != "organoids":
        raise HTTPException(400, "Drawing outlines is available for organoids for now.")
    r = w.results(name)
    if body.op == "erase":
        if body.cell_id is None:
            raise HTTPException(400, "Erase needs an object.")
        snapshot(r)
        add_correction(r, body.cell_id, "remove", user="app")
    elif body.op in EDIT_OPS:
        eng = json.loads((r / "summary.json").read_text())
        try:
            edit_results(r, read_gray(w.file_for(name)), body.model_dump(), eng.get("um_per_px"))
        except EditError as e:
            raise HTTPException(400, str(e)) from e
    else:
        raise HTTPException(400, f"Unknown edit '{body.op}'.")
    _drop_derived(w, name)
    return {"ok": True, "summary": w.summary(name)}


@app.post("/api/images/{name}/edit/undo")
def edit_undo(name: str, ws: str = "cells"):
    w = W(ws)
    if not undo_last(w.results(name)):
        raise HTTPException(400, "Nothing to undo.")
    _drop_derived(w, name)
    return {"ok": True, "summary": w.summary(name)}


class ApproveIn(BaseModel):
    approved: bool


@app.post("/api/images/{name}/approve")
def approve(name: str, body: ApproveIn, ws: str = "cells"):
    write_review(W(ws).results(name), approved=body.approved)
    return {"ok": True}


@app.post("/api/learn")
def learn(ws: str = "cells"):
    w = W(ws)
    try:
        return train(w.root, w.key())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


class EnabledIn(BaseModel):
    enabled: bool


@app.post("/api/model/enabled")
def model_enabled(body: EnabledIn, ws: str = "cells"):
    w = W(ws)
    set_model_enabled(w.root, w.key(), body.enabled)
    return state(ws)


class StrictIn(BaseModel):
    value: float


@app.put("/api/model/strictness")
def strictness(body: StrictIn, ws: str = "cells"):
    W(ws).save_app_state(strictness=min(max(body.value, 0.01), 0.99))
    return {"ok": True}


@app.get("/api/export.csv")
def export_summary(ws: str = "cells"):
    w = W(ws)
    rows = []
    for p in w.image_files():
        name = image_name(p.name)
        if not (w.results(name) / "summary.json").exists():
            continue
        sm = w.summary(name)
        reviewed = read_review(w.results(name)).get("approved", False)
        if w.tool.kind == "organoids":
            eng = json.loads((w.results(name) / "summary.json").read_text())
            rows.append({"image": name, "organoids_counted": sm["n_positive"], "objects_detected": sm["n_cells"],
                         "organoids_per_mm2_of_well": sm["positive_per_mm2"],
                         "estimated_organoids_per_whole_well": sm.get("per_whole_well"),
                         "well_area_analysed_mm2": sm["tissue_area_mm2"],
                         "well_visible_fraction": sm.get("well_visible_fraction"),
                         "um_per_px": eng.get("um_per_px"), "objects_corrected": sm["n_corrected"],
                         "called_by": sm["source"], "reviewed": reviewed})
        else:
            rows.append({"image": name, "cells": sm["n_cells"], "positive": sm["n_positive"],
                         "percent_positive": sm["pct_positive"], "positive_per_mm2": sm["positive_per_mm2"],
                         "tissue_area_mm2": sm["tissue_area_mm2"], "cells_corrected": sm["n_corrected"],
                         "called_by": sm["source"], "reviewed": reviewed})
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    fname = "organoid_summary.csv" if w.tool.kind == "organoids" else "results_summary.csv"
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={fname}"})


@app.get("/api/images/{name}/cells.csv")
def export_cells(name: str, ws: str = "cells"):
    w = W(ws)
    c = w.calls(name)
    keep = [k for k in w.tool.export_cols if k in c]
    buf = io.StringIO()
    c[keep].to_csv(buf, index=False)
    suffix = "organoids" if w.tool.kind == "organoids" else "cells"
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={name}_{suffix}.csv"})
