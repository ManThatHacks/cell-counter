"""Local web app: upload images, set the threshold, flip cells, learn from reviews.

Run:  python -m ifseg.app  [--workspace PATH] [--port 8000]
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
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

from ..corrections import add_correction
from ..io import ImageLoadError, load_image
from ..learn import active_model, model_info, model_key, set_model_enabled, train
from ..pipeline import IMAGE_SUFFIXES, analyze
from ..review import final_calls, read_review, write_review
from ..settings import Settings

STATIC = Path(__file__).parent / "static"


def image_name(file: str) -> str:
    return Path(file).stem.removesuffix(".ome")


class Workspace:
    def __init__(self, root: Path):
        self.root = Path(root)
        for sub in ("images", "results", "models"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict] = {}
        self.q: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    # --- settings ---------------------------------------------------------------
    @property
    def settings_path(self) -> Path:
        return self.root / "settings.yaml"

    def settings(self) -> Settings:
        if self.settings_path.exists():
            return Settings.load(self.settings_path)
        s = Settings(dapi_channel=0, marker_channel=1)
        s.call.method = "auto"
        return s

    def app_state(self) -> dict:
        p = self.root / "app.json"
        return json.loads(p.read_text()) if p.exists() else {"strictness": 0.5}

    def save_app_state(self, **kw) -> None:
        st = self.app_state()
        st.update(kw)
        (self.root / "app.json").write_text(json.dumps(st))

    def key(self) -> str:
        s = self.settings()
        return f"{s.marker_channel}-{s.compartment}"

    # --- images -----------------------------------------------------------------
    def image_files(self) -> list[Path]:
        return sorted(p for p in (self.root / "images").iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)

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
        return Settings.load(r / "settings.yaml").hash() == self.settings().hash()

    # --- analysis queue ---------------------------------------------------------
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
                PYR.drop(name)
                analyze(self.file_for(name), self.settings(), self.root / "results")
                self.jobs[name] = {"status": "done"}
            except Exception as e:  # noqa: BLE001 - shown to the user
                self.jobs[name] = {"status": "failed", "error": str(e) or traceback.format_exc(limit=1)}

    # --- calls ------------------------------------------------------------------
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
        return {"n_cells": n, "n_positive": npos, "pct_positive": round(100 * npos / n, 1) if n else None,
                "positive_per_mm2": round(npos / area, 1) if area else None, "tissue_area_mm2": area,
                "n_corrected": int(c["corrected"].sum()), "source": c["source"].iloc[0] if n else None,
                "warnings": eng.get("warnings", [])}


WS = Workspace(Path(os.environ.get("IFSEG_WORKSPACE", "workspace")))
app = FastAPI(title="ifseg")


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


@app.get("/api/state")
def state():
    s = WS.settings()
    images = []
    for p in WS.image_files():
        name = image_name(p.name)
        job = WS.jobs.get(name, {})
        status = job.get("status") if job.get("status") in ("queued", "running", "failed") else None
        if status is None:
            status = "ready" if WS.is_current(name) else ("outdated" if (WS.results(name) / "summary.json").exists()
                                                          else "new")
        entry = {"name": name, "file": p.name, "status": status, "error": job.get("error")}
        if status in ("ready", "outdated"):
            entry["approved"] = bool(read_review(WS.results(name)).get("approved"))
            entry["summary"] = WS.summary(name)
        images.append(entry)
    return {"settings": {"dapi_channel": s.dapi_channel, "marker_channel": s.marker_channel,
                         "compartment": s.compartment},
            "images": images, "model": model_info(WS.root, WS.key()), "key": WS.key(),
            "strictness": WS.app_state()["strictness"]}


@app.get("/api/channels")
def channels():
    files = WS.image_files()
    if not files:
        return {"channels": []}
    with tifffile.TiffFile(files[0]) as t:
        from ..io import _ome_metadata, _imagej_metadata, _to_channels_first
        names, _ = _ome_metadata(t)
        if not names:
            names, _ = _imagej_metadata(t)
        n = _to_channels_first(np.zeros(t.series[0].shape, np.uint8), t.series[0].axes).shape[0]
        if not any(names) and t.pages[0].photometric.name == "RGB" and n == 3:
            names = ["Red", "Green", "Blue"]  # merged colour image: name channels by colour
    names = (names + [""] * n)[:n]
    return {"channels": [{"index": i, "name": nm or f"Channel {i + 1}"} for i, nm in enumerate(names)]}


class SettingsIn(BaseModel):
    dapi_channel: int | str
    marker_channel: int | str
    compartment: str


@app.put("/api/settings")
def put_settings(body: SettingsIn):
    s = WS.settings()
    s.dapi_channel, s.marker_channel, s.compartment = body.dapi_channel, body.marker_channel, body.compartment
    s.save(WS.settings_path)  # keeps the workspace's calling rule (method, feature, cutoff)
    return state()


@app.post("/api/upload")
async def upload(files: list[UploadFile] = File(...)):
    saved = []
    for f in files:
        if Path(f.filename).suffix.lower() not in IMAGE_SUFFIXES:
            raise HTTPException(400, f"'{f.filename}' is not a TIFF image.")
        dest = WS.root / "images" / Path(f.filename).name
        dest.write_bytes(await f.read())
        saved.append(image_name(dest.name))
    return {"saved": saved}


class Names(BaseModel):
    names: list[str] | None = None


@app.post("/api/analyze")
def analyze_images(body: Names):
    names = body.names or [image_name(p.name) for p in WS.image_files() if not WS.is_current(image_name(p.name))]
    for n in names:
        WS.enqueue(n)
    return {"queued": names}


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


@app.get("/api/images/{name}/view/{which}.png")
def view(name: str, which: str):
    if which not in ("dapi", "marker"):
        raise HTTPException(404)
    cache = WS.results(name) / f"view_{which}.png"
    if not cache.exists():
        s = Settings.load(WS.results(name) / "settings.yaml")
        try:
            img = load_image(WS.file_for(name), s.dapi_channel, s.marker_channel, s.pixel_size_um)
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
def labels_png(name: str):
    """Cell ids packed into RGB (id = R + 256 G + 65536 B) so the browser can look up clicks."""
    cache = WS.results(name) / "labels_rgb.png"
    if not cache.exists():
        lab = tifffile.imread(WS.results(name) / "labels.tif").astype(np.uint32)
        rgb = np.stack([lab & 255, (lab >> 8) & 255, (lab >> 16) & 255], -1).astype(np.uint8)
        cache.write_bytes(_png(rgb))
    return Response(cache.read_bytes(), media_type="image/png", headers={"Cache-Control": "no-cache"})


TILE = 512


class Pyramid:
    """8-bit display layers (marker, nuclei) at halving resolutions, kept for the two latest images."""

    def __init__(self, keep: int = 2):
        self.keep = keep
        self.items: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.lock = threading.Lock()

    def get(self, name: str) -> list[tuple[np.ndarray, np.ndarray]]:
        with self.lock:
            if name in self.items:
                self.items[name] = self.items.pop(name)  # most recent last
                return self.items[name]
        levels = self._build(name)
        with self.lock:
            self.items[name] = levels
            while len(self.items) > self.keep:
                self.items.pop(next(iter(self.items)))
        return levels

    def drop(self, name: str) -> None:
        with self.lock:
            self.items.pop(name, None)

    @staticmethod
    def _to8(ch: np.ndarray) -> np.ndarray:
        if ch.dtype == np.uint8:
            return np.ascontiguousarray(ch)  # 8-bit: show values as stored
        lo, hi = np.percentile(ch[::4, ::4], [0.5, 99.8])
        return (np.clip((ch.astype(np.float32) - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)

    def _build(self, name: str):
        import cv2

        from ..io import _imagej_metadata, _ome_metadata, _resolve, _to_channels_first
        s = Settings.load(WS.results(name) / "settings.yaml")
        with tifffile.TiffFile(WS.file_for(name)) as t:
            names, _ = _ome_metadata(t)
            if not names:
                names, _ = _imagej_metadata(t)
            data = _to_channels_first(t.series[0].asarray(), t.series[0].axes)
        n = data.shape[0]
        names = (names + [""] * n)[:n]
        m = self._to8(data[_resolve(s.marker_channel, names, n, "marker")])
        d = self._to8(data[_resolve(s.dapi_channel, names, n, "DAPI")])
        levels = [(m, d)]
        while max(levels[-1][0].shape) > TILE:
            pm, pd_ = levels[-1]
            size = (max(pm.shape[1] // 2, 1), max(pm.shape[0] // 2, 1))
            levels.append((cv2.resize(pm, size, interpolation=cv2.INTER_AREA),
                           cv2.resize(pd_, size, interpolation=cv2.INTER_AREA)))
        return levels


PYR = Pyramid()


@app.get("/api/images/{name}/tile/{z}/{tx}/{ty}.png")
def tile(name: str, z: int, tx: int, ty: int):
    """One 512-px tile: red = marker, blue = nuclei (8-bit), at zoom level z (each level halves)."""
    levels = PYR.get(name)
    if not 0 <= z < len(levels):
        raise HTTPException(404)
    m, d = levels[z]
    ys, xs = slice(ty * TILE, (ty + 1) * TILE), slice(tx * TILE, (tx + 1) * TILE)
    mt, dt = m[ys, xs], d[ys, xs]
    if mt.size == 0:
        raise HTTPException(404)
    rgb = np.stack([mt, np.zeros_like(mt), dt], -1)
    return Response(_png(rgb), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/images/{name}/contours.bin")
def contours_bin(name: str):
    """Smooth cell outlines for sharp drawing when zoomed in.

    Binary, little-endian: uint32 n | int32 ids[n] | uint32 start[n+1] | uint16 xy[2*start[n]]
    (points along each outline, in image pixels).
    """
    cache = WS.results(name) / "contours.bin"
    if not cache.exists():
        import cv2
        from scipy import ndimage as ndi

        lab = tifffile.imread(WS.results(name) / "labels.tif")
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


@app.get("/api/images/{name}/cells")
def cells(name: str):
    r = WS.results(name)
    c = WS.calls(name)
    eng = json.loads((r / "summary.json").read_text())
    s = Settings.load(r / "settings.yaml")
    with tifffile.TiffFile(r / "labels.tif") as t:
        lab_shape = t.pages[0].shape
    img_px = _pixel_size(name)
    rev = read_review(r)
    return {
        "name": name,
        "shape": list(lab_shape),
        "tile": TILE,
        "levels": _n_levels(lab_shape),
        "pixel_size_um": img_px,
        "cell_id": c["cell_id"].tolist(),
        "x": (c["x_um"] / (img_px or 1.0)).round(1).tolist(),
        "y": (c["y_um"] / (img_px or 1.0)).round(1).tolist(),
        "positive": c["positive"].tolist(),
        "base_positive": c["base_positive"].tolist(),
        "corrected": c["corrected"].tolist(),
        "score": c["score"].round(4).tolist(),
        "mean": c["mean"].round(2).fillna(-1e9).tolist(),
        "p90": c["p90"].round(2).fillna(-1e9).tolist(),
        "contrast_p90": (c["contrast_p90"] if "contrast_p90" in c else c["p90"] * 0).round(2).fillna(-1e9).tolist(),
        "source": c["source"].iloc[0] if len(c) else "engine",
        "auto": {"feature": eng["call_feature"], "cutoff": eng["cutoff"]},
        "threshold": rev.get("threshold"),
        "approved": bool(rev.get("approved")),
        "marker": str(s.marker_channel),
        "marker_color": _marker_color(name, s.marker_channel),
        "summary": WS.summary(name),
    }


def _n_levels(shape) -> int:
    """Number of zoom levels the Pyramid builds for an image of this shape."""
    h, w = shape[:2]
    n = 1
    while max(h, w) > TILE:
        h, w, n = max(h // 2, 1), max(w // 2, 1), n + 1
    return n


def _marker_color(name: str, marker_channel) -> str:
    """'red' when the marker is the red channel of a merged RGB file, so it looks like the original."""
    with tifffile.TiffFile(WS.file_for(name)) as t:
        if t.pages[0].photometric.name == "RGB" and str(marker_channel) in ("0", "Red"):
            return "red"
    return "green"


def _pixel_size(name: str) -> float | None:
    s = Settings.load(WS.results(name) / "settings.yaml")
    if s.pixel_size_um:
        return s.pixel_size_um
    from ..io import _imagej_metadata, _ome_metadata
    with tifffile.TiffFile(WS.file_for(name)) as t:
        _, px = _ome_metadata(t)
        if px is None:
            _, px = _imagej_metadata(t)
    return px


class ThresholdIn(BaseModel):
    feature: str
    cutoff: float | None


@app.post("/api/images/{name}/threshold")
def set_threshold(name: str, body: ThresholdIn):
    th = None if body.cutoff is None else {"feature": body.feature, "cutoff": body.cutoff}
    write_review(WS.results(name), threshold=th)
    return {"ok": True, "summary": WS.summary(name)}


class FlipIn(BaseModel):
    cell_id: int
    positive: bool | None  # None = back to the automatic/threshold call


@app.post("/api/images/{name}/flip")
def flip(name: str, body: FlipIn):
    action = "clear" if body.positive is None else ("set_positive" if body.positive else "set_negative")
    add_correction(WS.results(name), body.cell_id, action, user="app")
    return {"ok": True, "summary": WS.summary(name)}


class ApproveIn(BaseModel):
    approved: bool


@app.post("/api/images/{name}/approve")
def approve(name: str, body: ApproveIn):
    write_review(WS.results(name), approved=body.approved)
    return {"ok": True}


@app.post("/api/learn")
def learn():
    try:
        return train(WS.root, WS.key())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


class EnabledIn(BaseModel):
    enabled: bool


@app.post("/api/model/enabled")
def model_enabled(body: EnabledIn):
    set_model_enabled(WS.root, WS.key(), body.enabled)
    return state()


class StrictIn(BaseModel):
    value: float


@app.put("/api/model/strictness")
def strictness(body: StrictIn):
    WS.save_app_state(strictness=min(max(body.value, 0.01), 0.99))
    return {"ok": True}


@app.get("/api/export.csv")
def export_summary():
    rows = []
    for p in WS.image_files():
        name = image_name(p.name)
        if (WS.results(name) / "summary.json").exists():
            sm = WS.summary(name)
            rows.append({"image": name, "cells": sm["n_cells"], "positive": sm["n_positive"],
                         "percent_positive": sm["pct_positive"], "positive_per_mm2": sm["positive_per_mm2"],
                         "tissue_area_mm2": sm["tissue_area_mm2"], "cells_corrected": sm["n_corrected"],
                         "called_by": sm["source"], "reviewed": read_review(WS.results(name)).get("approved", False)})
    buf = io.StringIO()
    pd.DataFrame(rows).to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=results_summary.csv"})


@app.get("/api/images/{name}/cells.csv")
def export_cells(name: str):
    c = WS.calls(name)
    keep = ["cell_id", "x_um", "y_um", "area_um2", "mean", "median", "p90", "positive", "corrected", "source"]
    buf = io.StringIO()
    c[keep].to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f"attachment; filename={name}_cells.csv"})
