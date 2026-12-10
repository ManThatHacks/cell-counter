"""Hand edits of organoid outlines: draw, redraw, split, join.

Every edit is kept as geometry (points in the photo's own pixels), never as object ids, so the
same edit can be replayed onto a fresh detection after the image is re-analysed (for example
after the plate type changes). Erasing is not an outline edit: it is a "remove" correction, so
the erased object stays in the table as a "not an organoid" example for learning.
"""
from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

from ..corrections import labels_hash, read_corrections
from .quant import AREA_MIN, measure

OPS = ("add", "redraw", "split", "join")
UNDO_KEEP = 30
_FILES = ("labels.tif", "cells.parquet", "corrections.jsonl", "edits.jsonl")


class EditError(ValueError):
    """An edit that cannot be applied; the message is shown to the user."""


def _poly_mask(shape, pts: np.ndarray) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.floor(pts).astype(np.int32)], 1)
    return m.astype(bool)


def _line_mask(shape, pts: np.ndarray, width: float) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.polylines(m, [np.floor(pts).astype(np.int32)], False, 1, thickness=max(1, int(round(width))))
    return m.astype(bool)


def _touched(lab: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ids, cnt = np.unique(lab[mask], return_counts=True)
    keep = ids > 0
    return ids[keep], cnt[keep]


def apply_edit(lab: np.ndarray, edit: dict) -> tuple[np.ndarray, set[int], set[int]]:
    """Apply one edit. Returns (new labels, ids created or reshaped, ids that no longer exist)."""
    op = edit["op"]
    pts = np.asarray(edit.get("points") or [], float).reshape(-1, 2)
    lab = lab.copy()
    shape = lab.shape

    if op in ("add", "redraw"):
        if len(pts) < 3:
            raise EditError("Draw a closed outline: press, trace all the way round, then release.")
        P = _poly_mask(shape, pts)
        if op == "add":
            m = P & (lab == 0)
            if m.sum() < AREA_MIN:
                raise EditError("That outline is too small, or it sits on organoids that are already outlined. "
                                "To correct an existing outline, use Redraw.")
            new = int(lab.max()) + 1
            lab[m] = new
            return lab, {new}, set()
        ids, cnt = _touched(lab, P)
        if not len(ids):
            raise EditError("Redraw replaces an existing outline: trace over an outlined organoid. "
                            "To add a missed one, use Draw.")
        t = int(ids[np.argmax(cnt)])
        lab[lab == t] = 0
        m = P & (lab == 0)
        if m.sum() < AREA_MIN:
            raise EditError("The new outline is too small.")
        lab[m] = t
        return lab, {t}, set()

    if op in ("split", "join"):
        if len(pts) < 2:
            raise EditError("Draw a line: press, drag, then release.")
        L = _line_mask(shape, pts, float(edit.get("width", 3)))
        ids, cnt = _touched(lab, L)
        if op == "split":
            if not len(ids):
                raise EditError("Draw the line across the organoid you want to split.")
            t = int(ids[np.argmax(cnt)])
            sl = ndi.find_objects((lab == t).astype(np.int32))[0]
            sub, obj = lab[sl], lab[sl] == t
            cc, n = ndi.label(obj & ~L[sl])
            sizes = ndi.sum(np.ones_like(cc), cc, np.arange(1, n + 1)) if n else np.zeros(0)
            parts = [k + 1 for k in np.argsort(-sizes) if sizes[k] >= AREA_MIN]
            if len(parts) < 2:
                raise EditError("Draw the line all the way across the organoid, from one edge to the other.")
            new_ids = [t] + list(range(int(lab.max()) + 1, int(lab.max()) + len(parts)))
            pieces = np.zeros_like(sub)
            for nid, comp in zip(new_ids, parts):
                pieces[cc == comp] = nid
            # the cut line and any crumbs go to the nearest piece, so no area is lost
            near = ndi.distance_transform_edt(pieces == 0, return_distances=False, return_indices=True)
            sub[obj] = pieces[tuple(near)][obj]
            return lab, set(new_ids), set()
        if len(ids) < 2:
            raise EditError("Draw a line that touches every organoid you want to join (at least two).")
        u = np.isin(lab, ids)
        ys, xs = np.nonzero(u)
        hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
        H = np.zeros(shape, np.uint8)
        cv2.fillPoly(H, [hull], 1)
        t = int(ids.min())
        fill = H.astype(bool) & ((lab == 0) | u)
        lab[u] = 0
        lab[fill] = t
        return lab, {t}, {int(i) for i in ids} - {t}

    raise EditError(f"Unknown edit '{op}'.")


def rim_for(gs: np.ndarray, lab: np.ndarray, i: int) -> tuple[float, float]:
    """Rim darkness of one object, with the detector's formula (dark ring vs background around it)."""
    from .quant import _CA, _SA

    ys, xs = np.nonzero(lab == i)
    x0, y0, r = xs.mean(), ys.mean(), max(2.0, np.sqrt(len(xs) / np.pi))
    H, W = gs.shape

    def sample(X, Y):
        return cv2.remap(gs, np.clip(X, 0, W - 1).astype(np.float32), np.clip(Y, 0, H - 1).astype(np.float32),
                         cv2.INTER_LINEAR).reshape(X.shape)

    rr = np.linspace(0.60 * r, 1.45 * r, max(12, int(0.9 * r)))
    prof = sample(x0 + np.outer(_CA, rr), y0 + np.outer(_SA, rr))
    rb = np.linspace(1.5 * r, 2.0 * r, 8)
    bg = np.median(sample(x0 + np.outer(_CA, rb), y0 + np.outer(_SA, rb)), axis=1)
    d = bg - prof.min(axis=1)
    return float(np.median(d)), float((d > 4).mean())


def finish_rows(table: pd.DataFrame, unit: float) -> pd.DataFrame:
    """Columns the app reads, from a `measure` table (shared by analysis and edits)."""
    cells = table.rename(columns={"id": "cell_id"})
    cells["x_um"] = cells["centroid_x"] * unit
    cells["y_um"] = cells["centroid_y"] * unit
    cells["area_um2"] = cells["area_px2"] * unit ** 2
    cells["diameter"] = cells["eq_diameter_px"] * unit       # µm when calibrated, else pixels
    cells["positive"] = True
    cells["score"] = 1.0
    return cells


def update_rows(cells: pd.DataFrame, lab: np.ndarray, gs: np.ndarray, changed: set[int], gone: set[int],
                um_per_px: float | None) -> pd.DataFrame:
    """Re-measure the objects an edit touched; everything else keeps its row."""
    cells = cells.copy()
    if "drawn" not in cells:
        cells["drawn"] = False
    cells = cells[~cells["cell_id"].isin(changed | gone)]
    present = [i for i in changed if (lab == i).any()]
    if present:
        only = np.where(np.isin(lab, present), lab, 0)
        t = measure(only, None, um_per_px)
        rims = [rim_for(gs, lab, int(i)) for i in t["id"]]
        t["rim_depth_gray"] = [round(a, 1) for a, _ in rims]
        t["rim_coverage"] = [round(b, 2) for _, b in rims]
        new = finish_rows(t, um_per_px or 1.0)
        new["drawn"] = True
        cells = pd.concat([cells, new[[c for c in new.columns if c in cells.columns or c == "drawn"]]],
                          ignore_index=True)
    cells["drawn"] = cells["drawn"].fillna(False).astype(bool)
    return cells.sort_values("cell_id").reset_index(drop=True)


def smoothed(gray: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.5)


def read_edits(results_dir: Path) -> list[dict]:
    p = Path(results_dir) / "edits.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def _carry_corrections(results_dir: Path, old_v: str, new_v: str, affected: set[int]) -> None:
    """Clicks on objects the edit did not touch stay valid under the new outlines."""
    out = []
    for c in read_corrections(results_dir):
        if c.get("labels_version") == old_v and int(c["cell_id"]) not in affected:
            c = dict(c, labels_version=new_v)
        out.append(c)
    if out:
        (results_dir / "corrections.jsonl").write_text("".join(json.dumps(c) + "\n" for c in out))


def snapshot(results_dir: Path) -> None:
    """Save the files an edit changes, for undo."""
    d = results_dir / "_undo" / f"{time.time_ns()}"
    d.mkdir(parents=True)
    for f in _FILES:
        if (results_dir / f).exists():
            shutil.copy2(results_dir / f, d / f)
    old = sorted((results_dir / "_undo").iterdir())
    for x in old[:-UNDO_KEEP]:
        shutil.rmtree(x, ignore_errors=True)


def undo_last(results_dir: Path) -> bool:
    u = results_dir / "_undo"
    snaps = sorted(u.iterdir()) if u.exists() else []
    if not snaps:
        return False
    last = snaps[-1]
    for f in _FILES:
        if (last / f).exists():
            shutil.copy2(last / f, results_dir / f)
        else:
            (results_dir / f).unlink(missing_ok=True)
    shutil.rmtree(last)
    return True


def edit_results(results_dir: Path, gray: np.ndarray, edit: dict, um_per_px: float | None) -> dict:
    """Apply an outline edit to saved results and log it for replay. Returns what changed."""
    results_dir = Path(results_dir)
    lab = tifffile.imread(results_dir / "labels.tif").astype(np.int32)
    new, changed, gone = apply_edit(lab, edit)          # raises EditError before anything is written
    snapshot(results_dir)
    cells = update_rows(pd.read_parquet(results_dir / "cells.parquet"), new, smoothed(gray), changed, gone, um_per_px)
    _carry_corrections(results_dir, labels_hash(lab), labels_hash(new), changed | gone)
    tifffile.imwrite(results_dir / "labels.tif", new, compression="zlib")
    cells.to_parquet(results_dir / "cells.parquet", index=False)
    entry = {"op": edit["op"], "points": np.round(np.asarray(edit["points"], float), 1).tolist(),
             "width": float(edit.get("width", 3)), "timestamp": datetime.now(timezone.utc).isoformat()}
    with open(results_dir / "edits.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    return {"changed": sorted(changed), "gone": sorted(gone)}


def replay(lab: np.ndarray, edits: list[dict]) -> tuple[np.ndarray, set[int], set[int], int]:
    """Re-apply logged edits to a fresh detection. Returns labels, drawn ids, removed ids, edits that no longer fit."""
    drawn: set[int] = set()
    removed: set[int] = set()
    lost = 0
    for e in edits:
        try:
            lab, ch, gone = apply_edit(lab, e)
        except EditError:
            lost += 1
            continue
        drawn = (drawn | ch) - gone
        removed |= gone | ch
    return lab, drawn, removed, lost
