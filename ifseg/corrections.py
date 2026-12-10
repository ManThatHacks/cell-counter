"""Read and apply user corrections that sit beside the engine output."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

ACTIONS = {"set_positive", "set_negative", "remove", "clear"}  # clear = undo any override


def labels_hash(labels: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(labels, dtype=np.int32).tobytes()).hexdigest()[:16]


def read_corrections(results_dir: str | Path) -> list[dict]:
    path = Path(results_dir) / "corrections.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def add_correction(results_dir: str | Path, cell_id: int, action: str, user: str = "") -> dict:
    if action not in ACTIONS:
        raise ValueError(f"Unknown action '{action}'; use one of {sorted(ACTIONS)}.")
    results_dir = Path(results_dir)
    labels = tifffile.imread(results_dir / "labels.tif")
    entry = {"cell_id": int(cell_id), "action": action, "user": user,
             "timestamp": datetime.now(timezone.utc).isoformat(), "labels_version": labels_hash(labels)}
    with open(results_dir / "corrections.jsonl", "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def apply_corrections(results_dir: str | Path, keep_removed: bool = False) -> pd.DataFrame:
    """Engine calls with corrections on top (latest entry per cell wins).

    Adds `corrected` (bool) and `engine_positive` columns. Removed (erased) cells are dropped,
    or with keep_removed kept as corrected negatives with `removed` = True (learning uses them).
    Objects the user drew (`drawn`) count as corrected positives unless a later click says no.
    Corrections made against older outlines are ignored here; run `remap_corrections`
    first after a rerun.
    """
    results_dir = Path(results_dir)
    cells = pd.read_parquet(results_dir / "cells.parquet").set_index("cell_id")
    cells["engine_positive"] = cells["positive"]
    cells["corrected"] = False
    cells["removed"] = False
    if "drawn" in cells:
        drawn = cells["drawn"].fillna(False).astype(bool)
        cells.loc[drawn, "positive"] = True
        cells.loc[drawn, "corrected"] = True
    current = labels_hash(tifffile.imread(results_dir / "labels.tif"))
    latest: dict[int, str] = {}
    for c in read_corrections(results_dir):
        if c.get("labels_version") == current and c.get("status") != "unmatched":
            latest[int(c["cell_id"])] = c["action"]
    removed = [cid for cid, a in latest.items() if a == "remove"]
    for cid, a in latest.items():
        if cid in cells.index and a in ("set_positive", "set_negative"):
            cells.loc[cid, "positive"] = a == "set_positive"
            cells.loc[cid, "corrected"] = True
    removed = [c for c in removed if c in cells.index]
    if keep_removed:
        cells.loc[removed, ["positive", "corrected", "removed"]] = [False, True, True]
    else:
        cells = cells.drop(index=removed)
    return cells.reset_index()


def remap_corrections(old_labels: np.ndarray, new_labels: np.ndarray, corrections: list[dict],
                      min_iou: float = 0.5) -> list[dict]:
    """Move corrections to the new cell that overlaps the old one with IoU >= min_iou.

    Unmatched corrections are kept with status 'unmatched' so nobody loses work.
    """
    old_v, new_v = labels_hash(old_labels), labels_hash(new_labels)
    out = []
    for c in corrections:
        c = dict(c)
        if c.get("labels_version") != old_v:
            out.append(c)
            continue
        old_mask = old_labels == c["cell_id"]
        hits, counts = np.unique(new_labels[old_mask], return_counts=True)
        best_id, best_iou = None, 0.0
        for nid, inter in zip(hits, counts):
            if nid == 0:
                continue
            union = old_mask.sum() + (new_labels == nid).sum() - inter
            iou = inter / union
            if iou > best_iou:
                best_id, best_iou = int(nid), iou
        if best_id is not None and best_iou >= min_iou:
            c.update(cell_id=best_id, labels_version=new_v, remapped_from=c["cell_id"])
            c.pop("status", None)
        else:
            c["status"] = "unmatched"
        out.append(c)
    return out
