"""The user's review of one image: chosen threshold, approval, and final calls.

Stored as review.json beside the engine output; engine files are never changed.
Final call for a cell = learned model (if active) or the user's threshold (if set)
or the engine's call, then the user's corrections on top.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .corrections import apply_corrections


def read_review(results_dir: str | Path) -> dict:
    p = Path(results_dir) / "review.json"
    return json.loads(p.read_text()) if p.exists() else {"approved": False, "threshold": None}


def write_review(results_dir: str | Path, **changes) -> dict:
    rev = read_review(results_dir)
    rev.update(changes)
    rev["updated"] = datetime.now(timezone.utc).isoformat()
    (Path(results_dir) / "review.json").write_text(json.dumps(rev, indent=2))
    return rev


def base_calls(cells: pd.DataFrame, review: dict, model=None, strictness: float = 0.5) -> pd.DataFrame:
    """Calls before corrections, with the source that made them."""
    out = pd.DataFrame(index=cells.index)
    if model is not None:
        score = model.predict_proba(cells)
        out["positive"] = score >= strictness
        out["score"] = score
        out["source"] = "model"
        return out
    th = review.get("threshold")
    if th:
        x = cells[th["feature"]].to_numpy(dtype=float)
        out["positive"] = np.nan_to_num(x, nan=-np.inf) >= th["cutoff"]
        out["score"] = cells["score"]
        out["source"] = "threshold"
        return out
    out["positive"] = cells["positive"].astype(bool)
    out["score"] = cells["score"]
    out["source"] = "engine"
    return out


def final_calls(results_dir: str | Path, model=None, strictness: float = 0.5,
                keep_removed: bool = False) -> pd.DataFrame:
    """Per-cell table with `positive` = the final answer and `corrected` flags."""
    results_dir = Path(results_dir)
    cells = apply_corrections(results_dir, keep_removed).set_index("cell_id")
    review = read_review(results_dir)
    base = base_calls(cells, review, model, strictness)
    corrected = cells["corrected"].astype(bool)
    cells["base_positive"] = base["positive"]
    cells["score"] = base["score"]
    cells["source"] = base["source"]
    cells["positive"] = np.where(corrected, cells["positive"], base["positive"]).astype(bool)
    return cells.reset_index()
