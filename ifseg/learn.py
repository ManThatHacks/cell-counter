"""Learn positive/negative calls from reviewed images.

Training data: every cell of every approved image, labelled with the user's final
answer (their threshold plus their flips). Flipped cells weigh more, because they
mark exactly where a threshold goes wrong.

Features are rescaled per image against that image's signal-free peak, so a
brighter or dimmer exposure does not shift what the model has learned.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from .call import negative_peak
from .review import final_calls, read_review

INTENSITY = ["mean", "median", "p90", "p99"]
CORRECTION_WEIGHT = 5.0
MIN_PER_CLASS = 20
MIN_PER_CLASS_ORGANOIDS = 5     # a well holds tens of organoids, not thousands of cells


def model_key(results_dir: str | Path) -> str:
    """Models are kept per marker and compartment, e.g. 'Ki67-nucleus'; organoids share one."""
    results_dir = Path(results_dir)
    s = yaml.safe_load((results_dir / "settings.yaml").read_text())
    if s.get("kind") == "organoid":
        return "organoids"
    return f"{s['marker_channel']}-{s['compartment']}"


def organoid_features(objs: pd.DataFrame) -> pd.DataFrame:
    """Shape and rim measures that tell a real organoid from a speck or a smudge.

    Size is taken relative to the photo's median organoid, so it does not depend on
    the photo's resolution or calibration.
    """
    f = pd.DataFrame(index=objs.index)
    d = objs["eq_diameter_px"].astype(float)
    f["log_rel_size"] = np.log(d / max(float(np.nanmedian(d)), 1e-6))
    for c in ("circularity", "solidity", "aspect_ratio", "rim_depth_gray", "rim_coverage"):
        f[c] = objs[c].astype(float) if c in objs else 0.0
    f["rim_rel"] = f["rim_depth_gray"] / max(float(np.nanmedian(f["rim_depth_gray"])), 1e-6)
    # real size when the plate is known (a reviewer's rule is often "smaller than X µm");
    # left blank for uncalibrated photos, which the model handles natively
    f["log_diam_um"] = np.log(objs["eq_diameter_um"].astype(float)) if "eq_diameter_um" in objs else np.nan
    return f.astype(float)


def image_features(cells: pd.DataFrame) -> pd.DataFrame:
    """Exposure-independent features for every cell of one image."""
    if "rim_depth_gray" in cells and "mean" not in cells:
        return organoid_features(cells)
    f = pd.DataFrame(index=cells.index)
    mode, width, _ = negative_peak(cells["mean"].to_numpy(dtype=float))
    width = width or 1.0
    for c in INTENSITY:
        if c in cells:
            m, w, _ = negative_peak(cells[c].to_numpy(dtype=float))
            f[c] = (cells[c] - m) / (w or 1.0)
    f["std"] = cells["std"] / width
    f["speckle"] = (cells["p99"] - cells["median"]) / width
    f["background"] = (cells["background"] - np.nanmedian(cells["background"])) / width
    f["log_area"] = np.log(cells["area_um2"].clip(lower=1e-3))
    dapi = cells["dapi_mean"]
    f["dapi"] = dapi / np.nanmedian(dapi) if dapi.notna().any() else 1.0
    # contrast with the neighbourhood, share of the cell that stands out, distance to unimaged edge
    for c in ("contrast_mean", "contrast_p90"):
        f[c] = cells[c] / width if c in cells else 0.0
    f["coverage"] = cells["coverage"] if "coverage" in cells else 0.0
    f["log_edge_dist"] = np.log1p(cells["edge_dist_um"].clip(lower=0)) if "edge_dist_um" in cells else np.log1p(1000.0)
    return f.astype(float)


@dataclass
class LearnedModel:
    estimator: object
    key: str
    version: int

    def predict_proba(self, cells: pd.DataFrame) -> np.ndarray:
        return self.estimator.predict_proba(image_features(cells))[:, 1]


def _new_estimator():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)


def _training_set(results_dirs: list[Path]) -> list[dict]:
    """One entry per approved image: features, labels, weights, engine calls."""
    sets = []
    for d in results_dirs:
        cells = final_calls(d, keep_removed=True)  # threshold + corrections (erased = not an object); never a model
        engine = pd.read_parquet(d / "cells.parquet").set_index("cell_id")["positive"]
        cells = cells.set_index("cell_id")
        sets.append({
            "name": d.name,
            "X": image_features(cells),
            "y": cells["positive"].astype(int).to_numpy(),
            "w": np.where(cells["corrected"], CORRECTION_WEIGHT, 1.0),
            "engine": engine.loc[cells.index].astype(int).to_numpy(),
            "xy": cells[["x_um", "y_um"]].to_numpy(),
        })
    return sets


def _fit(sets: list[dict]):
    est = _new_estimator()
    est.fit(pd.concat([s["X"] for s in sets]), np.concatenate([s["y"] for s in sets]),
            sample_weight=np.concatenate([s["w"] for s in sets]))
    return est


def _evaluate(sets: list[dict]) -> dict:
    """Fixes the user would have needed: learned model vs automatic threshold, on unseen cells.

    With 2+ images each image is held out in turn. With one image, cells are split
    into 4 spatial blocks so neighbouring cells never sit on both sides.
    """
    folds = []
    if len(sets) >= 2:
        for i in range(len(sets)):
            folds.append(([s for j, s in enumerate(sets) if j != i], [sets[i]]))
        how = "each reviewed image held out in turn"
    else:
        s = sets[0]
        cut_x, cut_y = np.median(s["xy"][:, 0]), np.median(s["xy"][:, 1])
        block = (s["xy"][:, 0] > cut_x).astype(int) * 2 + (s["xy"][:, 1] > cut_y)
        for b in range(4):
            tr, te = block != b, block == b
            pick = lambda m: {k: (v[m] if not isinstance(v, pd.DataFrame) else v[m]) for k, v in s.items() if k != "name"}
            folds.append(([pick(tr)], [pick(te)]))
        how = "one image split into 4 regions, each held out in turn"
    fixes_model = fixes_auto = n = 0
    for train, test in folds:
        y_all = np.concatenate([t["y"] for t in train])
        if min(y_all.sum(), len(y_all) - y_all.sum()) < 2:
            continue
        est = _fit(train)
        for t in test:
            pred = est.predict(t["X"])
            fixes_model += int((pred != t["y"]).sum())
            fixes_auto += int((t["engine"] != t["y"]).sum())
            n += len(t["y"])
    return {"cells_tested": n, "fixes_with_model": fixes_model, "fixes_with_auto_threshold": fixes_auto,
            "method": how}


def models_dir(workspace: str | Path, key: str) -> Path:
    return Path(workspace) / "models" / key


def train(workspace: str | Path, key: str) -> dict:
    """Train on all approved images for `key`; returns the scorecard."""
    workspace = Path(workspace)
    dirs = [d for d in sorted((workspace / "results").iterdir())
            if (d / "cells.parquet").exists() and read_review(d).get("approved") and model_key(d) == key]
    if not dirs:
        raise ValueError("Review at least one image and press 'Done reviewing' before learning.")
    sets = _training_set(dirs)
    y = np.concatenate([s["y"] for s in sets])
    need = MIN_PER_CLASS_ORGANOIDS if key == "organoids" else MIN_PER_CLASS
    if min(y.sum(), len(y) - y.sum()) < need:
        what = ("counted and {n} rejected objects" if key == "organoids" else "positive and {n} negative cells")
        raise ValueError(f"Need at least {need} " + what.format(n=need) + " in the reviewed images before learning.")
    scorecard = _evaluate(sets)
    est = _fit(sets)
    out = models_dir(workspace, key)
    out.mkdir(parents=True, exist_ok=True)
    version = 1 + max([int(p.stem[1:]) for p in out.glob("v*.joblib")], default=0)
    joblib.dump(est, out / f"v{version}.joblib")
    takes_over = scorecard["fixes_with_model"] < scorecard["fixes_with_auto_threshold"]
    info = {"key": key, "version": version, "images": [d.name for d in dirs],
            "n_cells": int(len(y)), "n_corrected": int(sum((s["w"] > 1).sum() for s in sets)),
            "scorecard": scorecard, "active": takes_over,
            "trained": datetime.now(timezone.utc).isoformat()}
    (out / f"v{version}.json").write_text(json.dumps(info, indent=2))
    if takes_over:
        (out / "active.json").write_text(json.dumps({"version": version}))
    return info


def active_model(workspace: str | Path, key: str) -> LearnedModel | None:
    out = models_dir(workspace, key)
    p = out / "active.json"
    if not p.exists():
        return None
    v = json.loads(p.read_text())["version"]
    return LearnedModel(joblib.load(out / f"v{v}.joblib"), key, v)


def model_info(workspace: str | Path, key: str) -> dict | None:
    out = models_dir(workspace, key)
    infos = sorted(out.glob("v*.json"), key=lambda p: int(p.stem[1:])) if out.exists() else []
    if not infos:
        return None
    latest = json.loads(infos[-1].read_text())
    act = out / "active.json"
    latest["active_version"] = json.loads(act.read_text())["version"] if act.exists() else None
    return latest


def set_model_enabled(workspace: str | Path, key: str, enabled: bool) -> None:
    """Let the user switch back to the plain threshold, or re-enable the latest model."""
    out = models_dir(workspace, key)
    act = out / "active.json"
    if not enabled:
        act.unlink(missing_ok=True)
        return
    info = model_info(workspace, key)
    if info:
        act.write_text(json.dumps({"version": info["version"]}))
