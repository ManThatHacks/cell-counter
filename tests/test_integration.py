"""End-to-end run with the real Cellpose-SAM model on a public tissue field.

Run with:  pytest -m slow     (needs scripts/prep_mcmicro.py to have been run)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

from ifseg import Settings, analyze

FIELD = Path(__file__).resolve().parents[1] / "data/public/mcmicro-001/fields/field0_sample.ome.tif"


@pytest.mark.slow
@pytest.mark.skipif(not FIELD.exists(), reason="public data not prepared")
def test_real_field_end_to_end(tmp_path):
    s = Settings(marker_channel="FOXP3")
    s.call.method = "auto"
    out = analyze(FIELD, s, tmp_path)
    cells = pd.read_parquet(out / "cells.parquet")
    labels = tifffile.imread(out / "labels.tif")
    summ = json.loads((out / "summary.json").read_text())
    assert set(cells["cell_id"]) == set(np.unique(labels[labels > 0]))
    assert summ["n_cells"] == len(cells) > 1000
    assert summ["n_positive"] == int(cells["positive"].sum())
    assert summ["tissue_area_mm2"] > 0.1
    assert (out / "overlay.png").exists()
