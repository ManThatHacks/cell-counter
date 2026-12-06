"""Organoid counter: faithful to v1.2 at its tuned size, stable across photo resolutions."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from ifseg.organoids.quant import TUNED_R, choose_scale, measure, segment
from organoid_synth import WELL_DIAMETER_MM, make_scene, render

ORIG = Path(__file__).parent / "organoid_original" / "organoid_quant.py"
SCENE = make_scene(seed=1, n=60)
TRUE_PER_MM2 = 60 / (np.pi * (WELL_DIAMETER_MM / 2) ** 2)


@pytest.mark.parametrize("well_r", [350, 600])
def test_count_and_density_stable_at_low_resolution(well_r):
    img = render(SCENE, well_r, seed=1)
    lab, table, summ = segment(img, well_diameter_mm=WELL_DIAMETER_MM)
    assert summ["analysed_at_scale"] > 1                     # upscaled to the tuned size
    assert lab.max() == 60
    assert summ["organoids_per_mm2"] == pytest.approx(TRUE_PER_MM2, rel=0.05)
    true_d = np.median([r * WELL_DIAMETER_MM * 1000 for _, _, r in SCENE])
    assert table["eq_diameter_um"].median() == pytest.approx(true_d, rel=0.06)
    assert lab.shape == img.shape                            # labels at the photo's own size


def test_scale_rule():
    for r, expect in [(970, 1.0), (840, 1.0), (1068, 1.0), (400, TUNED_R[0] / 400), (2000, TUNED_R[1] / 2000)]:
        img = render([], r, seed=0)
        s, mode, well = choose_scale(img)
        assert s == pytest.approx(expect, rel=0.02), (r, s)


def test_measure_on_known_shapes():
    lab = np.zeros((200, 300), np.int32)
    cv2.circle(lab, (60, 60), 20, 1, -1)
    cv2.rectangle(lab, (150, 100), (229, 139), 2, -1)          # 80 x 40
    t = measure(lab, um_per_px=2.0).set_index("id")
    assert t.loc[1, "eq_diameter_px"] == pytest.approx(41, abs=1.5)
    assert t.loc[2, "area_px2"] == 80 * 40
    assert 1.9 < t.loc[2, "aspect_ratio"] < 2.4      # ellipse fitted to a rectangle (v1.2 formula)
    assert t.loc[2, "area_um2"] == 80 * 40 * 4


def test_calibration_without_a_visible_well_explains():
    img = np.full((800, 800), 150, np.uint8)                  # evenly lit, no well edge anywhere
    with pytest.raises(ValueError, match="visible well edge"):
        segment(img, roi="field", well_diameter_mm=6.4)


@pytest.mark.slow
def test_identical_to_v12_at_tuned_size_and_stable_at_high_resolution(tmp_path):
    img = render(SCENE, 970, seed=1)
    p = tmp_path / "w.png"
    cv2.imwrite(str(p), img)
    subprocess.run([sys.executable, str(ORIG), str(p), str(tmp_path / "orig")], check=True, capture_output=True)
    orig = cv2.imread(str(tmp_path / "orig" / "mask_labels.png"), cv2.IMREAD_UNCHANGED).astype(np.int32)
    lab, table, summ = segment(img)
    assert summ["analysed_at_scale"] == 1.0
    assert np.array_equal(lab, orig)
    ref = pd.read_csv(tmp_path / "orig" / "organoids.csv").sort_values("id").reset_index(drop=True)
    for c in ["area_px2", "perimeter_px", "circularity", "solidity"]:
        assert np.allclose(table.sort_values("id")[c].to_numpy(), ref[c].to_numpy())
    big = render(SCENE, 2200, seed=1)
    lab, table, summ = segment(big, well_diameter_mm=WELL_DIAMETER_MM)
    assert lab.max() == 60 and summ["organoids_per_mm2"] == pytest.approx(TRUE_PER_MM2, rel=0.05)
