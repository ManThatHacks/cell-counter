"""Drawing tools for organoids: add, redraw, split, join, erase, undo, and replay after re-analysis."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

from ifseg.corrections import add_correction
from ifseg.learn import _training_set
from ifseg.organoids.edit import EditError, apply_edit, edit_results, undo_last
from ifseg.organoids.pipeline import OrganoidSettings, analyze_organoids, read_gray
from ifseg.review import final_calls
from organoid_synth import WELL_DIAMETER_MM, make_scene, render


def circle(cx, cy, r, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1).tolist()


def blank():
    lab = np.zeros((300, 400), np.int32)
    cv2.circle(lab, (80, 80), 30, 1, -1)
    cv2.circle(lab, (200, 80), 30, 2, -1)
    return lab


def test_add_fills_only_empty_pixels():
    lab, ch, gone = apply_edit(blank(), {"op": "add", "points": circle(300, 200, 25)})
    assert ch == {3} and not gone
    assert abs((lab == 3).sum() - np.pi * 25 ** 2) < 0.08 * np.pi * 25 ** 2
    with pytest.raises(EditError, match="Redraw"):
        apply_edit(blank(), {"op": "add", "points": circle(80, 80, 20)})     # entirely on organoid 1


def test_redraw_replaces_the_overlapped_outline():
    lab, ch, _ = apply_edit(blank(), {"op": "redraw", "points": circle(90, 90, 40)})
    assert ch == {1}
    ys, xs = np.nonzero(lab == 1)
    assert abs(xs.mean() - 90) < 1.5 and abs(ys.mean() - 90) < 1.5      # moved to the new outline
    assert (lab == 2).sum() == (blank() == 2).sum()                        # neighbour untouched
    with pytest.raises(EditError, match="Draw"):
        apply_edit(blank(), {"op": "redraw", "points": circle(320, 220, 20)})


def test_split_needs_a_full_cut_and_keeps_area():
    lab = np.zeros((200, 300), np.int32)
    cv2.ellipse(lab, (150, 100), (80, 30), 0, 0, 360, 5, -1)
    with pytest.raises(EditError, match="edge to the other"):
        apply_edit(lab, {"op": "split", "points": [[150, 60], [150, 100]]})   # stops halfway
    new, ch, gone = apply_edit(lab, {"op": "split", "points": [[150, 50], [150, 150]], "width": 3})
    assert len(ch) == 2 and 5 in ch and not gone
    assert (new > 0).sum() == (lab > 0).sum()                               # the cut line is given back


def test_join_merges_touched_objects():
    new, ch, gone = apply_edit(blank(), {"op": "join", "points": [[80, 80], [200, 80]]})
    assert ch == {1} and gone == {2}
    assert set(np.unique(new)) == {0, 1}
    assert (new == 1).sum() > (blank() > 0).sum()                            # gap between them filled
    with pytest.raises(EditError, match="at least two"):
        apply_edit(blank(), {"op": "join", "points": [[60, 80], [100, 80]]})


@pytest.fixture()
def well(tmp_path):
    """A synthetic well with one faint organoid the detector misses."""
    scene = make_scene(seed=5, n=20)
    img = render(scene, 970, seed=5)
    size = img.shape[0]
    # a faint extra organoid in empty floor: rim only ~3 grey levels deep, below the detector's limit
    yy, xx = np.mgrid[:size, :size]
    fx, fy, fr = size / 2, size / 2, 40
    while any(np.hypot(fx - (size / 2 + x * 970), fy - (size / 2 + y * 970)) < (r * 970 + fr) * 1.8 for x, y, r in scene):
        fx += 25
    d = np.hypot(xx - fx, yy - fy) / fr
    img = np.clip(img.astype(np.float32) - 3.0 * np.exp(-((d - 1) / 0.12) ** 2), 0, 255).astype(np.uint8)
    p = tmp_path / "images" / "A1.png"
    p.parent.mkdir()
    cv2.imwrite(str(p), img)
    s = OrganoidSettings(plate="custom", well_diameter_mm=WELL_DIAMETER_MM)
    out = analyze_organoids(p, s, tmp_path / "results")
    return p, s, out, (fx, fy, fr)


def _um(out):
    return json.loads((out / "summary.json").read_text())["um_per_px"]


def test_draw_missed_organoid_counts_keeps_clicks_and_undoes(well):
    p, s, out, (fx, fy, fr) = well
    before = pd.read_parquet(out / "cells.parquet")
    assert len(before) == 20                                     # the faint one was missed
    add_correction(out, 4, "set_negative")                       # a click made before drawing
    edit_results(out, read_gray(p), {"op": "add", "points": circle(fx, fy, fr * 1.05)}, _um(out))

    calls = final_calls(out)
    assert len(calls) == 21 and calls["positive"].sum() == 20    # 20 detected - 1 rejected + 1 drawn
    drawn = calls[calls["drawn"]]
    assert len(drawn) == 1 and drawn["corrected"].all()
    assert drawn["rim_depth_gray"].iloc[0] < 6                   # measured like the detector would
    assert drawn["eq_diameter_um"].iloc[0] == pytest.approx(2 * fr * 1.05 * _um(out), rel=0.1)
    assert not calls.set_index("cell_id").loc[4, "positive"]     # the earlier click survived the edit

    assert undo_last(out)
    assert len(final_calls(out)) == 20 and not (out / "edits.jsonl").exists()


def test_erase_hides_but_teaches(well):
    p, s, out, _ = well
    add_correction(out, 7, "remove")
    assert 7 not in final_calls(out)["cell_id"].values           # hidden from counts and the viewer
    (out / "review.json").write_text(json.dumps({"approved": True}))
    row = _training_set([out])[0]
    assert len(row["y"]) == 20 and row["y"].sum() == 19          # kept as a "not an organoid" example


def test_edits_replayed_after_reanalysis(well):
    p, s, out, (fx, fy, fr) = well
    edit_results(out, read_gray(p), {"op": "add", "points": circle(fx, fy, fr * 1.05)}, _um(out))
    # split the largest detected organoid through its centre
    big = pd.read_parquet(out / "cells.parquet").query("~drawn").sort_values("area_px2").iloc[-1]
    r = np.sqrt(big["area_px2"] / np.pi)
    cx, cy = big["centroid_x"], big["centroid_y"]
    edit_results(out, read_gray(p), {"op": "split", "points": [[cx, cy - 1.5 * r], [cx, cy + 1.5 * r]]}, _um(out))
    assert len(final_calls(out)) == 22

    s2 = OrganoidSettings(plate="96-well")                       # plate change -> new scale -> re-analysis
    analyze_organoids(p, s2, out.parent)
    calls = final_calls(out)
    assert len(calls) == 22 and calls["drawn"].sum() == 3         # drawn one + both halves of the split
    assert "no longer fit" not in " ".join(json.loads((out / "summary.json").read_text())["warnings"])
