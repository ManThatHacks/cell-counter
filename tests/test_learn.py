"""The learning loop: user flips teach a model that then needs fewer fixes."""
import shutil

import numpy as np
import pandas as pd
import pytest

from ifseg import Settings, add_correction, analyze
from ifseg.learn import active_model, model_info, set_model_enabled, train
from ifseg.review import final_calls, write_review
from synth import make_synth, oracle_segmenter, write_ome


def speckled_synth(seed):
    """Bright positives, plus 'speckled' positives: a few hot pixels, low average.

    The average-brightness threshold misses speckled cells; a person would not.
    """
    s = make_synth(seed=seed, pos_frac=0.25)
    rng = np.random.default_rng(seed + 100)
    ids = np.arange(1, s.labels.max() + 1)
    negs = np.array([i for i in ids if i not in s.positive_ids])
    neg_level = rng.lognormal(np.log(60), 0.35, len(ids) + 1)
    for i in negs:
        s.marker[s.labels == i] += neg_level[i] - 60
    speckled = set(rng.choice(negs, int(0.15 * len(ids)), replace=False).tolist())
    for i in speckled:
        ys, xs = np.nonzero(s.labels == i)
        pick = rng.choice(len(ys), 5, replace=False)
        s.marker[ys[pick], xs[pick]] += 2500
    s.positive_ids = s.positive_ids | speckled
    return s, speckled


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    (ws / "results").mkdir(parents=True)
    st = Settings(marker_channel="Ki67")
    st.call.method = "auto"
    imgs = {}
    for k, seed in (("a", 3), ("b", 4)):
        s, speckled = speckled_synth(seed)
        p = write_ome(tmp_path / f"{k}.ome.tif", s)
        out = analyze(p, st, ws / "results", segmenter=oracle_segmenter(s.labels))
        imgs[k] = (out, s, speckled)
    return ws, imgs


def _review_like_a_person(out, synth):
    """Flip every cell whose call disagrees with the truth, then approve."""
    calls = final_calls(out).set_index("cell_id")
    for cid, row in calls.iterrows():
        truth = cid in synth.positive_ids
        if bool(row["positive"]) != truth:
            add_correction(out, cid, "set_positive" if truth else "set_negative")
    write_review(out, approved=True)


def test_threshold_misses_speckled_cells(workspace):
    _, imgs = workspace
    out, s, speckled = imgs["b"]
    calls = final_calls(out).set_index("cell_id")
    missed = sum(not calls.loc[c, "positive"] for c in speckled)
    assert missed > 0.5 * len(speckled)


def test_model_learns_from_one_image_and_helps_on_the_next(workspace):
    ws, imgs = workspace
    out_a, s_a, _ = imgs["a"]
    _review_like_a_person(out_a, s_a)
    info = train(ws, "Ki67-nucleus")
    sc = info["scorecard"]
    assert info["n_corrected"] > 0
    assert sc["fixes_with_model"] < sc["fixes_with_auto_threshold"]
    assert info["active"]

    out_b, s_b, speckled_b = imgs["b"]
    model = active_model(ws, "Ki67-nucleus")
    with_model = final_calls(out_b, model).set_index("cell_id")
    without = final_calls(out_b).set_index("cell_id")
    truth = with_model.index.isin(list(s_b.positive_ids))
    err_model = int((with_model["positive"].to_numpy() != truth).sum())
    err_thresh = int((without["positive"].to_numpy() != truth).sum())
    assert err_model < 0.3 * err_thresh, (err_model, err_thresh)
    assert (with_model["source"] == "model").all()


def test_two_images_held_out_in_turn(workspace):
    ws, imgs = workspace
    for k in ("a", "b"):
        _review_like_a_person(imgs[k][0], imgs[k][1])
    info = train(ws, "Ki67-nucleus")
    assert "held out in turn" in info["scorecard"]["method"]
    assert info["version"] == 1 and len(info["images"]) == 2


def test_learning_needs_reviews(workspace):
    ws, _ = workspace
    with pytest.raises(ValueError, match="Done reviewing"):
        train(ws, "Ki67-nucleus")


def test_user_can_switch_model_off(workspace):
    ws, imgs = workspace
    _review_like_a_person(imgs["a"][0], imgs["a"][1])
    train(ws, "Ki67-nucleus")
    set_model_enabled(ws, "Ki67-nucleus", False)
    assert active_model(ws, "Ki67-nucleus") is None
    assert model_info(ws, "Ki67-nucleus")["active_version"] is None
    set_model_enabled(ws, "Ki67-nucleus", True)
    assert active_model(ws, "Ki67-nucleus").version == 1


def test_user_threshold_and_clear(workspace):
    _, imgs = workspace
    out, s, _ = imgs["a"]
    write_review(out, threshold={"feature": "mean", "cutoff": 1e9})
    calls = final_calls(out)
    assert not calls["positive"].any() and (calls["source"] == "threshold").all()
    cid = int(calls["cell_id"].iloc[0])
    add_correction(out, cid, "set_positive")
    assert final_calls(out).set_index("cell_id").loc[cid, "positive"]
    add_correction(out, cid, "clear")
    row = final_calls(out).set_index("cell_id").loc[cid]
    assert not row["positive"] and not row["corrected"]


def test_organoid_model_learns_reviewers_size_rule(tmp_path):
    """Reviewer rejects every object under 120 µm; the model should apply that to a new well."""
    import cv2
    from ifseg.organoids.pipeline import OrganoidSettings, analyze_organoids
    from organoid_synth import WELL_DIAMETER_MM, make_scene, render
    ws = tmp_path / "org"
    (ws / "results").mkdir(parents=True)
    s = OrganoidSettings(plate="custom", well_diameter_mm=WELL_DIAMETER_MM)
    outs = []
    for seed in (5, 6):
        img = render(make_scene(seed=seed, n=60), 600, seed=seed)
        p = tmp_path / f"w{seed}.png"
        cv2.imwrite(str(p), img)
        outs.append(analyze_organoids(p, s, ws / "results"))
    a, b = outs
    cells_a = pd.read_parquet(a / "cells.parquet")
    for cid, d in zip(cells_a.cell_id, cells_a.diameter):
        if d < 120:
            add_correction(a, int(cid), "set_negative")
    write_review(a, approved=True)
    info = train(ws, "organoids")
    assert info["n_corrected"] == int((cells_a.diameter < 120).sum()) > 5
    model = active_model(ws, "organoids")
    assert model is not None
    calls_b = final_calls(b, model)
    truth = calls_b["diameter"] >= 120
    wrong = calls_b.loc[calls_b["positive"] != truth, "diameter"]
    assert (calls_b["positive"] == truth).mean() >= 0.85
    # with one reviewed well the learned cutoff can only land between the nearest examples,
    # so any disagreement must sit close to the reviewer's 120 µm line
    assert ((wrong - 120).abs() < 25).all(), wrong.tolist()
