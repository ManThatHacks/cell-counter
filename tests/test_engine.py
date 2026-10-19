import json

import numpy as np
import pandas as pd
import pytest
import tifffile

from ifseg import Settings, add_correction, analyze, analyze_batch, apply_corrections
from ifseg.call import AutoThreshold, ControlThreshold, FixedThreshold
from ifseg.compartments import compartment_labels
from ifseg.corrections import labels_hash, remap_corrections
from ifseg.io import ImageLoadError, load_image
from ifseg.measure import measure_cells
from ifseg.tissue import tissue_area_mm2, tissue_from_nuclei, tissue_mask
from synth import make_synth, oracle_segmenter, write_ome


@pytest.fixture(scope="module")
def synth():
    return make_synth()


# --- loading -----------------------------------------------------------------

def test_load_by_name_and_pixel_size(tmp_path, synth):
    p = write_ome(tmp_path / "a.ome.tif", synth)
    img = load_image(p, "dapi", "Ki67")
    assert img.channel_names == ["DAPI", "Ki67"]
    assert img.pixel_size_um == pytest.approx(0.5)
    assert img.name == "a"
    assert np.allclose(img.dapi, synth.dapi.astype(np.uint16))


def test_missing_channel_lists_available(tmp_path, synth):
    p = write_ome(tmp_path / "a.ome.tif", synth)
    with pytest.raises(ImageLoadError, match="This file has: 0: DAPI, 1: Ki67"):
        load_image(p, "Hoechst", 1)


def test_unreadable_file(tmp_path):
    p = tmp_path / "bad.tif"
    p.write_bytes(b"not a tiff")
    with pytest.raises(ImageLoadError, match="Could not read"):
        load_image(p, 0, 1)


# --- tissue ------------------------------------------------------------------

def test_tissue_area_within_3pct(synth):
    mask = tissue_mask(synth.dapi, synth.pixel_size_um)
    true = synth.tissue.sum()
    assert abs(mask.sum() - true) / true < 0.03
    assert tissue_area_mm2(mask, 0.5) == pytest.approx(mask.sum() * 0.25 / 1e6)


def test_tissue_from_nuclei_area(synth):
    mask = tissue_from_nuclei(synth.labels, synth.pixel_size_um)
    true = synth.tissue.sum()
    assert abs(mask.sum() - true) / true < 0.05


def test_tissue_from_nuclei_keeps_sparse_stroma_and_drops_glass_specks():
    from skimage.draw import disk
    px = 0.5
    lab = np.zeros((1000, 1000), np.int32)
    k = 0
    for y in range(100, 900, 40):          # sparse cells 20 µm apart: dark gaps, but tissue
        for x in range(100, 600, 40):
            k += 1
            lab[disk((y, x), 5)] = k
    lab[disk((500, 900), 5)] = k + 1       # one lone speck on glass
    mask = tissue_from_nuclei(lab, px)
    sparse = np.zeros_like(mask)
    sparse[100:861, 100:561] = True
    assert mask[sparse].mean() > 0.99      # gaps between sparse cells are tissue
    assert not mask[500, 900]              # lone speck removed
    assert not mask[500, 800]              # glass stays glass


def test_blank_image_gives_empty_mask():
    assert not tissue_mask(np.zeros((100, 100), np.float32), 0.5).any()


# --- compartments ------------------------------------------------------------

def _one_disk(r=6, size=60):
    from skimage.draw import disk
    lab = np.zeros((size, size), np.int32)
    lab[disk((30, 30), r)] = 1
    return lab


def test_compartment_ring_sizes():
    lab = _one_disk()
    nuc = compartment_labels(lab, "nucleus")
    cyto = compartment_labels(lab, "cytoplasm", cytoplasm_ring_px=6)
    mem = compartment_labels(lab, "membrane", cytoplasm_ring_px=6, membrane_ring_px=2)
    assert (nuc == 1).sum() == (lab == 1).sum()
    assert not ((cyto > 0) & (lab > 0)).any()
    # ring areas ~ pi*(R^2 - r^2)
    assert (cyto == 1).sum() == pytest.approx(np.pi * (12**2 - 6**2), rel=0.1)
    assert (mem == 1).sum() == pytest.approx(np.pi * (12**2 - 10**2), rel=0.15)
    assert set(np.unique(mem[mem > 0])) <= set(np.unique(cyto[cyto > 0]))


def test_rings_do_not_overlap_between_neighbours():
    from skimage.draw import disk
    lab = np.zeros((40, 80), np.int32)
    lab[disk((20, 30), 6)] = 1
    lab[disk((20, 46), 6)] = 2
    cyto = compartment_labels(lab, "cytoplasm", cytoplasm_ring_px=6)
    assert (cyto == 1).sum() > 0 and (cyto == 2).sum() > 0
    assert (cyto == 1).sum() == pytest.approx((cyto == 2).sum(), rel=0.10)


# --- measurement -------------------------------------------------------------

def test_measured_means_match_painted_values(synth):
    df, _ = measure_cells(synth.labels, synth.labels, synth.marker, synth.tissue, synth.pixel_size_um)
    df = df.set_index("cell_id")
    pos = df.loc[sorted(synth.positive_ids), "mean"]
    neg = df.drop(index=sorted(synth.positive_ids))["mean"]
    assert pos.median() == pytest.approx(800, abs=10)   # background (40) subtracted
    assert neg.median() == pytest.approx(60, abs=10)
    assert df["background"].median() == pytest.approx(40, abs=3)
    assert df["area_um2"].median() == pytest.approx(np.pi * 6**2 * 0.25, rel=0.15)


def test_crowded_cells_fall_back_to_tissue_background():
    # cells packed edge to edge leave no room for a local background ring
    lab = np.zeros((60, 60), np.int32)
    k = 0
    for y in range(0, 60, 10):
        for x in range(0, 60, 10):
            k += 1
            lab[y:y + 10, x:x + 10] = k
    lab[:, 50:] = 0                       # a strip of free tissue for the median
    marker = np.where(lab > 0, 100.0, 20.0)
    tissue = np.ones_like(lab, bool)
    df, warns = measure_cells(lab, lab, marker, tissue, 0.5)
    assert df["background"].notna().all()
    assert df["mean"].dropna().median() == pytest.approx(80, abs=1)


# --- calls -------------------------------------------------------------------

@pytest.fixture(scope="module")
def feats(synth):
    df, _ = measure_cells(synth.labels, synth.labels, synth.marker, synth.tissue, synth.pixel_size_um)
    return df.set_index("cell_id")


def _called(res):
    return set(res.index[res["positive"]])


def test_fixed_threshold(feats, synth):
    assert _called(FixedThreshold("mean", 400).predict(feats)) == synth.positive_ids


def test_control_threshold_from_negative_image(feats, synth):
    ctrl = make_synth(seed=1, all_negative=True)
    cf, _ = measure_cells(ctrl.labels, ctrl.labels, ctrl.marker, ctrl.tissue, 0.5)
    c = ControlThreshold("mean", 99).fit(cf)
    assert 60 < c.cutoff < 100
    called = _called(c.predict(feats))
    n_neg = len(feats) - len(synth.positive_ids)
    assert synth.positive_ids <= called                      # every true positive found
    assert len(called - synth.positive_ids) <= 0.03 * n_neg  # ~1% false positives by design


def test_auto_threshold(feats, synth):
    a = AutoThreshold("mean").fit(feats)
    assert 60 < a.cutoff < 800
    called = _called(a.predict(feats))
    assert synth.positive_ids <= called
    assert len(called - synth.positive_ids) <= 0.01 * len(feats)
    assert a.warnings == []


def test_auto_threshold_all_negative_calls_almost_nothing():
    df = pd.DataFrame({"mean": np.random.default_rng(0).normal(100, 5, 2000)})
    a = AutoThreshold("mean").fit(df)
    assert a.predict(df)["positive"].mean() < 0.01


@pytest.mark.parametrize("pos_frac", [0.05, 0.5, 0.85])
def test_auto_threshold_continuous_positives(pos_frac):
    # Ki67-like: tight negative peak at 0, positives spread continuously above it
    rng = np.random.default_rng(1)
    n = 4000
    n_pos = int(n * pos_frac)
    neg = rng.normal(0, 20, n - n_pos)
    pos = rng.lognormal(np.log(400), 0.6, n_pos)
    df = pd.DataFrame({"mean": np.concatenate([neg, pos])})
    truth = np.r_[np.zeros(n - n_pos, bool), np.ones(n_pos, bool)]
    called = AutoThreshold("mean").fit(df).predict(df)["positive"].to_numpy()
    assert abs(called.mean() - pos_frac) < 0.03
    assert (called == truth).mean() > 0.97


def test_scores_rank_uncertainty(feats):
    res = FixedThreshold("mean", 400).predict(feats)
    assert res.loc[res["positive"], "score"].min() > 0.5 > res.loc[~res["positive"], "score"].max()


# --- full pipeline (Cellpose replaced by ground truth) --------------------------

def test_analyze_writes_complete_results(tmp_path, synth):
    p = write_ome(tmp_path / "img.ome.tif", synth)
    s = Settings(marker_channel="Ki67")
    s.call.method = "auto"
    out = analyze(p, s, tmp_path / "results", segmenter=oracle_segmenter(synth.labels))
    for f in ["labels.tif", "tissue_mask.tif", "cells.parquet", "summary.json", "overlay.png", "settings.yaml"]:
        assert (out / f).exists(), f
    cells = pd.read_parquet(out / "cells.parquet")
    summ = json.loads((out / "summary.json").read_text())
    labels = tifffile.imread(out / "labels.tif")
    assert set(cells["cell_id"]) == set(np.unique(labels[labels > 0]))
    assert summ["n_cells"] == len(cells) and summ["n_positive"] == int(cells["positive"].sum())
    called = set(cells.loc[cells["positive"], "cell_id"])
    assert synth.positive_ids <= called
    assert len(called - synth.positive_ids) <= 0.02 * len(cells)  # edge cells whose rim touches glass
    assert summ["positive_per_mm2"] == pytest.approx(summ["n_positive"] / summ["tissue_area_mm2"], rel=1e-2)
    assert Settings.load(out / "settings.yaml") == s


def test_control_method_requires_controls(tmp_path, synth):
    p = write_ome(tmp_path / "img.ome.tif", synth)
    with pytest.raises(ValueError, match="negative-control"):
        analyze(p, Settings(marker_channel="Ki67"), tmp_path / "r", segmenter=oracle_segmenter(synth.labels))


def test_batch_with_control_and_a_bad_file(tmp_path, synth):
    ctrl = make_synth(seed=1, all_negative=True)
    folder = tmp_path / "in"
    folder.mkdir()
    write_ome(folder / "sample.ome.tif", synth)
    write_ome(folder / "control.ome.tif", ctrl)
    (folder / "broken.tif").write_bytes(b"junk")

    truth = {"sample": synth.labels, "control": ctrl.labels}

    def seg(dapi, **kw):
        for lab in truth.values():
            if np.array_equal((dapi > 800), lab > 0):
                return lab.copy(), []
        raise AssertionError("unknown image")

    s = Settings(marker_channel="Ki67", control_images=["control.ome.tif"])
    path = analyze_batch(folder, s, tmp_path / "results", segmenter=seg)
    df = pd.read_csv(path).set_index("image")
    assert df.loc["broken", "status"] == "failed"
    assert df.loc["sample", "status"] == "ok" and df.loc["control", "status"] == "ok"
    assert df.loc["sample", "cutoff"] == df.loc["control", "cutoff"]
    extra = df.loc["sample", "n_positive"] - len(synth.positive_ids)
    assert 0 <= extra <= 0.03 * (df.loc["sample", "n_cells"] - len(synth.positive_ids))
    assert df.loc["control", "pct_positive"] <= 2.0


# --- corrections ---------------------------------------------------------------

def test_corrections_flip_and_remove(tmp_path, synth):
    p = write_ome(tmp_path / "img.ome.tif", synth)
    s = Settings(marker_channel="Ki67")
    s.call.method = "auto"
    out = analyze(p, s, tmp_path / "results", segmenter=oracle_segmenter(synth.labels))
    a_pos = min(synth.positive_ids)
    a_neg = next(i for i in range(1, 100) if i not in synth.positive_ids)
    add_correction(out, a_pos, "set_negative", "tester")
    add_correction(out, a_neg, "set_positive")
    add_correction(out, a_neg, "set_negative")      # latest wins
    add_correction(out, 3, "remove")
    final = apply_corrections(out).set_index("cell_id")
    assert not final.loc[a_pos, "positive"] and final.loc[a_pos, "corrected"]
    assert final.loc[a_pos, "engine_positive"]
    assert not final.loc[a_neg, "positive"]
    assert 3 not in final.index


def test_remap_by_overlap():
    old = np.zeros((50, 50), np.int32)
    old[5:15, 5:15] = 1
    old[30:40, 30:40] = 2
    new = np.zeros_like(old)
    new[6:16, 5:15] = 7          # same cell, shifted a pixel, new id
    corr = [{"cell_id": 1, "action": "set_positive", "labels_version": labels_hash(old)},
            {"cell_id": 2, "action": "remove", "labels_version": labels_hash(old)}]
    out = remap_corrections(old, new, corr)
    assert out[0]["cell_id"] == 7 and out[0]["labels_version"] == labels_hash(new)
    assert out[1]["status"] == "unmatched"


def test_rerun_remaps_existing_corrections(tmp_path, synth):
    p = write_ome(tmp_path / "img.ome.tif", synth)
    s = Settings(marker_channel="Ki67")
    s.call.method = "auto"
    out = analyze(p, s, tmp_path / "results", segmenter=oracle_segmenter(synth.labels))
    cid = min(synth.positive_ids)
    add_correction(out, cid, "set_negative")
    # rerun where every id is shifted by one (cell 1 becomes 2, ...)
    shifted = np.where(synth.labels > 0, synth.labels + 1, 0).astype(np.int32)
    shifted[synth.labels == synth.labels.max()] = 1
    analyze(p, s, tmp_path / "results", segmenter=oracle_segmenter(shifted))
    final = apply_corrections(out).set_index("cell_id")
    new_id = int(np.unique(shifted[synth.labels == cid])[0])
    assert final.loc[new_id, "corrected"] and not final.loc[new_id, "positive"]


def test_contrast_separates_compact_cell_from_haze_and_stitch_edge():
    from skimage.draw import disk
    px = 0.3225
    H, W = 600, 900
    lab = np.zeros((H, W), np.int32)
    centres = {"compact": (300, 150), "haze": (300, 450), "edge": (300, 852), "plain": (150, 300)}
    for k, (y, x) in enumerate(centres.values(), 1):
        lab[disk((y, x), 12, shape=lab.shape)] = k
    marker = np.full((H, W), 20.0)
    marker[disk(centres["compact"], 12)] += 150                        # compact bright cell
    yy, xx = np.mgrid[:H, :W]
    marker += 60 * np.exp(-((yy - 300) ** 2 + (xx - 450) ** 2) / (2 * 120 ** 2))  # broad haze
    unimaged = np.zeros((H, W), bool)
    unimaged[:, 860:] = True                                             # stitched black padding
    marker[:, 855:860] += 200                                            # bright line, overlaps the edge cell
    marker[unimaged] = 0
    tissue = ~unimaged
    df, _ = measure_cells(lab, lab, marker, tissue, px, unimaged=unimaged,
                          edge_exclusion_um=2.0, neighbourhood_um=10.0)
    d = df.set_index("cell_id")["contrast_p90"]
    compact, haze, edge, plain = d.loc[1], d.loc[2], d.loc[3], d.loc[4]
    assert compact > 80
    assert abs(haze) < 15 and abs(plain) < 15
    assert edge < 30                     # the bright line is excluded from measurement
    assert df.set_index("cell_id").loc[3, "edge_dist_um"] < 10
    assert df.set_index("cell_id").loc[1, "edge_dist_um"] > 100
