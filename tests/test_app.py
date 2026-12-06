"""Web app API, end to end, with Cellpose replaced by ground truth."""
import importlib
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from synth import make_synth, oracle_segmenter, write_ome


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("IFSEG_WORKSPACE", str(tmp_path / "ws"))
    import ifseg.app.server as server
    server = importlib.reload(server)
    synths = {}
    real_analyze = server.analyze

    def fake_analyze(path, settings, out_root):
        s = synths[path.name]
        return real_analyze(path, settings, out_root, segmenter=oracle_segmenter(s.labels))

    monkeypatch.setattr(server, "analyze", fake_analyze)
    return TestClient(server.app), synths, tmp_path


def _wait_ready(c, n):
    for _ in range(200):
        st = c.get("/api/state").json()
        if sum(i["status"] in ("ready", "failed") for i in st["images"]) == n:
            return st
        time.sleep(0.05)
    raise AssertionError(st)


def test_full_flow(client):
    c, synths, tmp = client
    s = make_synth(seed=5)
    p = write_ome(tmp / "slide1.ome.tif", s)
    synths["slide1.ome.tif"] = s
    r = c.post("/api/upload", files=[("files", ("slide1.ome.tif", p.read_bytes(), "image/tiff"))])
    assert r.json()["saved"] == ["slide1"]

    ch = c.get("/api/channels").json()["channels"]
    assert [x["name"] for x in ch] == ["DAPI", "Ki67"]
    c.put("/api/settings", json={"dapi_channel": "DAPI", "marker_channel": "Ki67", "compartment": "nucleus"})
    c.post("/api/analyze", json={})
    st = _wait_ready(c, 1)
    assert st["images"][0]["status"] == "ready", st

    cells = c.get("/api/images/slide1/cells").json()
    assert len(cells["cell_id"]) == s.labels.max()
    assert cells["source"] == "engine" and cells["shape"] == list(s.labels.shape)
    assert cells["pixel_size_um"] == pytest.approx(0.5)

    # label image round-trips through the RGB packing
    from io import BytesIO
    from PIL import Image
    rgb = np.asarray(Image.open(BytesIO(c.get("/api/images/slide1/labels.png").content))).astype(np.int64)
    ids = rgb[..., 0] + 256 * rgb[..., 1] + 65536 * rgb[..., 2]
    assert np.array_equal(ids, s.labels)
    assert c.get("/api/images/slide1/view/marker.png").status_code == 200

    # tiles: level 0 matches the image; the coarsest level fits in one tile
    from io import BytesIO as _B
    from PIL import Image as _I
    lv = cells["levels"]
    t0 = np.asarray(_I.open(_B(c.get("/api/images/slide1/tile/0/0/0.png").content)))
    assert t0.shape[:2] == (min(512, s.labels.shape[0]), min(512, s.labels.shape[1]))
    ref = s.marker.astype(np.uint16)[:512, :512].astype(float)   # 16-bit marker, stretched to 8-bit by the server
    assert np.corrcoef(t0[..., 0].ravel().astype(float), ref.ravel())[0, 1] > 0.95
    assert np.corrcoef(t0[..., 2].ravel().astype(float), s.dapi.astype(np.uint16)[:512, :512].ravel().astype(float))[0, 1] > 0.95
    top = np.asarray(_I.open(_B(c.get(f"/api/images/slide1/tile/{lv - 1}/0/0.png").content)))
    assert max(top.shape[:2]) <= 512
    assert c.get(f"/api/images/slide1/tile/{lv}/0/0.png").status_code == 404

    # traced outlines: one per cell, points inside the image, around the right cell
    buf = c.get("/api/images/slide1/contours.bin").content
    n = int(np.frombuffer(buf, "<u4", 1)[0])
    ids = np.frombuffer(buf, "<i4", n, 4)
    start = np.frombuffer(buf, "<u4", n + 1, 4 + 4 * n)
    xy = np.frombuffer(buf, "<u2", 2 * int(start[-1]), 4 + 4 * n + 4 * (n + 1)).reshape(-1, 2)
    assert n == s.labels.max() and set(ids) == set(range(1, n + 1))
    assert xy[:, 0].max() < s.labels.shape[1] and xy[:, 1].max() < s.labels.shape[0]
    k = 0
    pts = xy[start[k]:start[k + 1]]
    assert (s.labels[pts[:, 1], pts[:, 0]] == ids[k]).mean() > 0.9

    # threshold, flip, approve
    r = c.post("/api/images/slide1/threshold", json={"feature": "mean", "cutoff": 1e9}).json()
    assert r["summary"]["n_positive"] == 0
    r = c.post("/api/images/slide1/flip", json={"cell_id": 7, "positive": True}).json()
    assert r["summary"]["n_positive"] == 1 and r["summary"]["n_corrected"] == 1
    c.post("/api/images/slide1/flip", json={"cell_id": 7, "positive": None})
    c.post("/api/images/slide1/threshold", json={"feature": "mean", "cutoff": None})
    c.post("/api/images/slide1/approve", json={"approved": True})
    assert c.get("/api/state").json()["images"][0]["approved"]

    r = c.post("/api/learn")
    assert r.status_code == 200, r.text
    assert "scorecard" in r.json()

    csv = c.get("/api/export.csv").text
    assert csv.splitlines()[0].startswith("image,cells,positive,percent_positive")
    assert c.get("/api/images/slide1/cells.csv").status_code == 200


def test_bad_upload_rejected(client):
    c, _, _ = client
    r = c.post("/api/upload", files=[("files", ("notes.txt", b"hi", "text/plain"))])
    assert r.status_code == 400 and "not a multichannel TIFF" in r.json()["detail"]


def test_learn_without_reviews_explains(client):
    c, _, _ = client
    r = c.post("/api/learn")
    assert r.status_code == 400 and "Done reviewing" in r.json()["detail"]


# ---------------------------------------------------------------- organoid tool
def test_organoid_flow(client):
    import cv2
    from organoid_synth import WELL_DIAMETER_MM, make_scene, render
    c, _, tmp = client
    scene = make_scene(seed=3, n=25)
    img = render(scene, 450, seed=3)                          # low-resolution photo: gets rescaled
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    r = c.post("/api/upload?ws=organoids", files=[("files", ("well A1.jpg", buf.tobytes(), "image/jpeg"))])
    assert r.json()["saved"] == ["well A1"]
    st = c.put("/api/settings?ws=organoids", json={"plate": "custom", "well_diameter_mm": WELL_DIAMETER_MM,
                                                   "roi": "auto"}).json()
    assert st["tool"] == "organoids" and st["settings"]["well_diameter_mm"] == WELL_DIAMETER_MM
    c.post("/api/analyze?ws=organoids", json={})
    for _ in range(600):
        st = c.get("/api/state?ws=organoids").json()
        if st["images"][0]["status"] in ("ready", "failed"):
            break
        time.sleep(0.1)
    assert st["images"][0]["status"] == "ready", st
    sm = st["images"][0]["summary"]
    assert sm["n_positive"] == 25
    true_density = 25 / (np.pi * (WELL_DIAMETER_MM / 2) ** 2)
    assert sm["positive_per_mm2"] == pytest.approx(true_density, rel=0.06)
    assert sm["per_whole_well"] == pytest.approx(25, abs=1.5)

    cells = c.get("/api/images/well A1/cells?ws=organoids").json()
    assert cells["mode"] == "gray" and cells["diameter_unit"] == "µm"
    assert [f["key"] for f in cells["features"]] == ["diameter", "rim_depth_gray"]
    assert len(cells["diameter"]) == 25
    # grey tile, and outlines line up with the photo's own pixels
    from io import BytesIO
    from PIL import Image
    t0 = np.asarray(Image.open(BytesIO(c.get("/api/images/well A1/tile/0/0/0.png?ws=organoids").content)))
    assert (t0[..., 0] == t0[..., 1]).all() and (t0[..., 1] == t0[..., 2]).all()
    assert cells["shape"] == list(img.shape)

    # size slider drops the small ones; a click rejects one more
    d = np.array(cells["diameter"])
    cut = float(np.median(d))
    sm = c.post("/api/images/well A1/threshold?ws=organoids", json={"feature": "diameter", "cutoff": cut}).json()["summary"]
    assert sm["n_positive"] == int((d >= cut).sum())
    big = int(np.array(cells["cell_id"])[d >= cut][0])
    sm = c.post("/api/images/well A1/flip?ws=organoids", json={"cell_id": big, "positive": False}).json()["summary"]
    assert sm["n_positive"] == int((d >= cut).sum()) - 1

    csv = c.get("/api/export.csv?ws=organoids").text.splitlines()
    assert csv[0].startswith("image,organoids_counted,objects_detected,organoids_per_mm2_of_well")
    assert c.get("/api/images/well A1/cells.csv?ws=organoids").status_code == 200

    # the two tools keep separate image lists
    assert c.get("/api/state?ws=cells").json()["images"] == []


def test_organoid_upload_rejects_wrong_type(client):
    c, _, _ = client
    r = c.post("/api/upload?ws=organoids", files=[("files", ("notes.txt", b"hi", "text/plain"))])
    assert r.status_code == 400 and "JPG, PNG, TIFF or BMP" in r.json()["detail"]
