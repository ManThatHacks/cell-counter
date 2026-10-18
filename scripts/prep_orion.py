"""Cut 2048x2048 full-resolution fields out of an ORION-CRC whole slide over HTTP.

Picks fields from the low-resolution overview: mostly epithelium-rich regions with
Ki67 signal (closest to polyp tissue), plus a few random tissue fields.
Usage: python scripts/prep_orion.py CRC01 [n_epithelial] [n_random]
"""
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import zarr

sys.path.insert(0, str(Path(__file__).parent))
from remote_tiff import HTTPRangeFile  # noqa: E402

BUCKET = "https://lin-2023-orion-crc.s3.amazonaws.com/data"
SLIDES = {
    "CRC01": "CRC01/P37_S29_A24_C59kX_E15_20220106_014304_946511-zlib.ome.tiff",
    "CRC02": "CRC02/P37_S30_A24_C59kX_E15_20220106_014319_409148-zlib.ome.tiff",
    "CRC03": "CRC03/P37_S31_A24_C59kX_E15_20220106_014409_014236-zlib.ome.tiff",
}
CHANNELS = {"DAPI": 0, "Ki67": 16, "PanCK": 17, "ECAD": 14}  # Hoechst saved as DAPI
PX_UM = 0.325
FIELD = 2048
OVERVIEW_LEVEL = 5

slide = sys.argv[1] if len(sys.argv) > 1 else "CRC01"
n_epi = int(sys.argv[2]) if len(sys.argv) > 2 else 4
n_rand = int(sys.argv[3]) if len(sys.argv) > 3 else 2
out = Path(__file__).resolve().parents[1] / "data" / "public" / "orion-crc" / "fields"
out.mkdir(parents=True, exist_ok=True)

t0 = time.time()
tif = tifffile.TiffFile(HTTPRangeFile(f"{BUCKET}/{SLIDES[slide]}"))
group = zarr.open(tif.series[0].aszarr(), mode="r")
full = group["0"]
ov = group[str(OVERVIEW_LEVEL)]
scale = full.shape[1] / ov.shape[1]
print(f"index read in {time.time() - t0:.0f}s; full {full.shape}, overview {ov.shape}", flush=True)

ovd = {k: np.asarray(ov[i]).astype(float) for k, i in CHANNELS.items() if k != "ECAD"}
print(f"overview read at {time.time() - t0:.0f}s", flush=True)


def norm(x):
    lo, hi = np.percentile(x, [1, 99.5])
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


win = int(round(FIELD / scale))
tissue = norm(ovd["DAPI"]) > 0.15
epi = norm(ovd["PanCK"])
ki = norm(ovd["Ki67"])
cands = []
for y in range(0, ov.shape[1] - win, win // 2):
    for x in range(0, ov.shape[2] - win, win // 2):
        t = tissue[y:y + win, x:x + win].mean()
        if t < 0.7:
            continue
        cands.append((epi[y:y + win, x:x + win].mean() + ki[y:y + win, x:x + win].mean(), y, x))
cands.sort(reverse=True)


def pick(pool, n, taken):
    chosen = []
    for _, y, x in pool:
        if all(abs(y - yy) >= win or abs(x - xx) >= win for yy, xx in taken + chosen):
            chosen.append((y, x))
        if len(chosen) == n:
            break
    return chosen


epi_sites = pick(cands, n_epi, [])
rng = np.random.default_rng(0)
rand_sites = pick([cands[i] for i in rng.permutation(len(cands))], n_rand, epi_sites)

for kind, sites in (("epi", epi_sites), ("rand", rand_sites)):
    for j, (y, x) in enumerate(sites):
        Y, X = int(y * scale), int(x * scale)
        stack = np.stack([np.asarray(full[i, Y:Y + FIELD, X:X + FIELD]) for i in CHANNELS.values()])
        path = out / f"{slide}_{kind}{j}_y{Y}_x{X}.ome.tif"
        tifffile.imwrite(path, stack, ome=True, photometric="minisblack",
                         metadata={"axes": "CYX", "Channel": {"Name": list(CHANNELS)},
                                   "PhysicalSizeX": PX_UM, "PhysicalSizeY": PX_UM,
                                   "PhysicalSizeXUnit": "µm", "PhysicalSizeYUnit": "µm"})
        print(f"{path.name}  ({time.time() - t0:.0f}s)", flush=True)
