"""Organoid segmentation + morphometry for brightfield well photos, at any resolution.

Ported from Organoid Analyzer v1.2 (organoid_quant.py). The detector itself is unchanged:
ROI -> multi-scale Hough candidates -> NMS -> dark-rim verification -> per-object radial rim
refinement -> overlap resolution. Its size settings are in pixels and were tuned on photos
whose well is 840-1068 px in radius, so this version rescales any photo outside that range to its
nearest edge (TUNED_R), runs the detector, and maps the outlines back to the photo's own pixels,
where everything is measured. Photos already inside the range are not resampled at all, so they
give exactly the original result.
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np
import pandas as pd

from .well_roi import find_well, well_mask

# ---- detector settings (unchanged from v1.2; pixels at the reference scale) ----
RIM_DEPTH_MIN, RIM_COV_MIN, CIRC_MIN, AREA_MIN = 6.0, 0.60, 0.55, 40
WELL_VS_FIELD = 0.85
R_MAX_FRAC = 0.14
SMALL_R_MAX = 15
SMALL_DEPTH_FLOOR = 6.0
SMALL_DEPTH_K = 3.5

# ---- scale normalisation ----
# The detector was validated on wells of 840 px (control image) to 1068 px radius (whole-well
# photos). Photos inside this range are analysed as they are; others are rescaled to its nearest edge.
TUNED_R = (820.0, 1090.0)
SCALE_LIMITS = (1 / 8, 4.0)

NA = 180
_ANG = np.linspace(0, 2 * np.pi, NA, endpoint=False)
_CA, _SA = np.cos(_ANG), np.sin(_ANG)


def _lit_field(g: np.ndarray) -> np.ndarray:
    _, roi = cv2.threshold(g, 30, 255, cv2.THRESH_BINARY)
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(roi)
    if n < 2:
        return np.zeros(g.shape, np.uint8)
    return (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8) * 255


def _detect(g: np.ndarray, roi_arg: str):
    """The v1.2 detector on one 8-bit grey image. Returns (labels, objects, info)."""
    H, W = g.shape
    gf = g.astype(np.float32)
    gs = cv2.GaussianBlur(gf, (0, 0), 1.5)

    # ---------- 1. ROI: illuminated field, or the well floor ----------
    field = _lit_field(g)
    roi = cv2.erode(field, np.ones((31, 31), np.uint8)) > 0
    roi_mode, well = "field", None
    if roi_arg != "field":
        well = find_well(g)
        if well is None and roi_arg == "well":
            raise ValueError("No well found in this photo. Choose 'whole field' as the region instead.")
        if well is not None:
            wm = well_mask(g.shape, well)
            if roi_arg == "well" or wm.sum() < WELL_VS_FIELD * (field > 0).sum():
                roi, roi_mode = wm & (field > 0), "well"

    # ---------- 2. multi-scale circle candidates ----------
    cl = cv2.GaussianBlur(cv2.createCLAHE(3.0, (16, 16)).apply(g), (0, 0), 1.2)
    bands = [(4, 8), (7, 13), (12, 20), (18, 30), (28, 45), (42, 70), (65, 95)]
    if roi_mode == "well":
        r_max = R_MAX_FRAC * well["r"]
        for band in [(90, 135), (128, 190), (180, 270)]:
            if band[0] < r_max:
                bands.append(band)
    cands = []
    for rmin, rmax in bands:
        for p2 in (0.45, 0.60):
            c = cv2.HoughCircles(cl, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(5, int(rmin * 1.2)),
                                 param1=200, param2=p2, minRadius=rmin, maxRadius=rmax)
            if c is not None:
                cands.append(c[0])
    if roi_mode == "well" and roi.any():
        ys, xs = np.nonzero(roi)
        y0b, y1b, x0b, x1b = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        up = cv2.resize(cl[y0b:y1b, x0b:x1b], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        for rmin, rmax in [(6, 12), (10, 18), (16, 26), (24, 34)]:
            c = cv2.HoughCircles(up, cv2.HOUGH_GRADIENT_ALT, dp=1, minDist=max(5, rmin),
                                 param1=90, param2=0.35, minRadius=rmin, maxRadius=rmax)
            if c is not None:
                c = c[0].copy()
                c[:, :2] = (c[:, :2] - 0.5) / 2 + [x0b, y0b]
                c[:, 2] /= 2
                cands.append(c)
    C = np.vstack(cands) if cands else np.zeros((0, 3), np.float32)
    C = np.array([c for c in C if roi[int(np.clip(c[1], 0, H - 1)), int(np.clip(c[0], 0, W - 1))]]).reshape(-1, 3)

    def sample(X, Y):
        return cv2.remap(gs, np.clip(X, 0, W - 1).astype(np.float32),
                         np.clip(Y, 0, H - 1).astype(np.float32), cv2.INTER_LINEAR).reshape(X.shape)

    def rim_stats(x0, y0, r):
        rr = np.linspace(0.60 * r, 1.45 * r, max(12, int(0.9 * r)))
        prof = sample(x0 + np.outer(_CA, rr), y0 + np.outer(_SA, rr))
        rb = np.linspace(1.5 * r, 2.0 * r, 8)
        bg = np.median(sample(x0 + np.outer(_CA, rb), y0 + np.outer(_SA, rb)), axis=1)
        d = bg - prof.min(axis=1)
        return float(np.median(d)), float((d > 4).mean())

    def refine(x0, y0, r):
        rr = np.linspace(0.55 * r, 1.5 * r, max(16, int(1.4 * r)))
        prof = cv2.GaussianBlur(sample(x0 + np.outer(_CA, rr), y0 + np.outer(_SA, rr)), (1, 5), 0)
        rad = rr[prof.argmin(axis=1)]
        if roi_mode == "well":
            rb = np.linspace(1.5 * r, 2.0 * r, 8)
            bg = np.median(sample(x0 + np.outer(_CA, rb), y0 + np.outer(_SA, rb)), axis=1)
            depth = bg - prof.min(axis=1)
            strong = depth >= 0.5 * np.median(depth)
            m = np.median(rad[strong]) if strong.mean() > 0.3 else r
            win = (rr >= 0.85 * m) & (rr <= 1.15 * m)
            if win.sum() >= 3:
                pw = prof[:, win]
                rad = rr[win][pw.argmin(axis=1)]
                strong = (bg - pw.min(axis=1)) >= 0.5 * np.median(depth)
            rad = np.clip(np.where(strong, rad, m), 0.85 * m, 1.15 * m)
        pad = np.r_[rad[-9:], rad, rad[:9]]
        return np.array([np.median(pad[i:i + 19]) for i in range(NA)])

    S = np.array([(x0, y0, r, *rim_stats(x0, y0, r)) for x0, y0, r in C]).reshape(-1, 5)

    # ---------- 3. NMS (strongest rim wins) + rim verification ----------
    small_depth = noise = None
    if roi_mode == "well":
        hp = (gs - cv2.GaussianBlur(gs, (0, 0), 3))[roi]
        noise = float(1.4826 * np.median(np.abs(hp - np.median(hp)))) if hp.size else 0.0
        small_depth = max(SMALL_DEPTH_FLOOR, SMALL_DEPTH_K * noise)

        def valid(k):
            need = small_depth if k[2] <= SMALL_R_MAX else RIM_DEPTH_MIN
            return k[3] >= need and k[4] >= RIM_COV_MIN
        S = S[[valid(k) for k in S]].reshape(-1, 5) if len(S) else S
    kept = []
    for i in np.argsort(-(S[:, 3] * S[:, 4])):
        x, y, r = S[i, 0], S[i, 1], S[i, 2]
        if all(np.hypot(x - k[0], y - k[1]) > 0.55 * max(r, k[2]) for k in kept):
            kept.append(tuple(S[i]))
    n_nms = len(kept)
    if roi_mode != "well":
        kept = [k for k in kept if k[3] >= RIM_DEPTH_MIN and k[4] >= RIM_COV_MIN]
    if roi_mode == "well":
        kept = [k for k in kept if not any(b[2] > 2 * k[2] and np.hypot(k[0] - b[0], k[1] - b[1]) < b[2] - 0.5 * k[2]
                                           for b in kept)]

    # ---------- 4. refine contours ----------
    objs = []
    for x0, y0, r0, d, cov in kept:
        rad = refine(x0, y0, r0)
        pts = np.stack([x0 + rad * _CA, y0 + rad * _SA], 1)
        A = 0.5 * abs(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(np.roll(pts[:, 0], -1), pts[:, 1]))
        P = float(np.sum(np.hypot(*(np.roll(pts, -1, 0) - pts).T)))
        if A < AREA_MIN or 4 * np.pi * A / P ** 2 < CIRC_MIN:
            continue
        objs.append(dict(x=x0, y=y0, pts=pts, rim_depth=d, rim_cov=cov, r=float(rad.mean())))

    # ---------- 5. rasterise with overlap resolution (nearest normalised centre) ----------
    lab = np.zeros((H, W), np.int32)
    claim = np.full((H, W), np.inf, np.float32)
    for j, o in enumerate(objs, 1):
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [o["pts"].round().astype(np.int32)], 1)
        m = (m > 0) & roi
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        dist = np.hypot(xs - o["x"], ys - o["y"]) / o["r"]
        better = dist < claim[ys, xs]
        claim[ys[better], xs[better]] = dist[better]
        lab[ys[better], xs[better]] = j

    counts = np.bincount(lab.ravel(), minlength=len(objs) + 1)
    keep_ids = [j for j in range(1, len(objs) + 1) if counts[j] >= AREA_MIN]
    remap = np.zeros(len(objs) + 1, np.int32)
    for new, old in enumerate(keep_ids, 1):
        remap[old] = new
    lab = remap[lab]
    kept_objs = [objs[old - 1] for old in keep_ids]
    info = dict(roi_mode=roi_mode, well=well, roi=roi, n_candidates=int(len(C)), n_after_nms=int(n_nms),
                noise_grey=noise, small_rim_depth_min=small_depth)
    return lab, kept_objs, info


def measure(lab: np.ndarray, rim: list[tuple[float, float]] | None = None, um_per_px: float | None = None) -> pd.DataFrame:
    """Per-organoid morphometry on a label image (same formulas as v1.2)."""
    from scipy import ndimage as ndi

    recs = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):     # each organoid in its own small crop
        if sl is None:
            continue
        y0, x0 = sl[0].start, sl[1].start
        m = np.pad((lab[sl] == i).astype(np.uint8), 1)
        area = int(m.sum())
        if area == 0:
            continue
        cnt = max(cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
        cnt = cnt + np.array([x0 - 1, y0 - 1], np.int32)
        per = float(cv2.arcLength(cnt, True))
        (cx, cy), (MA, ma), _ = cv2.fitEllipse(cnt) if len(cnt) >= 5 else ((0, 0), (0, 0), 0)
        hull = cv2.convexHull(cnt)
        r = dict(id=i, centroid_x=round(float(cx), 1), centroid_y=round(float(cy), 1),
                 area_px2=area, eq_diameter_px=round(2 * np.sqrt(area / np.pi), 1), perimeter_px=round(per, 1),
                 circularity=round(min(1.0, 4 * np.pi * area / max(per, 1e-6) ** 2), 3),
                 solidity=round(area / max(cv2.contourArea(hull), 1), 3),
                 minor_axis_px=round(min(MA, ma), 1), major_axis_px=round(max(MA, ma), 1),
                 aspect_ratio=round(max(MA, ma) / max(min(MA, ma), 1e-6), 2))
        if rim is not None and i - 1 < len(rim):
            r["rim_depth_gray"], r["rim_coverage"] = round(rim[i - 1][0], 1), round(rim[i - 1][1], 2)
        if um_per_px:
            r["area_um2"] = round(area * um_per_px ** 2, 1)
            r["eq_diameter_um"] = round(r["eq_diameter_px"] * um_per_px, 1)
        recs.append(r)
    return pd.DataFrame(recs)


FIND_MAX_SIDE = 2000    # the well search costs ~size^2, so it runs on a reduced copy of big photos


def _find_well_fast(g: np.ndarray) -> dict | None:
    """find_well on a copy at most FIND_MAX_SIDE across; coordinates returned in full-size pixels."""
    f = max(g.shape) / FIND_MAX_SIDE
    if f <= 1:
        return find_well(g)
    small = cv2.resize(g, (round(g.shape[1] / f), round(g.shape[0] / f)), interpolation=cv2.INTER_AREA)
    w = find_well(small)
    if w is None:
        return None
    return {k: (v * f if k in ("cx", "cy", "r", "r_wall") else v) for k, v in w.items()}


def choose_scale(g: np.ndarray, roi: str = "auto") -> tuple[float, str, dict | None]:
    """Scale factor that brings this photo to the size the detector was tuned at."""
    field = _lit_field(g)
    field_r = float(np.sqrt((field > 0).sum() / np.pi))
    well = None if roi == "field" else _find_well_fast(g)
    mode = "field"
    if well is not None:
        if roi == "well" or np.pi * well["r"] ** 2 < WELL_VS_FIELD * (field > 0).sum():
            mode = "well"
    elif roi == "well":
        raise ValueError("No well found in this photo. Choose 'whole field' as the region instead.")
    # size of the well in pixels: the well itself if found, otherwise the lit field (often the same disc)
    have = well["r"] if well is not None else field_r
    if have <= 0:
        return 1.0, mode, well
    lo, hi = TUNED_R
    s = 1.0 if lo <= have <= hi else (lo / have if have < lo else hi / have)
    return float(np.clip(s, *SCALE_LIMITS)), mode, well


def segment(gray: np.ndarray, roi: str = "auto", well_diameter_mm: float | None = None,
            um_per_px: float | None = None):
    """Segment organoids in one well photo at any resolution.

    Returns (labels at the photo's own size, per-organoid table, summary dict).
    The summary includes the count normalised by the analysed well area.
    """
    g = np.asarray(gray)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
    if g.dtype != np.uint8:
        lo, hi = np.percentile(g, [0.1, 99.9])
        g = (np.clip((g.astype(np.float32) - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8)
    H, W = g.shape
    s, mode, well0 = choose_scale(g, roi)
    if s == 1.0:
        work = g
    else:
        size = (max(1, round(W * s)), max(1, round(H * s)))
        work = cv2.resize(g, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # at the tuned size, decide the region exactly as v1.2 does; after rescaling, use the mode found here
        lab_s, objs, info = _detect(work, roi if s == 1.0 else mode)

    if s == 1.0:
        lab, roi_mask = lab_s, info["roi"]
    else:
        lab = cv2.resize(lab_s.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        roi_mask = cv2.resize(info["roi"].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        lab[~roi_mask] = 0
        # an organoid can vanish when upsampled back only if it was a single pixel; keep ids contiguous
        ids = np.unique(lab[lab > 0])
        remap = np.zeros(int(lab_s.max()) + 1, np.int32)
        remap[ids] = np.arange(1, len(ids) + 1)
        objs = [objs[i - 1] for i in ids]
        lab = remap[lab]

    well = info["well"]
    if well is not None and s != 1.0:
        well = {k: (v / s if k in ("cx", "cy", "r", "r_wall") else v) for k, v in well.items()}
    if well is None:
        well = well0          # found on the original photo when choosing the scale (field mode skips the search)
    if well_diameter_mm and not um_per_px:
        # v1.2 calibrated only in "well" mode; here any detected well works, including photos where
        # the well wall bounds the lit field (analysed as "field", same disc)
        if well is None:
            raise ValueError("A well diameter needs a visible well edge, and none was found in this photo.")
        um_per_px = well_diameter_mm * 1000 / (2 * well["r"])

    table = measure(lab, [(o["rim_depth"], o["rim_cov"]) for o in objs], um_per_px)
    roi_px = int(roi_mask.sum())
    n = int(lab.max())
    total_area = float(table["area_px2"].sum()) if n else 0.0
    summary = dict(image_size=[W, H], analysed_at_scale=round(s, 4), roi_mode=info["roi_mode"],
                   n_candidates=info["n_candidates"], n_after_nms=info["n_after_nms"], n_organoids=n,
                   roi_area_px2=roi_px, total_area_px2=total_area,
                   pct_well_covered=round(100 * total_area / max(roi_px, 1), 2), um_per_px=um_per_px)
    # density is per mm2 of WELL: the part of the well disc inside the photo, not the analysed region
    # (which leaves out a thin rim along the wall), so a fully visible well counts its full area
    area_px = roi_px
    if well is not None:
        summary["well"] = dict(cx=round(well["cx"], 1), cy=round(well["cy"], 1), r_floor_px=round(well["r"], 1),
                               r_wall_px=round(well["r_wall"], 1), used_as_roi=info["roi_mode"] == "well")
        full = np.pi * well["r"] ** 2
        area_px = int(well_mask((H, W), well, margin_frac=0.0).sum())
        summary["well_area_in_photo_px2"] = area_px
        summary["well_visible_fraction"] = round(min(1.0, area_px / full), 3)
    if um_per_px:
        area_mm2 = area_px * (um_per_px / 1000) ** 2
        summary["analysed_area_mm2"] = round(area_mm2, 4)
        summary["organoids_per_mm2"] = round(n / area_mm2, 2) if area_mm2 else None
        summary["total_area_um2"] = round(total_area * um_per_px ** 2, 1)
    if summary.get("well_visible_fraction"):
        summary["organoids_per_whole_well"] = round(n / summary["well_visible_fraction"], 1)
    if info["small_rim_depth_min"] is not None:
        summary["small_organoids"] = dict(noise_grey=round(info["noise_grey"], 2),
                                          rim_depth_min=round(info["small_rim_depth_min"], 1),
                                          max_radius_px_at_reference=SMALL_R_MAX)
    return lab, table, summary
