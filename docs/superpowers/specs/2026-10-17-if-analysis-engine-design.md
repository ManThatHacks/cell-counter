# IF Analysis Engine — Design (Piece 1 of 5)

Date: 2026-10-17
Status: Approved in brainstorming, pending written-spec review

## Context

Long-term goal: a user-friendly app (local web app first) that lets everyday lab
engineers and bench workers analyze immunofluorescence (IF) tissue images, review
and correct results interactively, and have those corrections retrain the models so
mistakes drop over time. Existing tools are either not interactive or too complex
for non-technical users.

The project is split into five pieces, each with its own spec → plan → build cycle:

1. **Analysis engine** (this spec) — headless Python: image in, results folder out.
2. **Learning loop** — store corrections, retrain a positivity classifier, fine-tune
   Cellpose on corrected outlines, version models per marker, measure each model
   against held-out corrections.
3. **App server** — FastAPI service wrapping the engine; GPU job queue; project,
   image and result storage.
4. **App interface** — browser UI: drag-in images, pan/zoom viewer, click to flip
   calls, paint/erase outlines, plain-language results and export. Technical
   settings hidden behind defaults.
5. **Sharing** — run on one lab GPU machine, accessed from browsers, user accounts.

Pieces 2–4 must plug into this engine without changes to it.

## Scope of this spec

In scope:
- Input: multichannel TIFF / OME-TIFF, single fields of view (≈2000×2000 px or
  smaller), 20x, DAPI + one marker.
- Tissue-vs-background mask from DAPI.
- Nucleus segmentation with Cellpose-SAM (Cellpose ≥ 4, `cpsam` model).
- Per-run measurement compartment: nucleus, cytoplasm ring, or membrane ring.
- Per-cell measurements and a positive/negative call via threshold.
- Results folder per image, batch summary, QC overlay.
- Correction file formats (written later by the app; defined and readable here).

Out of scope (later pieces): classifier training, Cellpose fine-tuning, any UI,
web server, multi-user, whole-slide images, multiple markers, tissue sub-regions
(epithelium/stroma, polyp/normal).

## Environment

- Windows 11, Python 3.12, dedicated virtual environment in `Image analysis/.venv`.
- PyTorch with CUDA, Cellpose ≥ 4, tifffile, scikit-image, scipy, numpy, pandas,
  pyarrow, pydantic, PyYAML, matplotlib, pytest.
- GPU: RTX 3060 Laptop, 6 GB. Full 2000×2000 fields fit; engine falls back to
  overlapping tiles if GPU memory runs out, and to CPU (with a warning) if no GPU.

## Architecture

Package `ifseg` in `Image analysis/`. One public entry point:

```python
analyze(image_path, settings) -> ResultPaths   # writes results/<image_name>/
analyze_batch(folder, settings) -> batch summary path
```

Plus a CLI wrapper (`python -m ifseg analyze ...`, `python -m ifseg batch ...`).

Modules, run in sequence, each testable alone:

| Module | Purpose | Input → Output |
|---|---|---|
| `io.py` | Load TIFF, select channels by name or index, read pixel size (µm/px) | path, settings → DAPI array, marker array, pixel size, channel names |
| `segment.py` | Cellpose-SAM nuclei on DAPI (GPU, tiled fallback); drop nuclei whose centroid is outside the tissue mask | DAPI, mask → label image (int32, 0 = background) |
| `tissue.py` | Tissue mask. Default `nuclei`: join nuclei closer than `gap_um` (30), add a `margin_um` (5) rim, fill holes, drop specks below min area. Option `intensity`: blur DAPI → Otsu → fill holes. *Revised 2026-10-18:* Otsu dropped sparse stroma on ORION-CRC (1,737 real cells excluded in one field), because it always splits a field in two even when it is all tissue. | nuclei labels (or DAPI) → boolean mask |
| `compartments.py` | Build measurement regions per cell: `nucleus` (the label), `cytoplasm` (ring from expanding labels by N px, minus nucleus), `membrane` (outermost `membrane_ring_px` of that `cytoplasm_ring_px` expansion) | labels, compartment, ring widths → compartment label image |
| `measure.py` | Per-cell features on the marker channel, with local background subtracted | compartment labels, marker, pixel size → feature table |
| `call.py` | Positive/negative decision behind a `Caller` interface | feature table → call + score columns |
| `settings.py` | Pydantic model of all run settings with defaults; load/save YAML | YAML ↔ Settings |
| `pipeline.py` | Orchestrates steps, writes outputs, collects warnings | path, settings → results folder |

### The `Caller` interface

```python
class Caller(Protocol):
    name: str
    def fit(self, features: pd.DataFrame, **kw) -> None: ...      # optional
    def predict(self, features: pd.DataFrame) -> pd.DataFrame: ... # columns: positive (bool), score (float)
```

Implementations in this piece:
- `FixedThreshold(feature, cutoff)` — positive if feature ≥ cutoff.
- `ControlThreshold(feature, percentile=99)` — `fit` on cells from images flagged
  as negative controls; cutoff = that percentile; applied to the whole batch.
- `AutoThreshold(feature, k=3)` — per-image cutoff from the signal-free cells:
  lowest density peak of the cell intensities plus `k` robust widths, the width
  measured on the peak's lower side (median absolute deviation). Warns when fewer
  than 5% of cells sit at or below the peak.
  *Revised 2026-10-18:* the original two-population mixture failed on real Ki67
  (ORION-CRC colon), where positives spread continuously above a tight negative
  peak with no second peak; it gave negative cutoffs and ~100% positive calls.

Score = signed distance from cutoff, scaled to [0, 1] by a logistic, so the app can
sort “least certain” cells first. Piece 2 adds a trained classifier as another
`Caller` with no other changes.

### Settings (defaults)

```yaml
dapi_channel: "DAPI"        # name or 0-based index
marker_channel: 1           # name or 0-based index
pixel_size_um: null         # null = read from metadata
compartment: nucleus        # nucleus | cytoplasm | membrane
cytoplasm_ring_px: 6
membrane_ring_px: 2
tissue:
  method: nuclei            # nuclei | intensity
  gap_um: 30
  margin_um: 5
  blur_sigma_px: 4          # intensity method only
  min_object_area_um2: 5000
  fill_holes: true
segmentation:
  model: cpsam
  diameter_px: null         # null = Cellpose-SAM default (scale-free)
  use_gpu: true
  tile_on_oom: true
measure:
  background: local_ring    # local_ring | tissue_median | none
  background_ring_px: 10
call:
  method: control           # control | auto | fixed
  feature: mean
  percentile: 99
  cutoff: null              # used when method = fixed
control_images: []          # file names in the batch flagged as negative controls
```

## Outputs (the contract with later pieces)

```
results/<image_name>/
  labels.tif             # int32 nucleus label image; value = permanent cell_id
  tissue_mask.tif        # uint8 0/1
  cells.parquet          # one row per cell (+ cells.csv export on request)
  summary.json
  overlay.png            # DAPI (blue) + marker (green), outlines colored by call
  settings.yaml          # exact settings used
  corrections.jsonl      # written later by the app (format defined below)
  labels_corrected.tif   # written later by the app (corrected outlines)
results/batch_summary.csv
```

`cells.parquet` columns: `cell_id, x_um, y_um, area_um2, mean, median, p90,
integrated, background, call_method, positive, score`.

`summary.json` fields: `image, n_cells, n_positive, pct_positive,
tissue_area_mm2, positive_per_mm2, cutoff, call_method, settings_hash,
engine_version, cellpose_version, model_name, warnings[], status`.

### Corrections (defined here, written by the app in piece 4)

- **Call flips:** append-only `corrections.jsonl`, one JSON object per line:
  `{"cell_id": 123, "action": "set_positive" | "set_negative" | "remove",
  "user": "...", "timestamp": "ISO-8601", "labels_version": "<hash of labels.tif>"}`.
  The latest entry per cell wins.
- **Outline fixes:** saved as `labels_corrected.tif`; never overwrite `labels.tif`.
- **Final result** = engine output with corrections applied. The engine provides
  `apply_corrections(results_dir) -> DataFrame` so every consumer gets the same answer.
- **Reruns:** if a rerun changes `labels.tif`, each old correction moves to the new
  cell whose overlap with the old cell is IoU ≥ 0.5. Unmatched corrections are kept
  and flagged (`status: "unmatched"`) for review, never dropped.

## Error handling

Stop before GPU work, with an actionable message, when:
- a named channel is missing (message lists the available channel names);
- the tissue mask is empty;
- the file cannot be read as a multichannel image.

Record as warnings in `summary.json` and continue when:
- pixel size is missing (areas reported in px²; densities omitted);
- fewer than 50 cells are found;
- more than 1% of marker pixels inside tissue are saturated;
- running on CPU or in tiled mode;
- the auto threshold finds very few signal-free cells.

In batch mode, a failed image gets `status: "failed"` with the error message in
`batch_summary.csv`; the remaining images still run.

## Testing

1. **Synthetic unit tests (no GPU, seconds):** generated images with known tissue
   area, known nuclei and known positive cells. Checks: tissue area within 3%;
   compartment rings have the expected pixel counts; measurement means match the
   values painted in; each `Caller` recovers the known positives at a known cutoff;
   correction application and IoU remapping behave as specified. Segmentation is
   stubbed with the ground-truth labels in these tests.
2. **Integration test (GPU, marked slow):** one small public IF image through the
   full pipeline with Cellpose-SAM; checks all outputs exist, IDs are consistent
   across `labels.tif` and `cells.parquet`, and summary counts match the table.
3. **Visual review:** QC overlays on public images shown to the user, with the code
   and output that produced them, before each step is called done.

Development data: public fluorescence tissue images (e.g. Image Data Resource,
Human Protein Atlas) until the user's own TIFFs, including a negative control, are
available.

## Success criteria

- `analyze` produces a complete results folder for a 2000×2000 DAPI + marker TIFF
  in under 1 minute on the RTX 3060.
- All synthetic tests pass; integration test passes on GPU.
- The user agrees, from QC overlays, that nuclei outlines and positive calls look
  right on development images.
- Correction files written by hand are applied correctly by `apply_corrections`.
