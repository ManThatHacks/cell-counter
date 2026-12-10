# Cell Counter

Counts marker-positive cells in fluorescence tissue images and organoids in brightfield well photos. You fix calls with a click, and the app learns from your corrections. It runs on your own computer, with no account and no upload.

**[Website and download](https://manthathacks.github.io/cell-counter/)** · Windows 10/11, free, version 0.9 beta

## Two tools

- **Cells (fluorescence).** Input: multichannel TIFF with a nuclear stain plus one marker. Every nucleus is outlined with [Cellpose-SAM](https://github.com/MouseLand/cellpose). The marker is measured in the nucleus, cytoplasm, or membrane, and each cell is called positive or negative from an automatic, adjustable cut-off.
- **Organoids (brightfield).** Input: one well per photo, any resolution. The detector comes from Organoid Analyzer v1.2, with photos rescaled to its tuned well size. Output: count, organoids per mm² of well, and size and shape per organoid.

## Learning from corrections

1. Click an object to flip its call, or use **Check one by one**, which shows the least certain objects first (keys Y and N).
   For organoids you can also draw by hand: **Draw** a missed one, **Redraw** a poor outline, **Split** two stuck together, **Join** pieces, or **Erase** debris (keys 1-6). Drawn outlines are replayed after re-analysis, and erased objects teach the model what is not an organoid.
2. Mark the image reviewed and press **Learn from my reviews**. A gradient-boosting classifier trains on per-image-normalised features.
3. The model replaces the threshold only if it agrees with you better on images it did not train on.

## Speed

Measured on one 2048 × 2048 px field:

| Hardware | Time |
|---|---|
| 6-core processor | about 12 minutes |
| NVIDIA RTX 3060 | about 30 seconds |

Organoid photos take under 20 seconds on a processor.

## Running from source

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU wheel
.venv\Scripts\pip install -e .[dev]
.venv\Scripts\python -m ifseg.app --data "%USERPROFILE%\Documents\Cell Counter"
.venv\Scripts\python -m pytest
```

To build the Windows download, run `python packaging/build_windows.py`. It writes a self-contained folder and zip to `dist/`: a relocatable Python, pinned packages, CPU PyTorch, and the Cellpose-SAM weights. The website lives in `site/`.

## Credits

- Cell outlines: Cellpose-SAM (Pachitariu, Rariden & Stringer, 2025).
- Organoid detection: Organoid Analyzer v1.2 by Hicham.
- Example tissue images: ORION colorectal cancer dataset (Lin et al., *Nature Cancer* 2023).

Cell Counter is research software, not a medical device.
