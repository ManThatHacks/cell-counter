"""Build the Windows download: a self-contained folder plus its zip.

    python packaging/build_windows.py [--out dist] [--no-zip]

Layout of the result (dist/Cell Counter/):
    Start Cell Counter.bat     launcher (data goes to Documents/Cell Counter)
    Add GPU support.bat        optional: swaps in the CUDA build of PyTorch
    READ ME FIRST.txt
    _runtime/python/           relocatable CPython (python-build-standalone, via uv) + all packages
    _runtime/models/cpsam      Cellpose-SAM weights, so nothing is downloaded at first use

Package versions are pinned to this project's .venv, except PyTorch, which is the
processor-only build (the PyPI wheel for Windows) to keep the download under 2 GB.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
MODEL = Path.home() / ".cellpose" / "models" / "cpsam"
NAME = "Cell Counter"
DEV_ONLY = {"ifseg", "pytest", "matplotlib", "httpx", "playwright", "pluggy", "iniconfig",
            "torchvision", "greenlet", "pyee", "contourpy", "cycler", "fonttools", "kiwisolver", "pyparsing"}


def base_python() -> Path:
    cfg = (ROOT / ".venv" / "pyvenv.cfg").read_text(encoding="utf-8")
    home = Path(re.search(r"^home\s*=\s*(.+)$", cfg, re.M).group(1).strip())
    if not (home / "python.exe").exists():
        sys.exit(f"Base Python not found at {home}")
    return home


def constraints(dst: Path) -> Path:
    out = subprocess.run(["uv", "pip", "freeze", "--python", str(VENV_PY)], capture_output=True, text=True, check=True).stdout
    keep = []
    for line in out.splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s]+)$", line.strip())
        if not m:
            continue
        name, ver = m.group(1), m.group(2)
        if name.lower().replace("_", "-") in DEV_ONLY:
            continue
        keep.append(f"{name}=={ver.split('+')[0]}")  # torch 2.11.0+cu128 -> 2.11.0 (CPU wheel on PyPI)
    p = dst / "constraints.txt"
    p.write_text("\n".join(keep) + "\n", encoding="utf-8")
    return p


def crlf_copy(src: Path, dst: Path) -> None:
    text = src.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\n", "\r\n")
    dst.write_bytes(text.encode("utf-8"))


def size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "dist"))
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    out = Path(a.out)
    app = out / NAME
    if app.exists():
        shutil.rmtree(app)
    rt = app / "_runtime"
    (rt / "models").mkdir(parents=True)

    print("1/5 copying Python", flush=True)
    py_dir = rt / "python"
    shutil.copytree(base_python(), py_dir, ignore=shutil.ignore_patterns("__pycache__", "EXTERNALLY-MANAGED"))
    py = py_dir / "python.exe"

    print("2/5 installing packages (pinned to the dev environment, PyTorch for processor)", flush=True)
    cons = constraints(out)
    env = {**os.environ, "PYTHONNOUSERSITE": "1"}
    subprocess.run(["uv", "pip", "install", "--python", str(py), "--break-system-packages", "--no-cache",
                    "--compile-bytecode", "-c", os.path.relpath(cons, ROOT), "."], check=True, env=env, cwd=ROOT)

    # C++ headers/CMake files are only for compiling extensions: thousands of files and the
    # longest paths in the zip (Windows' built-in unzip fails past 260 characters)
    sp = py_dir / "Lib" / "site-packages"
    for d in (sp / "torch" / "include", sp / "torch" / "share"):
        shutil.rmtree(d, ignore_errors=True)

    print("3/5 adding the Cellpose-SAM model", flush=True)
    shutil.copy2(MODEL, rt / "models" / "cpsam")

    print("4/5 adding launchers and notes", flush=True)
    for f in (HERE / "windows").iterdir():
        if f.suffix in (".bat", ".txt"):
            crlf_copy(f, app / f.name)
    (app / "VERSION.txt").write_text(f"{NAME} {version}\r\n", encoding="utf-8")
    # "Add GPU support" swaps in the CUDA wheel of exactly this PyTorch version
    torch_pin = next(ln for ln in cons.read_text(encoding="utf-8").splitlines() if ln.startswith("torch=="))
    (rt / "gpu-requirements.txt").write_text(torch_pin + "\n", encoding="utf-8")

    print(f"   folder: {app}  ({size(app) / 1e9:.2f} GB)")
    if a.no_zip:
        return
    print("5/5 zipping", flush=True)
    z = out / f"CellCounter-{version}-windows.zip"
    if z.exists():
        z.unlink()
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as zf:
        for f in sorted(app.rglob("*")):
            if f.is_file():
                zf.write(f, Path(NAME) / f.relative_to(app))
    print(f"   zip: {z}  ({z.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
