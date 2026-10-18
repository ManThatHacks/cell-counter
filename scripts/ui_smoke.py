"""Drive the app in a headless browser like a user would; save screenshots.

Usage: python scripts/ui_smoke.py URL IMAGE [IMAGE ...]
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

url, images = sys.argv[1], sys.argv[2:]
out = Path("results/ui")
out.mkdir(parents=True, exist_ok=True)
errors = []

with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page(viewport={"width": 1500, "height": 900})
    page.on("console", lambda m: m.type == "error" and errors.append(m.text))
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.screenshot(path=out / "0_empty.png")

    t = time.time()
    page.set_input_files("#fileInput", images)
    page.wait_for_selector("#right:not([hidden])", timeout=300_000)
    page.wait_for_function("document.querySelectorAll('#imageList .chip.run').length === 0", timeout=600_000)
    print(f"upload -> all analyzed and first image shown: {time.time() - t:.0f}s")
    time.sleep(1)
    page.screenshot(path=out / "1_loaded.png")
    print("stats:", page.inner_text(".stats").replace("\n", " "))

    # zoom into the centre, then click a few cells to switch them
    box = page.locator("#viewer").bounding_box()
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    page.mouse.move(cx, cy)
    for _ in range(3):
        page.mouse.wheel(0, -300)
    time.sleep(0.3)
    before = page.inner_text("#statPos")
    switched = 0
    for dx, dy in [(0, 0), (90, 20), (-80, 70), (140, -90), (-120, -60), (40, 130)]:
        page.mouse.move(cx + dx, cy + dy)
        info = page.inner_text("#hoverInfo") if page.is_visible("#hoverInfo") else ""
        if info.startswith("Cell"):
            page.mouse.click(cx + dx, cy + dy)
            switched += 1
    time.sleep(0.5)
    print(f"switched {switched} cells; positive count {before} -> {page.inner_text('#statPos')};",
          page.inner_text("#statFix"))
    page.screenshot(path=out / "2_zoom_switched.png")
    import json, urllib.request
    st = json.load(urllib.request.urlopen(url + "/api/state"))
    shown = [i for i in st["images"] if i["name"] == page.inner_text("#imgTitle")][0]
    print("server says corrected:", shown["summary"]["n_corrected"])

    # undo one, move the slider
    page.keyboard.press("z")
    time.sleep(0.3)
    print("after undo:", page.inner_text("#statFix"))
    s = page.locator("#slider")
    sb = s.bounding_box()
    page.mouse.click(sb["x"] + sb["width"] * 0.7, sb["y"] + sb["height"] / 2)
    time.sleep(0.5)
    print("after slider:", page.inner_text("#statPct"), "| threshold", page.inner_text("#sliderVal"),
          "|", page.inner_text("#sliderHint"))
    page.screenshot(path=out / "3_slider.png")
    page.click("#resetAuto")
    time.sleep(1.5)
    print("back to automatic:", page.inner_text("#statPct"))

    # review, then learn
    page.click("#approveBtn")
    time.sleep(2)
    page.click("#learnBtn")
    try:
        page.wait_for_selector("#scorecard:not([hidden])", timeout=120_000)
    except Exception:  # noqa: BLE001 - an error toast explains why
        pass
    time.sleep(1)
    if page.is_visible("#scorecard"):
        print("scorecard:", page.inner_text("#scorecard").replace("\n", " "))
    if page.is_visible("#toast"):
        print("toast:", page.inner_text("#toast"))
    page.screenshot(path=out / "4_learned.png")
    b.close()

print("browser errors:", errors or "none")
