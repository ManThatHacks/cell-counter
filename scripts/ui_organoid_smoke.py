"""Drive the organoid tool in a headless browser; save screenshots; leave no labels behind.

Usage: python scripts/ui_organoid_smoke.py URL
"""
import sys
import time

from playwright.sync_api import sync_playwright

url = sys.argv[1]
errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 900})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.goto(url)
    pg.click(".tool[data-tool=organoids]")
    pg.wait_for_function("S.tool === 'organoids' && S.C && S.img && S.img.contours", timeout=120000)
    time.sleep(1.5)
    print("tab:", pg.inner_text(".tool.on").replace("\n", " "))
    print("list:", " | ".join(x.replace("\n", " ") for x in pg.locator("#imageList li").all_inner_texts()))
    print("plate:", pg.locator("#plateSel option:checked").inner_text(), "| region:", pg.locator("#roiSel option:checked").inner_text())
    print("stats:", " | ".join(f"{pg.inner_text(f'#stat{k}')} {pg.inner_text(f'#stat{k}l')}" for k in range(1, 5)))
    print("slider:", pg.inner_text("#sliderTitle"), "| feature:", pg.locator("#featureSel option:checked").inner_text(),
          "|", pg.inner_text("#sliderLo"), "…", pg.inner_text("#sliderHi"))
    print("toolbar: fluorescence buttons hidden:", pg.locator(".tbtn.fluo").first.is_hidden(), "| brightness label:", pg.inner_text("#gainLabel"))
    box = pg.locator("#viewer").bounding_box()
    pg.screenshot(path="results/ui/organoid_overview.png", clip=box)

    # open the high-resolution well, zoom on an organoid, hover it
    pg.locator("#imageList li", has_text="highres").click()
    pg.wait_for_function("S.C && S.C.name.includes('highres') && S.img && S.img.contours", timeout=120000)
    time.sleep(1)
    pg.evaluate(f"() => {{ const i = 0; S.view.scale = 0.9; S.view.ox = {box['width']}/2 - S.C.x[i]*0.9; S.view.oy = {box['height']}/2 - S.C.y[i]*0.9; render(); }}")
    time.sleep(1.5)
    pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    time.sleep(0.3)
    print("hover:", pg.inner_text("#hoverInfo") if pg.is_visible("#hoverInfo") else "(nothing)")
    pg.screenshot(path="results/ui/organoid_zoom.png", clip=box)

    # size slider moves the count; then back to automatic
    before = pg.inner_text("#stat1")
    sb = pg.locator("#slider").bounding_box()
    pg.mouse.click(sb["x"] + sb["width"] * 0.6, sb["y"] + sb["height"] / 2)
    time.sleep(0.6)
    print(f"slider at 60%: counted {before} -> {pg.inner_text('#stat1')} (cutoff {pg.inner_text('#sliderVal')})")
    pg.click("#resetAuto")
    time.sleep(1.5)
    print("back to automatic:", pg.inner_text("#stat1"))

    # review mode wording (skip only: no labels written)
    pg.click("#reviewBtn")
    time.sleep(0.8)
    print("review:", pg.inner_text("#rbCount"), "|", pg.inner_text("#rbState"), "| buttons:", pg.inner_text("#rbYes"), "/", pg.inner_text("#rbNo"))
    pg.keyboard.press("ArrowRight")
    pg.keyboard.press("Escape")

    # switch back to cells and forth again
    pg.click(".tool[data-tool=cells]")
    pg.wait_for_function("S.tool === 'cells' && S.C && S.img", timeout=180000)
    time.sleep(1)
    print("cells tab:", pg.inner_text("#imgTitle"), "|", pg.inner_text("#stat1"), pg.inner_text("#stat1l"),
          "| channels box shown:", pg.is_visible("#settingsBox"), "| plate box hidden:", pg.is_hidden("#plateBox"))
    print("gpu select:", pg.locator("#gpuSel option:checked").inner_text(), "| enabled:", pg.is_enabled("#gpuSel"))
    pg.click(".tool[data-tool=organoids]")
    pg.wait_for_function("S.tool === 'organoids' && S.C", timeout=60000)
    print("back to organoids:", pg.inner_text("#imgTitle"))
    b.close()
print("browser errors:", errors or "none")
