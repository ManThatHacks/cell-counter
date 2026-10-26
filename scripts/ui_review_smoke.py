"""Check the tiled viewer and review mode on one image in a headless browser.

Usage: python scripts/ui_review_smoke.py URL IMAGE_NAME [--decide]
Without --decide, review-mode decisions are not sent (skip only), so no labels are written.
"""
import sys
import time

from playwright.sync_api import sync_playwright

url, name = sys.argv[1], sys.argv[2]
decide = "--decide" in sys.argv
errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 900})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    t = time.time()
    pg.goto(url)
    pg.wait_for_selector("#imageList li")
    pg.locator("#imageList li", has_text=name).click()
    pg.wait_for_function(f"S.C && S.C.name === '{name}' && S.img && S.img.contours", timeout=180000)
    time.sleep(1.5)
    print(f"opened with outlines in {time.time() - t:.1f}s; tiles cached: {pg.evaluate('tiles.size')}")
    heap = pg.evaluate("performance.memory ? Math.round(performance.memory.usedJSHeapSize / 1e6) : -1")
    print("JS heap MB:", heap)
    box = pg.locator("#viewer").bounding_box()
    pg.screenshot(path=f"results/ui/{name}_overview.png", clip=box)

    # hover detection works from outlines: zoom on a positive cell and hover it
    i = pg.evaluate("S.C.positive.findIndex(Boolean)")
    pg.evaluate(f"() => {{ S.view.scale = 3; S.view.ox = {box['width']}/2 - S.C.x[{i}]*3; S.view.oy = {box['height']}/2 - S.C.y[{i}]*3; render(); }}")
    time.sleep(1.5)
    pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    time.sleep(0.3)
    print("hover:", pg.inner_text("#hoverInfo") if pg.is_visible("#hoverInfo") else "(nothing)")

    # review mode
    pg.click("#reviewBtn")
    time.sleep(1.5)
    print("review bar:", pg.inner_text("#rbCount"), "|", pg.inner_text("#rbState"))
    pg.screenshot(path=f"results/ui/{name}_review.png", clip=box)
    for _ in range(3):
        pg.keyboard.press("y" if decide else "ArrowRight")
        time.sleep(0.4)
    print("after 3 steps:", pg.inner_text("#rbCount"), "|", pg.inner_text("#statFix") or "(no decisions recorded)")
    pg.keyboard.press("Escape")
    time.sleep(0.3)
    print("review bar hidden after Esc:", pg.is_hidden("#reviewBar"))
    b.close()
print("browser errors:", errors or "none")
