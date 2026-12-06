"""Screenshots for the website, from public/synthetic images only.

Start a server on public data first, e.g.
    python -m ifseg.app --workspace workspace --organoids workspace_organoid_demo --port 8010 --no-browser
then:
    python scripts/site_screenshots.py http://127.0.0.1:8010 site/img
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

url, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
errors = []


def shot(pg, name, clip=None):
    pg.screenshot(path=str(out / f"{name}.jpg"), type="jpeg", quality=84, clip=clip)
    print("saved", name)


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1440, "height": 860}, device_scale_factor=1, color_scheme="light")
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.goto(url)
    pg.evaluate("localStorage.setItem('ifseg.tool','cells')")
    pg.reload()
    pg.wait_for_function("S.tool === 'cells' && S.C && S.img && S.img.contours", timeout=300000)
    time.sleep(2.5)
    shot(pg, "cells")

    # zoom on the densest positive area
    box = pg.locator("#viewer").bounding_box()
    pg.evaluate(f"""() => {{
        const n = S.C.x.length; let bx = 0, by = 0, best = -1;
        for (let k = 0; k < 400; k++) {{
            const i = Math.floor(Math.random() * n); if (!S.C.positive[i]) continue;
            let c = 0; for (let j = 0; j < n; j++) if (S.C.positive[j] && Math.abs(S.C.x[j]-S.C.x[i]) < 60 && Math.abs(S.C.y[j]-S.C.y[i]) < 60) c++;
            if (c > best) {{ best = c; bx = S.C.x[i]; by = S.C.y[i]; }}
        }}
        S.view.scale = 3.2; S.view.ox = {box['width']}/2 - bx*3.2; S.view.oy = {box['height']}/2 - by*3.2; render();
    }}""")
    time.sleep(2.5)
    shot(pg, "cells_zoom", clip=box)

    pg.click("#reviewBtn")
    time.sleep(2)
    shot(pg, "review", clip=box)
    pg.keyboard.press("Escape")

    pg.click(".tool[data-tool=organoids]")
    pg.wait_for_function("S.tool === 'organoids' && S.C && S.img && S.img.contours", timeout=120000)
    pg.locator("#imageList li", has_text="highres").click()
    pg.wait_for_function("S.C && S.C.name.includes('highres') && S.img && S.img.contours", timeout=120000)
    time.sleep(2.5)
    shot(pg, "organoids")
    b.close()
print("browser errors:", errors or "none")
