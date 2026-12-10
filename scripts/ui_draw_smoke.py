"""Use every organoid drawing tool with real mouse movements; check counts; undo everything.

Usage: python scripts/ui_draw_smoke.py URL IMAGE_NAME [SCREENSHOT_DIR]
(use a scratch copy of a workspace: the edits are undone at the end, but they are real)
"""
import math
import sys
import time

from playwright.sync_api import sync_playwright

url, name = sys.argv[1], sys.argv[2]
shots = sys.argv[3] if len(sys.argv) > 3 else None
errors = []


def count(pg):
    return int(pg.inner_text("#stat1"))


with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 900})
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.on("console", lambda m: m.type == "error" and errors.append(m.text))
    pg.goto(url)
    pg.click(".tool[data-tool=organoids]")
    pg.wait_for_function("S.tool === 'organoids' && S.images.length", timeout=60000)
    pg.locator("#imageList li", has_text=name).click()
    pg.wait_for_function(f"S.C && S.C.name === '{name}' && S.img && S.img.contours", timeout=120000)
    time.sleep(1)
    box = pg.locator("#viewer").bounding_box()
    print("palette visible:", pg.is_visible("#editbar"), "| buttons:", pg.inner_text("#editbar").replace("\n", " "))

    def scr(x, y):
        v = pg.evaluate("S.view")
        return box["x"] + v["ox"] + x * v["scale"], box["y"] + v["oy"] + y * v["scale"]

    def trace(pts):
        pg.mouse.move(*scr(*pts[0])); pg.mouse.down()
        for q in pts[1:]:
            pg.mouse.move(*scr(*q), steps=2)
        pg.mouse.up()
        time.sleep(1.2)

    def ring(cx, cy, r, n=40):
        return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n + 1)]

    def wait_settle():
        pg.wait_for_function("S.img && S.img.contours", timeout=30000); time.sleep(0.4)

    n0 = count(pg)
    # largest organoid and an empty spot on the floor away from every organoid
    info = pg.evaluate("""() => {
        const C = S.C, d = C.diameter, n = d.length; let big = 0;
        for (let i = 1; i < n; i++) if (d[i] > d[big]) big = i;
        const well = C.well; let spot = null;
        for (let t = 0; t < 4000 && !spot; t++) {
            const a = Math.random() * 2 * Math.PI, r = Math.sqrt(Math.random()) * well.r_floor_px * 0.7;
            const x = well.cx + r * Math.cos(a), y = well.cy + r * Math.sin(a);
            let ok = true; for (let i = 0; i < n; i++) if (Math.hypot(C.x[i] - x, C.y[i] - y) < 120) { ok = false; break; }
            if (ok) spot = [x, y];
        }
        const px = C.pixel_size_um || 1;
        return { bx: C.x[big], by: C.y[big], br: d[big] / 2 / px, spot };
    }""")
    # zoom so a 60 px organoid is comfortable to trace
    pg.evaluate(f"() => {{ S.view.scale = 1.2; S.view.ox = {box['width']}/2 - {info['spot'][0]}*1.2; S.view.oy = {box['height']}/2 - {info['spot'][1]}*1.2; render(); }}")
    time.sleep(0.8)

    pg.keyboard.press("2")
    print("draw hint:", pg.inner_text("#legendHint"))
    trace(ring(*info["spot"], 30)); wait_settle()
    n1 = count(pg)
    print(f"Draw:   {n0} -> {n1}", "| drawn objects:", pg.evaluate("S.C.corrected.filter(Boolean).length"))
    if shots:
        pg.screenshot(path=f"{shots}/draw_added.png", clip=box)

    pg.keyboard.press("6")
    pg.mouse.click(*scr(*info["spot"])); wait_settle()
    print(f"Erase:  {n1} -> {count(pg)}")
    pg.keyboard.press("z"); time.sleep(1.5); wait_settle()
    print(f"Undo:   -> {count(pg)}")

    # split the biggest organoid, then join the halves back
    bx, by, br = info["bx"], info["by"], info["br"]
    pg.evaluate(f"() => {{ S.view.scale = 1.5; S.view.ox = {box['width']}/2 - {bx}*1.5; S.view.oy = {box['height']}/2 - {by}*1.5; render(); }}")
    time.sleep(0.8)
    pg.keyboard.press("4")
    before = count(pg)
    trace([(bx, by - 1.6 * br), (bx, by), (bx, by + 1.6 * br)]); wait_settle()
    print(f"Split:  {before} -> {count(pg)}")
    if shots:
        pg.screenshot(path=f"{shots}/draw_split.png", clip=box)
    pg.keyboard.press("5")
    before = count(pg)
    trace([(bx - 0.5 * br, by), (bx + 0.5 * br, by)]); wait_settle()
    print(f"Join:   {before} -> {count(pg)}")

    pg.keyboard.press("3")
    d_before = pg.evaluate(f"() => {{ const C = S.C; let k = 0, m = 1e9; for (let i = 0; i < C.x.length; i++) {{ const q = Math.hypot(C.x[i] - {bx}, C.y[i] - {by}); if (q < m) {{ m = q; k = i; }} }} return C.diameter[k]; }}")
    trace(ring(bx, by, br * 0.7)); wait_settle()
    d_after = pg.evaluate(f"() => {{ const C = S.C; let k = 0, m = 1e9; for (let i = 0; i < C.x.length; i++) {{ const q = Math.hypot(C.x[i] - {bx}, C.y[i] - {by}); if (q < m) {{ m = q; k = i; }} }} return C.diameter[k]; }}")
    print(f"Redraw: diameter {d_before:.0f} -> {d_after:.0f} (traced at 70% size), count {count(pg)}")

    # a bad gesture gives a message, not a crash
    pg.keyboard.press("4")
    pg.evaluate("fitView()"); time.sleep(0.5)
    H = pg.evaluate("S.img.H")
    trace([(80, H / 2), (140, H / 2)])                       # on the plate, left of the well: touches nothing
    print("bad split message:", pg.inner_text("#toast") if pg.is_visible("#toast") else "(none)")

    pg.keyboard.press("Escape")
    print("Esc back to clicking:", pg.evaluate("S.mode"))
    for _ in range(8):
        if not pg.evaluate("S.undo.length"):
            break
        pg.keyboard.press("z"); time.sleep(1.5)
    wait_settle()
    print(f"Undo all: -> {count(pg)} (started at {n0})")
    b.close()
print("browser errors:", errors or "none")
