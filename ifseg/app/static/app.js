"use strict";
// Cell Counter front end: one image at a time on a canvas, outlines coloured by call,
// click to switch a cell, slider to move the threshold, buttons to review and learn.

const $ = (id) => document.getElementById(id);
let savedTool = "cells";
try { savedTool = localStorage.getItem("ifseg.tool") || "cells"; } catch (_) {}
const S = {
  tool: savedTool === "organoids" ? "organoids" : "cells", words: {}, plates: {},
  images: [], settings: null, model: null, strictness: 0.5, sel: null,
  layers: { dapi: true, marker: true, outlines: true },
  view: { scale: 1, ox: 0, oy: 0 },
  img: null,   // pixel data of the selected image
  C: null,     // cell table of the selected image
  undo: [],
  mode: "switch",   // organoids: switch | add | redraw | split | join | erase
};
const COLORS = { pos: [255, 212, 0, 255], neg: [154, 163, 173, 200], fix: "#ff3db8" };

// ---------- helpers -------------------------------------------------------------------
// every API request names the tool it is for (?ws=cells or ?ws=organoids)
const withTool = (p) => (p.startsWith("/api/") && !/[?&]ws=/.test(p) ? p + (p.includes("?") ? "&" : "?") + "ws=" + S.tool : p);
async function api(path, opts = {}) {
  const r = await fetch(withTool(path), opts);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.headers.get("content-type")?.includes("json") ? r.json() : r;
}
const post = (p, body) => api(p, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body ?? {}) });
const put = (p, body) => api(p, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

let toastTimer;
function toast(msg, err = false) {
  const t = $("toast");
  t.textContent = msg; t.className = err ? "err" : ""; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), err ? 7000 : 3500);
}
const fmt = (x, d = 0) => (x == null || Number.isNaN(x) ? "–" : Number(x).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d }));

// ---------- state & image list ------------------------------------------------------------
async function refreshState() {
  const st = await api("/api/state");
  if (st.tool !== S.tool) return st;              // the user switched tools while this was loading
  S.images = st.images; S.settings = st.settings; S.model = st.model; S.strictness = st.strictness;
  S.words = st.words || {}; S.plates = st.plates || {}; S.gpu = st.gpu;
  renderTool(); renderList(); renderSettings(); renderModel();
  const busy = st.images.some((i) => i.status === "queued" || i.status === "running");
  if (S.sel) {
    const cur = st.images.find((i) => i.name === S.sel);
    if (cur && cur.status === "ready" && !S.C) selectImage(S.sel);
  } else {
    const first = st.images.find((i) => i.status === "ready");
    if (first) selectImage(first.name);
  }
  clearTimeout(refreshState.t);
  if (busy) refreshState.t = setTimeout(refreshState, 1500);
  return st;
}

function renderList() {
  const ul = $("imageList");
  ul.innerHTML = "";
  $("emptyList").hidden = S.images.length > 0;
  $("viewerEmpty").hidden = !!S.C;
  $("viewerEmpty").textContent = S.images.length ? "Analyzing… the first image appears here when ready."
                                                 : "Add images on the left to get started.";
  for (const im of S.images) {
    const li = document.createElement("li");
    if (im.name === S.sel) li.className = "sel";
    let meta = "";
    if (im.status === "ready" || im.status === "outdated") {
      meta = S.tool === "organoids"
        ? `<span>${fmt(im.summary.n_positive)} organoids${im.summary.positive_per_mm2 != null ? ` · ${fmt(im.summary.positive_per_mm2, 1)}/mm²` : ""}</span>`
        : `<span>${fmt(im.summary.pct_positive, 1)}% positive</span>`;
      if (im.approved) meta += `<span class="chip ok">reviewed</span>`;
      if (im.status === "outdated") meta += `<span class="chip warn">settings changed</span>`;
    } else if (im.status === "running") meta = `<span class="chip run">analyzing…</span>`;
    else if (im.status === "queued") meta = `<span class="chip run">waiting</span>`;
    else if (im.status === "failed") meta = `<span class="chip bad" title="${(im.error || "").replace(/"/g, "'")}">failed – hover for why</span>`;
    else meta = `<span class="chip">not analyzed</span>`;
    li.innerHTML = `<span class="nm">${im.name}</span><span class="meta">${meta}</span>`;
    if (im.status === "ready" || im.status === "outdated") li.onclick = () => selectImage(im.name);
    ul.appendChild(li);
  }
  $("reanalyze").hidden = !S.images.some((i) => i.status === "outdated" || i.status === "new");
}

// ---------- tools ---------------------------------------------------------------------------
function renderTool() {
  const org = S.tool === "organoids";
  document.querySelectorAll(".tool").forEach((b) => b.classList.toggle("on", b.dataset.tool === S.tool));
  $("settingsBox").hidden = org; $("plateBox").hidden = !org;
  $("editbar").hidden = !org || !S.img;
  $("addHint").textContent = org
    ? "Brightfield photos (JPG, PNG, TIFF or BMP), one well per photo. Any resolution."
    : "Multichannel TIFF files with a nuclear stain (DAPI/Hoechst) and one marker.";
  $("fileInput").accept = org ? ".jpg,.jpeg,.png,.tif,.tiff,.bmp" : ".tif,.tiff";
  $("exportAll").href = withTool("/api/export.csv");
  const g = S.gpu || { available: false, use: false };
  $("gpuSel").value = g.use ? "gpu" : "cpu";
  $("gpuSel").disabled = !g.available;
  $("gpuRow").title = g.available
    ? "Use the graphics card for cell outlines (much faster). Organoid counting always runs on the processor."
    : g.installable
      ? "Your NVIDIA graphics card can speed up cell outlines: close the app, run \"Add GPU support\" in the Cell Counter folder, then start it again."
      : "No usable graphics card found: everything runs on the processor (CPU).";
  $("gpuSel").options[0].textContent = g.available ? "GPU (graphics card)" : g.installable ? "GPU (needs \"Add GPU support\")" : "GPU (not found)";
  applyWords();
}
function applyWords() {
  const w = S.words || {};
  document.querySelectorAll(".w-positive").forEach((e) => (e.textContent = w.positive || "positive"));
  document.querySelectorAll(".w-negative").forEach((e) => (e.textContent = w.negative || "negative"));
  const obj = w.object || "cell";
  document.querySelectorAll(".w-a-object").forEach((e) => (e.textContent = `${/^[aeiou]/i.test(obj) ? "an" : "a"} ${obj}`));
}
function switchTool(tool) {
  if (tool === S.tool) return;
  stopReview(); setMode("switch");
  S.tool = tool; S.sel = null; S.C = null; S.img = null; S.images = []; SL = null; channelList = [];
  try { localStorage.setItem("ifseg.tool", tool); } catch (_) {}
  tiles.clear();
  $("right").hidden = true; $("toolbar").hidden = true; $("legend").hidden = true; $("hoverInfo").hidden = true; $("editbar").hidden = true;
  render(); renderTool(); renderList();
  loadChannels().then(refreshState).catch((e) => toast(e.message, true));
}
document.querySelectorAll(".tool").forEach((b) => b.addEventListener("click", () => switchTool(b.dataset.tool)));
$("gpuSel").addEventListener("change", async (e) => {
  try {
    await put("/api/gpu", { use_gpu: e.target.value === "gpu" });
    toast(e.target.value === "gpu" ? "Cell outlines will use the graphics card." : "Everything will run on the processor (slower for cell outlines).");
  } catch (err) { toast(err.message, true); }
});

// ---------- settings ------------------------------------------------------------------------
let channelList = [];
async function loadChannels() {
  channelList = S.tool === "cells" ? (await api("/api/channels")).channels : [];
  renderSettings();
}
function renderPlate() {
  const st = S.settings || {};
  const opts = [["", "Not set (sizes in pixels)"], ...Object.entries(S.plates).map(([k, v]) => [k, `${k} plate (≈ ${v} mm well)`]), ["custom", "Other: type the well diameter"]];
  $("plateSel").innerHTML = opts.map(([v, l]) => `<option value="${v}">${l}</option>`).join("");
  $("plateSel").value = st.plate || "";
  $("customRow").hidden = st.plate !== "custom";
  if (st.well_diameter_mm) $("wellMm").value = st.well_diameter_mm;
  $("roiSel").value = st.roi || "auto";
}
async function saveOrganoidSettings() {
  const plate = $("plateSel").value || null;
  $("customRow").hidden = plate !== "custom";
  const mm = parseFloat($("wellMm").value);
  if (plate === "custom" && !(mm > 0)) return;        // wait until a diameter is typed
  try {
    await put("/api/settings", { plate, well_diameter_mm: plate === "custom" ? mm : null, roi: $("roiSel").value });
    await refreshState();
  } catch (e) { toast(e.message, true); }
}
["plateSel", "roiSel"].forEach((id) => $(id).addEventListener("change", saveOrganoidSettings));
$("wellMm").addEventListener("change", saveOrganoidSettings);
function renderSettings() {
  if (S.tool === "organoids") return renderPlate();
  const fill = (sel, val) => {
    sel.innerHTML = channelList.map((c) => `<option value="${c.index}">${c.name}</option>`).join("");
    const byName = channelList.find((c) => c.name === String(val));
    sel.value = byName ? byName.index : val;
  };
  if (!S.settings || !channelList.length) return;
  fill($("dapiSel"), S.settings.dapi_channel);
  fill($("markerSel"), S.settings.marker_channel);
  $("compSel").value = S.settings.compartment;
}
function chosenSettings() {
  const name = (i) => { const c = channelList[+i]; return c && !c.name.startsWith("Channel ") ? c.name : +i; };
  return { dapi_channel: name($("dapiSel").value), marker_channel: name($("markerSel").value), compartment: $("compSel").value };
}
async function saveSettings() {
  const s = chosenSettings();
  if (String(s.dapi_channel) === String(s.marker_channel)) return toast("Nuclear stain and marker must be different channels.", true);
  await put("/api/settings", s);
  await refreshState();
}
function guessSettings() {
  const isNuc = (n) => /dapi|hoechst|dna|nuc/i.test(n);
  const d = channelList.find((c) => isNuc(c.name)) || channelList[0];
  const m = channelList.find((c) => c.index !== d.index);
  $("dapiSel").value = d.index; $("markerSel").value = m ? m.index : 1;
}

// ---------- upload & analysis --------------------------------------------------------------
async function upload(files) {
  if (!files.length) return;
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  toast(`Uploading ${files.length} image${files.length > 1 ? "s" : ""}…`);
  try {
    const first = S.images.length === 0;
    await api("/api/upload", { method: "POST", body: fd });
    await loadChannels();
    if (first && S.tool === "cells") { guessSettings(); await put("/api/settings", chosenSettings()); }
    await post("/api/analyze", {});
    toast("Analyzing. Each image takes a few seconds.");
    await refreshState();
  } catch (e) { toast(e.message, true); }
}

// ---------- selecting an image ----------------------------------------------------------------
async function reloadImage() {
  const name = S.sel, view = { ...S.view };
  const C = await api(`/api/images/${encodeURIComponent(name)}/cells`);
  if (S.sel !== name) return;
  setupImage(C, true);
  S.view = view;
  const K = await loadContours(name);
  if (S.sel === name && S.img) { S.img.contours = K; render(); }
  updateListSummary(C.summary);
}
async function selectImage(name) {
  S.sel = name; S.undo = []; stopReview(); stroke = null;
  renderList();
  try {
    const C = await api(`/api/images/${encodeURIComponent(name)}/cells`);
    if (S.sel !== name) return;
    setupImage(C);
    const K = await loadContours(name);
    if (S.sel === name && S.img) { S.img.contours = K; render(); }
  } catch (e) { toast(`Could not open ${name}: ${e.message}`, true); }
}

function setupImage(C, keepView = false) {
  const [H, W] = C.shape;
  let maxId = 0; for (const id of C.cell_id) maxId = Math.max(maxId, id);
  const idx = new Int32Array(maxId + 1).fill(-1);
  C.cell_id.forEach((id, i) => (idx[id] = i));
  C.override = C.corrected.map((c, i) => (c ? C.positive[i] : null));
  C.base = C.base_positive.slice();
  S.C = C;
  S.img = { W, H, idx, levels: C.levels, tile: C.tile, contours: null };
  if (!keepView) { tiles.clear(); tileVersion++; fitView(); }
  $("viewerEmpty").hidden = true; $("toolbar").hidden = false; $("legend").hidden = false; $("right").hidden = false;
  $("editbar").hidden = S.tool !== "organoids";
  $("imgTitle").textContent = C.name;
  $("exportCells").href = withTool(`/api/images/${encodeURIComponent(C.name)}/cells.csv`);
  applyDisplay();
  setupSlider(); renderStats(); renderApprove();
}

function applyDisplay() {
  const gray = S.C && S.C.mode === "gray";
  document.querySelectorAll(".tbtn.fluo").forEach((b) => (b.hidden = gray));
  $("gainLabel").textContent = gray ? "Brightness" : "Marker brightness";
  if (gray) { S.layers.marker = true; S.layers.dapi = true; }
  applyWords();
}

// ---------- image tiles ------------------------------------------------------------------------
// The server cuts each image into 512-px tiles at halving resolutions; only tiles in view are
// fetched, so even the largest polyps stay light in the browser.
const tiles = new Map();   // key "z/x/y" -> {raw, canvas, version, loading}
let tileVersion = 0;       // bumps when layers or brightness change, so tiles are re-tinted
const MAX_TILES = 160;

function tintTile(t) {
  const L = S.layers, gain = Math.pow(2, +$("gainMarker").value);
  const lut = new Uint8ClampedArray(256);
  for (let v = 0; v < 256; v++) lut[v] = L.marker ? v * gain : 0;
  const mc = S.C && S.C.marker_color === "red" ? 0 : 1;
  const src = t.raw.data, out = new ImageData(t.raw.width, t.raw.height), d = out.data;
  if (S.C && S.C.mode === "gray") {                 // brightfield photo: grey, brightness applies to all
    for (let j = 0; j < src.length; j += 4) { const v = lut[src[j]]; d[j] = v; d[j + 1] = v; d[j + 2] = v; d[j + 3] = 255; }
    if (!t.canvas || t.canvas.width !== out.width || t.canvas.height !== out.height) t.canvas = new OffscreenCanvas(out.width, out.height);
    t.canvas.getContext("2d").putImageData(out, 0, 0);
    t.version = tileVersion;
    return;
  }
  for (let j = 0; j < src.length; j += 4) {
    d[j] = 0; d[j + 1] = 0;
    d[j + mc] = lut[src[j]];
    d[j + 2] = L.dapi ? Math.round(src[j + 2] * 0.85) : 0;
    d[j + 3] = 255;
  }
  if (!t.canvas || t.canvas.width !== out.width || t.canvas.height !== out.height) t.canvas = new OffscreenCanvas(out.width, out.height);
  t.canvas.getContext("2d").putImageData(out, 0, 0);
  t.version = tileVersion;
}
function getTile(z, x, y) {
  const key = `${z}/${x}/${y}`;
  let t = tiles.get(key);
  if (t) { tiles.delete(key); tiles.set(key, t); }   // most recently used last
  else {
    t = { raw: null, canvas: null, version: -1, loading: true };
    tiles.set(key, t);
    const name = S.sel;
    fetch(withTool(`/api/images/${encodeURIComponent(name)}/tile/${z}/${x}/${y}.png`))
      .then((r) => (r.ok ? r.blob() : Promise.reject(r.status)))
      .then((b) => createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" }))
      .then((bmp) => {
        if (S.sel !== name) return;
        const c = new OffscreenCanvas(bmp.width, bmp.height), g = c.getContext("2d", { willReadFrequently: true });
        g.drawImage(bmp, 0, 0);
        t.raw = g.getImageData(0, 0, bmp.width, bmp.height); t.loading = false;
        render();
      })
      .catch(() => { t.loading = false; });
    while (tiles.size > MAX_TILES) tiles.delete(tiles.keys().next().value);
  }
  if (t.raw && t.version !== tileVersion) tintTile(t);
  return t.raw ? t : null;
}
function drawTiles(w, h) {
  const { scale, ox, oy } = S.view, { W, H, levels, tile: TS } = S.img;
  const dpr = window.devicePixelRatio || 1;
  const want = Math.min(levels - 1, Math.max(0, Math.floor(Math.log2(1 / (scale * dpr)))));
  const x0 = Math.max(0, -ox / scale), y0 = Math.max(0, -oy / scale);
  const x1 = Math.min(W, (w - ox) / scale), y1 = Math.min(H, (h - oy) / scale);
  // coarsest level first as a backdrop, then the sharp level over it
  for (const z of want === levels - 1 ? [want] : [levels - 1, want]) {
    const f = Math.pow(2, z), span = TS * f;
    for (let ty = Math.floor(y0 / span); ty * span < y1; ty++) {
      for (let tx = Math.floor(x0 / span); tx * span < x1; tx++) {
        const t = getTile(z, tx, ty);
        if (t) ctx.drawImage(t.canvas, tx * span, ty * span, t.canvas.width * f, t.canvas.height * f);
      }
    }
  }
}

// ---------- drawing --------------------------------------------------------------------------
const canvas = $("viewer"), ctx = canvas.getContext("2d");
let renderQueued = false;
function render() {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => { renderQueued = false; renderNow(); });
}
function renderNow() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!S.img) return;
  const { scale, ox, oy } = S.view;
  ctx.setTransform(scale * dpr, 0, 0, scale * dpr, ox * dpr, oy * dpr);
  // blend neighbouring pixels like microscope software, at every zoom level
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  drawTiles(w, h);
  if (S.layers.outlines) {
    // outlines whenever objects are big enough on screen to show a shape; tiny ones become dots.
    // Images with many thousands of cells wait until cells are larger: drawing 30 000 outlines
    // at once takes seconds per frame.
    const K = S.img.contours, minPx = K && K.n > 5000 ? 15 : 5;
    if (K && K.size * scale >= minPx) drawVectorOutlines(w, h);
    else drawPositiveDots();
    // a dot on every cell the user changed
    ctx.fillStyle = COLORS.fix;
    const r = Math.max(2.5 / scale, 1.5);
    S.C.override.forEach((o, i) => {
      if (o === null || (o === S.C.base[i] && !(S.C.drawn && S.C.drawn[i]))) return;
      ctx.beginPath(); ctx.arc(S.C.x[i], S.C.y[i], r, 0, 2 * Math.PI); ctx.fill();
    });
  }
  if (R.on) drawReviewRing();
  if (stroke) drawStroke();
}
function drawStroke() {
  const { scale } = S.view, p = stroke.pts;
  if (p.length < 2) return;
  const closed = stroke.op === "add" || stroke.op === "redraw";
  const path = new Path2D();
  path.moveTo(p[0][0], p[0][1]);
  for (let k = 1; k < p.length; k++) path.lineTo(p[k][0], p[k][1]);
  if (closed) { path.closePath(); ctx.fillStyle = "rgba(127,227,255,0.18)"; ctx.fill(path); }
  ctx.setLineDash(closed ? [] : [6 / scale, 4 / scale]);
  ctx.lineWidth = 2 / scale; ctx.strokeStyle = "#7fe3ff"; ctx.stroke(path);
  ctx.setLineDash([]);
}
// objects too small on screen for a visible outline: positives show as yellow dots
function drawPositiveDots() {
  const { scale } = S.view, C = S.C;
  ctx.fillStyle = `rgb(${COLORS.pos.slice(0, 3).join(",")})`;
  const r = 3 / scale;
  ctx.beginPath();
  for (let i = 0; i < C.positive.length; i++) {
    if (!C.positive[i]) continue;
    ctx.moveTo(C.x[i] + r, C.y[i]); ctx.arc(C.x[i], C.y[i], r, 0, 2 * Math.PI);
  }
  ctx.fill();
}
// sharp outlines when zoomed in: draw each visible cell's traced outline as a line
function drawVectorOutlines(w, h) {
  const { scale, ox, oy } = S.view, K = S.img.contours, C = S.C;
  const x0 = -ox / scale, y0 = -oy / scale, x1 = (w - ox) / scale, y1 = (h - oy) / scale;
  const pos = new Path2D(), neg = new Path2D();
  for (let k = 0; k < K.n; k++) {
    if (K.maxx[k] < x0 || K.minx[k] > x1 || K.maxy[k] < y0 || K.miny[k] > y1) continue;
    const i = K.idx[k]; if (i < 0) continue;
    const p = C.positive[i] ? pos : neg;
    const s = K.start[k], e = K.start[k + 1];
    p.moveTo(K.xy[2 * s] + 0.5, K.xy[2 * s + 1] + 0.5);
    for (let j = s + 1; j < e; j++) p.lineTo(K.xy[2 * j] + 0.5, K.xy[2 * j + 1] + 0.5);
    p.closePath();
  }
  ctx.lineJoin = "round";
  ctx.lineWidth = 1.4 / scale;
  ctx.strokeStyle = `rgba(${COLORS.neg.slice(0, 3).join(",")},0.8)`; ctx.stroke(neg);
  ctx.lineWidth = 2 / scale;
  ctx.strokeStyle = `rgb(${COLORS.pos.slice(0, 3).join(",")})`; ctx.stroke(pos);
}

async function loadContours(name) {
  const buf = await (await fetch(withTool(`/api/images/${encodeURIComponent(name)}/contours.bin`), { cache: "no-store" })).arrayBuffer();
  const n = new Uint32Array(buf, 0, 1)[0];
  const ids = new Int32Array(buf, 4, n);
  const start = new Uint32Array(buf, 4 + 4 * n, n + 1);
  const xy = new Uint16Array(buf, 4 + 4 * n + 4 * (n + 1), 2 * start[n]);
  const minx = new Float32Array(n), miny = new Float32Array(n), maxx = new Float32Array(n), maxy = new Float32Array(n);
  const idx = new Int32Array(n), byCell = new Int32Array(S.C.cell_id.length).fill(-1);
  for (let k = 0; k < n; k++) {
    let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity;
    for (let j = start[k]; j < start[k + 1]; j++) {
      const x = xy[2 * j], y = xy[2 * j + 1];
      if (x < a) a = x; if (x > c) c = x; if (y < b) b = y; if (y > d) d = y;
    }
    minx[k] = a; miny[k] = b; maxx[k] = c + 1; maxy[k] = d + 1;
    idx[k] = ids[k] < S.img.idx.length ? S.img.idx[ids[k]] : -1;
    if (idx[k] >= 0) byCell[idx[k]] = k;
  }
  const sizes = Array.from({ length: n }, (_, k) => Math.max(maxx[k] - minx[k], maxy[k] - miny[k])).sort((a, b) => a - b);
  const size = n ? sizes[Math.floor(n / 2)] : 0;   // typical object size in image pixels
  return { n, start, xy, minx, miny, maxx, maxy, idx, byCell, size };
}

function fitView() {
  const w = canvas.clientWidth, h = canvas.clientHeight, { W, H } = S.img;
  const scale = Math.min(w / W, h / H) * 0.96;
  S.view = { scale, ox: (w - W * scale) / 2, oy: (h - H * scale) / 2 };
  render();
}
window.addEventListener("resize", () => render());

// ---------- viewer interaction ------------------------------------------------------------------
const toImage = (ev) => {
  const r = canvas.getBoundingClientRect();
  return [(ev.clientX - r.left - S.view.ox) / S.view.scale, (ev.clientY - r.top - S.view.oy) / S.view.scale];
};
// which cell is under the pointer: test the traced outlines (point in polygon)
function cellAt(ev) {
  if (!S.img || !S.img.contours) return -1;
  const [x, y] = toImage(ev);
  const K = S.img.contours;
  for (let k = 0; k < K.n; k++) {
    if (x < K.minx[k] || x > K.maxx[k] || y < K.miny[k] || y > K.maxy[k]) continue;
    let inside = false;
    for (let a = K.start[k], b = K.start[k + 1] - 1; a < K.start[k + 1]; b = a++) {
      const xa = K.xy[2 * a] + 0.5, ya = K.xy[2 * a + 1] + 0.5, xb = K.xy[2 * b] + 0.5, yb = K.xy[2 * b + 1] + 0.5;
      if ((ya > y) !== (yb > y) && x < ((xb - xa) * (y - ya)) / (yb - ya) + xa) inside = !inside;
    }
    if (inside) return K.idx[k];
  }
  return -1;
}
canvas.addEventListener("wheel", (ev) => {
  if (!S.img) return;
  ev.preventDefault();
  const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
  const f = Math.pow(1.0015, -ev.deltaY);
  const ns = Math.min(Math.max(S.view.scale * f, 0.05), 20);
  S.view.ox = mx - (mx - S.view.ox) * (ns / S.view.scale);
  S.view.oy = my - (my - S.view.oy) * (ns / S.view.scale);
  S.view.scale = ns;
  render();
}, { passive: false });
let drag = null, stroke = null, spaceDown = false;
const STROKE_MODES = ["add", "redraw", "split", "join"];
canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
canvas.addEventListener("pointerdown", (ev) => {
  canvas.setPointerCapture(ev.pointerId);
  if (S.img && STROKE_MODES.includes(S.mode) && ev.button === 0 && !spaceDown && !R.on) {
    stroke = { op: S.mode, pts: [toImage(ev)], sx: ev.clientX, sy: ev.clientY };
    $("hoverInfo").hidden = true;
    return;
  }
  drag = { x: ev.clientX, y: ev.clientY, ox: S.view.ox, oy: S.view.oy, moved: false };
});
canvas.addEventListener("pointermove", (ev) => {
  if (stroke) {
    if (Math.hypot(ev.clientX - stroke.sx, ev.clientY - stroke.sy) >= 3) {
      stroke.pts.push(toImage(ev)); stroke.sx = ev.clientX; stroke.sy = ev.clientY; render();
    }
    return;
  }
  if (drag) {
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
    if (drag.moved) { S.view.ox = drag.ox + dx; S.view.oy = drag.oy + dy; render(); canvas.style.cursor = "grabbing"; }
    return;
  }
  const i = cellAt(ev), hi = $("hoverInfo");
  if (i < 0) { hi.hidden = true; return; }
  const C = S.C;
  const val = C.source === "model" ? `model ${(100 * C.score[i]).toFixed(0)}% sure` : `${featureLabel(featureOf())} ${fmtFeature(featureOf(), C[featureOf()][i])}`;
  const w = C.words || {};
  hi.textContent = `${cap(w.object || "cell")} ${C.cell_id[i]} · ${val} · ${C.positive[i] ? (w.positive || "positive") : (w.negative || "negative")}${C.drawn && C.drawn[i] ? " (drawn by you)" : C.override[i] !== null ? " (checked by you)" : ""}`;
  hi.hidden = false;
});
canvas.addEventListener("pointerup", (ev) => {
  if (stroke) { const s = stroke; stroke = null; render(); sendStroke(s); return; }
  const wasClick = drag && !drag.moved && ev.button === 0;
  drag = null; canvas.style.cursor = "";
  if (!wasClick) return;
  const i = cellAt(ev);
  if (i < 0) return;
  if (S.mode === "erase") sendEdit({ op: "erase", cell_id: S.C.cell_id[i] });
  else if (S.mode === "switch" || R.on) switchCell(i);
});
canvas.addEventListener("pointerleave", () => ($("hoverInfo").hidden = true));

async function switchCell(i, toOverride) {
  const C = S.C;
  const prev = C.override[i];
  let next;
  if (toOverride !== undefined) next = toOverride;
  else { const want = !C.positive[i]; next = want === C.base[i] ? null : want; }
  if (toOverride === undefined) S.undo.push({ i, prev });
  C.override[i] = next;
  C.positive[i] = next === null ? C.base[i] : next;
  render(); renderStats(); drawHist();
  try {
    const r = await post(`/api/images/${encodeURIComponent(C.name)}/flip`, { cell_id: C.cell_id[i], positive: next });
    updateListSummary(r.summary);
  } catch (e) { toast(`Change not saved: ${e.message}`, true); }
}
function undo() {
  const u = S.undo.pop();
  if (!u) return toast("Nothing to undo.");
  if (u.edit) {
    post(`/api/images/${encodeURIComponent(S.C.name)}/edit/undo`, {})
      .then(reloadImage).catch((e) => toast(`Could not undo: ${e.message}`, true));
    return;
  }
  switchCell(u.i, u.prev);
}
const MODE_HINTS = {
  add: "Draw: trace all the way round a missed organoid, then let go.",
  redraw: "Redraw: trace the correct outline over an organoid, then let go.",
  split: "Split: draw a line across an organoid, from edge to edge.",
  join: "Join: draw a line that touches every organoid to join.",
  erase: "Erase: click an object to remove it from the count.",
};
let legendDefault = null;
function setMode(mode) {
  S.mode = mode; stroke = null;
  document.querySelectorAll("#editbar .tbtn").forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  const lh = $("legendHint");
  if (legendDefault === null) legendDefault = lh.innerHTML;
  if (MODE_HINTS[mode]) { lh.textContent = MODE_HINTS[mode] + " Right-drag or hold Space to move the image."; lh.classList.add("mode"); }
  else { lh.innerHTML = legendDefault; lh.classList.remove("mode"); applyWords(); }
  canvas.style.cursor = mode === "erase" ? "not-allowed" : "";
  render();
}
document.querySelectorAll("#editbar .tbtn").forEach((b) => b.addEventListener("click", () => { stopReview(); setMode(b.dataset.mode); }));
function sendStroke(s) {
  const pts = s.pts;
  if (s.op === "add" || s.op === "redraw") {
    if (pts.length < 3) return toast("Trace all the way round the organoid before letting go.");
  } else if (pts.length < 2) return toast("Press, drag a line, then let go.");
  sendEdit({ op: s.op, points: pts.map(([x, y]) => [+x.toFixed(1), +y.toFixed(1)]), width: Math.max(2, 3 / S.view.scale) });
}
async function sendEdit(body) {
  if (!S.C) return;
  try {
    await post(`/api/images/${encodeURIComponent(S.C.name)}/edit`, body);
    S.undo.push({ edit: true });
    await reloadImage();
  } catch (e) { toast(e.message, true); }
}
function updateListSummary(summary) {
  const im = S.images.find((x) => x.name === S.sel);
  if (im && summary) { im.summary = summary; renderList(); }
}

// ---------- stats ---------------------------------------------------------------------------
function renderStats() {
  const C = S.C, n = C.positive.length;
  let pos = 0, checked = 0, fixed = 0;
  for (let i = 0; i < n; i++) {
    if (C.positive[i]) pos++;
    if (C.override[i] !== null) { checked++; if (C.override[i] !== C.base[i]) fixed++; }
  }
  const area = C.summary.tissue_area_mm2, w = C.words || {};
  const stats = C.tool === "organoids"
    ? [[fmt(pos), "organoids counted"],
       [area ? fmt(pos / area, 1) : "–", area ? "per mm² of well" : "per mm² (choose the plate)"],
       [C.summary.well_visible_fraction ? fmt(pos / C.summary.well_visible_fraction) : "–", "estimated per whole well"],
       [fmt(n), "objects detected"]]
    : [[n ? `${fmt(100 * pos / n, 1)}%` : "–", "positive"], [fmt(pos), "positive cells"], [fmt(n), "cells"],
       [area ? fmt(pos / area) : "–", "positive / mm²"]];
  stats.forEach(([v, l], k) => { $(`stat${k + 1}`).textContent = v; $(`stat${k + 1}l`).textContent = l; });
  const obj = w.object || "cell";
  $("statFix").textContent = checked
    ? `You checked ${checked} ${obj}${checked > 1 ? "s" : ""} on this image${fixed ? ` and changed ${fixed}` : ""}.` : "";
}

// ---------- threshold / strictness slider -------------------------------------------------------
const T = (v) => Math.sign(v) * Math.log10(1 + Math.abs(v));
const Tinv = (t) => Math.sign(t) * (Math.pow(10, Math.abs(t)) - 1);
const featureOf = () => (S.C.threshold ? S.C.threshold.feature : $("featureSel").value || S.C.auto.feature);
const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);
const featureLabel = (k) => ((S.C.features || []).find((f) => f.key === k) || { label: k }).label;
const fmtFeature = (k, v) => (k === "diameter" ? `${fmt(Math.max(0, v))} ${S.C.diameter_unit || ""}`.trim() : fmt(Math.max(0, v)));
let SL = null; // {mode, lo, hi, cutoff, feature}

function quantile(arr, q) {
  const a = arr.filter((v) => v > -1e8).sort((x, y) => x - y);
  return a.length ? a[Math.min(a.length - 1, Math.max(0, Math.floor(q * (a.length - 1))))] : 0;
}
function setupSlider() {
  const C = S.C;
  if (C.source === "model") {
    SL = { mode: "model", lo: 0, hi: 1, cutoff: S.strictness };
    $("sliderTitle").textContent = C.tool === "organoids" ? "Count if the model is at least" : "Positive if the model is at least";
    $("featureRow").hidden = true;
    $("resetAuto").textContent = "Back to 50%";
    $("sliderHint").textContent = "The learned model makes these calls. Move right to accept fewer, surer ones.";
  } else {
    const feature = C.threshold ? C.threshold.feature : C.auto.feature;
    $("featureSel").innerHTML = (C.features || []).map((f) => `<option value="${f.key}">${f.label}</option>`).join("");
    $("featureSel").value = feature;
    const vals = C[feature];
    const cutoff = C.threshold ? C.threshold.cutoff : C.auto.cutoff;
    SL = { mode: "threshold", feature, lo: T(quantile(vals, 0.005)), hi: T(quantile(vals, 0.999)), cutoff };
    // a "count everything" cutoff of 0 sits at the left end; the track itself starts at the smallest real value
    if (cutoff > 0) SL.lo = Math.min(SL.lo, T(cutoff));
    SL.hi = Math.max(SL.hi, T(cutoff));
    $("sliderTitle").textContent = (C.words || {}).slider || "Positive if brighter than";
    $("featureRow").hidden = false;
    $("resetAuto").textContent = "Back to automatic";
    $("sliderHint").textContent = C.threshold ? "You set this threshold." : ((C.words || {}).auto || "");
  }
  syncSliderInput(); drawHist();
}
function sliderPos(cut) {
  const t = SL.mode === "model" ? cut : T(cut);
  return Math.round(1000 * (t - SL.lo) / (SL.hi - SL.lo || 1));
}
function sliderCut(pos) {
  const t = SL.lo + (SL.hi - SL.lo) * pos / 1000;
  return SL.mode === "model" ? t : Tinv(t);
}
function syncSliderInput() {
  $("slider").value = sliderPos(SL.cutoff);
  const show = (v) => (SL.mode === "model" ? `${Math.round(v * 100)}% sure` : fmtFeature(SL.feature, v));
  $("sliderVal").textContent = show(SL.cutoff);
  const ends = SL.mode === "model" ? ["0%", "100%"] : SL.feature === "diameter" ? ["small", "large"]
    : SL.feature === "rim_depth_gray" ? ["faint rim", "dark rim"] : ["dim", "bright"];
  $("sliderLo").textContent = ends[0]; $("sliderHi").textContent = ends[1];
}
function applyCutoff() {
  const C = S.C, n = C.positive.length;
  const vals = SL.mode === "model" ? C.score : C[SL.feature];
  for (let i = 0; i < n; i++) {
    C.base[i] = vals[i] >= SL.cutoff;
    C.positive[i] = C.override[i] === null ? C.base[i] : C.override[i];
  }
  render(); renderStats(); drawHist(); syncSliderInput();
}
function drawHist() {
  const cv = $("hist"), dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr;
  const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  if (!SL) return;
  const C = S.C, bins = 70, counts = new Array(bins).fill(0);
  const vals = SL.mode === "model" ? C.score : C[SL.feature];
  const tr = (v) => (SL.mode === "model" ? v : T(v));
  for (const v of vals) {
    if (v < -1e8) continue;
    const b = Math.floor(bins * (tr(v) - SL.lo) / (SL.hi - SL.lo || 1));
    counts[Math.min(bins - 1, Math.max(0, b))]++;
  }
  const max = Math.max(...counts, 1), bw = w / bins;
  const cutX = w * (tr(SL.cutoff) - SL.lo) / (SL.hi - SL.lo || 1);
  const css = getComputedStyle(document.documentElement);
  for (let b = 0; b < bins; b++) {
    const bh = (h - 14) * Math.sqrt(counts[b] / max);
    g.fillStyle = (b + 0.5) * bw >= cutX ? css.getPropertyValue("--pos") : css.getPropertyValue("--neg");
    g.fillRect(b * bw + 0.5, h - 12 - bh, bw - 1, bh);
  }
  g.fillStyle = css.getPropertyValue("--text");
  g.fillRect(cutX - 1, 0, 2, h - 12);
  if (SL.mode === "threshold" && S.C.auto.feature === SL.feature) {
    const ax = w * (T(S.C.auto.cutoff) - SL.lo) / (SL.hi - SL.lo || 1);
    g.fillStyle = css.getPropertyValue("--muted");
    g.beginPath(); g.moveTo(ax, h - 10); g.lineTo(ax - 5, h); g.lineTo(ax + 5, h); g.fill();
  }
}
$("slider").addEventListener("input", (e) => { SL.cutoff = sliderCut(+e.target.value); applyCutoff(); });
$("slider").addEventListener("change", async () => {
  try {
    if (SL.mode === "model") { await put("/api/model/strictness", { value: SL.cutoff }); S.strictness = SL.cutoff; }
    else {
      const r = await post(`/api/images/${encodeURIComponent(S.C.name)}/threshold`, { feature: SL.feature, cutoff: SL.cutoff });
      S.C.threshold = { feature: SL.feature, cutoff: SL.cutoff };
      $("sliderHint").textContent = "You set this threshold.";
      updateListSummary(r.summary);
    }
  } catch (e) { toast(`Threshold not saved: ${e.message}`, true); }
});
$("featureSel").addEventListener("change", async (e) => {
  // keep the same share of positive cells when switching what is measured
  const C = S.C, f = e.target.value;
  const pos = C.base.filter(Boolean).length / C.base.length;
  const cut = quantile(C[f], 1 - pos);
  SL = { mode: "threshold", feature: f, lo: T(quantile(C[f], 0.005)), hi: T(quantile(C[f], 0.999)), cutoff: cut };
  applyCutoff();
  await post(`/api/images/${encodeURIComponent(C.name)}/threshold`, { feature: f, cutoff: cut });
  C.threshold = { feature: f, cutoff: cut };
});
$("resetAuto").addEventListener("click", async () => {
  if (SL.mode === "model") { SL.cutoff = 0.5; applyCutoff(); await put("/api/model/strictness", { value: 0.5 }); S.strictness = 0.5; return; }
  await post(`/api/images/${encodeURIComponent(S.C.name)}/threshold`, { feature: S.C.auto.feature, cutoff: null });
  selectImage(S.C.name);
});

// ---------- review & learning ----------------------------------------------------------------------
function renderApprove() {
  const b = $("approveBtn"), done = S.C.approved;
  b.textContent = done ? "✓ Reviewed (click to reopen)" : "Done reviewing this image";
  b.classList.toggle("done", done);
}
$("approveBtn").addEventListener("click", async () => {
  const want = !S.C.approved;
  try {
    await post(`/api/images/${encodeURIComponent(S.C.name)}/approve`, { approved: want });
    S.C.approved = want; renderApprove();
    const im = S.images.find((x) => x.name === S.sel); if (im) im.approved = want;
    renderList(); renderModel();
    if (want) {
      const next = S.images.find((x) => x.status === "ready" && !x.approved);
      toast(next ? "Marked as reviewed. Next unreviewed image opened." : "Marked as reviewed.");
      if (next) selectImage(next.name);
    }
  } catch (e) { toast(e.message, true); }
});

function renderModel() {
  const m = S.model;
  const reviewed = S.images.filter((i) => i.approved).length;
  const active = m && m.active_version;
  $("modelBadge").hidden = !active;
  if (active) $("modelBadge").textContent = `Learned model v${m.active_version} in use`;
  $("learnStatus").textContent = !m
    ? `${reviewed} image${reviewed === 1 ? "" : "s"} reviewed. The app learns from reviewed images when you press the button.`
    : `Last trained on ${m.images.length} image${m.images.length > 1 ? "s" : ""} (${fmt(m.n_cells)} cells, ${fmt(m.n_corrected)} changed by you). ${reviewed} reviewed now.`;
  $("useModelRow").hidden = !m;
  $("useModel").checked = !!active;
}
function showScorecard(info) {
  const sc = info.scorecard, el = $("scorecard");
  const better = info.active;
  el.innerHTML = `<span class="big">${better ? "The learned model is better – it now makes the calls." : "Not better yet – the automatic threshold stays in charge."}</span>
    Tested on ${fmt(sc.cells_tested)} cells you reviewed (${sc.method}):<br>
    learned model would have needed <b>${fmt(sc.fixes_with_model)}</b> fixes,<br>
    automatic threshold would have needed <b>${fmt(sc.fixes_with_auto_threshold)}</b>.
    ${better ? "" : "<br>Review more images and try again."}`;
  el.hidden = false;
}
$("learnBtn").addEventListener("click", async () => {
  const b = $("learnBtn");
  b.disabled = true; b.textContent = "Learning…";
  try {
    const info = await post("/api/learn");
    showScorecard(info);
    await refreshState();
    if (S.sel) selectImage(S.sel);
  } catch (e) { toast(e.message, true); }
  b.disabled = false; b.textContent = "Learn from my reviews";
});
$("useModel").addEventListener("change", async (e) => {
  await post("/api/model/enabled", { enabled: e.target.checked });
  await refreshState();
  if (S.sel) selectImage(S.sel);
});

// ---------- review cells one by one -----------------------------------------------------------------
// Positives plus borderline negatives, least certain first. Each decision is saved as the user's
// call for that cell, so it also becomes training data.
const R = { on: false, queue: [], pos: 0 };

function buildQueue() {
  const C = S.C, n = C.positive.length, skipDone = $("reviewSkipDone").checked;
  const model = SL.mode === "model";
  const vals = model ? C.score : C[SL.feature];
  const cut = SL.cutoff;
  const dist = (v) => (model ? Math.abs(v - cut) : Math.abs(T(v) - T(cut)));
  const near = (v) => (model ? v >= 0.2 : v >= 0.5 * cut);
  const q = [];
  for (let i = 0; i < n; i++) {
    if (skipDone && C.override[i] !== null) continue;
    if (C.positive[i] || near(vals[i])) q.push(i);
  }
  q.sort((a, b) => dist(vals[a]) - dist(vals[b]));
  return q;
}
function startReview() {
  if (!S.img || !S.img.contours) return toast("The image is still loading.");
  if (S.mode !== "switch") setMode("switch");
  R.queue = buildQueue(); R.pos = 0; R.on = true;
  if (!R.queue.length) { R.on = false; return toast("No cells left to check on this image."); }
  $("reviewBar").hidden = false; $("reviewBtn").textContent = "Stop checking";
  if (document.activeElement && document.activeElement.blur) document.activeElement.blur();  // so Space/Enter can't re-click the button
  if (S.view.scale < 2.5) S.view.scale = 3;
  showReviewCell();
}
function stopReview() {
  if (!R.on) return;
  R.on = false; $("reviewBar").hidden = true; $("reviewBtn").textContent = "Check one by one";
  render();
}
function showReviewCell() {
  if (R.pos >= R.queue.length) { stopReview(); toast("All candidates checked on this image."); return; }
  const i = R.queue[R.pos], C = S.C;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  S.view.ox = w / 2 - C.x[i] * S.view.scale;
  S.view.oy = h / 2 - C.y[i] * S.view.scale;
  const who = C.override[i] !== null ? "you" : C.source === "model" ? "learned model" : "threshold";
  const val = SL.mode === "model" ? `model ${(100 * C.score[i]).toFixed(0)}% sure` : `${featureLabel(SL.feature)} ${fmtFeature(SL.feature, C[SL.feature][i])} (cutoff ${fmtFeature(SL.feature, SL.cutoff)})`;
  $("rbCount").textContent = `${cap((C.words || {}).object || "cell")} ${R.pos + 1} of ${R.queue.length}`;
  const wd = C.words || {};
  $("rbState").textContent = `now ${C.positive[i] ? (wd.positive || "positive") : (wd.negative || "negative")} by ${who} · ${val}`;
  render();
}
function decide(val) {
  if (!R.on) return;
  const i = R.queue[R.pos];
  S.undo.push({ i, prev: S.C.override[i] });
  switchCell(i, val);
  R.pos++; showReviewCell();
}
function drawReviewRing() {
  const i = R.queue[R.pos]; if (i === undefined) return;
  const K = S.img.contours, k = K.byCell[i], s = S.view.scale;
  const rad = k >= 0 ? Math.max(K.maxx[k] - K.minx[k], K.maxy[k] - K.miny[k]) / 2 + 8 / s : 14;
  ctx.save();
  ctx.setLineDash([6 / s, 4 / s]); ctx.lineWidth = 2 / s; ctx.strokeStyle = "#3ee0ff";
  ctx.beginPath(); ctx.arc(S.C.x[i], S.C.y[i], rad, 0, 2 * Math.PI); ctx.stroke();
  ctx.restore();
}
$("reviewBtn").addEventListener("click", () => (R.on ? stopReview() : startReview()));
$("rbYes").addEventListener("click", () => decide(true));
$("rbNo").addEventListener("click", () => decide(false));
$("rbSkip").addEventListener("click", () => { R.pos++; showReviewCell(); });
$("rbBack").addEventListener("click", () => { R.pos = Math.max(0, R.pos - 1); showReviewCell(); });
$("rbStop").addEventListener("click", stopReview);

// ---------- toolbar, keys, wiring ----------------------------------------------------------------
function toggleLayer(layer) {
  S.layers[layer] = !S.layers[layer];
  document.querySelector(`.tbtn[data-layer="${layer}"]`).classList.toggle("on", S.layers[layer]);
  if (layer !== "outlines") tileVersion++;
  render();
}
document.querySelectorAll(".tbtn[data-layer]").forEach((b) => b.addEventListener("click", () => toggleLayer(b.dataset.layer)));
$("undoBtn").addEventListener("click", undo);
$("gainMarker").addEventListener("input", (e) => {
  $("gainVal").textContent = `${Math.pow(2, +e.target.value).toFixed(1).replace(/\.0$/, "")}×`;
  if (S.img) { tileVersion++; render(); }
});
$("fitBtn").addEventListener("click", () => S.img && fitView());
document.addEventListener("keydown", (e) => {
  if (!S.img) return;
  const typing = e.target.tagName === "SELECT" || (e.target.tagName === "INPUT" && !["checkbox", "range", "button"].includes(e.target.type));
  const k = e.key.toLowerCase();
  // during a review the keys work wherever focus is (a ticked checkbox, a clicked button…)
  if (R.on && !typing) {
    const act = { y: () => decide(true), n: () => decide(false), escape: stopReview,
                  arrowright: () => { R.pos++; showReviewCell(); }, " ": () => { R.pos++; showReviewCell(); },
                  arrowleft: () => { R.pos = Math.max(0, R.pos - 1); showReviewCell(); } }[k];
    if (act) { e.preventDefault(); act(); return; }
  }
  if (typing) return;
  if (k === " " && STROKE_MODES.includes(S.mode)) { e.preventDefault(); spaceDown = true; return; }
  if (k === "escape" && (stroke || S.mode !== "switch")) { if (stroke) { stroke = null; render(); } else setMode("switch"); return; }
  const modes = ["switch", "add", "redraw", "split", "join", "erase"];
  if (S.tool === "organoids" && /^[1-6]$/.test(k)) { setMode(modes[+k - 1]); return; }
  const fluo = !(S.C && S.C.mode === "gray");
  if (k === "d" && fluo) toggleLayer("dapi"); else if (k === "m" && fluo) toggleLayer("marker");
  else if (k === "o") toggleLayer("outlines"); else if (k === "z") undo(); else if (k === "f") fitView();
});
document.addEventListener("keyup", (e) => { if (e.key === " ") spaceDown = false; });
$("fileInput").addEventListener("change", (e) => { upload([...e.target.files]); e.target.value = ""; });
const wrap = $("viewerWrap");
wrap.addEventListener("dragover", (e) => e.preventDefault());
wrap.addEventListener("drop", (e) => { e.preventDefault(); upload([...e.dataTransfer.files]); });
["dapiSel", "markerSel", "compSel"].forEach((id) => $(id).addEventListener("change", saveSettings));
$("reanalyze").addEventListener("click", async () => {
  await post("/api/analyze", {}); toast("Re-analyzing…"); S.C = null; await refreshState();
});

(async () => {
  renderTool();
  try { await loadChannels(); await refreshState(); } catch (e) { toast(e.message, true); }
})();
