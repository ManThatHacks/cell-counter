"use strict";
// Cell Counter front end: one image at a time on a canvas, outlines coloured by call,
// click to switch a cell, slider to move the threshold, buttons to review and learn.

const $ = (id) => document.getElementById(id);
const S = {
  images: [], settings: null, model: null, strictness: 0.5, sel: null,
  layers: { dapi: true, marker: true, outlines: true },
  view: { scale: 1, ox: 0, oy: 0 },
  img: null,   // pixel data of the selected image
  C: null,     // cell table of the selected image
  undo: [],
};
const COLORS = { pos: [255, 212, 0, 255], neg: [154, 163, 173, 200], fix: "#ff3db8" };

// ---------- helpers -------------------------------------------------------------------
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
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

async function loadPixels(url) {
  const blob = await (await fetch(url, { cache: "no-store" })).blob();
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = new OffscreenCanvas(bmp.width, bmp.height);
  const x = c.getContext("2d", { willReadFrequently: true });
  x.drawImage(bmp, 0, 0);
  return { w: bmp.width, h: bmp.height, data: x.getImageData(0, 0, bmp.width, bmp.height).data };
}

// ---------- state & image list ------------------------------------------------------------
async function refreshState() {
  const st = await api("/api/state");
  S.images = st.images; S.settings = st.settings; S.model = st.model; S.strictness = st.strictness;
  renderList(); renderSettings(); renderModel();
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
      meta = `<span>${fmt(im.summary.pct_positive, 1)}% positive</span>`;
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

// ---------- settings ------------------------------------------------------------------------
let channelList = [];
async function loadChannels() {
  channelList = (await api("/api/channels")).channels;
  renderSettings();
}
function renderSettings() {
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
    if (first) { guessSettings(); await put("/api/settings", chosenSettings()); }
    await post("/api/analyze", {});
    toast("Analyzing. Each image takes a few seconds.");
    await refreshState();
  } catch (e) { toast(e.message, true); }
}

// ---------- selecting an image ----------------------------------------------------------------
async function selectImage(name) {
  S.sel = name; S.undo = [];
  renderList();
  try {
    const [C, dapi, marker, lab] = await Promise.all([
      api(`/api/images/${encodeURIComponent(name)}/cells`),
      loadPixels(`/api/images/${encodeURIComponent(name)}/view/dapi.png`),
      loadPixels(`/api/images/${encodeURIComponent(name)}/view/marker.png`),
      loadPixels(`/api/images/${encodeURIComponent(name)}/labels.png`),
    ]);
    if (S.sel !== name) return;
    setupImage(C, dapi, marker, lab);
    // sharp outlines arrive a moment later; the pixel outlines show until then
    loadContours(name).then((K) => { if (S.sel === name && S.img) { S.img.contours = K; render(); } })
      .catch(() => {});
  } catch (e) { toast(`Could not open ${name}: ${e.message}`, true); }
}

function setupImage(C, dapi, marker, lab) {
  const W = lab.w, H = lab.h, N = W * H;
  const g = (d) => { const a = new Uint8Array(N); for (let i = 0; i < N; i++) a[i] = d[i * 4]; return a; };
  const ids = new Int32Array(N);
  for (let i = 0; i < N; i++) ids[i] = lab.data[i * 4] | (lab.data[i * 4 + 1] << 8) | (lab.data[i * 4 + 2] << 16);

  const n = C.cell_id.length;
  let maxId = 0; for (const id of C.cell_id) maxId = Math.max(maxId, id);
  const idx = new Int32Array(maxId + 1).fill(-1);
  C.cell_id.forEach((id, i) => (idx[id] = i));

  // boundary pixels per cell, stored compactly (CSR)
  const counts = new Int32Array(n);
  const isEdge = (p, x, y, id) => x === 0 || x === W - 1 || y === 0 || y === H - 1 ||
    ids[p - 1] !== id || ids[p + 1] !== id || ids[p - W] !== id || ids[p + W] !== id;
  for (let y = 0, p = 0; y < H; y++) for (let x = 0; x < W; x++, p++) {
    const id = ids[p]; if (id && id <= maxId && idx[id] >= 0 && isEdge(p, x, y, id)) counts[idx[id]]++;
  }
  const start = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) start[i + 1] = start[i] + counts[i];
  const edge = new Int32Array(start[n]); const fill = start.slice(0, n);
  for (let y = 0, p = 0; y < H; y++) for (let x = 0; x < W; x++, p++) {
    const id = ids[p]; if (id && id <= maxId && idx[id] >= 0 && isEdge(p, x, y, id)) edge[fill[idx[id]]++] = p;
  }

  C.override = C.corrected.map((c, i) => (c ? C.positive[i] : null));
  C.base = C.base_positive.slice();
  S.C = C;
  S.img = { W, H, dapi: g(dapi.data), marker: g(marker.data), ids, idx, edgeStart: start, edge,
            composite: new OffscreenCanvas(W, H), overlay: new OffscreenCanvas(W, H) };
  S.img.overlayData = new ImageData(W, H);

  buildComposite(); drawAllOutlines(); fitView();
  $("viewerEmpty").hidden = true; $("toolbar").hidden = false; $("legend").hidden = false; $("right").hidden = false;
  $("imgTitle").textContent = C.name;
  $("exportCells").href = `/api/images/${encodeURIComponent(C.name)}/cells.csv`;
  setupSlider(); renderStats(); renderApprove();
}

// ---------- drawing --------------------------------------------------------------------------
function buildComposite() {
  const { W, H, dapi, marker, composite } = S.img;
  const im = new ImageData(W, H), d = im.data, L = S.layers;
  const gain = Math.pow(2, +$("gainMarker").value);  // display only
  const lut = new Uint8ClampedArray(256);
  for (let v = 0; v < 256; v++) lut[v] = L.marker ? v * gain : 0;
  // marker in red if the file stores it in red (merged RGB), otherwise green
  const mc = S.C && S.C.marker_color === "red" ? 0 : 1;
  for (let i = 0, j = 0; i < W * H; i++, j += 4) {
    d[j] = 0; d[j + 1] = 0;
    d[j + mc] = lut[marker[i]];
    d[j + 2] = L.dapi ? Math.round(dapi[i] * 0.85) : 0;
    d[j + 3] = 255;
  }
  composite.getContext("2d").putImageData(im, 0, 0);
}
function paintCell(i) {
  const { edge, edgeStart, overlayData } = S.img;
  const c = S.C.positive[i] ? COLORS.pos : COLORS.neg;
  const d = overlayData.data;
  for (let k = edgeStart[i]; k < edgeStart[i + 1]; k++) {
    const j = edge[k] * 4; d[j] = c[0]; d[j + 1] = c[1]; d[j + 2] = c[2]; d[j + 3] = c[3];
  }
}
function drawAllOutlines() {
  for (let i = 0; i < S.C.cell_id.length; i++) paintCell(i);
  flushOverlay();
}
function flushOverlay() { S.img.overlay.getContext("2d").putImageData(S.img.overlayData, 0, 0); render(); }

const canvas = $("viewer"), ctx = canvas.getContext("2d");
function render() {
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
  ctx.drawImage(S.img.composite, 0, 0);
  if (S.layers.outlines) {
    if (S.img.contours && scale >= 0.9) drawVectorOutlines(w, h);
    else { ctx.imageSmoothingEnabled = false; ctx.drawImage(S.img.overlay, 0, 0); }
    // a dot on every cell the user changed
    ctx.fillStyle = COLORS.fix;
    const r = Math.max(2.5 / scale, 1.5);
    S.C.override.forEach((o, i) => {
      if (o === null) return;
      ctx.beginPath(); ctx.arc(S.C.x[i], S.C.y[i], r, 0, 2 * Math.PI); ctx.fill();
    });
  }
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
  const buf = await (await fetch(`/api/images/${encodeURIComponent(name)}/contours.bin`, { cache: "no-store" })).arrayBuffer();
  const n = new Uint32Array(buf, 0, 1)[0];
  const ids = new Int32Array(buf, 4, n);
  const start = new Uint32Array(buf, 4 + 4 * n, n + 1);
  const xy = new Uint16Array(buf, 4 + 4 * n + 4 * (n + 1), 2 * start[n]);
  const minx = new Float32Array(n), miny = new Float32Array(n), maxx = new Float32Array(n), maxy = new Float32Array(n);
  const idx = new Int32Array(n);
  for (let k = 0; k < n; k++) {
    let a = Infinity, b = Infinity, c = -Infinity, d = -Infinity;
    for (let j = start[k]; j < start[k + 1]; j++) {
      const x = xy[2 * j], y = xy[2 * j + 1];
      if (x < a) a = x; if (x > c) c = x; if (y < b) b = y; if (y > d) d = y;
    }
    minx[k] = a; miny[k] = b; maxx[k] = c + 1; maxy[k] = d + 1;
    idx[k] = ids[k] < S.img.idx.length ? S.img.idx[ids[k]] : -1;
  }
  return { n, start, xy, minx, miny, maxx, maxy, idx };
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
function cellAt(ev) {
  if (!S.img) return -1;
  const [x, y] = toImage(ev).map(Math.floor);
  if (x < 0 || y < 0 || x >= S.img.W || y >= S.img.H) return -1;
  const id = S.img.ids[y * S.img.W + x];
  return id && id < S.img.idx.length ? S.img.idx[id] : -1;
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
let drag = null;
canvas.addEventListener("pointerdown", (ev) => { drag = { x: ev.clientX, y: ev.clientY, ox: S.view.ox, oy: S.view.oy, moved: false }; canvas.setPointerCapture(ev.pointerId); });
canvas.addEventListener("pointermove", (ev) => {
  if (drag) {
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
    if (drag.moved) { S.view.ox = drag.ox + dx; S.view.oy = drag.oy + dy; render(); canvas.style.cursor = "grabbing"; }
    return;
  }
  const i = cellAt(ev), hi = $("hoverInfo");
  if (i < 0) { hi.hidden = true; return; }
  const C = S.C;
  const val = C.source === "model" ? `model ${(100 * C.score[i]).toFixed(0)}% sure` : `brightness ${fmt(Math.max(0, C[featureOf()][i]))}`;
  hi.textContent = `Cell ${C.cell_id[i]} · ${val} · ${C.positive[i] ? "positive" : "negative"}${C.override[i] !== null ? " (changed by you)" : ""}`;
  hi.hidden = false;
});
canvas.addEventListener("pointerup", (ev) => {
  const wasClick = drag && !drag.moved;
  drag = null; canvas.style.cursor = "";
  if (wasClick) { const i = cellAt(ev); if (i >= 0) switchCell(i); }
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
  paintCell(i); flushOverlay(); renderStats(); drawHist();
  try {
    const r = await post(`/api/images/${encodeURIComponent(C.name)}/flip`, { cell_id: C.cell_id[i], positive: next });
    updateListSummary(r.summary);
  } catch (e) { toast(`Change not saved: ${e.message}`, true); }
}
function undo() {
  const u = S.undo.pop();
  if (!u) return toast("Nothing to undo.");
  switchCell(u.i, u.prev);
}
function updateListSummary(summary) {
  const im = S.images.find((x) => x.name === S.sel);
  if (im && summary) { im.summary = summary; renderList(); }
}

// ---------- stats ---------------------------------------------------------------------------
function renderStats() {
  const C = S.C, n = C.positive.length;
  let pos = 0, fixed = 0;
  for (let i = 0; i < n; i++) { if (C.positive[i]) pos++; if (C.override[i] !== null) fixed++; }
  $("statPct").textContent = n ? `${fmt(100 * pos / n, 1)}%` : "–";
  $("statPos").textContent = fmt(pos);
  $("statN").textContent = fmt(n);
  const area = C.summary.tissue_area_mm2;
  $("statDens").textContent = area ? fmt(pos / area) : "–";
  $("statFix").textContent = fixed ? `You changed ${fixed} cell${fixed > 1 ? "s" : ""} on this image.` : "";
}

// ---------- threshold / strictness slider -------------------------------------------------------
const T = (v) => Math.sign(v) * Math.log10(1 + Math.abs(v));
const Tinv = (t) => Math.sign(t) * (Math.pow(10, Math.abs(t)) - 1);
const featureOf = () => (S.C.threshold ? S.C.threshold.feature : $("featureSel").value);
let SL = null; // {mode, lo, hi, cutoff, feature}

function quantile(arr, q) {
  const a = arr.filter((v) => v > -1e8).sort((x, y) => x - y);
  return a.length ? a[Math.min(a.length - 1, Math.max(0, Math.floor(q * (a.length - 1))))] : 0;
}
function setupSlider() {
  const C = S.C;
  if (C.source === "model") {
    SL = { mode: "model", lo: 0, hi: 1, cutoff: S.strictness };
    $("sliderTitle").textContent = "Positive if the model is at least";
    $("featureRow").hidden = true;
    $("resetAuto").textContent = "Back to 50%";
    $("sliderHint").textContent = "The learned model makes these calls. Move right to call fewer, surer cells positive.";
  } else {
    const feature = C.threshold ? C.threshold.feature : C.auto.feature;
    $("featureSel").value = feature;
    const vals = C[feature];
    const cutoff = C.threshold ? C.threshold.cutoff : C.auto.cutoff;
    SL = { mode: "threshold", feature, lo: T(quantile(vals, 0.005)), hi: T(quantile(vals, 0.999)), cutoff };
    SL.lo = Math.min(SL.lo, T(cutoff)); SL.hi = Math.max(SL.hi, T(cutoff));
    $("sliderTitle").textContent = "Positive if brighter than";
    $("featureRow").hidden = false;
    $("resetAuto").textContent = "Back to automatic";
    $("sliderHint").textContent = C.threshold ? "You set this threshold." : "Suggested automatically from the signal-free cells. Drag to adjust.";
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
  const show = (v) => (SL.mode === "model" ? `${Math.round(v * 100)}% sure` : fmt(Math.max(0, v)));
  $("sliderVal").textContent = show(SL.cutoff);
  $("sliderLo").textContent = SL.mode === "model" ? "0%" : "dim";
  $("sliderHi").textContent = SL.mode === "model" ? "100%" : "bright";
}
function applyCutoff() {
  const C = S.C, n = C.positive.length;
  const vals = SL.mode === "model" ? C.score : C[SL.feature];
  for (let i = 0; i < n; i++) {
    C.base[i] = vals[i] >= SL.cutoff;
    C.positive[i] = C.override[i] === null ? C.base[i] : C.override[i];
  }
  drawAllOutlines(); renderStats(); drawHist(); syncSliderInput();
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

// ---------- toolbar, keys, wiring ----------------------------------------------------------------
function toggleLayer(layer) {
  S.layers[layer] = !S.layers[layer];
  document.querySelector(`.tbtn[data-layer="${layer}"]`).classList.toggle("on", S.layers[layer]);
  if (layer !== "outlines") buildComposite();
  render();
}
document.querySelectorAll(".tbtn[data-layer]").forEach((b) => b.addEventListener("click", () => toggleLayer(b.dataset.layer)));
$("undoBtn").addEventListener("click", undo);
$("gainMarker").addEventListener("input", (e) => {
  $("gainVal").textContent = `${Math.pow(2, +e.target.value).toFixed(1).replace(/\.0$/, "")}×`;
  if (S.img) { buildComposite(); render(); }
});
$("fitBtn").addEventListener("click", () => S.img && fitView());
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || !S.img) return;
  const k = e.key.toLowerCase();
  if (k === "d") toggleLayer("dapi"); else if (k === "m") toggleLayer("marker");
  else if (k === "o") toggleLayer("outlines"); else if (k === "z") undo(); else if (k === "f") fitView();
});
$("fileInput").addEventListener("change", (e) => { upload([...e.target.files]); e.target.value = ""; });
const wrap = $("viewerWrap");
wrap.addEventListener("dragover", (e) => e.preventDefault());
wrap.addEventListener("drop", (e) => { e.preventDefault(); upload([...e.dataTransfer.files]); });
["dapiSel", "markerSel", "compSel"].forEach((id) => $(id).addEventListener("change", saveSettings));
$("reanalyze").addEventListener("click", async () => {
  await post("/api/analyze", {}); toast("Re-analyzing…"); S.C = null; await refreshState();
});

(async () => {
  try { await loadChannels(); await refreshState(); } catch (e) { toast(e.message, true); }
})();
