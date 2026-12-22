/* ==========================================================================
   Swiss Landscape Signatures — atlas application
   Vanilla JS + deck.gl (maps). Charts are hand-rolled SVG per the dataviz
   method (thin marks, hairline grid, direct labels, validated palette).
   ========================================================================== */
"use strict";

/* Build stamp injected at deploy time (_build_dist.sh replaces 1789651672).
   Appended to data fetches so a new deploy busts the browser's data cache on a
   normal reload: index.html is no-cache → it references app.js?v=<newhash> →
   the fresh app.js carries a new BUILD → data/*.json?v=<BUILD> misses cache. */
const BUILD = "1789651672";
const bust = (u) => u + (u.includes("?") ? "&" : "?") + "v=" + BUILD;

/* ------------------------------------------------------------------ state */
const S = {
  meta: null, clusters: [], byId: new Map(), extra: {}, medoids: new Map(),
  axes: null, axesExtra: {}, rasterMeta: null, evidence: null, clusterability: null,
  archetypes: null, docs: null,
  gradient: null, axesGrid: null, cellByXY: null, axesByXY: null, boundSegs: null,
  points: null,
  view: null, inited: {},
  atlas: {
    deck: null,
    active: [],              // ordered layer keys: "field:gradient", "struct:cluster_distinct", "axis:5", "ica:12", "pts:comm", "pts:arch"
    detail: null,            // last-activated key — drives the detail card
    commSel: null,           // Set of visible community ids (null = all 116)
    archSel: null,           // Set of visible archetype ids (null = all 48)
    rev: 0,                  // selection revision (cache key for point subsets)
    bounds: false, ptSize: 1.2, pointsLoaded: false,
  },
  pred: { deck: null, last: null, modes: null },
  comm: { sel: null, sort: "cluster_size", q: "", photosOnly: false },
  palette: null,
};

let API = new URL(location.href).searchParams.get("api") || "http://127.0.0.1:8766";
// Remote deployments ship data/remote_config.json carrying the current Predict
// tunnel URL (written by _run_predict_tunnel.sh); an explicit ?api= wins.
fetch("data/remote_config.json")
  .then((r) => (r.ok ? r.json() : null))
  .then((c) => { if (c?.api && !new URL(location.href).searchParams.get("api")) API = c.api; })
  .catch(() => {});

/* ------------------------------------------------------------------ utils */
const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const fmt = {
  int: (n) => (n == null ? "n/a" : Number(n).toLocaleString("en-US")),
  f: (n, d = 3) => (n == null || Number.isNaN(+n) ? "n/a" : Number(n).toFixed(d)),
  pct: (n, d = 1) => (n == null || Number.isNaN(+n) ? "n/a" : (n * 100).toFixed(d) + "%"),
};
const _json = new Map();
function J(url, dflt) {
  if (!_json.has(url)) {
    _json.set(url, fetch(bust(url)).then((r) => { if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.json(); })
      .catch((e) => { if (dflt !== undefined) return dflt; throw e; }));
  }
  return _json.get(url);
}
function el(html) { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; }

function hslToRgb(h, s, l) {
  h = ((h % 360) + 360) % 360 / 360;
  if (s === 0) { const v = Math.round(l * 255); return [v, v, v]; }
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s, p = 2 * l - q;
  const c = (t) => { if (t < 0) t += 1; if (t > 1) t -= 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t; if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6; return p; };
  return [Math.round(c(h + 1 / 3) * 255), Math.round(c(h) * 255), Math.round(c(h - 1 / 3) * 255)];
}
function buildPalette(n = 256) { // must match prepare_data._palette_rgb (raster hues)
  const out = new Uint8Array(n * 3);
  for (let i = 0; i < n; i++) {
    const [r, g, b] = hslToRgb(((i * 47) + 17) % 360, 0.7, i % 2 ? 0.62 : 0.55);
    out[3 * i] = r; out[3 * i + 1] = g; out[3 * i + 2] = b;
  }
  return out;
}
const commColor = (id) => { const p = S.palette, i = (id % 256) * 3; return `rgb(${p[i]},${p[i + 1]},${p[i + 2]})`; };
const commName = (id) => { const c = S.byId.get(id); return c?.display_name || `Community ${id}`; };

/* ------------------------------------------------------------- colormaps */
function rampFn(stops) {
  return (t) => {
    t = Math.max(0, Math.min(1, t));
    for (let i = 0; i < stops.length - 1; i++) {
      if (t <= stops[i + 1][0]) {
        const a = stops[i], b = stops[i + 1], f = (t - a[0]) / (b[0] - a[0] + 1e-9);
        return [0, 1, 2].map((k) => Math.round(a[k + 1] + (b[k + 1] - a[k + 1]) * f));
      }
    }
    return stops.at(-1).slice(1);
  };
}
const CMAP = {
  coolwarm: rampFn([[0, 59, 76, 192], [0.25, 122, 158, 234], [0.5, 221, 221, 221], [0.75, 233, 132, 113], [1, 180, 4, 38]]),
  viridis: rampFn([[0, 68, 1, 84], [0.25, 59, 82, 139], [0.5, 33, 145, 140], [0.75, 94, 201, 98], [1, 253, 231, 37]]),
  inferno: rampFn([[0, 0, 0, 4], [0.25, 87, 16, 110], [0.5, 188, 55, 84], [0.75, 249, 142, 9], [1, 252, 255, 164]]),
  magma: rampFn([[0, 0, 0, 4], [0.25, 81, 18, 124], [0.5, 183, 55, 121], [0.75, 252, 137, 97], [1, 252, 253, 191]]),
  // multi-hue diverging (RdYlBu reversed, matplotlib-matched) — the dominant gradient
  rdylbu: rampFn([[0, 49, 54, 149], [0.25, 144, 195, 221], [0.5, 254, 254, 190], [0.75, 248, 139, 81], [1, 165, 0, 38]]),
};
function cssRamp(name) {
  const f = CMAP[name] || CMAP.viridis;
  const stops = [];
  for (let i = 0; i <= 8; i++) { const [r, g, b] = f(i / 8); stops.push(`rgb(${r},${g},${b}) ${(i / 8 * 100).toFixed(0)}%`); }
  return `linear-gradient(90deg, ${stops.join(", ")})`;
}

/* --------------------------------------------------------------- SVG kit */
const CHART = { blue: "#2e6bbd", red: "#c8332b", green: "#2e8f57", violet: "#8a55c8", ink: "#fff", ink2: "#fff", mut: "#fff", hair: "rgba(255,255,255,0.14)", hair2: "rgba(255,255,255,0.28)" };

function hBars(rows, { max = 1, w = 520, bar = 16, gap = 12, color = CHART.blue, valFmt = (v) => fmt.f(v, 3), labelW = 120 } = {}) {
  const h = rows.length * (bar + gap) + 6;
  const plotW = w - labelW - 60;
  let out = `<svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img">`;
  rows.forEach((r, i) => {
    const y = i * (bar + gap) + 3, bw = Math.max(2, (r.v / max) * plotW);
    out += `<text x="${labelW - 8}" y="${y + bar / 2 + 3.5}" text-anchor="end" class="lbl">${esc(r.label)}</text>`;
    out += `<rect x="${labelW}" y="${y}" width="${bw}" height="${bar}" rx="0" fill="${r.color || color}"/>`;
    out += `<rect x="${labelW + bw - Math.min(4, bw)}" y="${y}" width="${Math.min(4, bw)}" height="${bar}" rx="2" fill="${r.color || color}"/>`;
    out += `<text x="${labelW + bw + 8}" y="${y + bar / 2 + 3.5}">${valFmt(r.v)}</text>`;
  });
  out += `<line x1="${labelW}" y1="0" x2="${labelW}" y2="${h - 2}" class="axis-line" stroke-width="1"/>`;
  return out + "</svg>";
}

function stepChart(series, { w = 560, h = 240, pad = { l: 40, r: 16, t: 14, b: 30 }, xLabel = "", yLabel = "", marker = null } = {}) {
  const xs = series[0].pts.map((p) => p[0]);
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const ymax = Math.max(...series.flatMap((s) => s.pts.map((p) => p[1]))) * 1.08;
  const X = (x) => pad.l + (x - xmin) / (xmax - xmin) * (w - pad.l - pad.r);
  const Y = (y) => h - pad.b - (y / ymax) * (h - pad.t - pad.b);
  let out = `<svg class="svg-chart" viewBox="0 0 ${w} ${h}" role="img">`;
  const yt = niceTicks(0, ymax, 4);
  for (const t of yt) {
    out += `<line x1="${pad.l}" x2="${w - pad.r}" y1="${Y(t)}" y2="${Y(t)}" class="grid" stroke-width="1"/>`;
    out += `<text x="${pad.l - 7}" y="${Y(t) + 3.5}" text-anchor="end">${t}</text>`;
  }
  for (const x of xs) out += `<text x="${X(x)}" y="${h - pad.b + 16}" text-anchor="middle">${x}</text>`;
  out += `<line x1="${pad.l}" x2="${w - pad.r}" y1="${Y(0)}" y2="${Y(0)}" class="axis-line" stroke-width="1"/>`;
  if (xLabel) out += `<text x="${(pad.l + w - pad.r) / 2}" y="${h - 4}" text-anchor="middle">${esc(xLabel)}</text>`;
  for (const s of series) {
    let d = "";
    s.pts.forEach(([x, y], i) => {
      const px = X(x), py = Y(y);
      d += i === 0 ? `M ${px} ${py}` : ` H ${px} V ${py}`;
    });
    out += `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"/>`;
    for (const [x, y] of s.pts) out += `<circle cx="${X(x)}" cy="${Y(y)}" r="4" fill="${s.color}" stroke="#fff" stroke-width="2"><title>${esc(s.name)} · ρ=${x} → ${y}</title></circle>`;
    const last = s.pts.at(-1), first = s.pts[0];
    out += `<text x="${X(first[0])}" y="${Y(first[1]) - 9}" text-anchor="start" class="lbl">${first[1]}</text>`;
    out += `<text x="${X(last[0]) + 8}" y="${Y(last[1]) + 3.5}" class="lbl">${last[1]}</text>`;
  }
  if (marker) {
    out += `<line x1="${X(marker.x)}" x2="${X(marker.x)}" y1="${pad.t}" y2="${h - pad.b}" stroke="${CHART.hair2}" stroke-width="1"/>`;
    out += `<text x="${X(marker.x)}" y="${pad.t + 2}" text-anchor="middle" class="lbl">${esc(marker.label)}</text>`;
  }
  return out + "</svg>";
}
function niceTicks(lo, hi, n) {
  const span = hi - lo, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 5, 10].map((m) => m * mag).find((s) => span / s <= n + 0.5) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v * 100) / 100);
  return out;
}

/* --------------------------------------------------------------- deck kit */
function showRenderError(canvas, err) {
  const wrap = canvas.closest(".plate"); if (!wrap || $(".render-error", wrap)) return;
  const msg = String(err?.message || err || "unknown");
  wrap.appendChild(el(`<div class="render-error"><b>Could not render this plate</b>
    ${/webgl|context/i.test(msg) ? `<div>The browser refused a WebGL context; enable hardware acceleration (chrome://settings/system) and reload.</div>` : ""}
    <pre>${esc(msg)}</pre></div>`));
}
function cartoTiles(id) {
  return new deck.TileLayer({
    // CARTO basemaps require a key (unkeyed tiles are watermarked); the key is public by design
    id, data: "https://basemaps.cartocdn.com/dark_nolabels/{z}/{x}/{y}.png?key=cb1_3oke_1_c75a074257d351051c0064e2",
    minZoom: 0, maxZoom: 19, tileSize: 256,
    renderSubLayers: (props) => {
      const t = props.tile; let b;
      if (t.bbox && typeof t.bbox.west === "number") b = [t.bbox.west, t.bbox.south, t.bbox.east, t.bbox.north];
      else if (Array.isArray(t.boundingBox)) b = [t.boundingBox[0][0], t.boundingBox[0][1], t.boundingBox[1][0], t.boundingBox[1][1]];
      else return null;
      return new deck.BitmapLayer(props, { data: null, image: props.data, bounds: b });
    },
  });
}
function chDeck(canvas, extra = {}) {
  return new deck.Deck({
    canvas,
    views: new deck.MapView({ id: "m", controller: true }),
    initialViewState: { longitude: 8.23, latitude: 46.82, zoom: 7.05, minZoom: 5.4, maxZoom: 15 },
    controller: true,
    parameters: { clearColor: [0.051, 0.063, 0.086, 1] },
    onError: (e) => { console.error("[deck]", e); showRenderError(canvas, e); },
    ...extra,
  });
}

/* binary loaders (formats written by prepare_data.py) */
async function fetchMaybeChunked(url) {
  // Cloudflare Pages caps files at 25 MiB: the deploy splits big binaries into
  // url.partN + a url-adjacent parts manifest. Local serving keeps one file.
  try {
    const mr = await fetch(url.replace(/\.bin$/, "_parts.json"));
    if (mr.ok) {
      const meta = await mr.json();
      const parts = await Promise.all(Array.from({ length: meta.parts }, (_, i) =>
        fetch(`${url}.part${i}`).then((r) => { if (!r.ok) throw new Error(`part ${i}`); return r.arrayBuffer(); })));
      const out = new Uint8Array(meta.bytes);
      let off = 0;
      for (const b of parts) { out.set(new Uint8Array(b), off); off += b.byteLength; }
      return out.buffer;
    }
  } catch (e) { /* fall through to the single-file path */ }
  return fetch(url).then((r) => r.arrayBuffer());
}
async function loadPointsBin(url) {
  const buf = await fetchMaybeChunked(url);
  const dv = new DataView(buf);
  const ver = dv.getUint32(4, true);
  const n = dv.getUint32(8, true), wide = dv.getUint32(12, true) === 1;
  let off = 16;
  const lat = new Float32Array(buf, off, n); off += n * 4;
  const lon = new Float32Array(buf, off, n); off += n * 4;
  const cid = wide ? new Uint16Array(buf, off, n) : new Uint8Array(buf, off, n);
  off += n * (wide ? 2 : 1);
  // v2+: trailing u8 = dominant archetype (v1's slot was legacy zeros);
  // v3: second trailing u8 = per-frame localizability quantile (0 = missing)
  const arch = ver >= 2 ? new Uint8Array(buf, off, n) : null;
  off += n;
  const loc = ver >= 3 ? new Uint8Array(buf, off, n) : null;
  return { n, lat, lon, cid, arch, loc };
}
async function ensurePoints() {
  if (!S.points) S.points = await loadPointsBin("data/points.bin");
  if (!S._ptPos) {
    const { lat, lon, n } = S.points, p = new Float32Array(n * 2);
    for (let i = 0; i < n; i++) { p[2 * i] = lon[i]; p[2 * i + 1] = lat[i]; }
    S._ptPos = p;
  }
  return S.points;
}

/* photo lightbox */
function lightbox(src, cap = "") {
  const lb = el(`<div class="lightbox"><img src="${src}" alt=""/><div class="lb-cap">${esc(cap)}</div></div>`);
  lb.addEventListener("click", () => lb.remove());
  document.body.appendChild(lb);
}
document.addEventListener("click", (e) => {
  const img = e.target.closest("[data-zoom]");
  if (img) lightbox(img.dataset.zoom || img.src, img.dataset.cap || "");
});

/* pole split for bipolar VLM axis names ("+pole vs −pole") */
const splitPoles = (name) => {
  const p = String(name || "").split(/\s+(?:to|vs\.?|↔|—|–|->|→)\s+/i);
  return p.length === 2 ? [p[0].trim(), p[1].trim()] : [name, name];
};

/* ------------------------------------------------------------------ boot */
const VIEWS = ["finding", "manifold", "atlas", "communities", "evidence", "predict", "docs"];
const INIT = { finding: initFinding, manifold: initManifold, atlas: initAtlas, communities: initCommunities, evidence: initEvidence, predict: initPredict, docs: initDocs };

function parseHash() {
  const h = location.hash.replace(/^#\/?/, "");
  const [path, qs] = h.split("?");
  return { view: VIEWS.includes(path) ? path : "finding", params: new URLSearchParams(qs || "") };
}
async function route() {
  const { view, params } = parseHash();
  S.view = view;
  $$(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === view));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
  window.scrollTo({ top: 0, behavior: "instant" });
  if (!S.inited[view]) { S.inited[view] = true; try { await INIT[view](params); } catch (e) { console.error(`[${view}]`, e); } }
  else if (view === "atlas" && params.toString()) applyAtlasParams(params);
  else if (view === "communities" && params.get("c") != null) selectCommunity(+params.get("c"));
  if (view === "atlas" && S.atlas.deck) setTimeout(() => S.atlas.deck.redraw(true), 40);
  if (view === "predict" && S.pred.deck) setTimeout(() => S.pred.deck.redraw(true), 40);
}
window.addEventListener("hashchange", route);
document.addEventListener("keydown", (e) => {
  if (e.target.matches("input,select,textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  const i = +e.key - 1;
  if (i >= 0 && i < VIEWS.length) location.hash = `#/${VIEWS[i]}`;
});

async function boot() {
  if (new URL(location.href).searchParams.get("static")) document.documentElement.classList.add("static");
  const [meta, clusters, extra, medoids, axes, axesExtra, ica, rasterMeta, archetypes] = await Promise.all([
    J("data/run_meta.json"), J("data/clusters.json"), J("data/clusters_extra.json", {}),
    J("data/medoids.json", []), J("data/axes.json"), J("data/axes_extra.json", {}),
    J("data/ica.json", null),
    J("data/raster_meta.json"),
    J("data/archetypes.json", null),
  ]);
  S.meta = meta; S.clusters = clusters; S.extra = extra;
  S.byId = new Map(clusters.map((c) => [c.cluster_id, c]));
  S.medoids = new Map(medoids.map((m) => [m.cluster_id, m]));
  S.axes = axes; S.axesExtra = axesExtra; S.ica = ica; S.rasterMeta = rasterMeta;
  S.archetypes = archetypes;
  S.palette = buildPalette(256);
  $("#mast-status").textContent = "Three vision models · one continuum";
  if (!location.hash) location.hash = "#/finding";
  route();
  const q = new URL(location.href).searchParams; // dev helpers for headless screenshots
  if (q.get("scroll")) setTimeout(() => window.scrollTo({ top: +q.get("scroll"), behavior: "instant" }), 900);
  if (q.get("shift")) document.body.style.transform = `translateY(-${+q.get("shift")}px)`;
}

/* ======================================================================= */
/*  FINDING                                                                */
/* ======================================================================= */
function runCounter(b) {
  if (b._done) return;
  b._done = true;
  const target = +b.dataset.count, dur = 1600;
  if (document.documentElement.classList.contains("static")) { b.textContent = target.toLocaleString("en-US"); return; }
  const t0 = performance.now();
  const tick = (t) => {
    const p = Math.max(0, Math.min(1, (t - t0) / dur)), e2 = 1 - (1 - p) ** 3;
    b.textContent = Math.round(target * e2).toLocaleString("en-US");
    if (p < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
  // rAF can be throttled/paused (headless, background tabs) — guarantee the number
  setTimeout(() => { b.textContent = target.toLocaleString("en-US"); }, dur + 400);
}
async function initFinding() {
  // reveal-on-scroll (with a fallback: above-the-fold content must never stay hidden)
  const io = new IntersectionObserver((es) => es.forEach((x) => x.isIntersecting && x.target.classList.add("in")),
    { threshold: 0.14 });
  $$("#view-finding .reveal").forEach((n) => io.observe(n));
  setTimeout(() => $$("#view-finding .hero .reveal").forEach((n) => n.classList.add("in")), 700);
  setTimeout(() => $$("#view-finding .reveal").forEach((n) => {
    const r = n.getBoundingClientRect();
    if (r.top < innerHeight && r.bottom > 0) n.classList.add("in");
  }), 1200);

  // stat count-up
  const cio = new IntersectionObserver((es) => {
    es.forEach((x) => { if (x.isIntersecting) { cio.unobserve(x.target); runCounter(x.target); } });
  }, { threshold: 0.4 });
  $$("#hero-statbar b").forEach((b) => cio.observe(b));
  setTimeout(() => $$("#hero-statbar b").forEach(runCounter), 900);

  morphInit();
  stripInit();
  pyramidInit();
  axisRailInit();
  mosaicInit();
  triInit();
}

/* The Manifold tab: the full interface, kept alive across tab switches */
async function initManifold() {
  const f = $("#manifold-frame");
  if (!f.getAttribute("src")) f.src = "field3d.html?embed=1";
}

/* the Swiss Manifold, slowly orbiting — the measured answer: one continuous fabric */
function morphInit() {
  const box = $("#orbit-box");
  const staticMode = document.documentElement.classList.contains("static") ||
    matchMedia("(prefers-reduced-motion: reduce)").matches;
  let started = false;
  const start = async () => {
    if (started) return; started = true;
    const buf = await (await fetch(bust("data/field3d_points.bin"))).arrayBuffer();
    const dv = new DataView(buf);
    const n = dv.getUint32(4, true);
    let o = 8;
    const xs = new Float32Array(buf, o, n); o += 4 * n;
    const ys = new Float32Array(buf, o, n); o += 4 * n;
    const dim = new Float32Array(buf, o, n); o += 4 * n;
    const rgb = new Uint8Array(buf, o, 3 * n);
    // same column recipe as field3d.html, coarser fill for the side panel
    const T_MIN = 10, T_MAX = 200, KM = 22 * 0.65 / T_MAX, DZ = 1.0;
    let dmin = Infinity, dmax = -Infinity, xk = 0, yk = 0;
    for (let i = 0; i < n; i++) {
      if (dim[i] < dmin) dmin = dim[i]; if (dim[i] > dmax) dmax = dim[i];
      if (xs[i] > xk) xk = xs[i]; if (ys[i] > yk) yk = ys[i];
    }
    const zTop = (i) => (T_MIN + (T_MAX - T_MIN) * (dim[i] - dmin) / (dmax - dmin)) * KM;
    const h01 = (i, k) => {
      let h = (Math.imul(i + 1, 2654435761) ^ Math.imul(k + 1, 1597334677)) >>> 0;
      h = Math.imul(h ^ (h >>> 16), 2246822519) >>> 0;
      return (h >>> 8) / 16777216;
    };
    let total = 0;
    for (let i = 0; i < n; i++) total += ((zTop(i) / DZ) | 0) + 1;
    const pos = new Float32Array(3 * total), col = new Uint8Array(4 * total);
    let p = 0;
    for (let i = 0; i < n; i++) {
      const zt = zTop(i), fills = (zt / DZ) | 0;
      for (let k = 0; k <= fills; k++) {
        pos[3 * p] = xs[i]; pos[3 * p + 1] = ys[i];
        pos[3 * p + 2] = k === fills ? zt : (k + h01(i, k)) * DZ;
        col[4 * p] = rgb[3 * i]; col[4 * p + 1] = rgb[3 * i + 1];
        col[4 * p + 2] = rgb[3 * i + 2]; col[4 * p + 3] = 255;
        p += 1;
      }
    }
    class OrbitCore extends deck.PointCloudLayer {
      getShaders() {
        const s = super.getShaders();
        s.inject = { ...(s.inject || {}), "fs:DECKGL_FILTER_COLOR":
          "float ga = exp(-7.0 * dot(geometry.uv, geometry.uv)); if (ga < 0.55) discard; color.a *= ga;" };
        return s;
      }
    }
    OrbitCore.layerName = "OrbitCore";
    class OrbitHalo extends deck.PointCloudLayer {
      getShaders() {
        const s = super.getShaders();
        s.inject = { ...(s.inject || {}), "fs:DECKGL_FILTER_COLOR":
          "color.a *= exp(-7.0 * dot(geometry.uv, geometry.uv));" };
        return s;
      }
    }
    OrbitHalo.layerName = "OrbitHalo";
    const data = { length: total, attributes: {
      getPosition: { value: pos, size: 3 }, getColor: { value: col, size: 4 } } };
    const mk = (id, Cls, params) => new Cls({ id, data, pointSize: 1.6, material: false,
      coordinateSystem: deck.COORDINATE_SYSTEM.CARTESIAN, pickable: false, ...params });
    const w = box.clientWidth || 640, h = box.clientHeight || 480;
    const vs0 = { target: [xk / 2, yk / 2, 5], rotationX: 42, rotationOrbit: 0,
      zoom: Math.log2(Math.min(w / xk, h / yk)) - 0.32 };
    const dko = new deck.Deck({
      parent: box,
      views: new deck.OrbitView({ orthographic: true, near: -4000, far: 4000 }),
      controller: false,
      viewState: vs0,
      layers: [mk("o-core", OrbitCore, {}),
        mk("o-halo", OrbitHalo, { parameters: { depthWriteEnabled: false, depthCompare: "less-equal" } })],
      style: { background: "#050608" },
    });
    if (!staticMode) {
      let orbit = 0;
      const spin = () => {
        if (S._orbitVisible) {           // only burn frames while the panel shows
          orbit += 0.055;
          dko.setProps({ viewState: { ...vs0, rotationOrbit: orbit } });
        }
        requestAnimationFrame(spin);
      };
      requestAnimationFrame(spin);
    }
  };
  const io = new IntersectionObserver((es) => es.forEach((x) => {
    S._orbitVisible = x.isIntersecting;
    if (x.isIntersecting) start();
  }), { rootMargin: "160px" });
  io.observe(box);
}
async function stripInit() {
  const strip = await J("data/strip.json", { gids: [] });
  const track = $("#strip-track");
  const imgs = strip.gids.map((g) => `<img src="data/strip/${g}.jpg" loading="lazy" alt=""/>`).join("");
  track.innerHTML = imgs + imgs; // duplicate for seamless marquee
}

async function pyramidInit() {
  const ev = await J("data/evidence_extra.json", {});
  const layers = ev.pyramid?.layers || [];
  $("#pyramid").innerHTML = layers.map((l, i) => `
    <div class="pyr-row reveal ${i ? `d${Math.min(i, 4)}` : ""}">
      <div class="pyr-no">0${l.n}</div>
      <div class="pyr-title"><b>${esc(l.title)}</b><span>${esc(l.sub)}</span></div>
      <div class="pyr-text">${esc(l.text)}</div>
    </div>`).join("");
  const io = new IntersectionObserver((es) => es.forEach((x) => x.isIntersecting && x.target.classList.add("in")), { threshold: 0.1 });
  $$("#pyramid .reveal").forEach((n) => io.observe(n));
  setTimeout(() => $$("#pyramid .reveal").forEach((n) => {
    const r = n.getBoundingClientRect();
    if (r.top < innerHeight && r.bottom > 0) n.classList.add("in");
  }), 1300);
}

function axisRailInit() {
  const ex = S.axesExtra || {};
  $("#axis-rail").innerHTML = S.axes.axes.map((a) => {
    const [pp, pm] = splitPoles(a.name);
    const hi = (ex[String(a.axis)]?.["+"] || a.exemplars_high || []).slice(0, 2);
    const lo = (ex[String(a.axis)]?.["-"] || a.exemplars_low || []).slice(0, 2);
    const img = (g) => `<img src="data/axis_thumbs/${g}.jpg" loading="lazy" onerror="this.style.visibility='hidden'" alt=""/>`;
    return `<a class="axis-card" href="#/atlas?axis=${a.axis}">
      <div class="ax-imgs"><div class="col">${lo.map(img).join("")}</div><div class="col">${hi.map(img).join("")}</div></div>
      <div class="ax-poles"><span>− ${esc(pm)}</span><span>${esc(pp)} +</span></div>
      <div class="ax-name">${a.axis}. ${esc(a.name)}</div>
      <div class="ax-meta"><div class="agree-meter"><i style="width:${(a.agreement || 0) * 100}%"></i></div>
      <span class="mono">agreement ${fmt.f(a.agreement, 2)}</span></div></a>`;
  }).join("");
}

async function mosaicInit() {
  const picks = [];
  const sorted = [...S.clusters].sort((a, b) => b.cluster_size - a.cluster_size);
  for (const c of sorted) {
    const t = S.extra[String(c.cluster_id)]?.thumbs;
    if (t?.length) picks.push({ gid: t[0], cid: c.cluster_id });
    if (picks.length >= 9) break;
  }
  $("#region-mosaic").innerHTML = picks.map((p) =>
    `<img src="data/community_thumbs/${p.gid}.jpg" loading="lazy" alt="" title="${esc(commName(p.cid))}"/>`).join("");
}

function triInit() {
  $("#tri-diagram").innerHTML = `
  <svg viewBox="0 0 780 440" role="img" aria-label="Cross-model agreement diagram">
    <defs><marker id="dotm" markerWidth="6" markerHeight="6" refX="3" refY="3"><circle cx="3" cy="3" r="2" fill="#fff"/></marker></defs>
    <g font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="11" fill="#fff">
      <line x1="262" y1="102" x2="518" y2="102" stroke="rgba(255,255,255,0.32)" stroke-width="1.6"/>
      <line x1="180" y1="140" x2="362" y2="326" stroke="rgba(255,255,255,0.32)" stroke-width="1.2"/>
      <line x1="600" y1="140" x2="418" y2="326" stroke="rgba(255,255,255,0.32)" stroke-width="1.2"/>
      <text x="390" y="52" text-anchor="middle" fill="#fff" font-weight="bold">CKA 0.899 · partition AMI 0.684</text>
      <text x="390" y="68" text-anchor="middle">same family, 76% of the seed ceiling</text>
      <text x="222" y="242" text-anchor="middle" transform="rotate(46 222 242)">SVCCA@32 ≈ 0.90 · AMI 0.529</text>
      <text x="558" y="242" text-anchor="middle" transform="rotate(-46 558 242)">CKA ≈ 0.47 · cuts diverge</text>
      <g text-anchor="middle">
        <rect x="105" y="70" width="150" height="64" rx="4" fill="#101216"/>
        <text x="180" y="97" fill="#fff" font-weight="bold" font-size="13">DINOv3 ViT-7B</text>
        <text x="180" y="116" fill="#fff">4096-D · 116 comm.</text>
        <rect x="525" y="70" width="150" height="64" rx="4" fill="#101216"/>
        <text x="600" y="97" fill="#fff" font-weight="bold" font-size="13">DINOv3 ViT-H</text>
        <text x="600" y="116" fill="#fff">1280-D · 103 comm.</text>
        <rect x="315" y="322" width="150" height="78" rx="4" fill="#101216" stroke="#c8332b" stroke-width="1.4"/>
        <text x="390" y="345" fill="#fff" font-weight="bold" font-size="13">V-JEPA 2.1</text>
        <text x="390" y="364" fill="#fff">1664-D · 113 comm.</text>
        <text x="390" y="384" fill="#fff" font-size="11" opacity="0.82">a different model family</text>
      </g>
      <text x="390" y="408" text-anchor="middle" fill="#fff">V-JEPA 2.1 corroborates the continuum’s shape but is dominated by capture</text>
      <text x="390" y="424" text-anchor="middle" fill="#fff">source (PERMANOVA 0/5), a caveat carried, not hidden.</text>
    </g>
  </svg>`;
}

/* ======================================================================= */
/*  ATLAS                                                                  */
/* ======================================================================= */
/* The signature field: ALL 32 registered cross-model axes rendered at once.
   A spatial PCA over the regionally-smoothed axis fields gives the top-3
   geographic modes; cells are colored by their position along them in
   perceptually-uniform Oklab (mode 1 -> lightness, modes 2+3 -> the hue plane,
   hue wheel anchored so axis 1's suburban pole reads orange). Loadings,
   landmark pins and the honesty numbers come from raster_meta.signature. */
const M2D_ICON = "conic-gradient(#7ac36a,#2fb2a7,#4a8fdf,#c05de8,#e86aa6,#f2803a,#7ac36a)";

const FIELD_LAYERS = [
  { id: "manifold2d", name: "The Swiss Manifold (2D)", sub: "155k observed blocks · PaCMAP → perceptual color", manifold: true,
    tag: "The Swiss Manifold: flat (the 3D view's 2D twin)",
    method: "The flat version of the Swiss Manifold: every observed ~300 m block of street-level capture is drawn at its location and colored by a 3-component PaCMAP embedding of its full 32-axis visual signature, the identical computation and palette behind the interactive 3D point volume on the landing page. PaCMAP arranges blocks with similar overall signatures near each other in a 3-dimensional space that is then read directly as perceptual color, so similar color means similar overall visual character across all 32 axes at once. Unlike the kriged signature-field plate, nothing here is interpolated: only observed blocks are drawn, and the color of each comes from the same per-block record that powers the 3D view. Open the landing page's manifold for the volumetric version, where column height carries the local intrinsic dimension." },
  { id: "sampling", name: "Sampling locations", sub: "5,932,938 frames \u00b7 every observed point", points: "sampling",
    tag: "The sampling: every frame location",
    method: "Every geolocated street-level frame inside Switzerland, drawn as a single white point at its exact position: 5,932,938 points, no aggregation, no interpolation. This is the observation footprint of the whole atlas: the road, rail and trail network along which the imagery was captured. Where this layer is dark, nothing was observed, and every other layer is either empty there or interpolating." },
  { id: "localizability", name: "Localizability", sub: "per-frame measurement · every Swiss frame", points: "loc", ramp: "viridis", poles: ["generic", "distinctive"],
    tag: "Plate II: localizability, per frame",
    method: "For each of the 7,215,142 images we find its k=100 most visually similar images anywhere in Switzerland (exact cosine kNN in the raw embedding space, with self, near-duplicates, same-panorama and same-burst neighbours masked) and measure the geographic spread of where those look-alikes actually are (standard distance of their coordinates). Localizability = −log(spread), density-corrected: scores are residualized on local sampling density, so heavily-photographed places do not read as distinctive merely because coverage is dense (verified against a coordinate-permutation null). High = the visual character of a scene pins down where it is; low = the scene could be almost anywhere. Every geolocated frame is drawn at its own location, colored by its own score (quantile-scaled): the measurement itself, per point, with no interpolation." },
  { id: "edges", name: "Rate of change", sub: "perceptual edges · observed", ramp: "inferno", poles: ["homogeneous", "steep transition"],
    tag: "Plate III: perceptual-edge field",
    method: "The local rate of visual change: around each image, embedding distance is regressed against geographic distance (a local variogram), and the capture-noise floor (the ‘nugget’ measured from co-located image pairs) is subtracted, so camera and session artifacts don’t masquerade as landscape change. High values are perceptual edges: zones where the visual character changes fastest; they align with official Landschaftstypologie boundaries at 2.4× chance. Shown as observed: binned and lightly smoothed, with alpha fading where street-level coverage is sparse, no interpolation into unobserved terrain." },
  { id: "ws1_localid", name: "Local dimension", sub: "intrinsic dimension (WS1) · h3 hexes, kriged", ramp: "magma", poles: ["low (simple)", "high (visually rich)"],
    tag: "Plate IV: local intrinsic dimension (WS1)",
    method: "The intrinsic dimensionality of the local visual-embedding cloud: within each hexagonal unit, the spectrum of the local embedding covariance counts how many independent visual directions the area’s images actually span, at a matched sample size per unit, so densely photographed places do not read as extra-dimensional merely from having more frames. High = visually rich: many independent ways scenes vary; low = visually simple or repetitive. Unlike the other plates this field is estimated per areal unit, not per image: hex estimates are interpolated to a continuous surface by ordinary kriging." },
];
const STRUCT_LAYERS = [
  { id: "cluster_distinct", name: "Community mosaic", sub: "116 communities · majority per cell", tag: "Plate V: Leiden communities (mosaic)" },
  { id: "cluster_grad", name: "Communities by gradient", sub: "each colored by its mean axis-1", ramp: "coolwarm", tag: "Plate VI: communities as cuts through the gradient" },
  { id: "dom_archetype", name: "Archetype mosaic", sub: "48 archetypes · dominant per cell", tag: "Plate VII: dominant archetype" },
  { id: "arch_style", name: "Architectural style", sub: "arch subspace ⊥ vegetation · 12 clusters, dominant per cell",
    tag: "Plate VIII: architectural-style field",
    method: "The architecture-specific subspace of the raw image embedding (the directions that track building appearance, orthogonalized against vegetation so terrain/greenery do not leak in), clustered into 12 style groups and shown as the dominant group per cell. Descriptive, not a partition of record: over all 7.2M frames this axis is dominated by built-content presence/type and, in places, capture source; but genuine regional building character is present (e.g. a coherent Italian-south / Ticino group). Read it as where building appearance is similar, not as administrative regions." },
  { id: "vegetation", name: "Vegetation field", sub: "vegetation subspace · 8 clusters, dominant per cell",
    tag: "Plate IX: vegetation subspace field",
    method: "The vegetation-specific subspace of the raw image embedding (directions tracking vegetation appearance), clustered into 8 groups, dominant per cell. Strongly elevation/biome-banded: the alpine, plateau, Jura and southern-valley vegetation zones read as coherent bands, the expected continuous geographic structure of Swiss vegetation." },
];

/* layer keys: "field:gradient" · "struct:cluster_distinct" · "axis:5" · "ica:12" · "pts:comm" · "pts:arch" */
const keyOf = (kind, id) => `${kind}:${id}`;
const parseKey = (k) => { const i = k.indexOf(":"); return { kind: k.slice(0, i), id: k.slice(i + 1) }; };

async function initAtlas(params) {
  const check = (kind, id, inner, cls = "rail-item") =>
    `<label class="${cls}"><input type="checkbox" data-kind="${kind}" data-id="${id}"/>${inner}</label>`;
  $("#rail-fields").innerHTML = FIELD_LAYERS.map((L) => check("field", L.id,
    `<span class="ic" style="background:${L.manifold ? M2D_ICON : L.id === "sampling" ? "#fff" : cssRamp(L.ramp)}"></span><span>${esc(L.name)}<span class="sub">${esc(L.sub)}</span></span>`)).join("");
  $("#rail-structure").innerHTML = STRUCT_LAYERS.map((L) => check("struct", L.id,
    `<span class="ic" style="${L.id === "cluster_grad" ? `background:${cssRamp("coolwarm")}` : "background:conic-gradient(#e05a44,#eda100,#3aa565,#4a8fdf,#a875e8,#e05a44)"}"></span><span>${esc(L.name)}<span class="sub">${esc(L.sub)}</span></span>`)).join("");
  $("#rail-axes").innerHTML = S.axes.axes.map((a) => check("axis", a.axis,
    `<span class="no">${String(a.axis).padStart(2, "0")}</span><span class="nm">${esc(a.name)}</span><span class="ag">${fmt.f(a.agreement, 2)}</span>`, "rail-axis")).join("");
  $("#rail-ica").innerHTML = (S.ica?.axes || []).map((a) => check("ica", a.axis,
    `<span class="no">${String(a.axis).padStart(2, "0")}</span><span class="nm">${esc(a.name)}${a.nuisance_flag ? " ⚠" : ""}</span>`, "rail-axis")).join("");

  buildCompGroups();

  $("#atlas-bounds").addEventListener("change", (e) => { S.atlas.bounds = e.target.checked; drawAtlas(); });
  $("#pt-size").addEventListener("input", (e) => { S.atlas.ptSize = +e.target.value; drawAtlas(); });
  $("#atlas-rail").addEventListener("change", (e) => {
    const b = e.target.closest("input[data-kind]"); if (!b) return;
    toggleAtlasLayer(b.dataset.kind, b.dataset.id, b.checked);
  });

  S.atlas.deck = chDeck($("#atlas-canvas"), {
    onClick: ({ coordinate }) => coordinate && openTrace(coordinate[0], coordinate[1]),
    onHover: ({ coordinate }) => {
      $("#atlas-coords").textContent = coordinate ? `${coordinate[1].toFixed(4)}°N ${coordinate[0].toFixed(4)}°E` : "";
    },
    getTooltip: atlasTooltip,
  });
  applyAtlasParams(params);
}

const isPointKey = (key) => {
  const { kind, id } = parseKey(key);
  return kind === "pts" || (kind === "field" && !!FIELD_LAYERS.find((l) => l.id === id)?.points);
};

function applyAtlasParams(params) {
  if (params?.get("axis")) S.atlas.active = [keyOf("axis", +params.get("axis"))];
  else if (params?.get("layer")) {
    let id = params.get("layer");
    if (id === "axis1" || id === "gradient") id = "manifold2d"; // legacy deep links
    S.atlas.active = [keyOf(FIELD_LAYERS.some((l) => l.id === id) ? "field" : "struct", id)];
  } else if (!S.atlas.active.length) S.atlas.active = ["field:manifold2d"];
  S.atlas.detail = S.atlas.active.at(-1) ?? null;
  const needsPts = S.atlas.active.some(isPointKey);
  const go = () => { syncRailChecks(); drawAtlas(); renderDetail(); };
  if (needsPts && !S.atlas.pointsLoaded) {
    ensurePoints().then(() => { S.atlas.pointsLoaded = true; go(); });
  } else go();
}

function syncRailChecks() {
  $$("#atlas-rail input[data-kind]").forEach((b) => {
    b.checked = S.atlas.active.includes(keyOf(b.dataset.kind, b.dataset.id));
  });
  $$("#atlas-rail .comp-body").forEach((el2) => {
    el2.hidden = !S.atlas.active.includes(`pts:${el2.dataset.which}`);
  });
  $("#points-controls").hidden = !S.atlas.active.some(isPointKey);
}

async function toggleAtlasLayer(kind, id, on) {
  const key = keyOf(kind, id);
  const act = S.atlas.active;
  if (on) {
    if (!act.includes(key)) act.push(key);
    S.atlas.detail = key;
    if (isPointKey(key) && !S.atlas.pointsLoaded) {
      $("#atlas-legend").innerHTML = `<span class="legend-note">loading the Swiss point bank (~62 MB, once)…</span>`;
      await ensurePoints();
      S.atlas.pointsLoaded = true;
    }
  } else {
    const i = act.indexOf(key);
    if (i >= 0) act.splice(i, 1);
    if (S.atlas.detail === key) S.atlas.detail = act.at(-1) ?? null;
  }
  syncRailChecks();
  drawAtlas();
  renderDetail();
}

/* ---- component checkbox groups: 116 communities · 48 archetypes ---------- */
function buildCompGroups() {
  const comm = [...S.clusters].sort((a, b) => a.cluster_id - b.cluster_id)
    .map((c) => ({ id: c.cluster_id, name: c.display_name || `Community ${c.cluster_id}` }));
  const arch = (S.archetypes?.archetypes || []).map((a) => ({ id: a.i, name: a.vlm_name || `Archetype ${a.i + 1}` }));
  const group = (which, title, sub, items) => `
    <div class="comp-group">
      <label class="rail-item comp-head"><input type="checkbox" data-kind="pts" data-id="${which}"/>
        <span class="ic" style="background:conic-gradient(#e05a44,#eda100,#3aa565,#4a8fdf,#a875e8,#e05a44)"></span>
        <span>${esc(title)}<span class="sub">${esc(sub)}</span></span></label>
      <div class="comp-body" data-which="${which}" hidden>
        <div class="comp-tools">
          <input type="search" class="comp-filter" data-which="${which}" placeholder="filter…"/>
          <button data-act="all" data-which="${which}">all</button>
          <button data-act="none" data-which="${which}">none</button>
        </div>
        <div class="comp-list" id="comp-list-${which}">
          ${items.map((it) => `<div class="comp-row" data-name="${esc(it.name.toLowerCase())}">
            <label><input type="checkbox" class="comp-i" data-which="${which}" data-id="${it.id}" checked/>
              <i style="background:${commColor(it.id)}"></i>
              <span class="no">${String(it.id).padStart(3, "0")}</span><span class="nm">${esc(it.name)}</span></label>
            <button class="solo" data-which="${which}" data-id="${it.id}" title="show only this one">solo</button>
          </div>`).join("")}
        </div>
        <div class="comp-count mono" id="comp-count-${which}"></div>
      </div>
    </div>`;
  $("#comp-groups").innerHTML =
    group("comm", "The 116 communities", "as individual frames · toggle each", comm) +
    (arch.length ? group("arch", "The 48 archetypes", "dominant mixture component per frame", arch) : "");

  $("#comp-groups").addEventListener("change", (e) => {
    const b = e.target.closest(".comp-i"); if (!b) return;
    updateCompSel(b.dataset.which);
  });
  $("#comp-groups").addEventListener("click", (e) => {
    const solo = e.target.closest(".solo");
    if (solo) {
      e.preventDefault();
      const w = solo.dataset.which, id = +solo.dataset.id;
      $$(`.comp-i[data-which="${w}"]`).forEach((i) => { i.checked = +i.dataset.id === id; });
      if (!S.atlas.active.includes(`pts:${w}`)) {
        const master = $(`#comp-groups input[data-kind="pts"][data-id="${w}"]`);
        master.checked = true;
        toggleAtlasLayer("pts", w, true).then(() => updateCompSel(w));
      } else updateCompSel(w);
      return;
    }
    const act = e.target.closest("[data-act]");
    if (act) {
      const w = act.dataset.which, on = act.dataset.act === "all";
      $$(`.comp-i[data-which="${w}"]`).forEach((i) => { i.checked = on; });
      updateCompSel(w);
    }
  });
  $("#comp-groups").addEventListener("input", (e) => {
    const f = e.target.closest(".comp-filter"); if (!f) return;
    const q = f.value.trim().toLowerCase();
    $$(`#comp-list-${f.dataset.which} .comp-row`).forEach((r) => {
      r.hidden = q && !(r.dataset.name.includes(q) || r.querySelector(".no").textContent.includes(q));
    });
  });
}

function updateCompSel(which) {
  const boxes = $$(`.comp-i[data-which="${which}"]`);
  const on = boxes.filter((b) => b.checked).map((b) => +b.dataset.id);
  const sel = on.length === boxes.length ? null : new Set(on);
  if (which === "comm") { S.atlas.commSel = sel; S.atlas.commRev = (S.atlas.commRev || 0) + 1; }
  else { S.atlas.archSel = sel; S.atlas.archRev = (S.atlas.archRev || 0) + 1; }
  drawAtlas();
}

/* filtered point subsets (CPU-built typed arrays; cached per selection rev) */
function buildPtSub(which) {
  if (!S.points) return null;
  const src = which === "comm" ? S.points.cid : S.points.arch;
  if (!src) return null; // v1 points.bin has no archetype channel
  const sel = which === "comm" ? S.atlas.commSel : S.atlas.archSel;
  const rev = which === "comm" ? (S.atlas.commRev || 0) : (S.atlas.archRev || 0);
  const ck = `${which}|${rev}`;
  S._ptSub = S._ptSub || {};
  if (S._ptSub[which]?.ck === ck) return S._ptSub[which];
  const { n } = S.points, pal = S.palette;
  let sub;
  if (!sel) {
    const colKey = `_cols_${which}`;
    if (!S[colKey]) {
      const col = new Uint8Array(n * 4);
      for (let i = 0; i < n; i++) {
        const c = (src[i] % 256) * 3;
        col[4 * i] = pal[c]; col[4 * i + 1] = pal[c + 1]; col[4 * i + 2] = pal[c + 2]; col[4 * i + 3] = 150;
      }
      S[colKey] = col;
    }
    sub = { ck, n, pos: S._ptPos, col: S[colKey], idx: null };
  } else {
    const keep = new Uint32Array(n); let m = 0;
    for (let i = 0; i < n; i++) if (sel.has(src[i])) keep[m++] = i;
    const pos = new Float32Array(m * 2), col = new Uint8Array(m * 4), idx = new Uint32Array(m);
    const { lat, lon } = S.points;
    for (let j = 0; j < m; j++) {
      const i = keep[j]; idx[j] = i;
      pos[2 * j] = lon[i]; pos[2 * j + 1] = lat[i];
      const c = (src[i] % 256) * 3;
      col[4 * j] = pal[c]; col[4 * j + 1] = pal[c + 1]; col[4 * j + 2] = pal[c + 2]; col[4 * j + 3] = 185;
    }
    sub = { ck, n: m, pos, col, idx };
  }
  S._ptSub[which] = sub;
  const cnt = $(`#comp-count-${which}`);
  if (cnt) {
    const total = which === "comm" ? S.clusters.length : (S.archetypes?.archetypes?.length || 48);
    cnt.textContent = `${fmt.int(sub.n)} frames · ${sel ? sel.size : total} of ${total} visible`;
  }
  return sub;
}

const archName = (k) => S.archetypes?.archetypes?.[k]?.vlm_name || `Archetype ${k + 1}`;

/* per-axis med/MAD over the axes-grid cells, for σ-style hover readouts */
function sigAxStats() {
  if (S._axStats || !S.axesGrid) return S._axStats;
  const nA = S.axes.axes.length, cells = S.axesGrid.cells;
  const stats = [];
  for (let j = 0; j < nA; j++) {
    const vals = [];
    for (const c of cells) if (c.a[j] != null) vals.push(c.a[j]);
    vals.sort((p, q) => p - q);
    const med = vals[vals.length >> 1] ?? 0;
    const dev = vals.map((v) => Math.abs(v - med)).sort((p, q) => p - q);
    stats.push({ med, mad: (dev[dev.length >> 1] ?? 1) * 1.4826 + 1e-9 });
  }
  S._axStats = stats;
  return stats;
}

function atlasTooltip(info) {
  const { index, layer } = info;
  if (layer?.id === "atlas-manifold2d" && info.coordinate && S.axesGrid) {
    const g = S.axesGrid;
    const ix = Math.floor((info.coordinate[0] - g.lon0) / g.clon);
    const iy = Math.floor((info.coordinate[1] - g.lat0) / g.clat);
    const av = S.axesByXY?.get(ix * 100000 + iy);
    if (!av) return null;
    const st = sigAxStats();
    const ranked = av.map((v, j) => v == null ? null : { j, z: (v - st[j].med) / st[j].mad })
      .filter(Boolean).sort((p, q) => Math.abs(q.z) - Math.abs(p.z)).slice(0, 3);
    const rows = ranked.map((o) => {
      const ax = S.axes.axes[o.j];
      const g = (S.axesExtra?.[String(ax.axis)]?.[o.z >= 0 ? "+" : "-"] || [])[0];
      return `<div style="display:flex;align-items:center;gap:7px;margin-top:3px">${g ? `<img src="data/axis_thumbs/${g}.jpg" style="width:36px;height:24px;object-fit:cover;border-radius:2px" alt=""/>` : ""}<span>axis ${ax.axis} <b style="color:#fff">${o.z >= 0 ? "+" : "−"}${Math.abs(o.z).toFixed(1)}σ</b></span></div>`;
    }).join("");
    return { html: `<b style="color:#fff">strongest axes here: pole examples</b>${rows}<div style="color:#fff;font-size:10px;margin-top:3px">of all 32 · click for the full profile</div>`,
      style: { background: "rgba(5,6,8,0.94)", border: "1px solid #2a2d33", borderRadius: "4px", padding: "7px 10px", fontSize: "12px", fontFamily: "Helvetica Neue, Helvetica, Arial, sans-serif" } };
  }
  if (!layer || !layer.id.startsWith("atlas-pts-") || index == null || index < 0) return null;
  const which = layer.id.slice("atlas-pts-".length);
  const sub = S._ptSub?.[which];
  const i = which === "loc" ? index : (sub?.idx ? sub.idx[index] : index);
  const cid = S.points.cid[i], c = S.byId.get(cid);
  const ak = S.points.arch ? S.points.arch[i] : null;
  const lq = S.points.loc ? S.points.loc[i] : 0;
  let head = commName(cid), sub2;
  if (which === "arch" && ak != null) {
    head = archName(ak);
    sub2 = `archetype ${ak + 1} · in ${esc(commName(cid))}`;
  } else if (which === "loc") {
    head = lq ? `localizability p${Math.round(((lq - 1) / 254) * 100)}` : "localizability: no estimate";
    sub2 = `${lq ? "quantile of the per-frame distinctiveness score · " : ""}${esc(commName(cid))}`;
  } else {
    sub2 = `community ${cid}${c ? ` · ${fmt.int(c.cluster_size)} images` : ""}${ak != null ? ` · archetype ${ak + 1}` : ""}`;
  }
  return { html: `<b style="color:#fff">${esc(head)}</b><div style="color:#fff;font-size:10px;margin-top:2px">${sub2}</div>`,
    style: { background: "rgba(5,6,8,0.94)", border: "1px solid #2a2d33", borderRadius: "4px", padding: "7px 10px", fontSize: "12px", fontFamily: "Helvetica Neue, Helvetica, Arial, sans-serif" } };
}

function pngFor(key) {
  const rm = S.rasterMeta, { kind, id } = parseKey(key);
  if (kind === "axis") return (rm.axis_png || "grad_axis_{:02d}.png").replace("{:02d}", String(id).padStart(2, "0"));
  if (kind === "ica") return (rm.ica_png || "grad_ica_{:02d}.png").replace("{:02d}", String(id).padStart(2, "0"));
  if (kind === "field" || kind === "struct") return rm.layers[id];
  return null;
}

function locColors() {
  // per-frame localizability: viridis LUT over the quantile byte (0 = missing)
  if (S._cols_loc || !S.points?.loc) return S._cols_loc;
  const lut = new Uint8Array(256 * 4);
  for (let b = 1; b < 256; b++) {
    const [r, g, bl] = CMAP.viridis((b - 1) / 254);
    lut[4 * b] = r; lut[4 * b + 1] = g; lut[4 * b + 2] = bl; lut[4 * b + 3] = 170;
  }
  const { loc, n } = S.points, out = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    const o = loc[i] * 4;
    out[4 * i] = lut[o]; out[4 * i + 1] = lut[o + 1]; out[4 * i + 2] = lut[o + 2]; out[4 * i + 3] = lut[o + 3];
  }
  S._cols_loc = out;
  return out;
}

function ensureManifold2d() {
  // the Swiss Manifold's per-block payload (positions km + PaCMAP colors), shared
  // with field3d.html; lon/lat recovered by inverting the same km projection
  S._m2dP ??= (async () => {
    const buf = await (await fetch(bust("data/field3d_points.bin"))).arrayBuffer();
    const dv = new DataView(buf);
    const n = dv.getUint32(4, true);
    let o = 8;
    const xs = new Float32Array(buf, o, n); o += 4 * n;
    const ys = new Float32Array(buf, o, n); o += 4 * n;
    o += 4 * n;                                     // per-block dim (3D only)
    const rgb = new Uint8Array(buf, o, 3 * n);
    const [W, Sb] = S.rasterMeta.bounds;
    const kx = 111.320 * Math.cos(46.8 * Math.PI / 180), ky = 110.540;
    const pos = new Float32Array(2 * n), col = new Uint8Array(4 * n);
    for (let i = 0; i < n; i++) {
      pos[2 * i] = W + xs[i] / kx;
      pos[2 * i + 1] = Sb + ys[i] / ky;
      col[4 * i] = rgb[3 * i]; col[4 * i + 1] = rgb[3 * i + 1];
      col[4 * i + 2] = rgb[3 * i + 2]; col[4 * i + 3] = 235;
    }
    S.manifold2d = { n, pos, col };
  })();
  return S._m2dP;
}

async function drawAtlas() {
  const d = S.atlas.deck; if (!d) return;
  const rm = S.rasterMeta;
  const layers = [cartoTiles("atlas-tiles")];
  const rasterKeys = S.atlas.active.filter((k) => !isPointKey(k));
  if (S.atlas.active.includes("field:manifold2d")) ensureTraceGrids(); // hover readout data
  for (const key of rasterKeys) {
    const png = pngFor(key); if (!png) continue;
    const crisp = parseKey(key).kind === "struct";
    layers.push(new deck.BitmapLayer({
      id: `atlas-raster-${key}`, image: bust("data/" + png), bounds: rm.bounds,
      // the data rasters are equirectangular (constant-degree grid); without this
      // they warp against the web-mercator view (~1 km N-S mid-map)
      _imageCoordinateSystem: deck.COORDINATE_SYSTEM.LNGLAT,
      opacity: rasterKeys.length > 1 ? 0.62 : 0.86,
      pickable: key === "field:gradient",
      textureParameters: crisp ? { minFilter: "nearest", magFilter: "nearest" } : undefined,
    }));
  }
  if (S.atlas.active.includes("field:sampling") && S.points) {
    layers.push(new deck.ScatterplotLayer({
      id: "atlas-sampling",
      data: { length: S.points.n, attributes: { getPosition: { value: S._ptPos, size: 2 } } },
      getFillColor: [255, 255, 255, 210],
      getRadius: Math.max(0.5, S.atlas.ptSize * 0.55), radiusUnits: "pixels",
      radiusMinPixels: 0.5, radiusMaxPixels: 4,
      stroked: false, pickable: false,
      updateTriggers: { getRadius: S.atlas.ptSize },
    }));
  }
  if (S.atlas.active.includes("field:manifold2d")) {
    if (!S.manifold2d) ensureManifold2d().then(() => { drawAtlas(); drawAtlasLegend(); });
    else layers.push(new deck.ScatterplotLayer({
      id: "atlas-manifold2d",
      data: { length: S.manifold2d.n, attributes: {
        getPosition: { value: S.manifold2d.pos, size: 2 },
        getFillColor: { value: S.manifold2d.col, size: 4 } } },
      getRadius: 2, radiusUnits: "pixels", radiusMinPixels: 1.5, radiusMaxPixels: 3,
      stroked: false, pickable: true,
    }));
  }
  if (S.atlas.active.includes("field:localizability") && S.points) {
    const col = locColors();
    if (col) layers.push(new deck.ScatterplotLayer({
      id: "atlas-pts-loc",
      data: { length: S.points.n, attributes: { getPosition: { value: S._ptPos, size: 2 }, getFillColor: { value: col, size: 4 } } },
      getRadius: S.atlas.ptSize, radiusUnits: "pixels", radiusMinPixels: S.atlas.ptSize, radiusMaxPixels: S.atlas.ptSize,
      stroked: false, pickable: true,
    }));
  }
  for (const which of ["comm", "arch"]) {
    if (!S.atlas.active.includes(`pts:${which}`)) continue;
    const sub = buildPtSub(which); if (!sub) continue;
    layers.push(new deck.ScatterplotLayer({
      id: `atlas-pts-${which}`,
      data: { length: sub.n, attributes: { getPosition: { value: sub.pos, size: 2 }, getFillColor: { value: sub.col, size: 4 } } },
      getRadius: S.atlas.ptSize, radiusUnits: "pixels", radiusMinPixels: S.atlas.ptSize, radiusMaxPixels: S.atlas.ptSize,
      stroked: false, pickable: true, updateTriggers: { getFillColor: sub.ck, getPosition: sub.ck },
    }));
  }
  if (S.atlas.bounds) {
    await ensureTraceGrids();
    layers.push(new deck.PathLayer({
      id: "atlas-bounds", data: S.boundSegs, getPath: (x) => x.path,
      getColor: [10, 12, 17, 215], getWidth: 1.1, widthUnits: "pixels", widthMinPixels: 1,
    }));
  }
  d.setProps({ layers });
  drawAtlasLegend();
}

function drawAtlasLegend() {
  const lg = $("#atlas-legend"), tag = $("#atlas-plate-tag");
  const act = S.atlas.active;
  const ramp = (name, lo, hi) => `<span class="legend-ramp"><span class="pole">${esc(lo)}</span>
    <span class="ramp" style="background:${cssRamp(name)}"></span><span class="pole">${esc(hi)}</span></span>`;
  if (!act.length) {
    tag.textContent = "Atlas: nothing selected";
    lg.innerHTML = `<span class="legend-note">check any combination of layers in the rail: fields, communities, archetypes, axes, ICA components</span>`;
    return;
  }
  const parts = [];
  for (const key of act) {
    const { kind, id } = parseKey(key);
    if (kind === "field") {
      const L = FIELD_LAYERS.find((x) => x.id === id);
      if (L.manifold) {
        parts.push(`<span class="legend-name">color = 3-component PaCMAP of the full 32-axis signature: similar color, similar signature · ${
          S.manifold2d ? fmt.int(S.manifold2d.n) + " observed blocks" : "loading blocks…"} · <a href="field3d.html">open the 3D manifold</a></span>`);
      } else if (L.id === "sampling") {
        parts.push(`<span class="legend-sw"><i style="background:#fff"></i>every frame location · ${S.points ? fmt.int(S.points.n) + " points" : "loading…"} · white = observed</span>`);
      } else if (L.points) {
        parts.push(ramp(L.ramp, L.poles?.[0] ?? "low", L.poles?.[1] ?? "high") +
          `<span class="legend-name">${esc(L.name)} · ${S.points ? fmt.int(S.points.n) + " frames, " : ""}per-frame, no interpolation</span>`);
      } else {
        parts.push(ramp(L.ramp, L.poles?.[0] ?? "low", L.poles?.[1] ?? "high") + `<span class="legend-name">${esc(L.name)}</span>`);
      }
    } else if (kind === "struct") {
      const L = STRUCT_LAYERS.find((x) => x.id === id);
      parts.push(`<span class="legend-sw"><i style="background:conic-gradient(#e05a44,#eda100,#3aa565,#4a8fdf,#a875e8,#e05a44)"></i>${esc(L.name)}</span>`);
    } else if (kind === "axis") {
      const a = S.axes.axes[id - 1], [pp, pm] = splitPoles(a.name);
      parts.push(ramp("coolwarm", `− ${pm}`, `+ ${pp}`) + `<span class="legend-name">axis ${id}</span>`);
    } else if (kind === "ica") {
      const ia = S.ica?.axes?.[id - 1], [pp, pm] = splitPoles(ia?.name || "− vs +");
      parts.push(ramp("coolwarm", `− ${pm}`, `+ ${pp}`) + `<span class="legend-name">ICA ${id}</span>`);
    } else if (kind === "pts") {
      const sub = S._ptSub?.[id];
      parts.push(`<span class="legend-sw"><i style="background:conic-gradient(#e05a44,#eda100,#3aa565,#4a8fdf,#a875e8,#e05a44)"></i>${
        id === "comm" ? "communities" : "archetypes"} · ${sub ? fmt.int(sub.n) + " frames" : "…"}</span>`);
    }
  }
  const one = act.length === 1 ? parseKey(act[0]) : null;
  if (one) {
    const L = one.kind === "field" ? FIELD_LAYERS.find((x) => x.id === one.id)
      : one.kind === "struct" ? STRUCT_LAYERS.find((x) => x.id === one.id) : null;
    tag.textContent = L ? L.tag
      : one.kind === "axis" ? `Axis ${one.id}: ${S.axes.axes[one.id - 1].name}`
      : one.kind === "ica" ? `ICA ${one.id}: ${S.ica?.axes?.[one.id - 1]?.name || ""}`
      : one.id === "comm" ? "Plate 0: the 116 communities, frame by frame" : "Plate 0: the 48 archetypes, frame by frame";
  } else tag.textContent = `Atlas: ${act.length} layers`;
  lg.innerHTML = parts.join("") +
    `<span class="legend-note">${act.some((k) => k.startsWith("pts:")) ? "hover points to identify · " : ""}click the map to trace a place through every layer</span>`;
}

/* detail card under the plate — driven by the last-activated layer */
function renderDetail() {
  const host = $("#axis-detail");
  const det = S.atlas.detail;
  if (!det) { host.innerHTML = ""; return; }
  const { kind, id } = parseKey(det);
  if (kind === "field") {
    const L = FIELD_LAYERS.find((x) => x.id === id);
    const lidNote = id === "ws1_localid" && S.rasterMeta.localid
      ? ` <span class="mono" style="color:var(--ink-3)">current support: ${esc(S.rasterMeta.localid.support)}</span>` : "";
    host.innerHTML = L?.method ? `<div class="axis-detail-card"><div class="ad-head"><h3>${esc(L.name)}: how it is computed</h3></div>
      <p class="fine">${esc(L.method)}${lidNote}</p></div>` : "";
    return;
  }
  if (kind === "ica") {
    const ia = S.ica?.axes?.[id - 1];
    if (ia && ia.vlm_name) {
      const per = Object.entries(ia.vlm_by_model || {}).map(([m, v]) =>
        `<span class="chip">${esc(m)}: ${esc(v.name || "n/a")}${v.confidence ? ` · ${esc(v.confidence)}` : ""}</span>`).join(" ");
      host.innerHTML = `<div class="axis-detail-card"><div class="ad-head"><h3>ICA ${id}: ${esc(ia.name)}</h3>
        <span class="chip">7B model-specific</span>${ia.nuisance_flag ? '<span class="chip red">capture-artifact band</span>' : ""}</div>
        <p class="fine">One of 32 maximally-independent directions of the raw native-4096 embedding: a finer, model-specific lens beside the shared cross-model atlas. Named from open-vocabulary pole captions by two independent VLMs. ${per}${ia.nuisance_flag ? " The extreme band of this direction is dominated by capture artifacts; the name reflects the clean remainder." : ""}</p></div>`;
    } else {
      host.innerHTML = `<div class="axis-detail-card"><div class="ad-head"><h3>ICA component ${id}</h3><span class="chip">7B model-specific</span></div>
        <p class="fine">One of 32 maximally-independent directions of the raw native-4096 embedding. Finer and less generic than the shared axes, but without a cross-model anchor or a VLM name yet: diagnostic texture, not a headline instrument.</p></div>`;
    }
    return;
  }
  if (kind !== "axis") { host.innerHTML = ""; return; }
  const a = S.axes.axes[id - 1];
  const ex = S.axesExtra[String(a.axis)] || {};
  const hi = (ex["+"] || a.exemplars_high || []).slice(0, 4);
  const lo = (ex["-"] || a.exemplars_low || []).slice(0, 4);
  const [pp, pm] = splitPoles(a.name);
  const img = (g) => `<img src="data/axis_thumbs/${g}.jpg" loading="lazy" data-zoom="data/axis_thumbs/${g}.jpg" data-cap="axis ${a.axis} exemplar · image ${g}" onerror="this.remove()" alt=""/>`;
  const syn = (p) => { const s = a.pole_synthesis?.[p] || {}; return s["qwen3.5"] || s["gemma4-e4b"] || Object.values(s)[0] || ""; };
  const corr = (a.correlates || []).slice(0, 7).map((c) => {
    const wpct = Math.min(100, Math.abs(c.rho) * 190);
    const side = c.rho >= 0;
    return `<div class="corr-row"><span class="rho">${side ? "+" : "−"}${Math.abs(c.rho).toFixed(2)}</span>
      <span class="track"><i style="${side ? "left:50%" : "right:50%"};width:${wpct / 2}%;background:${side ? CHART.red : CHART.blue}"></i></span>
      <span class="nm">${esc(c.name)}</span></div>`;
  }).join("");
  const chips = (arr) => (arr || []).slice(0, 6).map(([cid]) =>
    `<button class="comm-chip" data-comm="${cid}"><i style="background:${commColor(cid)}"></i>${esc(commName(cid))}</button>`).join("");
  const byModel = Object.entries(a.vlm_by_model || {}).map(([m, v]) =>
    `<span class="chip">${esc(m)}: ${esc(v.name || "n/a")}${v.confidence ? ` · ${esc(v.confidence)}` : ""}</span>`).join(" ");
  host.innerHTML = `<div class="axis-detail-card">
    <div class="ad-head"><h3>Axis ${a.axis}: ${esc(a.name)}</h3>
      <span class="chip red">agreement ${fmt.f(a.agreement, 2)}</span>
      ${a.vlm_confidence ? `<span class="chip">VLM confidence ${esc(a.vlm_confidence)}</span>` : ""}
      ${a.nuisance_flag ? `<span class="chip red">capture-artifact band</span>` : ""}</div>
    <p class="fine">Named from open-vocabulary captions of the pole photographs by two independent VLMs; grounded post-hoc against LABES / geodata correlates. ${byModel}</p>
    <div class="ad-cols">
      <div class="pole-block"><div class="pb-head"><span>+ ${esc(pp)}</span><span style="color:${CHART.red}">warm pole</span></div>
        <div class="pole-strip">${hi.map(img).join("")}</div><div class="pole-syn">${esc(syn("+").slice(0, 300))}${syn("+").length > 300 ? "…" : ""}</div></div>
      <div class="pole-block"><div class="pb-head"><span>− ${esc(pm)}</span><span style="color:${CHART.blue}">cool pole</span></div>
        <div class="pole-strip">${lo.map(img).join("")}</div><div class="pole-syn">${esc(syn("-").slice(0, 300))}${syn("-").length > 300 ? "…" : ""}</div></div>
    </div>
    <div class="ad-cols">
      <div class="ad-corr"><h5>External grounding: strongest correlates</h5>${corr ||
        `<p class="fine">ρ ≤ 0.13 with every tested covariate: visual structure the indicators don’t yet name.</p>`}</div>
      <div class="ad-comms"><h5>Communities at the poles</h5>
        <div style="margin-bottom:6px">${chips(a.communities_high)}</div><div>${chips(a.communities_low)}</div></div>
    </div></div>`;
  $$("#axis-detail [data-comm]").forEach((b) => b.addEventListener("click", () => {
    location.hash = `#/communities?c=${b.dataset.comm}`;
  }));
}

/* trace-through-the-stack */
async function ensureTraceGrids() {
  if (S.gradient && S.axesGrid) return;
  const [g, ag] = await Promise.all([J("data/gradient_grid.json"), J("data/axes_grid.json")]);
  S.gradient = g; S.axesGrid = ag;
  S.cellByXY = new Map(); S.axesByXY = new Map();
  for (const c of g.cells) S.cellByXY.set(c.x * 100000 + c.y, c);
  for (const c of ag.cells) S.axesByXY.set(c.x * 100000 + c.y, c.a);
  const byXY = new Map(g.cells.map((c) => [c.x * 100000 + c.y, c.cluster]));
  const segs = [];
  for (const c of g.cells) {
    const w = g.lon0 + c.x * g.clon, e2 = w + g.clon, s2 = g.lat0 + c.y * g.clat, n2 = s2 + g.clat;
    const right = byXY.get((c.x + 1) * 100000 + c.y);
    if (right != null && right !== c.cluster) segs.push({ path: [[e2, s2], [e2, n2]] });
    const up = byXY.get(c.x * 100000 + (c.y + 1));
    if (up != null && up !== c.cluster) segs.push({ path: [[w, n2], [e2, n2]] });
  }
  S.boundSegs = segs;
}
async function openTrace(lng, lat) {
  const card = $("#trace-card");
  card.hidden = false;
  card.innerHTML = `<div class="tc-sub">tracing ${lat.toFixed(4)}°N ${lng.toFixed(4)}°E …</div>`;
  await ensureTraceGrids();
  const g = S.gradient;
  const ix = Math.floor((lng - g.lon0) / g.clon), iy = Math.floor((lat - g.lat0) / g.clat);
  const cell = S.cellByXY.get(ix * 100000 + iy);
  if (!cell) { card.innerHTML = `<button class="tc-close">×</button><div class="tc-sub">no street-level coverage at ${lat.toFixed(3)}°N ${lng.toFixed(3)}°E</div>`; wireTraceClose(card); return; }
  const c = S.byId.get(cell.cluster) || {};
  const thumbs = S.extra[String(cell.cluster)]?.thumbs || [];
  const axv = S.axesByXY.get(ix * 100000 + iy) || [];
  const st = sigAxStats() || [];
  const ranked = axv.map((v, i) => (v == null || !st[i]) ? null : ({ i, z: (v - st[i].med) / st[i].mad }))
    .filter(Boolean).sort((p, q) => Math.abs(q.z) - Math.abs(p.z));
  const axRows = ranked.map((o) => {
    const ax = S.axes.axes[o.i], pos = o.z >= 0;
    const g = (S.axesExtra?.[String(ax.axis)]?.[pos ? "+" : "-"] || [])[0];
    const w = Math.min(100, Math.abs(o.z) * 22);
    return `<div class="trace-ax">${g ? `<img class="tx" src="data/axis_thumbs/${g}.jpg" loading="lazy" alt=""/>` : `<span class="tx"></span>`}<span style="flex:1">axis ${ax.axis}</span>
      <span class="bar"><i style="${pos ? "left:50%" : "right:50%"};width:${w / 2}%;background:${pos ? "#e05a44" : "#4a8fdf"}"></i></span>
      <span class="val">${pos ? "+" : "−"}${Math.abs(o.z).toFixed(1)}σ</span></div>`;
  }).join("");
  card.innerHTML = `<button class="tc-close" aria-label="close">×</button>
    <h4>${esc(commName(cell.cluster))}</h4>
    <div class="tc-sub">community ${cell.cluster} · ${fmt.int(c.cluster_size)} images · ${cell.count} in this cell · ${lat.toFixed(4)}°N ${lng.toFixed(4)}°E</div>
    ${thumbs.length ? `<img class="tc-photo" src="data/community_thumbs/${thumbs[0]}.jpg" alt=""/>` : ""}
    <div class="trace-kv">
      <div class="cell"><div class="v">${cell.axis1 == null ? "n/a" : (cell.axis1 > 0 ? "+" : "") + cell.axis1.toFixed(2)}</div><div class="k">axis 1 score</div></div>
      <div class="cell"><div class="v">${cell.loc == null ? "n/a" : cell.loc.toFixed(2)}</div><div class="k">localizability</div></div>
      <div class="cell"><div class="v">${cell.grad == null ? "n/a" : cell.grad.toFixed(2)}</div><div class="k">rate of change</div></div>
      <div class="cell"><div class="v">${cell.edge ? "yes" : "no"}</div><div class="k">perceptual edge</div></div>
    </div>
    <div class="trace-axes"><div class="tc-sub" style="margin:2px 0 4px">the full ${ranked.length}-axis profile here, strongest first · each photo is an example of the pole this place leans toward</div><div class="trace-ax-scroll">${axRows}</div></div>
    <a class="tc-link" href="#/communities?c=${cell.cluster}">open community ${cell.cluster} →</a>`;
  wireTraceClose(card);
}
function wireTraceClose(card) { $(".tc-close", card)?.addEventListener("click", () => { card.hidden = true; }); }

/* ======================================================================= */
/*  COMMUNITIES                                                            */
/* ======================================================================= */
function initCommunities(params) {
  $("#comm-search").addEventListener("input", (e) => { S.comm.q = e.target.value.toLowerCase(); renderCommList(); });
  $("#comm-sort").addEventListener("change", (e) => { S.comm.sort = e.target.value; renderCommList(); });
  $("#comm-photos").addEventListener("change", (e) => { S.comm.photosOnly = e.target.checked; renderCommList(); });
  const first = params?.get("c") != null ? +params.get("c") : null;
  renderCommList();
  selectCommunity(first ?? (filteredComms()[0]?.cluster_id ?? 0));
}
function filteredComms() {
  let rows = [...S.clusters];
  if (S.comm.photosOnly) rows = rows.filter((c) => (S.extra[String(c.cluster_id)]?.thumbs || []).length);
  if (S.comm.q) rows = rows.filter((c) =>
    `${c.cluster_id} ${c.display_name || ""} ${c.stl_type || ""} ${c.vlm_name || ""}`.toLowerCase().includes(S.comm.q));
  const asc = S.comm.sort === "cluster_id";
  rows.sort((a, b) => asc ? a.cluster_id - b.cluster_id : (b[S.comm.sort] ?? -1e9) - (a[S.comm.sort] ?? -1e9));
  return rows;
}
function renderCommList() {
  const rows = filteredComms();
  const maxSz = Math.max(...S.clusters.map((c) => c.cluster_size));
  $("#comm-count").textContent = `${rows.length} of ${S.clusters.length}`;
  $("#comm-list").innerHTML = rows.map((c) => `
    <button class="comm-row ${S.comm.sel === c.cluster_id ? "active" : ""}" data-cid="${c.cluster_id}">
      <span class="dot" style="background:${commColor(c.cluster_id)}"></span>
      <span class="cid">${String(c.cluster_id).padStart(3, "0")}</span>
      <span class="nm">${esc(c.display_name || "n/a")}<small>${esc(c.stl_type || "")}</small></span>
      <span class="sz"><b>${compact(c.cluster_size)}</b><span class="szbar"><i style="width:${(c.cluster_size / maxSz * 100).toFixed(1)}%"></i></span></span>
    </button>`).join("");
  $$("#comm-list .comm-row").forEach((b) => b.addEventListener("click", () => selectCommunity(+b.dataset.cid)));
}
const compact = (n) => n >= 1e6 ? (n / 1e6).toFixed(2) + "M" : n >= 1e3 ? Math.round(n / 1e3) + "k" : String(n);

function selectCommunity(cid) {
  S.comm.sel = cid;
  $$("#comm-list .comm-row").forEach((b) => b.classList.toggle("active", +b.dataset.cid === cid));
  const c = S.byId.get(cid); if (!c) return;
  const ex = S.extra[String(cid)] || {};
  const m = S.medoids.get(cid) || {};
  const thumbs = (ex.thumbs || []).slice(0, 8);
  const syn = c.vlm_synthesis ? (c.vlm_synthesis["qwen3.5"] || c.vlm_synthesis["gemma4-e4b"] || Object.values(c.vlm_synthesis)[0]) : null;
  const stab = [["seed", c.seed_stability], ["neighborhood k", c.k_stability], ["graph type", c.graph_stability], ["resolution", c.resolution_stability]];
  const gates = [
    { ok: !!c.cross_paradigm_pass, t: c.cross_paradigm_pass ? "cross-paradigm: pass" : "cross-paradigm: fails" },
    { ok: !!c.modally_separated, t: c.modally_separated ? "modally separated" : "not modally separated" },
    { ok: !c.nuisance_confounded, t: c.nuisance_confounded ? `nuisance-confounded (${esc(c.nuisance_worst_field || "")})` : "nuisance-clean" },
  ];
  const axbars = (c.axis_profile || []).map((p) => {
    const pos = p.mean >= 0, w = Math.min(100, Math.abs(p.mean) * 40);
    return `<div class="row"><span class="lbl">${p.axis}. ${esc(p.pole)}</span>
      <span class="track"><i style="${pos ? "left:50%" : "right:50%"};width:${w / 2}%;background:${pos ? CHART.red : CHART.blue}"></i></span>
      <span class="val">${pos ? "+" : ""}${p.mean.toFixed(2)}</span></div>`;
  }).join("");
  $("#comm-detail").innerHTML = `
    <div class="cd-head"><span class="dot" style="background:${commColor(cid)}"></span>
      <div><h3>${esc(c.display_name || `Community ${cid}`)}${c.artifact_community ? ' <span class="chip red">capture artifact</span>' : c.artifact_suspect ? ' <span class="chip">artifact-suspect</span>' : ""}</h3>
      <div class="cd-sub">community ${String(cid).padStart(3, "0")} · ${fmt.int(c.cluster_size)} images · ${c.artifact_community ? `a capture-artifact community (${Math.round((c.artifact_frac || 0) * 100)}% flagged frames, e.g. tunnel interiors), reported honestly, not a landscape signature` : "a region of the gradient, not a discrete type"}</div></div></div>
    ${thumbs.length
      ? `<div class="cd-gallery">${thumbs.map((g) => `<img src="data/community_thumbs/${g}.jpg" loading="lazy" data-zoom="data/community_thumbs/${g}.jpg" data-cap="${esc(c.display_name || "")} · image ${g}" alt=""/>`).join("")}</div>
         <div class="fine">${ex.medoid_cached ? "first image = the community medoid · " : ""}cached members, ranked by similarity to the medoid</div>`
      : `<div class="cd-nophoto">no member photographs in the local cache for this community: imagery was cached for the 36 VLM-characterized communities and the axis poles</div>`}
    ${syn ? `<div class="cd-syn">“${esc(syn.slice(0, 460))}${syn.length > 460 ? "…" : ""}”<span class="src">VLM synthesis · ${esc(Object.keys(c.vlm_synthesis)[0])} · 150 member images</span></div>` : ""}
    <div class="cd-sec"><h5>Verdict gates</h5><div class="gate-chips">
      ${gates.map((g) => `<span class="chip ${g.ok ? "ok" : ""}">${g.t}</span>`).join("")}
      ${c.candidate_signature_flag ? `<span class="chip red">passed the pre-registered candidate gate</span>` : ""}</div></div>
    <div class="cd-sec"><h5>Key numbers</h5><div class="metric-grid">
      <div class="metric"><div class="v">${fmt.f(c.overall_cluster_confidence, 2)}</div><div class="k">overall stability</div></div>
      <div class="metric"><div class="v">${fmt.pct(c.typology_purity, 0)}</div><div class="k">STL purity</div></div>
      <div class="metric"><div class="v">${c.negative_control_qvalue != null ? (c.negative_control_qvalue < 0.001 ? "<0.001" : fmt.f(c.negative_control_qvalue, 3)) : "n/a"}</div><div class="k">spatial-null q</div></div>
      <div class="metric"><div class="v">${fmt.f(c.consensus_co_association, 2)}</div><div class="k">consensus co-assoc.</div></div>
    </div></div>
    <div class="cd-sec"><h5>Where it sits on the shared axes</h5><div class="axisbars">${axbars || '<p class="fine">n/a</p>'}</div></div>
    <div class="cd-sec"><h5>Stability under perturbation</h5>
      ${hBars(stab.map(([label, v]) => ({ label, v: v ?? 0 })), { max: 1, w: 520, labelW: 128, valFmt: (v) => fmt.f(v, 2) })}
      <p class="fine">fraction of this community’s images keeping their assignment when the pipeline re-runs with that parameter perturbed</p></div>
    <div class="cd-sec"><h5>External grounding</h5>
      <p class="fine">dominant Swiss Landschaftstypologie: <b>${esc(c.stl_type || "n/a")}</b> (purity ${fmt.pct(c.typology_purity, 1)}, log₂ enrichment ${fmt.f(c.log2_enrichment, 2)}) · medoid image ${m.medoid_image_id ? `<span class="mono">${esc(String(m.medoid_image_id))}</span>` : "n/a"} · intra-cluster cosine p50 ${fmt.f(m.intra_p50_sim, 3)}</p></div>
    <div class="cd-sec"><a class="btn btn-ink" href="#/atlas?layer=cluster_distinct">see the mosaic in the atlas →</a></div>`;
  $("#comm-detail").scrollTop = 0;
}

/* ======================================================================= */
/*  EVIDENCE                                                               */
/* ======================================================================= */
async function initEvidence() {
  const [cl, ev] = await Promise.all([J("data/clusterability.json", {}), J("data/evidence_extra.json", {})]);
  S.clusterability = cl; S.evidence = ev;
  const m = S.meta;

  $("#verdict-band").innerHTML = `
    <div class="vb-cell"><b>Continuum</b><span>verdict on all three backbones: 0 archipelago readings in 546 setting combinations</span></div>
    <div class="vb-cell"><b class="red">0</b><span>persistent density modes · certified V2 gap −12.5 / −14.3 / −15.6</span></div>
    <div class="vb-cell"><b>99.993%</b><span>of 7.2 M points in one connected H0 piece · gap-ratio 0.032</span></div>
    <div class="vb-cell"><b>~${m.intrinsic_dim_corrected ? Math.round(m.intrinsic_dim_corrected) : 25}</b><span>intrinsic dimensions: a low-dimensional continuum (bias-robust, certified)</span></div>`;

  // instruments table — the full battery ran at k=100; the certified V2 gap was
  // additionally swept at k=50 / 200 (that is all those reports contain)
  const K = cl.k100 || {};
  const g = (o, path) => path.split(".").reduce((x, p) => (x == null ? x : x[p]), o);
  const range = (a) => Array.isArray(a) ? `${(+a[0]).toFixed(0)}–${(+a[1]).toFixed(0)}%` : "n/a";
  const gap = (k) => fmt.f(g(cl[k], "gap_statistic.gap") ?? cl[k]?.gap_statistic, 2);
  const rows = [
    ["Dip statistic (kNN distance)", fmt.f(g(K, "dip_nn_distance.dip") ?? K.dip_nn_distance, 4), "≪ 0.01 ⇒ unimodal"],
    ["Density-mode gap (V2, certified)", `${gap("k50")} <span style="color:${CHART.mut}">(k50)</span> · <b>${gap("k100")}</b> <span style="color:${CHART.mut}">(k100)</span> · ${gap("k200")} <span style="color:${CHART.mut}">(k200)</span>`, "negative at every scale ⇒ 0 persistent modes"],
    ["H0 persistence gap-ratio", fmt.f(K.h0_gap_ratio, 3), "≪ 1 ⇒ no separated pieces"],
    ["H0 largest component", fmt.pct(K.h0_largest_component_fraction, 3), "one piece holds ~everything"],
    ["HDBSCAN noise (EOM)", range(K.hdbscan_noise_pct_eom_range), "collapses into mega-blobs"],
    ["HDBSCAN noise (leaf)", range(K.hdbscan_noise_pct_leaf_range), "no density valleys"],
    ["Neighbor-MLE dimension (saturated)", fmt.f(K.intrinsic_dim_full, 1), "resolution-pinned under-read"],
  ];
  $("#ev-instruments").innerHTML = `<table class="data"><thead><tr><th>instrument</th><th>full-data reading (7,215,142 points)</th><th>interpretation</th></tr></thead><tbody>
    <tr><th>Verdict</th><td class="good">${esc((K.verdict || "").split(/\s+\u2014\s+|:\s/)[0].trim() || "n/a")}</td><td class="num">all instruments, all scales</td></tr>
    ${rows.map(([lbl, v, note]) => `<tr><th>${lbl}</th><td class="num">${v}</td><td class="num">${note}</td></tr>`).join("")}
  </tbody></table>
  <p class="fine">The simplest estimator saturates at a resolution ceiling near ~14; a bias-robust cross-check corrects it to ~${m.intrinsic_dim_corrected ? Math.round(m.intrinsic_dim_corrected) : 25}, which <i>strengthens</i> the continuum reading.</p>`;

  // sensitivity chart
  const sw = ev.sensitivity?.free_threshold_sweep;
  if (sw) {
    const toPts = (o) => Object.entries(o).map(([k, v]) => [+k, v]).sort((a, b) => a[0] - b[0]);
    const s1 = { name: "top-responsibility", color: CHART.blue, pts: toPts(sw.modal_pass_vs_rho_topresp) };
    const s2 = { name: "self-responsibility", color: CHART.red, pts: toPts(sw.modal_pass_vs_rho_selfresp) };
    $("#ev-sensitivity").innerHTML = stepChart([s1, s2], {
      xLabel: "modal-separation threshold ρ", marker: { x: ev.sensitivity.operating_point?.rho ?? 0.5, label: "pre-registered ρ" },
    }) + `<div class="chart-legend">
      <span class="legend-sw"><i style="background:${CHART.blue}"></i>top-responsibility definition</span>
      <span class="legend-sw"><i style="background:${CHART.red}"></i>self-responsibility definition</span></div>`;
  }

  // stability bars
  const st = m.stability_mean || {};
  $("#ev-stability").innerHTML = hBars([
    { label: "seed", v: st.seed }, { label: "neighborhood k", v: st.k },
    { label: "graph type", v: st.graph }, { label: "resolution", v: st.resolution },
  ].map((r) => ({ ...r, v: r.v ?? 0 })), { max: 1, w: 540, labelW: 130, valFmt: (v) => fmt.f(v, 3) });

  // headline table
  const hd = ev.headline;
  if (hd) {
    $("#ev-headline").innerHTML = `<table class="data"><thead><tr><th></th>${hd.backbones.map((b, i) => `<th>${esc(b)}<br/><span style="text-transform:none;letter-spacing:0">${esc(hd.tags[i])}</span></th>`).join("")}</tr></thead>
      <tbody>${hd.rows.map((r) => `<tr><th>${esc(r.label)}</th>${r.values.map((v) => `<td class="num">${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  }

  // STL concordance
  const stl = cl.stl_concordance;
  if (stl) {
    const sweep = Object.entries(stl.partition_sweep || {});
    $("#ev-stl").innerHTML = `
      <table class="data"><thead><tr><th>representation</th><th>AMI</th><th>null q95</th><th>K</th></tr></thead><tbody>
      ${sweep.map(([tag, v]) => `<tr${tag.startsWith("native") ? ' style="background:rgba(200,51,43,0.06)"' : ""}>
        <th>${esc(tag)}${tag.startsWith("native") ? " · canonical" : ""}</th>
        <td class="num">${fmt.f(v.ami, 3)}</td><td class="num">${fmt.f(v.ami_null_q95, 3)}</td><td class="num">${v.n_clusters ?? "n/a"}</td></tr>`).join("")}
      </tbody></table>
      <p class="fine">${stl.n_types} official STL types over ${fmt.int(stl.n_typed)} typed images. AMI ≈ 3–4× the spatial null on every representation:
      the visual partition tracks the expert typology far above chance, and the typology reads as a <i>projection of the gradient</i>
      (η² peaks at rank 2–4: ${fmt.f(stl.geometry_spectrum?.r2?.eta2, 2)}–${fmt.f(stl.geometry_spectrum?.r4?.eta2, 2)} vs null ≈ ${fmt.f(stl.geometry_spectrum?.r4?.null_q95, 2)}).
      Perceptual edges hit STL boundaries at ${fmt.f(stl.edges_vs_boundaries?.lift, 2)}× chance.</p>`;
  }

  $("#ev-provenance").innerHTML = [
    ["Known-answer certification", "Every verdict instrument ran the synthetic battery first (true blobs, true continua, known-dimension manifolds, overlap sweeps, bridged datasets) through the real pipeline steps. Blobs read archipelago; continua read continuum; the V2 gap fires on genuine 2-hump data and stays quiet on ramps."],
    ["Retired instruments stay retired", "The V1 gap measured concentration, not multimodality: retired and rebuilt as the certified V2. The early “archipelago” H0 was a bridge-edge bug (21.76 → 0.032 after the fix). The “0% soft ambiguity” was a high-D saturation artifact (calibrated: 89–98% transition zones)."],
    ["A complete audit trail (F1–F9)", "Most consequentially F8: positional image_id was never a cross-variant key; the verified repair moved cross-backbone AMI from 0.05 to 0.68 and withdrew the “model-specific clusters” claim. All completions are artifact-verified, never marker-trusted."],
    ["Pre-registration where it bites", "Candidate criteria, WS1 hypotheses, the STL-concordance null and the entire statistical-bounds extension were registered before their runs. No representation is crowned: canonical = raw embeddings, zero dimensionality reduction."],
  ].map(([t, p]) => `<div class="prov-card"><b>${t}</b><p>${p}</p></div>`).join("");
}

/* ======================================================================= */
/*  PREDICT                                                                */
/* ======================================================================= */
async function initPredict() {
  const st = $("#pred-status");
  try {
    await fetch(`${API}/health`).then((r) => { if (!r.ok) throw 0; return r.json(); });
    st.textContent = "location model ready";
    st.className = "status-chip ok mono";
  } catch {
    st.textContent = "the prediction model is offline right now (it runs on a live GPU and isn't always available)";
    st.className = "status-chip err mono";
  }
  const file = $("#pred-file"), dz = $("#pred-drop");
  file.addEventListener("change", (e) => predictFile(e.target.files[0]));
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("drag"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
  dz.addEventListener("drop", (e) => { e.preventDefault(); dz.classList.remove("drag"); const f = e.dataTransfer.files[0]; if (f) predictFile(f); });
  S.pred.deck = chDeck($("#pred-canvas"));
  drawPredict();
}
async function predictFile(f) {
  if (!f) return;
  $("#pred-preview").hidden = false;
  $("#pred-img").src = URL.createObjectURL(f);
  $("#pred-meta").textContent = `${f.name} · ${(f.size / 1024).toFixed(0)} kB`;
  $("#pred-note").textContent = "encoding with DINOv3 and querying the location field…";
  const fd = new FormData(); fd.append("file", f);
  let res;
  try {
    const r = await fetch(`${API}/predict?top_k=8`, { method: "POST", body: fd });
    if (!r.ok) throw new Error(`HTTP ${r.status}: ${(await r.text()).slice(0, 160)}`);
    res = await r.json();
  } catch (e) { $("#pred-note").textContent = `prediction failed: ${e.message}`; return; }
  $("#pred-note").textContent = `predicted in ${res.latency_ms} ms`;
  S.pred.last = res;
  S.pred.modes = res.modes || null;
  renderModes(res);
  drawPredict();
}
function renderModes(res) {
  const panel = $("#pred-modes-panel");
  const modes = res.modes;
  if (!modes || !modes.length) {
    panel.hidden = false;
    $("#pred-modes-sub").textContent = "";
    $("#pred-modes").innerHTML = `<p class="fine">This checkpoint exposes no location-density head: the server
      is running without the trained MDN. Predictions by location are unavailable.</p>`;
    return;
  }
  panel.hidden = false;
  const wsum = modes.reduce((a, m) => a + m.weight, 0);
  $("#pred-modes-sub").textContent = `top ${modes.length} modes · ${(wsum * 100).toFixed(0)}% of mass`;
  $("#pred-modes").innerHTML = modes.slice(0, 6).map((m, i) => `
    <div class="mode-row">
      <span class="rank mono">${i + 1}</span>
      <span><span class="nm mono">${m.lat.toFixed(3)}°N ${m.lon.toFixed(3)}°E</span>
        <small>±${m.sigma_km} km (this mode’s 1σ)</small>
        <span class="pbar"><i style="width:${(m.weight / modes[0].weight * 100).toFixed(1)}%"></i></span></span>
      <span class="p">${(m.weight * 100).toFixed(1)}%</span>
    </div>`).join("");
}
function drawPredict() {
  if (!S.pred.deck) return;
  const layers = [cartoTiles("pred-tiles")];
  const modes = S.pred.modes;
  if (modes && modes.length) {
    // per-mode 1-sigma extent (honest local spread, no dense field)
    layers.push(new deck.ScatterplotLayer({
      id: "pred-mode-sigma", data: modes,
      getPosition: (m) => [m.lon, m.lat],
      getRadius: (m) => m.sigma_km * 1000, radiusUnits: "meters",
      getFillColor: (m) => [200, 51, 43, Math.round(14 + 40 * (m.weight / modes[0].weight))],
      stroked: true, getLineColor: [200, 51, 43, 90], getLineWidth: 1, lineWidthUnits: "pixels",
    }));
    layers.push(new deck.ScatterplotLayer({
      id: "pred-modes", data: modes,
      getPosition: (m) => [m.lon, m.lat],
      getRadius: (m) => 5 + 11 * Math.sqrt(m.weight / modes[0].weight),
      radiusUnits: "pixels", stroked: true,
      getFillColor: [200, 51, 43, 235], getLineColor: [242, 239, 231, 240], getLineWidth: 1.5,
      pickable: true,
    }));
    layers.push(new deck.TextLayer({
      id: "pred-mode-ranks", data: modes.slice(0, 5).map((m, i) => ({ ...m, r: i + 1 })),
      getPosition: (m) => [m.lon, m.lat], getText: (m) => String(m.r),
      getSize: 11, getColor: [242, 239, 231, 255],
      fontFamily: "Helvetica Neue, Helvetica, Arial, sans-serif", fontWeight: 700,
    }));
    const m0 = modes[0];
    $("#pred-map-info").textContent =
      `most likely location: ${m0.lat.toFixed(3)}°N ${m0.lon.toFixed(3)}°E · weight ${(m0.weight * 100).toFixed(1)}% · ±${m0.sigma_km} km (median modal error ~20 km)`;
    if (S.pred.fitted !== S.pred.last) {           // fly to the predicted modes once per result
      S.pred.fitted = S.pred.last;
      const big = modes.filter((m) => m.weight >= 0.02);
      const lons = big.map((m) => m.lon), lats = big.map((m) => m.lat);
      const lo = [Math.min(...lons), Math.min(...lats)], hi = [Math.max(...lons), Math.max(...lats)];
      const span = Math.max((hi[0] - lo[0]) * 1.9, (hi[1] - lo[1]) * 2.6, 0.25);
      const zoom = Math.min(11, Math.max(7, Math.log2(360 / span) - 1.2));
      S.pred.deck.setProps({ initialViewState: {
        longitude: (lo[0] + hi[0]) / 2, latitude: (lo[1] + hi[1]) / 2, zoom,
        minZoom: 5.4, maxZoom: 15, transitionDuration: 700,
      } });
    }
  }
  S.pred.deck.setProps({ layers });
}

/* ======================================================================= */
/*  DOCS                                                                   */
/* ======================================================================= */
async function initDocs() {
  S.docs = await J("data/docs.json", {});
  const docs = [
    ["summary_md", "Summary", "the finding in brief"],
    ["finding_md", "The Finding", "what the data shows, in full"],
    ["methods_pub_md", "Methods & Evidence", "how it works, and why to trust it"],
    ["glossary_md", "Glossary", "plain-language definitions"],
  ].filter(([k]) => S.docs[k]);
  $("#doc-pick").innerHTML = docs.map(([k, t, s], i) =>
    `<button data-doc="${k}" class="${i === 0 ? "active" : ""}">${t}<span class="sub" style="display:block;font-family:var(--mono);font-size:9.5px;color:var(--ink-3)">${s}</span></button>`).join("");
  const render = (key) => {
    $$("#doc-pick button").forEach((b) => b.classList.toggle("active", b.dataset.doc === key));
    const html = renderMarkdown(S.docs[key] || "");
    const body = $("#doc-body");
    body.innerHTML = html;
    // TOC from h2s
    let n = 0;
    const toc = [];
    $$("#doc-body h2, #doc-body h1").forEach((h) => {
      const id = `h_${n++}`; h.id = id;
      toc.push(`<a href="#${id}" onclick="event.preventDefault();document.getElementById('${id}').scrollIntoView({behavior:'smooth'})">${esc(h.textContent.slice(0, 60))}</a>`);
    });
    $("#doc-toc").innerHTML = toc.join("");
    window.scrollTo({ top: 0 });
  };
  $("#doc-pick").addEventListener("click", (e) => { const b = e.target.closest("[data-doc]"); if (b) render(b.dataset.doc); });
  if (docs.length) render(docs[0][0]);
  else $("#doc-body").innerHTML = "<p>Documents are temporarily unavailable.</p>";
}

/* minimal markdown (headings, lists, tables, code, blockquote, hr, inline) */
function renderMarkdown(md) {
  if (!md) return "";
  const escT = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const lines = md.split("\n"), out = [];
  let inCode = false, inUl = false, inOl = false, inBq = false, para = [];
  const flushP = () => { if (para.length) { out.push(`<p>${inline(para.join(" "))}</p>`); para = []; } };
  const closeU = () => { if (inUl) { out.push("</ul>"); inUl = false; } };
  const closeO = () => { if (inOl) { out.push("</ol>"); inOl = false; } };
  const closeB = () => { if (inBq) { out.push("</blockquote>"); inBq = false; } };
  const isSep = (s) => /\|/.test(s) && /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(s);
  const splitRow = (s) => { let t = s.trim(); if (t.startsWith("|")) t = t.slice(1); if (t.endsWith("|")) t = t.slice(0, -1); return t.split("|").map((c) => c.trim()); };
  for (let i = 0; i < lines.length; i++) {
    const raw = lines[i];
    if (raw.trim().startsWith("```")) {
      flushP();
      if (inCode) { out.push("</code></pre>"); inCode = false; }
      else { closeU(); closeO(); closeB(); out.push("<pre><code>"); inCode = true; }
      continue;
    }
    if (inCode) { out.push(escT(raw)); continue; }
    if (/^\s*\|/.test(raw) && i + 1 < lines.length && isSep(lines[i + 1])) {
      flushP(); closeU(); closeO(); closeB();
      const head = splitRow(raw); const rows = [];
      i += 2;
      while (i < lines.length && lines[i].trim() !== "" && /\|/.test(lines[i])) { rows.push(splitRow(lines[i])); i++; }
      i--;
      out.push(`<table><thead><tr>${head.map((c) => `<th>${inline(escT(c))}</th>`).join("")}</tr></thead><tbody>${
        rows.map((r) => `<tr>${head.map((_, k) => `<td>${inline(escT(r[k] || ""))}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
      continue;
    }
    if (/^\s*([-*_])\1{2,}\s*$/.test(raw)) { flushP(); closeU(); closeO(); closeB(); out.push("<hr/>"); continue; }
    if (raw.startsWith("> ")) { flushP(); closeU(); closeO(); if (!inBq) { out.push("<blockquote>"); inBq = true; } out.push(inline(escT(raw.slice(2)))); continue; }
    closeB();
    const hm = raw.match(/^(#{1,6})\s+(.*)$/);
    if (hm) { flushP(); closeU(); closeO(); out.push(`<h${hm[1].length}>${inline(escT(hm[2]))}</h${hm[1].length}>`); continue; }
    if (/^\s*\d+\.\s+/.test(raw)) { flushP(); closeU(); if (!inOl) { out.push("<ol>"); inOl = true; } out.push(`<li>${inline(escT(raw.replace(/^\s*\d+\.\s+/, "")))}</li>`); continue; }
    if (/^\s*[-*]\s+/.test(raw)) { flushP(); closeO(); if (!inUl) { out.push("<ul>"); inUl = true; } out.push(`<li>${inline(escT(raw.replace(/^\s*[-*]\s+/, "")))}</li>`); continue; }
    closeU(); closeO();
    if (raw.trim() === "") { flushP(); continue; }
    para.push(escT(raw));
  }
  flushP(); closeU(); closeO(); closeB();
  return out.join("\n");
}
function inline(s) {
  return s.replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>')
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>");
}

boot();
