// v2 atlas — canvas map of the adaptive partition with switchable cell layers and a cell panel. Plain JS, no libraries.
(async function () {
  const $ = id => document.getElementById(id);
  const status = m => { $('status').textContent = m; };
  status('loading…');
  const man = await (await fetch('data/manifest.json')).json();
  const cells = await (await fetch('data/cells.json')).json();
  const sqBuf = new Int32Array(await (await fetch('data/squares.i32')).arrayBuffer());
  const [X0, Y0, ROOT] = man.root; const NSQ = sqBuf.length / 4;
  // square geometry in LV95 metres
  const sqCell = new Int32Array(NSQ), sqX = new Float64Array(NSQ), sqY = new Float64Array(NSQ), sqS = new Float64Array(NSQ);
  for (let i = 0; i < NSQ; i++) { const L = sqBuf[4 * i + 1], s = ROOT / 2 ** L; sqCell[i] = sqBuf[4 * i]; sqX[i] = X0 + sqBuf[4 * i + 2] * s; sqY[i] = Y0 + sqBuf[4 * i + 3] * s; sqS[i] = s; }
  // layers
  const layers = { size: { name: 'cell size (m)', get: i => cells[i].s, log: true, cmap: 'viridis' }, n: { name: 'frames per cell', get: i => cells[i].n, log: true, cmap: 'viridis' } };
  const axisData = {};
  for (const f of ['F3', 'FD']) {
    if (!man.layers.includes('axis_' + f)) continue;
    const meta = await (await fetch(`data/axis_${f}.json`)).json();
    const arr = new Float32Array(await (await fetch(`data/axis_${f}.f32`)).arrayBuffer());
    axisData[f] = { meta, arr };
    layers['axis_' + f] = { name: `${f} axes (${meta.K})`, axes: meta.axes, frame: f };
  }
  if (man.layers.includes('capture')) {
    const cap = await (await fetch('data/capture.json')).json();
    layers.capture_dominant = { name: 'capture: dominant source', cat: cap.sources, get: i => cap.dominant[i] };
    layers.capture_share = { name: 'capture: dominant-source share', get: i => cap.share[i], cmap: 'viridis' };
    layers.capture_entropy = { name: 'capture: source entropy (nats)', get: i => cap.entropy[i], cmap: 'viridis' };
    layers.capture_nsrc = { name: 'capture: number of sources', get: i => cap.n_sources[i], cmap: 'viridis' };
  }
  if (man.layers.includes('spatial_W4')) {
    const sp = await (await fetch('data/spatial_W4.json')).json();
    layers.spatial_rgb = { name: 'spatial W4: form PC1–3 as RGB (unnamed)', rgb: sp.rgb };
    layers.spatial_n = { name: 'spatial W4: viewpoints per cell', get: i => Math.max(sp.n[i], 1), log: true, cmap: 'viridis' };
  }
  for (const f of ['F3', 'FD']) {
    if (!man.layers.includes('regions_' + f)) continue;
    const rg = await (await fetch(`data/regions_${f}.json`)).json();
    for (const K in rg.rungs) {
      const r = rg.rungs[K]; const names = r.regions.map(x => `region ${x.r}${x.valid ? '' : ' (fails a validity test)'}: ${x.n_cells} cells${x.terms ? ' · ' + x.terms.slice(0, 80) : ''}`);
      layers[`regions_${f}_${K}`] = { name: `${f} content regions on the partition, K ${K} (${r.regions.filter(x => x.valid).length}/${K} valid)`, cat: names, get: i => r.label[i] < 0 ? NaN : r.label[i], validMask: r.regions.map(x => x.valid) };
    }
  }
  for (const f of ['F3', 'FD', 'RAW']) {
    try {
      const lg = await (await fetch(`data/lineages_${f}.json`)).json();
      const names = lg.lineages.sort((p, q) => p.l - q.l).map(x => `lineage ${x.l}: ${x.n_cells} cells · rungs ${x.rungs} · ${x.elev} m · ${x.canton} · ${x.biogeo}`);
      layers[`lineages_${f}`] = { name: `${f} persistent lineages on the partition (${lg.lineages.length})`, cat: names, get: i => lg.label[i] < 0 ? NaN : lg.label[i] };
    } catch (e) { /* not exported yet */ }
  }
  const layerSel = $('layer'), axisSel = $('axis');
  for (const k in layers) { const o = document.createElement('option'); o.value = k; o.textContent = layers[k].name; layerSel.appendChild(o); }
  function fillAxes() {
    axisSel.innerHTML = ''; const L = layers[layerSel.value];
    if (!L.axes) { axisSel.disabled = true; return; }
    axisSel.disabled = false;
    for (const a of L.axes) { const o = document.createElement('option'); o.value = a.k; o.textContent = `${a.k}  +${a.pos.split(' · ').slice(0, 2).join(' · ')}  −${a.neg.split(' · ').slice(0, 2).join(' · ')}`; axisSel.appendChild(o); }
  }
  // colour maps
  const viridis = t => { const c = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]; const x = Math.min(Math.max(t, 0), 1) * 4, i = Math.min(Math.floor(x), 3), u = x - i; return c[i].map((v, k) => v + (c[i + 1][k] - v) * u); };
  const rdbu = t => { const u = Math.min(Math.max(t, -1), 1), w = [245, 245, 245], b = [33, 102, 172], r = [178, 24, 43], c = u < 0 ? b : r, a = Math.abs(u); return w.map((v, k) => v + (c[k] - v) * a); };
  const rgb = a => `rgb(${a.map(v => v | 0).join(',')})`;
  const TAB20 = [[31,119,180],[255,127,14],[44,160,44],[214,39,40],[148,103,189],[140,86,75],[227,119,194],[127,127,127],[188,189,34],[23,190,207],[174,199,232],[255,187,120],[152,223,138],[255,152,150],[197,176,213],[196,156,148],[247,182,210],[199,199,199],[219,219,141],[158,218,229]];
  const tab20 = j => TAB20[j % 20];
  let value = new Float32Array(cells.length), vmax = 1, vmin = 0, mode = 'seq';
  function computeLayer() {
    const L = layers[layerSel.value];
    if (L.axes) {
      const k = +axisSel.value, K = L.axes.length, arr = axisData[L.frame].arr; mode = 'div';
      const vals = []; for (let i = 0; i < cells.length; i++) { value[i] = arr[i * K + k]; if (isFinite(value[i])) vals.push(Math.abs(value[i])); }
      vals.sort((a, b) => a - b); vmax = vals[Math.floor(vals.length * 0.98)] || 1; vmin = -vmax;
      const a = L.axes[k]; $('legend').innerHTML = `<b>${L.frame} axis ${a.k}</b><br>+ ${a.pos}<br>− ${a.neg}<br>${a.extent} · range ${a.range_km} km${a.capture_suspect ? ' · capture-suspect' : ''}${a.seasonal ? ' · seasonal' : ''}${a.source_bound ? ' · source-bound' : ''}${a.capture_content ? ' · capture-content' : ''}<br>colour ±${vmax.toFixed(2)} sd`;
    } else if (L.rgb) {
      mode = 'rgb'; $('legend').innerHTML = `<b>${L.name}</b><br>colour = the cell's first three principal components of the 1,224-d Utonia read (same colour = similar 3-D form); black = no W4 read`;
    } else if (L.cat) {
      mode = 'cat'; for (let i = 0; i < cells.length; i++) value[i] = L.get(i);
      $('legend').innerHTML = `<b>${L.name}</b><br>` + L.cat.map((n, j) => `<span style="color:${rgb(tab20(j))}">■</span> ${n}`).join('<br>'); $('legend').style.maxWidth = '520px';
    } else {
      mode = 'seq'; const vals = []; for (let i = 0; i < cells.length; i++) { value[i] = L.log ? Math.log10(L.get(i)) : L.get(i); vals.push(value[i]); }
      vals.sort((a, b) => a - b); vmin = vals[0]; vmax = vals[vals.length - 1];
      $('legend').innerHTML = `<b>${L.name}</b><br>${L.log ? '10^' : ''}${vmin.toFixed(1)} … ${L.log ? '10^' : ''}${vmax.toFixed(1)}`;
    }
  }
  function colorOf(i) {
    if (mode === 'rgb') { const c = layers[layerSel.value].rgb[i]; return c ? rgb(c.map(x => x * 255)) : '#000'; }
    const v = value[i]; if (!isFinite(v)) return '#000';
    if (mode === 'cat') { const L = layers[layerSel.value]; const c = tab20(v); return (L.validMask && !L.validMask[v]) ? rgb(c.map(x => 0.35 * x + 0.65 * 60)) : rgb(c); }
    return mode === 'div' ? rgb(rdbu(v / vmax)) : rgb(viridis((v - vmin) / (vmax - vmin || 1)));
  }
  // view + drawing
  const cv = $('cv'), ctx = cv.getContext('2d'); let k = 0.0025, tx = 0, ty = 0;   // metres → px scale, offset
  function resize() { cv.width = $('map').clientWidth; cv.height = $('map').clientHeight; draw(); }
  function toPx(x, y) { return [(x - 2480000) * k + tx, cv.height - ((y - 1070000) * k + ty)]; }
  function fromPx(px, py) { return [(px - tx) / k + 2480000, (cv.height - py - ty) / k + 1070000]; }
  let selected = -1;
  function draw() {
    ctx.fillStyle = '#111'; ctx.fillRect(0, 0, cv.width, cv.height);
    const [xa, yb] = fromPx(0, 0), [xb, ya] = fromPx(cv.width, cv.height);
    for (let i = 0; i < NSQ; i++) {
      const s = sqS[i]; if (sqX[i] + s < xa || sqX[i] > xb || sqY[i] + s < ya || sqY[i] > yb) continue;
      const [px, py] = toPx(sqX[i], sqY[i] + s); const w = Math.max(s * k, 0.6);
      ctx.fillStyle = colorOf(sqCell[i]); ctx.fillRect(px, py, w, w);
    }
    if (selected >= 0) { ctx.strokeStyle = '#ff6'; ctx.lineWidth = 2; for (let i = 0; i < NSQ; i++) if (sqCell[i] === selected) { const s = sqS[i], [px, py] = toPx(sqX[i], sqY[i] + s); ctx.strokeRect(px, py, s * k, s * k); } }
  }
  function fit() { k = Math.min(cv.width / 360000, cv.height / 230000) * 0.98; tx = (cv.width - 360000 * k) / 2; ty = (cv.height - 230000 * k) / 2; draw(); }
  // hit test: spatial index of squares on a 4 km grid
  const grid = new Map(); const G = 4096;
  for (let i = 0; i < NSQ; i++) { const s = sqS[i]; for (let gx = Math.floor((sqX[i] - X0) / G); gx <= Math.floor((sqX[i] + s - 1 - X0) / G); gx++) for (let gy = Math.floor((sqY[i] - Y0) / G); gy <= Math.floor((sqY[i] + s - 1 - Y0) / G); gy++) { const key = gx * 100000 + gy; if (!grid.has(key)) grid.set(key, []); grid.get(key).push(i); } }
  function cellAt(x, y) { const key = Math.floor((x - X0) / G) * 100000 + Math.floor((y - Y0) / G); for (const i of (grid.get(key) || [])) if (x >= sqX[i] && x < sqX[i] + sqS[i] && y >= sqY[i] && y < sqY[i] + sqS[i]) return sqCell[i]; return -1; }
  // interaction
  let drag = null, moved = false;
  cv.addEventListener('mousedown', e => { drag = [e.clientX, e.clientY, tx, ty]; moved = false; });
  window.addEventListener('mousemove', e => { if (!drag) return; const dx = e.clientX - drag[0], dy = e.clientY - drag[1]; if (Math.abs(dx) + Math.abs(dy) > 3) moved = true; tx = drag[2] + dx; ty = drag[3] - dy; draw(); });
  window.addEventListener('mouseup', e => { if (drag && !moved) { const r = cv.getBoundingClientRect(); const [x, y] = fromPx(e.clientX - r.left, e.clientY - r.top); select(cellAt(x, y)); } drag = null; });
  cv.addEventListener('wheel', e => { e.preventDefault(); const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top; const f = e.deltaY < 0 ? 1.2 : 1 / 1.2; const [x, y] = fromPx(mx, my); k *= f; const [nx, ny] = toPx(x, y); tx += mx - nx; ty -= my - ny; draw(); }, { passive: false });
  async function select(ci) {
    selected = ci; draw(); const side = $('side'); if (ci < 0) { side.innerHTML = '<div class="muted">No cell here.</div>'; return; }
    const c = cells[ci]; let h = `<h2>cell ${c.id}</h2><div>${c.s >= 1000 ? (c.s / 1000) + ' km' : c.s + ' m'} anchor square · ${c.q} square${c.q > 1 ? 's' : ''} · <b>${c.n.toLocaleString()}</b> frames · centroid E ${c.cx.toLocaleString()} N ${c.cy.toLocaleString()}</div>`;
    for (const f in axisData) {
      const { meta, arr } = axisData[f], K = meta.K; const rows = [];
      for (let a = 0; a < K; a++) { const v = arr[ci * K + a]; if (isFinite(v)) rows.push([a, v]); }
      rows.sort((p, q) => Math.abs(q[1]) - Math.abs(p[1]));
      h += `<h2>${f} axes — cell mean (sd units), strongest first</h2>`;
      if (!rows.length) h += '<div class="muted">fewer than 50 frames: no axis means</div>';
      for (const [a, v] of rows.slice(0, 12)) { const ax = meta.axes[a]; const w = Math.min(Math.abs(v) / 2, 1) * 120; h += `<div class="bar"><span style="width:26px">${a}</span><span class="b ${v < 0 ? 'neg' : ''}" style="width:${w}px"></span><span>${v.toFixed(2)}</span><span class="muted" style="font-size:10px">${v >= 0 ? '+' + ax.pos.split(' · ').slice(0, 3).join(' · ') : '−' + ax.neg.split(' · ').slice(0, 3).join(' · ')}</span></div>`; }
    }
    side.innerHTML = h + '<h2>sample frames</h2><div class="muted">loading…</div>';
    try {
      const d = await (await fetch(`data/cells/${c.id}.json`)).json();
      side.innerHTML = h + `<h2>sample frames (${d.samples.length}, source-stratified)</h2><div class="thumbs">` + d.samples.map(s => `<div><img src="data/${s.t}" loading="lazy" title="${s.src} · E ${s.x} N ${s.y}"><div class="tag">${s.src}</div></div>`).join('') + '</div>';
    } catch (e) { side.innerHTML = h + '<h2>sample frames</h2><div class="muted">not extracted yet</div>'; }
  }
  $('goto').addEventListener('change', e => {
    const v = e.target.value.trim(); let ci = -1;
    if (v.includes(',')) { const [x, y] = v.split(',').map(Number); ci = cellAt(x, y); if (ci >= 0) { const c = cells[ci]; k = Math.max(k, 0.05); const [px, py] = toPx(c.cx, c.cy); tx += cv.width / 2 - px; ty -= cv.height / 2 - py; } }
    else { ci = cells.findIndex(c => c.id === +v); if (ci >= 0) { const c = cells[ci]; k = Math.max(k, 0.05); const [px, py] = toPx(c.cx, c.cy); tx += cv.width / 2 - px; ty -= cv.height / 2 - py; } }
    select(ci);
  });
  layerSel.addEventListener('change', () => { fillAxes(); computeLayer(); draw(); });
  axisSel.addEventListener('change', () => { computeLayer(); draw(); });
  window.addEventListener('resize', resize);
  fillAxes(); computeLayer(); resize(); fit();
  status(`${cells.length.toLocaleString()} cells · ${NSQ.toLocaleString()} squares · layers: ${man.layers.join(', ')} · built ${man.built}`);
})();
