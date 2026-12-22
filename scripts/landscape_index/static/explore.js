'use strict';

// Native EPSG:2056 throughout. Map aggregation is a display choice; record coordinates stay exact.
const $ = id => document.getElementById(id);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const count = value => Number.isFinite(Number(value)) ? Math.round(Number(value)).toLocaleString('en-CH') : '—';
const percent = value => Number.isFinite(Number(value)) && value != null ? `${(Number(value) * 100).toFixed(1)}%` : '—';
const decimal = value => Number.isFinite(Number(value)) && value != null ? Number(value).toPrecision(3) : '—';
const metric = value => value >= 1000 ? `${Number((value / 1000).toPrecision(3))} km` : `${Number(value.toPrecision(3))} m`;
const families = ['apple', 'commons', 'flickr', 'google', 'mapillary'];
const canvas = $('explore-map');
const ctx = canvas.getContext('2d');
const state = {
  camera: {e: 2660000, n: 1190000, width: 430000}, w: 1, h: 1,
  summary: null, data: null, pattern: null, selected: null, hover: null,
  mapTicket: 0, mapTimer: null, mapRunning: false, mapQueued: false, mapGeneration: 0, mapDue: 0, aerialTicket: 0, aerial: null,
  aerialCache: new Map(), aerialFailure: false, photoBox: null, photoOffset: 0,
  photoTotal: 0, photoTicket: 0, photoAbort: null, photoObserver: null,
  imageTicket: 0, image: null, imageId: null, uploadId: null, uploadToken: 0, matchOffset: 0,
  uploadTimer: null, uploadPreview: null, uploadRetries: 0, relations: null, relationTab: 'joint',
  searchTicket: 0, searchTimer: null, patternTicket: 0, neighborObserver: null, drag: null, touch: new Map(), pinch: null,
  photoCache: new Map(), photoJobs: [], activePhotos: 0, photoEpoch: 0,
};

async function api(url, options = {}) {
  const response = await fetch(url, options);
  let body;
  try { body = await response.json(); } catch (_) { throw new Error(`The local service returned an unreadable response (${response.status}).`); }
  if (!response.ok) { const error = new Error(body.error || body.message || `The local service returned HTTP ${response.status}.`); error.status = response.status; throw error; }
  return body;
}
function text(id, value) { $(id).textContent = value; }
function toast(message) {
  text('explore-toast', message); $('explore-toast').hidden = false;
  clearTimeout(toast.timer); toast.timer = setTimeout(() => { $('explore-toast').hidden = true; }, 7000);
}
function bounds() {
  const halfWidth = state.camera.width / 2, halfHeight = halfWidth * state.h / state.w;
  return [state.camera.e - halfWidth, state.camera.n - halfHeight, state.camera.e + halfWidth, state.camera.n + halfHeight];
}
function project(e, n) {
  const scale = state.w / state.camera.width;
  return [state.w / 2 + (e - state.camera.e) * scale, state.h / 2 - (n - state.camera.n) * scale];
}
function unproject(x, y) {
  const scale = state.camera.width / state.w;
  return [state.camera.e + (x - state.w / 2) * scale, state.camera.n - (y - state.h / 2) * scale];
}
function queryBox(box) { return box.map(v => v.toFixed(3)).join(','); }
function mapParameters(box) {
  const params = new URLSearchParams({bbox: queryBox(box)});
  if (state.pattern) params.set('pattern', state.pattern.id);
  return params;
}
function clampCamera() {
  state.camera.width = Math.max(30, Math.min(900000, state.camera.width));
  state.camera.e = Math.max(2300000, Math.min(3000000, state.camera.e));
  state.camera.n = Math.max(900000, Math.min(1450000, state.camera.n));
}
function nationalView(refresh = true) {
  state.camera = {e: 2660000, n: 1190000, width: Math.max(430000, 270000 * state.w / state.h)};
  if (refresh) { clearSelection(false); scheduleMap(0); }
  draw();
}
function resize() {
  const rect = canvas.getBoundingClientRect(), first = state.w === 1;
  state.w = Math.max(1, rect.width); state.h = Math.max(1, rect.height);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(state.w * dpr); canvas.height = Math.round(state.h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (first) nationalView(false);
  draw(); scheduleMap(200);
}
function zoom(factor, x = state.w / 2, y = state.h / 2) {
  const before = unproject(x, y);
  state.camera.width *= factor; clampCamera();
  const after = unproject(x, y);
  state.camera.e += before[0] - after[0]; state.camera.n += before[1] - after[1];
  clampCamera(); draw(); scheduleMap(450);
}
function scheduleMap(delay = 350) {
  state.mapGeneration++; state.mapQueued = true; state.mapDue = Date.now() + delay;
  clearTimeout(state.mapTimer);
  state.mapTimer = setTimeout(loadMap, delay);
}
function draw() {
  ctx.clearRect(0, 0, state.w, state.h);
  ctx.fillStyle = '#e1e6d9'; ctx.fillRect(0, 0, state.w, state.h);
  if ($('aerial-layer').checked && state.aerial) {
    const a = state.aerial, nw = project(a.bbox[0], a.bbox[3]), se = project(a.bbox[2], a.bbox[1]);
    ctx.drawImage(a.image, nw[0], nw[1], se[0] - nw[0], se[1] - nw[1]);
    ctx.fillStyle = 'rgba(235,239,224,.16)'; ctx.fillRect(0, 0, state.w, state.h);
  } else {
    // A coordinate grid remains usable when the optional geographic imagery is offline.
    const box = bounds(), step = niceStep(state.camera.width / 7);
    ctx.strokeStyle = '#d0d9c9'; ctx.lineWidth = 1;
    for (let e = Math.ceil(box[0] / step) * step; e < box[2]; e += step) {
      const x = project(e, box[1])[0]; ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, state.h); ctx.stroke();
    }
    for (let n = Math.ceil(box[1] / step) * step; n < box[3]; n += step) {
      const y = project(box[0], n)[1]; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(state.w, y); ctx.stroke();
    }
  }
  if (state.data && $('observations-layer').checked) {
    const data = state.data, largest = data.items.reduce((value, item) => Math.max(value, item.views), 1);
    const alpha = Number($('observations-opacity').value) / 100;
    for (const item of data.items) {
      // Fixed square-root rates preserve comparisons across patterns and zooms.
      // Count shading is logarithmic, with one photograph at the low endpoint.
      const fraction = state.pattern ? Math.sqrt(item.rate) : largest > 1 ? Math.log(item.views) / Math.log(largest) : 1;
      const isEmptyMatch = state.pattern && item.matches === 0;
      const color = isEmptyMatch ? '#939d91' : colorAt(fraction);
      ctx.globalAlpha = isEmptyMatch ? alpha * .3 : alpha;
      ctx.fillStyle = color;
      if (data.mode === 'cells') {
        const [x, y] = project(item.e, item.n + data.cell_m), size = data.cell_m * state.w / state.camera.width;
        ctx.fillRect(x + .5, y + .5, Math.max(.8, size - 1), Math.max(.8, size - 1));
      } else {
        const [x, y] = project(item.e, item.n);
        ctx.beginPath(); ctx.arc(x, y, Math.min(10, 3 + Math.log2(1 + item.views)), 0, 2 * Math.PI); ctx.fill();
        ctx.strokeStyle = '#f7faf0'; ctx.lineWidth = .7; ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;
  }
  if (typeof drawGeography === 'function') drawGeography();
  if (state.selected) drawHighlight(state.selected, '#f5e5af', 2.5);
  if (state.hover && state.hover !== state.selected) drawHighlight(state.hover, '#ffffff', 1.5);
  const neighbors = state.relations?.neighbors?.[state.relationTab] || [];
  for (let i = neighbors.length - 1; i >= 0; i--) {
    const row = neighbors[i], [x, y] = project(row.e, row.n);
    if (x < -20 || x > state.w + 20 || y < -20 || y > state.h + 20) continue;
    ctx.beginPath(); ctx.arc(x, y, 9, 0, 2 * Math.PI); ctx.fillStyle = '#b4732a'; ctx.fill();
    ctx.strokeStyle = '#fff8e8'; ctx.lineWidth = 1.5; ctx.stroke();
    ctx.font = '9px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillStyle = '#fff'; ctx.fillText(String(i + 1), x, y);
  }
  if (state.image?.image && Number.isFinite(state.image.image.e)) {
    const [x, y] = project(state.image.image.e, state.image.image.n);
    ctx.beginPath(); ctx.arc(x, y, 12, 0, 2 * Math.PI); ctx.strokeStyle = '#264866'; ctx.lineWidth = 3; ctx.stroke();
    ctx.beginPath(); ctx.arc(x, y, 3, 0, 2 * Math.PI); ctx.fillStyle = '#264866'; ctx.fill();
  }
  const barMeters = niceStep(state.camera.width / state.w * 85);
  $('scale-bar').querySelector('i').style.width = `${barMeters * state.w / state.camera.width}px`;
  $('scale-bar').querySelector('span').textContent = metric(barMeters);
}
function niceStep(raw) { const base = 10 ** Math.floor(Math.log10(raw)); return [1, 2, 5, 10].find(n => n * base >= raw) * base; }
function colorAt(fraction) {
  const stops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  const position = Math.max(0, Math.min(1, fraction)) * (stops.length - 1);
  const index = Math.min(stops.length - 2, Math.floor(position));
  const t = position - index, a = stops[index], b = stops[index + 1];
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`;
}
function drawHighlight(item, color, width) {
  ctx.strokeStyle = color; ctx.lineWidth = width;
  const cell = item._cell || 0;
  if (cell) { const [x, y] = project(item.e, item.n + cell), size = cell * state.w / state.camera.width; ctx.strokeRect(x + .5, y + .5, size - 1, size - 1); }
  else { const [x, y] = project(item.e, item.n); ctx.beginPath(); ctx.arc(x, y, 12, 0, 2 * Math.PI); ctx.stroke(); }
}
async function loadMap() {
  // Cancelling fetch does not cancel a server scan. Run one map read at a time and
  // coalesce every intervening pan/zoom into the latest requested viewport.
  if (state.mapRunning) { state.mapQueued = true; return; }
  state.mapRunning = true; state.mapQueued = false;
  const ticket = ++state.mapTicket, generation = state.mapGeneration;
  const box = bounds(), patternId = state.pattern?.id || null;
  $('map-loading').hidden = false; text('map-loading', state.data ? 'Updating observed locations…' : 'Loading the geographic index…');
  $('map-error').hidden = true;
  loadAerial(box);
  try {
    const params = mapParameters(box); params.set('pixels', String(Math.round(Math.max(100, Math.min(3000, state.w)))));
    const result = await api(`/api/map?${params}`);
    if (ticket !== state.mapTicket || generation !== state.mapGeneration || patternId !== (state.pattern?.id || null)) return;
    state.data = result; state.hover = null;
    for (const item of result.items) item._cell = result.mode === 'cells' ? result.cell_m : 0;
    updateLegend(); draw();
    if (!state.photoBox) { state.photoOffset = 0; loadPhotos(); }
  } catch (error) {
    if (ticket !== state.mapTicket || generation !== state.mapGeneration) return;
    $('map-error').querySelector('span').textContent = `Map data unavailable. ${error.message}`;
    $('map-error').hidden = false;
  } finally {
    state.mapRunning = false;
    if (state.mapQueued) {
      clearTimeout(state.mapTimer);
      state.mapTimer = setTimeout(loadMap, Math.max(0, state.mapDue - Date.now()));
    } else $('map-loading').hidden = true;
  }
}
function updateLegend() {
  const data = state.data;
  const largest = data.items.reduce((value, item) => Math.max(value, item.views), 1);
  text('legend-title', state.pattern ? `${state.pattern.id} · observed membership` : 'Photographic coverage');
  text('map-resolution', data.mode === 'points' ? 'Recorded coordinates · no aggregation' : `${metric(data.cell_m)} display cells · zoom to refine`);
  ['low', 'quarter', 'middle', 'three-quarter', 'high'].forEach((label, index) => {
    const position = index / 4;
    text(`legend-${label}`, state.pattern ? `${(position * position * 100).toLocaleString('en-CH', {maximumFractionDigits: 2})}%` : count(largest ** position));
  });
  text('legend-transform', state.pattern
    ? 'Share of observed photographs · square-root colours · grey: no members'
    : `Photographs per ${data.mode === 'points' ? 'recorded location' : 'display cell'} · logarithmic colours`);
  text('map-counts', `${count(data.totals.views)} photographs in view${state.pattern ? ` · ${count(data.totals.matches)} pattern members` : ''}.${state.relations?.status === 'available' ? ' Numbered amber points: reference-bank neighbours.' : ''}`);
  text('map-scope-text', [data.scope, data.denominator, data.boundary].filter(v => typeof v === 'string').join(' '));
}
function loadAerial(box) {
  if (!$('aerial-layer').checked) return;
  const ticket = ++state.aerialTicket;
  const width = Math.round(Math.min(1800, state.w * Math.min(window.devicePixelRatio || 1, 1.5)));
  const height = Math.max(1, Math.round(width * state.h / state.w));
  const key = `${queryBox(box)}:${width}:${height}`;
  if (state.aerialCache.has(key)) { state.aerial = state.aerialCache.get(key); draw(); return; }
  const params = new URLSearchParams({SERVICE:'WMS',VERSION:'1.3.0',REQUEST:'GetMap',LAYERS:'ch.swisstopo.swissimage',STYLES:'',CRS:'EPSG:2056',BBOX:queryBox(box),WIDTH:String(width),HEIGHT:String(height),FORMAT:'image/png',TRANSPARENT:'TRUE'});
  const image = new Image(); image.crossOrigin = 'anonymous';
  image.onload = () => {
    const result = {image, bbox: box}; state.aerialCache.set(key, result);
    while (state.aerialCache.size > 4) state.aerialCache.delete(state.aerialCache.keys().next().value);
    if (ticket !== state.aerialTicket) return;
    state.aerial = result; state.aerialFailure = false; draw();
  };
  image.onerror = () => {
    if (ticket !== state.aerialTicket) return;
    if (!state.aerialFailure) toast('Aerial imagery is unavailable. The observed photograph map still works.');
    state.aerialFailure = true; draw();
  };
  image.src = `https://wms.geo.admin.ch/?${params}`;
}
function hit(x, y) {
  if (!state.data || !$('observations-layer').checked) return null;
  const [e, n] = unproject(x, y), data = state.data;
  if (data.mode === 'cells') return data.items.find(row => e >= row.e && e < row.e + data.cell_m && n >= row.n && n < row.n + data.cell_m) || null;
  let nearest = null, best = 15 ** 2;
  for (const row of data.items) { const point = project(row.e, row.n), d = (point[0] - x) ** 2 + (point[1] - y) ** 2; if (d < best) { best = d; nearest = row; } }
  return nearest;
}
function sourceChips(counts) {
  const names = state.data?.source_families || state.summary?.population?.family_names || families;
  return `<div class="source-chips">${(counts || []).map((v, i) => v ? `<span>${esc(names[i] || `source ${i}`)} ${count(v)}</span>` : '').join('')}</div>`;
}
function hoverAt(x, y) {
  const item = hit(x, y); state.hover = item;
  if (!item) { $('map-tooltip').hidden = true; draw(); return; }
  const tip = $('map-tooltip');
  tip.innerHTML = `<strong>${count(item.views)} photographs${state.pattern ? ` · ${count(item.matches)} members (${percent(item.rate)})` : ''}</strong><br>Mean retained support ${percent(item.mean_support)}${sourceChips(item.source_counts)}<span>Click to inspect this ${item._cell ? 'cell' : 'location'}.</span>`;
  tip.style.left = `${Math.max(8, Math.min(state.w - 258, x + 14))}px`; tip.style.top = `${Math.max(8, Math.min(state.h - 140, y + 14))}px`; tip.hidden = false; draw();
}
function inspectAt(x, y) {
  const neighbors = state.relations?.neighbors?.[state.relationTab] || [];
  for (const row of neighbors) {
    const p = project(row.e, row.n);
    if (Math.hypot(p[0] - x, p[1] - y) <= 11 && row.global_index != null) { openImage(row.global_index); return; }
  }
  const item = hit(x, y);
  if (!item) { clearSelection(); return; }
  state.selected = item;
  const cell = item._cell;
  const box = cell ? [item.e, item.n, item.e + cell, item.n + cell] : [item.e - .05, item.n - .05, item.e + .05, item.n + .05];
  // Counts for a clipped edge cell describe the visible cell portion, never its hidden area.
  if (cell && state.data.bbox) {
    box[0] = Math.max(box[0], state.data.bbox[0]); box[1] = Math.max(box[1], state.data.bbox[1]);
    box[2] = Math.min(box[2], state.data.bbox[2]); box[3] = Math.min(box[3], state.data.bbox[3]);
  }
  state.photoBox = box; state.photoOffset = 0;
  $('selected-evidence').hidden = false;
  $('selected-evidence').innerHTML = `<p><strong>${count(item.views)} observed photographs</strong>${state.pattern ? ` · ${count(item.matches)} members (${percent(item.rate)})` : ''}</p><p>Mean retained support ${percent(item.mean_support)} · all observations at this ${cell ? 'visible cell portion' : 'recorded location'}.</p><p class="small-note">LV95 ${item.e.toFixed(2)}, ${item.n.toFixed(2)}${cell ? ` · ${metric(cell)} display cell` : ' · exact recorded location; positional accuracy not inferred'}</p>${sourceChips(item.source_counts)}${cell ? '<button type="button" id="zoom-selected">Zoom into this cell →</button>' : ''}`;
  $('zoom-selected')?.addEventListener('click', () => {
    state.camera.e = (box[0] + box[2]) / 2; state.camera.n = (box[1] + box[3]) / 2;
    state.camera.width = Math.max(40, (box[2] - box[0]) * 2, (box[3] - box[1]) * state.w / state.h * 2);
    clearSelection(false); draw(); scheduleMap(0);
  });
  text('photo-scope', cell ? 'Selected map cell' : 'Selected location'); $('use-viewport').hidden = false;
  draw(); loadPhotos();
}
function clearSelection(refresh = true) {
  state.selected = null; state.photoBox = null; state.photoOffset = 0;
  $('selected-evidence').hidden = true; $('use-viewport').hidden = true; text('photo-scope', 'Visible map');
  draw(); if (refresh) loadPhotos();
}

// Lazy photograph resolution preserves the returned identities, including unavailable photographs.
function prunePhotoQueue(scope = 'all') {
  state.photoEpoch++;
  for (const job of state.photoJobs) if ((scope === 'all' || job.scope === scope) && state.photoCache.get(job.id)?.status === 'pending') state.photoCache.delete(job.id);
  state.photoJobs = scope === 'all' ? [] : state.photoJobs.filter(job => job.scope !== scope);
}
function photoRequest(id, callback, priority = false, scope = 'map') {
  const key = String(id), cached = state.photoCache.get(key);
  if (cached && cached.status !== 'pending') { callback(cached); return; }
  if (cached) { cached.callbacks.push(callback); return; }
  state.photoCache.set(key, {status:'pending',callbacks:[callback]});
  const job = {id:key,epoch:state.photoEpoch,scope};
  if (priority) state.photoJobs.unshift(job); else state.photoJobs.push(job);
  pumpPhotos();
}
function pumpPhotos() {
  while (state.activePhotos < 2 && state.photoJobs.length) {
    const job = state.photoJobs.shift(); state.activePhotos++;
    api(`/api/photo/${encodeURIComponent(job.id)}`).then(result => completePhoto(job.id, result)).catch(error => completePhoto(job.id, {status:'unavailable',reason:error.message})).finally(() => { state.activePhotos--; pumpPhotos(); });
  }
}
function completePhoto(id, result) {
  const callbacks = state.photoCache.get(id)?.callbacks || [];
  state.photoCache.set(id, result);
  if (state.photoCache.size > 240) {
    for (const [key, value] of state.photoCache) { if (value.status !== 'pending' && key !== id) { state.photoCache.delete(key); break; } }
  }
  for (const callback of callbacks) callback(result);
}
function installPhoto(button, note, id, priority = false, scope = 'map') {
  if (id == null) { button.innerHTML = '<span class="photo-placeholder">No original-view identity available.</span>'; return; }
  button.innerHTML = '<span class="photo-placeholder"><span class="busy">Resolving original photograph…</span></span>';
  photoRequest(id, result => {
    if (!button.isConnected) return;
    if (result.status === 'available' && result.url) {
      const image = document.createElement('img'); image.alt = `Original photograph ${id}`; image.loading = 'lazy'; image.src = result.url;
      image.onerror = () => { button.innerHTML = '<span class="photo-placeholder">Photograph could not be displayed.</span>'; };
      button.replaceChildren(image);
      if (note) note.textContent = result.identity_status === 'equivalent_not_identical' ? 'Equivalent recovered view; not byte-identical.' : result.identity_status === 'identical' ? 'Verified original image.' : `Identity: ${result.identity_status || 'not reported'}.`;
      if (note && result.support_note) note.title = result.support_note;
    } else {
      button.innerHTML = `<span class="photo-placeholder"><span class="symbol">◻</span>${esc(result.status === 'pending' || result.status === 'busy' ? 'Photograph recovery is busy.' : 'Photograph unavailable.')}</span>`;
      button.title = result.reason || 'No substitute image has been selected.';
      if (note) note.textContent = result.reason || 'No substitute selected.';
    }
  }, priority, scope);
}
function observePhotos(container) {
  state.photoObserver?.disconnect();
  const root = window.innerWidth > 760 ? $('evidence-panel') : null;
  state.photoObserver = new IntersectionObserver(entries => {
    for (const entry of entries) if (entry.isIntersecting) {
      const button = entry.target; state.photoObserver.unobserve(button);
      installPhoto(button, button.closest('figure')?.querySelector('.identity-note'), button.dataset.photoId);
    }
  }, {root,rootMargin:'140px'});
  for (const button of container.querySelectorAll('[data-photo-id]')) state.photoObserver.observe(button);
}
function photoCard(item, detail = '') {
  const id = item.global_index;
  return `<figure class="photo-card"><button type="button" data-photo-id="${esc(id)}" aria-label="Open image ${esc(id)}"><span class="photo-placeholder"><span class="symbol">◻</span>Original photograph</span></button><figcaption><span class="photo-id">IMAGE ${esc(id)}</span>${esc(item.source || 'Source not reported')} · ${item.n_usable != null ? `${count(item.n_usable)} / 64 cells` : `${percent(item.support)} mean support`}${detail}<span class="identity-note"></span></figcaption></figure>`;
}
async function loadPhotos() {
  const ticket = ++state.photoTicket, box = state.photoBox || bounds();
  state.photoAbort?.abort(); state.photoAbort = new AbortController();
  prunePhotoQueue('map'); state.photoObserver?.disconnect();
  $('map-photo-grid').innerHTML = '<p class="small-note busy">Finding photographs in this area…</p>';
  $('photo-previous').disabled = true; $('photo-next').disabled = true;
  const params = mapParameters(box); params.set('offset', state.photoOffset); params.set('limit', 12);
  if (state.selected && !state.selected._cell) params.set('point', [state.selected.e, state.selected.n].join(','));
  try {
    const result = await api(`/api/map/photos?${params}`, {signal:state.photoAbort.signal});
    if (ticket !== state.photoTicket) return;
    state.photoTotal = result.total;
    text('photo-summary', `${count(result.total)} ${state.pattern ? `${state.pattern.id} member photographs` : 'photographs'} in ${state.photoBox ? 'the selected area' : 'the visible map'}. ${state.pattern ? 'Clear the pattern to inspect all observations.' : 'Every qualifying original remains accessible.'}`);
    $('map-photo-grid').innerHTML = result.items.length ? result.items.map(item => photoCard(item)).join('') : '<p class="small-note">No qualifying photographs in this area. Try zooming out or clearing the selected pattern.</p>';
    text('photo-page', result.total ? `${count(state.photoOffset + 1)}–${count(state.photoOffset + result.items.length)} of ${count(result.total)}` : '0 photographs');
    text('photo-selection-rule', result.selection_rule || 'All qualifying original photographs remain pageable. No substitute photos.');
    $('photo-previous').disabled = state.photoOffset === 0; $('photo-next').disabled = state.photoOffset + result.items.length >= result.total;
    observePhotos($('map-photo-grid'));
  } catch (error) {
    if (ticket !== state.photoTicket || error.name === 'AbortError') return;
    $('map-photo-grid').innerHTML = `<p class="small-note">Photographs unavailable. ${esc(error.message)} <button type="button" id="retry-photos">Retry</button></p>`;
    $('retry-photos')?.addEventListener('click', loadPhotos); text('photo-page', 'Unavailable');
  }
}
function terms(row, side) {
  const values = row[`terms_${side}`] || [];
  return values.length ? values.slice(0, 3).join(' · ') : `Direction ${Number(row[`axis_${side}`]) + 1}`;
}
function patternLabel(row) { return `${terms(row, 'a')} × ${terms(row, 'b')}`; }
function patternOutcome(category) {
  return ({residual_tail_dependence:'Residual tail dependence',no_resolved_tail_excess:'No resolved tail excess',less_joint_tail_than_copula:'Less joint tail than the copula'})[category] || category || 'Measured combination';
}
function patternButton(row) {
  return `<button type="button" class="pattern-result" data-pattern="${esc(row.id)}"><span class="result-id">${esc(row.id)} · D${Number(row.axis_a) + 1} ${esc(row.pole_a)} × D${Number(row.axis_b) + 1} ${esc(row.pole_b)}</span><span class="result-terms">${esc(patternLabel(row))}</span><span class="result-stats">${count(row.joint_views)} photographs · ${esc(patternOutcome(row.category))}</span></button>`;
}
async function searchPatterns() {
  const ticket = ++state.searchTicket, q = $('explore-pattern-search').value.trim();
  $('pattern-results').hidden = false; $('pattern-results').innerHTML = '<p class="pattern-results-empty busy">Searching the full inventory…</p>';
  try {
    const result = await api(`/api/patterns?${new URLSearchParams({q,limit:'12',sort:'views'})}`);
    if (ticket !== state.searchTicket) return;
    $('pattern-results').innerHTML = `<p class="small-note">${count(result.total)} results${result.total > result.items.length ? ` · showing the first ${result.items.length} by national membership` : ''}. <a href="/index.html">Full inventory ↗</a></p>${result.items.map(patternButton).join('') || '<p class="pattern-results-empty">No measured terms or pattern IDs match.</p>'}`;
  } catch (error) { if (ticket === state.searchTicket) $('pattern-results').innerHTML = `<p class="pattern-results-empty">${esc(error.message)}</p>`; }
}
async function selectPattern(id, options = {}) {
  if (typeof geographicPatternOptions === 'function') options = geographicPatternOptions(options);
  const ticket = ++state.patternTicket;
  try {
    const record = options.record || await api(`/api/pattern/${encodeURIComponent(id)}`);
    if (ticket !== state.patternTicket) return;
    const row = record.summary || record;
    state.pattern = row; state.data = null; state.photoOffset = 0;
    $('pattern-context').hidden = false;
    text('map-title', `${row.id} · observed occurrences`);
    text('map-subtitle', 'Colour is the fraction of observed photographs that meet both measured tail conditions.');
    $('pattern-description').innerHTML = `${esc(patternLabel(row))}<br><span>D${Number(row.axis_a) + 1} ${esc(row.pole_a)} × D${Number(row.axis_b) + 1} ${esc(row.pole_b)} · ${esc(patternOutcome(row.category))} · <a href="/index.html#pattern=${encodeURIComponent(row.id)}">Evidence record ↗</a></span>${state.uploadId && state.image?.patterns?.some(item => item.id === row.id) ? '<span class="query-provisional">Uploaded-photo match: provisional. Mapped archive memberships remain exact.</span>' : ''}`;
    $('pattern-results').hidden = true;
    if (options.national !== false) nationalView(false);
    clearSelection(false); if (typeof preserveGeographicInquiry === 'function') { preserveGeographicInquiry(); if (geographicInquiryActive()) loadPhotos(); } draw(); scheduleMap(0); updateMatchedSelection();
    if (options.hash !== false) setHash({pattern:row.id});
  } catch (error) { toast(`Pattern unavailable. ${error.message}`); }
}
function clearPattern() {
  ++state.patternTicket; state.pattern = null; state.data = null; $('pattern-context').hidden = true;
  text('map-title', 'Explore the observed landscape.'); text('map-subtitle', 'Pan from the national view to individual photographed locations.');
  clearSelection(false); if (typeof preserveGeographicInquiry === 'function') { preserveGeographicInquiry(); if (geographicInquiryActive()) loadPhotos(); } updateMatchedSelection(); scheduleMap(0); setHash(state.uploadId ? {upload:state.uploadId} : state.imageId != null ? {image:state.imageId} : {});
}
function updateMatchedSelection() {
  for (const button of $('image-context').querySelectorAll('[data-pattern]')) button.classList.toggle('active', button.dataset.pattern === state.pattern?.id);
}

function setHash(values) {
  const params = new URLSearchParams(values);
  if (state.image && !params.has('image') && !params.has('upload')) {
    if (state.uploadId) params.set('upload', state.uploadId);
    else if (state.imageId != null) params.set('image', String(state.imageId));
  }
  // Startup rewrites the query/pattern hash while geographic inference is still
  // pending. Preserve its saved area until that same query can restore it.
  if (typeof addGeographicInquiryToHash === 'function') addGeographicInquiryToHash(params);
  history.replaceState(null, '', `${location.pathname}${params.size ? `#${params}` : ''}`);
}
function clearImage() {
  if (typeof resetGeography === 'function') resetGeography();
  ++state.imageTicket; ++state.uploadToken; clearTimeout(state.uploadTimer); state.neighborObserver?.disconnect(); prunePhotoQueue('relations');
  state.image = null; state.imageId = null; state.uploadId = null; state.relations = null;
  $('image-context').hidden = true; $('upload-status').hidden = true;
  if (state.uploadPreview) { URL.revokeObjectURL(state.uploadPreview); state.uploadPreview = null; }
  draw(); if (state.data) updateLegend();
  setHash(state.pattern ? {pattern:state.pattern.id} : {});
}
function supportDescription(data) {
  const countValue = data.n_usable ?? data.image?.n_usable;
  return countValue != null ? `${count(countValue)} / 64 retained cells` : data.support != null ? `${percent(data.support)} retained support` : 'Support not reported';
}
function compatibilityNote(data) {
  const compatibility = data.compatibility;
  if (!compatibility) return '<aside class="compatibility-note"><strong>Provisional new-image matches</strong><p>This result does not include an archived-versus-new numerical compatibility check. Threshold memberships may differ from archived profiles.</p></aside>';
  const probe = compatibility.probe || [], findings = [];
  if (Number.isFinite(probe.profile_relative_l2_error)) findings.push(`${(probe.profile_relative_l2_error * 100).toFixed(2)}% relative L2 profile difference`);
  if (Number.isFinite(probe.pair_membership_differences) && Number.isFinite(probe.pair_candidates)) findings.push(`${count(probe.pair_membership_differences)} of ${count(probe.pair_candidates)} pair-threshold memberships changed`);
  if (probe.support_changed_cells === 0 && Number.isFinite(probe.archive_retained_cells)) findings.push(`retained cells unchanged (${count(probe.archive_retained_cells)} / 64)`);
  else if (Number.isFinite(probe.support_changed_cells)) findings.push(`${count(probe.support_changed_cells)} retained-cell memberships changed`);
  return `<aside class="compatibility-note"><strong>Provisional new-image matches</strong><p>${findings.length ? `${count(probe.photographs || 1)} known-original check${probe.photographs === 1 ? '' : 's'}: ${esc(findings.join('; '))}.` : esc(compatibility.summary || 'A measured numerical difference remains between archived and new-image profiles.')}</p><p>${esc(compatibility.limitation || 'This check does not establish numerical equivalence for other photographs. Threshold crossings can change pattern membership.')}</p><p>Archived photograph memberships are unchanged.</p></aside>`;
}
function renderImage(data, uploaded = false) {
  const container = $('image-context'), image = data.image || data;
  const profile = (data.profile || []).slice(0, 6), patterns = data.patterns || [];
  const id = uploaded ? null : image.global_index;
  const preview = uploaded ? (data.preview_url || state.uploadPreview) : null;
  container.hidden = false;
  container.innerHTML = `<div class="context-heading"><h2>${uploaded ? 'New photograph' : `Image ${esc(id)}`}</h2><button type="button" data-action="clear-image">Close ×</button></div>${uploaded && preview ? `<img class="context-image" src="${esc(preview)}" alt="Submitted photograph">` : `<div class="query-photo"><button type="button" class="query-photo-button" aria-label="Photograph ${esc(id)}"><span class="photo-placeholder busy">Resolving original photograph…</span></button><span class="identity-note"></span></div>`}<p class="image-meta">${uploaded ? 'One new view · local frozen-model encoding' : `${esc(image.source)} · original view ${esc(id)}`}<br>${esc(supportDescription(data))}${image.e != null ? ` · LV95 ${Number(image.e).toFixed(1)}, ${Number(image.n).toFixed(1)}` : ''}</p>${uploaded && profile.length ? compatibilityNote(data) : ''}${!uploaded && image.e != null ? '<button type="button" class="context-link" data-action="focus-query">Zoom to this photographed location ↗</button>' : ''}${profile.length ? `<p class="eyebrow">Leading measured directions</p>${profile.map(p => `<div class="profile-line"><span>${esc((p.terms || []).slice(0, 3).join(' · ') || `Direction ${p.axis_number}`)}</span><span>D${p.axis_number} ${esc(p.pole)}<br>${decimal(p.score)}</span></div>`).join('')}<p class="small-note">Ordered by magnitude relative to the registered tail threshold. Words are measured associations; they are not semantic labels.</p>` : '<p class="context-message">No supported profile is available.</p>'}<p class="small-note">${profile.length ? (uploaded ? `${count(data.pattern_count ?? patterns.length)} provisional joint-pattern matches in this new photograph.` : `${count(data.pattern_count ?? patterns.length)} measured joint patterns active in this photograph.`) : 'Pattern membership was not calculated.'}</p>${patterns.length ? `<div class="matched-patterns"></div><p class="small-note">All matches are pageable, ordered by national membership. The most prevalent active pattern is mapped initially; choose another to see its observed national members.</p>` : '<p class="small-note">No joint inventory pattern is active; this does not imply an absence of useful visual information.</p>'}${uploaded ? '<button type="button" class="context-link" data-action="export-upload">Export query evidence JSON ↓</button><p class="context-message">The model projects this photograph into the frozen representation. A relationship is not evidence that an unseen place is geographically represented or that a landscape interpretation is validated.</p>' : `<a class="context-link" href="/index.html#image=${encodeURIComponent(id)}">Full image profile and evidence ↗</a> · <a class="context-link" href="/api/export/image/${encodeURIComponent(id)}">Export JSON</a>`}<div id="relationship-section"><p class="small-note busy">Finding relationships in the existing reference bank…</p></div>`;
  if (!uploaded) installPhoto(container.querySelector('.query-photo-button'), container.querySelector('.identity-note'), id, true, 'context');
  state.matchOffset = 0; renderMatchedPatterns(); updateMatchedSelection();
}
function renderMatchedPatterns() {
  const container = $('image-context').querySelector('.matched-patterns'); if (!container) return;
  const rows = state.image?.patterns || [], offset = state.matchOffset;
  container.innerHTML = rows.slice(offset,offset+6).map(row => `<button type="button" data-pattern="${esc(row.id)}"><strong>${esc(row.id)}</strong><span>${esc(patternLabel(row))}</span></button>`).join('');
  let pager = $('matched-pattern-pager');
  if (!pager) { pager = document.createElement('div'); pager.id = 'matched-pattern-pager'; pager.className = 'matched-pattern-pager'; container.after(pager); }
  pager.innerHTML = `<button type="button" data-action="matches-prev" ${offset===0?'disabled':''}>←</button><span>${count(offset+1)}–${count(Math.min(offset+6,rows.length))} of ${count(rows.length)}</span><button type="button" data-action="matches-next" ${offset+6>=rows.length?'disabled':''}>→</button>`;
  updateMatchedSelection();
}
function exportUpload() {
  if (!state.image || !state.uploadId) return;
  const value = {id:state.uploadId,result:state.image};
  const url = URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));
  const link = document.createElement('a'); link.href=url; link.download=`landscape-index-query-${state.uploadId}.json`; link.click();
  setTimeout(()=>URL.revokeObjectURL(url),5000);
}
async function openImage(id, options = {}) {
  if (typeof resetGeography === 'function') resetGeography();
  if (!/^\d+$/.test(String(id))) { toast('Enter a non-negative original image ID.'); return; }
  const ticket = ++state.imageTicket; ++state.uploadToken; clearTimeout(state.uploadTimer);
  prunePhotoQueue(); state.neighborObserver?.disconnect(); state.relations = null; state.image = null; state.uploadId = null;
  $('image-context').hidden = false; $('image-context').innerHTML = `<p class="busy small-note">Opening original image ${esc(id)}…</p>`;
  $('upload-status').hidden = true; text('existing-image', ''); $('existing-image').value = String(id);
  try {
    const data = await api(`/api/image/${encodeURIComponent(id)}`);
    if (ticket !== state.imageTicket) return;
    state.image = data; state.imageId = Number(id); renderImage(data); if (typeof loadGeography === 'function') loadGeography('image', id); draw();
    const selectedPattern = data.patterns?.find(row => row.id === options.initialPattern) || data.patterns?.[0];
    if (selectedPattern) await selectPattern(selectedPattern.id, {record:selectedPattern,hash:false,national:options.national !== false});
    else { state.pattern = null; $('pattern-context').hidden = true; text('map-title','Explore the observed landscape.'); text('map-subtitle','This photograph has no active joint inventory pattern. Coverage remains visible.'); scheduleMap(0); }
    if (ticket !== state.imageTicket) return;
    setHash({image:String(id), ...(state.pattern ? {pattern:state.pattern.id} : {})});
    if (!options.initial) $('image-context').scrollIntoView({behavior:'smooth',block:'nearest'});
    try {
      const relations = await api(`/api/relationships/${encodeURIComponent(id)}`);
      if (ticket !== state.imageTicket) return;
      if (typeof geographicInquiryActive !== 'function' || !geographicInquiryActive()) { state.relations = relations; state.relationTab = 'joint'; renderRelationships(); draw(); if (state.data) updateLegend(); }
    } catch (error) { if (ticket === state.imageTicket && (typeof geographicInquiryActive !== 'function' || !geographicInquiryActive())) renderRelationships({status:'unavailable',reason:error.message}); }
  } catch (error) {
    if (ticket !== state.imageTicket) return;
    $('image-context').innerHTML = `<div class="context-heading"><h2>Image unavailable</h2><button type="button" data-action="clear-image">Close ×</button></div><p class="context-message">${esc(error.message)}</p>`;
  }
}
function renderRelationships(value = state.relations) {
  state.neighborObserver?.disconnect(); prunePhotoQueue('relations');
  const element = $('relationship-section'); if (!element) return;
  if (value?.status !== 'available') {
    element.innerHTML = `<p class="context-message">Reference-bank relationships unavailable. ${esc(value?.reason || 'No compatible reference response was supplied.')}</p>`; return;
  }
  const names = {joint:'Joint profile',content:'Content',configuration:'Configuration'};
  element.innerHTML = `<div class="relationship-heading"><h3>Reference-bank neighbours</h3><button type="button" data-action="fit-neighbours">Map these ↗</button></div><div class="relationship-tabs" role="tablist" aria-label="Relationship distance">${Object.entries(names).map(([key, name]) => `<button type="button" id="relation-tab-${key}" role="tab" aria-selected="${state.relationTab === key}" aria-controls="relationship-results" tabindex="${state.relationTab === key ? '0' : '-1'}" data-relation-tab="${key}">${name}</button>`).join('')}</div><p class="small-note">Exact distances within ${count(value.geographic_scope?.reference_captures ?? value.provenance?.reference_captures ?? 262144)} ${value.geographic_scope?.bbox ? 'regional' : 'national'} reference captures. Each neighbour averages supported views; the query is one photograph. These are representation neighbours, not all-corpus nearest photographs.</p><div id="relationship-results" role="tabpanel" aria-labelledby="relation-tab-${state.relationTab}"></div><p class="small-note">${esc(value.distance || '')}</p>`;
  renderNeighborCards();
  if (typeof renderGeographicRelationshipScope === 'function') renderGeographicRelationshipScope();
}
function renderNeighborCards() {
  const element = $('relationship-results'); if (!element) return;
  const rows = state.relations?.neighbors?.[state.relationTab] || [], key = `${state.relationTab}_distance`;
  element.innerHTML = `<p class="small-note">${rows.length} neighbours, ordered by ${esc(state.relationTab)} distance. Numbered amber markers locate these reference captures.</p><div class="neighbor-grid">${rows.map((row, i) => `<figure class="photo-card"><button type="button" data-neighbor-photo="${esc(row.global_index)}" aria-label="Open neighbour ${i + 1}, image ${esc(row.global_index)}"><span class="photo-placeholder"><span class="symbol">${i + 1}</span>Reference capture</span></button><figcaption><span class="photo-id">${i + 1} · IMAGE ${esc(row.global_index ?? 'unavailable')}</span>${esc(row.source)} · ${count(row.supported_views)} views<br>Mean support ${percent(row.support)} · distance ${decimal(row[key])}<span class="identity-note"></span></figcaption></figure>`).join('')}</div>`;
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) if (entry.isIntersecting) {
      const button = entry.target; observer.unobserve(button);
      installPhoto(button, button.closest('figure').querySelector('.identity-note'), !/^\d+$/.test(button.dataset.neighborPhoto) ? null : button.dataset.neighborPhoto, false, 'relations');
    }
  }, {root:window.innerWidth > 760 ? $('evidence-panel') : null,rootMargin:'80px'});
  for (const button of element.querySelectorAll('[data-neighbor-photo]')) observer.observe(button);
  state.neighborObserver?.disconnect(); state.neighborObserver = observer;
}
function fitNeighbors() {
  const rows = state.relations?.neighbors?.[state.relationTab] || []; if (!rows.length) return;
  const es = rows.map(r => r.e), ns = rows.map(r => r.n);
  state.camera.e = (Math.min(...es) + Math.max(...es)) / 2; state.camera.n = (Math.min(...ns) + Math.max(...ns)) / 2;
  state.camera.width = Math.max(3000, (Math.max(...es) - Math.min(...es)) * 1.4, (Math.max(...ns) - Math.min(...ns)) * state.w / state.h * 1.4);
  clampCamera(); clearSelection(false); if (typeof preserveGeographicInquiry === 'function') { preserveGeographicInquiry(); if (geographicInquiryActive()) loadPhotos(); } draw(); scheduleMap(0);
}
function uploadStatus(message, error = false) {
  $('upload-status').hidden = false; $('upload-status').classList.toggle('error', error); text('upload-status',message);
}
async function upload(file) {
  if (!file) return;
  if (!['image/jpeg','image/png','image/webp'].includes(file.type)) { uploadStatus('Choose a JPEG, PNG or WebP photograph.', true); return; }
  if (file.size > 24 * 1024 ** 2) { uploadStatus('Choose a photograph smaller than 24 MiB.', true); return; }
  if (typeof resetGeography === 'function') resetGeography();
  const token = ++state.uploadToken; ++state.imageTicket; clearTimeout(state.uploadTimer); prunePhotoQueue(); state.neighborObserver?.disconnect();
  state.image = null; state.imageId = null; state.relations = null; state.uploadId = null;
  if (state.uploadPreview) URL.revokeObjectURL(state.uploadPreview);
  state.uploadPreview = URL.createObjectURL(file);
  $('image-context').hidden = false;
  $('image-context').innerHTML = `<div class="context-heading"><h2>New photograph</h2><button type="button" data-action="clear-image">Close ×</button></div><img class="context-image" src="${esc(state.uploadPreview)}" alt="Photograph submitted for local processing"><p class="small-note">Encoding only this photograph with the frozen national model. The corpus is not retrained or re-encoded.</p>`;
  uploadStatus('Submitting photograph to the local service…'); draw();
  try {
    const response = await api('/api/uploads',{method:'POST',headers:{'Content-Type':file.type},body:file});
    if (token !== state.uploadToken) return;
    state.uploadRetries = 0; state.uploadId = response.id; setHash({upload:response.id}); handleUpload(response,token);
  } catch (error) { if (token === state.uploadToken) uploadStatus(error.message,true); }
}
function handleUpload(response, token) {
  if (token !== state.uploadToken) return;
  if (response.status === 'complete') {
    const result = response.result;
    if (!result) { uploadStatus('Processing completed without a readable result.',true); return; }
    state.image = result; state.relations = result.relationships || null; state.relationTab = 'joint';
    renderImage(result,true); renderRelationships(); if (typeof loadGeography === 'function') loadGeography('upload', response.id || state.uploadId); uploadStatus('Local encoding complete. New-image pattern matches are provisional; the measured compatibility check is shown below.');
    const preferred = new URLSearchParams(location.hash.slice(1)).get('pattern');
    const selectedPattern = result.patterns?.find(row => row.id === preferred) || result.patterns?.[0];
    if (selectedPattern) selectPattern(selectedPattern.id,{record:selectedPattern,hash:false});
    else clearPattern();
    setHash({upload:response.id || state.uploadId, ...(state.pattern ? {pattern:state.pattern.id} : {})}); draw(); if (state.data) updateLegend(); return;
  }
  if (['unsupported','failed','interrupted'].includes(response.status)) {
    if (response.result) { state.image=response.result; renderImage(response.result,true); renderRelationships({status:'unavailable',reason:'No supported query profile was produced.'}); }
    uploadStatus(response.message || response.reason || `Photograph processing ${response.status}.`,true); return;
  }
  if (!['queued','processing'].includes(response.status)) { uploadStatus(`Unrecognized processing state: ${response.status || 'missing'}.`,true); return; }
  uploadStatus(response.message || (response.status === 'queued' ? 'Queued for serialized local CPU processing…' : 'Encoding the photograph on the local CPU…'));
  state.uploadTimer = setTimeout(() => pollUpload(state.uploadId,token),2000);
}
async function pollUpload(id, token) {
  if (token !== state.uploadToken) return;
  try { const response=await api(`/api/uploads/${encodeURIComponent(id)}`); state.uploadRetries = 0; handleUpload(response,token); }
  catch(error) {
    if (token !== state.uploadToken) return;
    state.uploadRetries++;
    if (error.status === 404 || error.status === 400 || state.uploadRetries >= 6) { uploadStatus(`Cannot read processing status. ${error.message} Reopen this page to retry the saved job.`,true); return; }
    uploadStatus(`Cannot read processing status. ${error.message} Retrying in five seconds.`,true);
    state.uploadTimer = setTimeout(() => pollUpload(id,token),5000);
  }
}

function canvasPoint(event) { const rect=canvas.getBoundingClientRect(); return [event.clientX-rect.left,event.clientY-rect.top]; }
canvas.addEventListener('pointerdown',event => {
  if (event.button !== 0 && event.pointerType === 'mouse') return;
  canvas.setPointerCapture(event.pointerId); const point=canvasPoint(event); state.touch.set(event.pointerId,point);
  state.drag={id:event.pointerId,x:point[0],y:point[1],start:point,e:state.camera.e,n:state.camera.n,moved:false}; canvas.classList.add('dragging'); $('map-tooltip').hidden=true;
  if (state.touch.size === 2) { const values=[...state.touch.values()]; state.pinch={distance:Math.hypot(values[1][0]-values[0][0],values[1][1]-values[0][1]),width:state.camera.width}; }
});
canvas.addEventListener('pointermove',event => {
  const point=canvasPoint(event);
  if (state.touch.has(event.pointerId)) state.touch.set(event.pointerId,point);
  if (state.pinch && state.touch.size === 2) {
    const values=[...state.touch.values()], distance=Math.hypot(values[1][0]-values[0][0],values[1][1]-values[0][1]);
    if (distance > 0) { state.camera.width=state.pinch.width*state.pinch.distance/distance; clampCamera(); if(state.drag)state.drag.moved=true; draw(); scheduleMap(300); } return;
  }
  if (state.drag?.id === event.pointerId) {
    const dx=point[0]-state.drag.x,dy=point[1]-state.drag.y;
    if (Math.hypot(point[0]-state.drag.start[0],point[1]-state.drag.start[1])>4) state.drag.moved=true;
    if (state.drag.moved) { const m=state.camera.width/state.w; state.camera.e=state.drag.e-dx*m; state.camera.n=state.drag.n+dy*m;clampCamera();draw();scheduleMap(300); } return;
  }
  hoverAt(...point);
});
function endPointer(event) {
  const point=canvasPoint(event), clicked=state.drag?.id===event.pointerId&&!state.drag.moved&&!state.pinch;
  state.touch.delete(event.pointerId); state.pinch=null; state.drag=null;canvas.classList.remove('dragging');
  if (clicked && event.type!=='pointercancel') inspectAt(...point); else scheduleMap(100);
}
canvas.addEventListener('pointerup',endPointer);canvas.addEventListener('pointercancel',endPointer);
canvas.addEventListener('pointerleave',()=>{state.hover=null;$('map-tooltip').hidden=true;if(!state.drag)draw();});
canvas.addEventListener('wheel',event=>{event.preventDefault();zoom(Math.exp(Math.max(-180,Math.min(180,event.deltaY))*.003),...canvasPoint(event));},{passive:false});
canvas.addEventListener('dblclick',event=>{event.preventDefault();zoom(.5,...canvasPoint(event));});
canvas.addEventListener('keydown',event=>{
  if(['+','=','-','ArrowUp','ArrowDown','ArrowLeft','ArrowRight','Enter','Home'].includes(event.key))event.preventDefault();
  const move=state.camera.width*.15;
  if(event.key==='+'||event.key==='=')return zoom(.5);if(event.key==='-')return zoom(2);if(event.key==='Home')return nationalView();if(event.key==='Enter')return inspectAt(state.w/2,state.h/2);
  if(event.key==='ArrowUp')state.camera.n+=move;if(event.key==='ArrowDown')state.camera.n-=move;if(event.key==='ArrowLeft')state.camera.e-=move;if(event.key==='ArrowRight')state.camera.e+=move;
  if(event.key.startsWith('Arrow')){clampCamera();draw();scheduleMap(180);}
});
$('zoom-in').addEventListener('click',()=>zoom(.5));$('zoom-out').addEventListener('click',()=>zoom(2));$('national-view').addEventListener('click',()=>nationalView());
$('aerial-layer').addEventListener('change',()=>{draw();if($('aerial-layer').checked)loadAerial(bounds());});
$('observations-layer').addEventListener('change',draw);$('observations-opacity').addEventListener('input',draw);$('retry-map').addEventListener('click',loadMap);
$('use-viewport').addEventListener('click',()=>clearSelection());$('clear-pattern').addEventListener('click',clearPattern);
$('photo-previous').addEventListener('click',()=>{state.photoOffset=Math.max(0,state.photoOffset-12);loadPhotos();});
$('photo-next').addEventListener('click',()=>{state.photoOffset+=12;loadPhotos();});
$('map-photo-grid').addEventListener('click',event=>{const button=event.target.closest('[data-photo-id]');if(button)openImage(button.dataset.photoId);});
$('explore-pattern-search').addEventListener('input',()=>{clearTimeout(state.searchTimer);state.searchTimer=setTimeout(searchPatterns,250);});
$('explore-pattern-search').addEventListener('focus',()=>{if(!$('pattern-results').innerHTML)searchPatterns();else $('pattern-results').hidden=false;});
$('explore-pattern-search').addEventListener('keydown',event=>{if(event.key==='Escape')$('pattern-results').hidden=true;});
$('pattern-results').addEventListener('click',event=>{const button=event.target.closest('[data-pattern]');if(button)selectPattern(button.dataset.pattern);});
$('existing-form').addEventListener('submit',event=>{event.preventDefault();openImage($('existing-image').value.trim());});
$('image-context').addEventListener('click',event=>{
  const button=event.target.closest('button');if(!button)return;
  if(button.dataset.action==='clear-image')return clearImage();if(button.dataset.action==='fit-neighbours')return fitNeighbors();
  if(button.dataset.action==='export-upload')return exportUpload();
  if(button.dataset.action==='focus-query'&&state.image?.image){const row=state.image.image;state.camera={e:row.e,n:row.n,width:1200};clearSelection(false);draw();scheduleMap(0);return;}
  if(button.dataset.action==='matches-prev'){state.matchOffset=Math.max(0,state.matchOffset-6);return renderMatchedPatterns();}
  if(button.dataset.action==='matches-next'){state.matchOffset+=6;return renderMatchedPatterns();}
  if(button.dataset.pattern)return selectPattern(button.dataset.pattern);
  if(button.dataset.neighborPhoto && /^\d+$/.test(button.dataset.neighborPhoto))return openImage(button.dataset.neighborPhoto);
  if(button.dataset.relationTab){state.relationTab=button.dataset.relationTab;renderRelationships();draw();}
});
$('image-context').addEventListener('keydown',event=>{
  const tab=event.target.closest('[data-relation-tab]');if(!tab||!['ArrowLeft','ArrowRight','Home','End'].includes(event.key))return;
  event.preventDefault();const keys=['joint','content','configuration'];let index=keys.indexOf(state.relationTab);
  if(event.key==='ArrowLeft')index=(index+2)%3;if(event.key==='ArrowRight')index=(index+1)%3;if(event.key==='Home')index=0;if(event.key==='End')index=2;
  state.relationTab=keys[index];renderRelationships();$(`relation-tab-${keys[index]}`).focus();draw();
});
$('upload-file').addEventListener('change',event=>upload(event.target.files?.[0]));
for(const name of ['dragenter','dragover'])$('upload-zone').addEventListener(name,event=>{event.preventDefault();$('upload-zone').classList.add('drag-over');});
for(const name of ['dragleave','drop'])$('upload-zone').addEventListener(name,event=>{event.preventDefault();$('upload-zone').classList.remove('drag-over');});
$('upload-zone').addEventListener('drop',event=>upload(event.dataTransfer.files?.[0]));
new ResizeObserver(resize).observe(canvas.parentElement);
async function boot() {
  try {state.summary=await api('/api/summary');} catch(error){toast(`Summary unavailable. ${error.message}`);}
  const hash=new URLSearchParams(location.hash.slice(1));
  if(hash.has('image'))openImage(hash.get('image'),{initial:true,initialPattern:hash.get('pattern')});
  else if(hash.has('upload')) {state.uploadId=hash.get('upload');pollUpload(state.uploadId,++state.uploadToken);}
  else if(hash.has('pattern'))selectPattern(hash.get('pattern'),{hash:false});
}
boot();
