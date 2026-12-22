'use strict';

// This layer displays the original Swiss-conditional prediction throughout an
// inquiry. Selecting an area changes the evidence search, never its probability.
const geographicInquiry = {
  revision: 0, query: null, prediction: null, selection: null,
  predictionAbort: null, relationshipAbort: null, relationshipRevision: 0,
  visible: true, installed: false, nationalRelations: null, relationStatus: '',
  observationsBeforeAutomatic: null, interactionRevision: 0,
  pendingInquiry: null,
};

function geographicQueryKey(kind, id) { return `${kind}:${String(id)}`; }
function geographicQueryCurrent(query) {
  return geographicInquiry.query?.key === query.key
    && (query.kind === 'upload' ? String(state.uploadId) === query.id : String(state.imageId) === query.id)
    && !!state.image;
}
function geographicInquiryActive() { return !!geographicInquiry.selection; }
function geographicPatternOptions(options = {}) {
  return geographicInquiryActive() ? {...options, national: false} : options;
}
function setGeographicObservations(checked) {
  const layer = $('observations-layer');
  if (geographicInquiry.observationsBeforeAutomatic == null) {
    geographicInquiry.observationsBeforeAutomatic = layer.checked;
  }
  layer.checked = checked;
}
function restoreGeographicObservations(forget = true) {
  if (geographicInquiry.observationsBeforeAutomatic != null) {
    $('observations-layer').checked = geographicInquiry.observationsBeforeAutomatic;
  }
  if (forget) geographicInquiry.observationsBeforeAutomatic = null;
}
function validGeographicBox(box) {
  return Array.isArray(box) && box.length === 4 && box.every(Number.isFinite)
    && box.every(value => Math.abs(value) < 10000000)
    && box[2] > box[0] && box[3] > box[1]
    && box[2] - box[0] <= 2000000 && box[3] - box[1] <= 2000000;
}
function geographicHashInquiry(query) {
  const params = new URLSearchParams(location.hash.slice(1));
  if (params.get(query.kind) !== query.id || !params.has('inquiry')) return null;
  const raw = params.get('inquiry'), values = raw.split(',');
  if (values.length !== 4 || values.some(value => !value.trim())) return null;
  const box = values.map(Number);
  return validGeographicBox(box) ? {raw, box} : null;
}
function addGeographicInquiryToHash(params) {
  const query = geographicInquiry.query;
  if (!query || params.get(query.kind) !== query.id) return;
  const saved = geographicInquiry.selection
    ? queryBox(geographicInquiry.selection.bbox)
    : geographicInquiry.pendingInquiry?.raw;
  if (saved != null) params.set('inquiry', saved);
}
function saveGeographicInquiryHash(selection) {
  const query = geographicInquiry.query;
  if (!query) return;
  const params = new URLSearchParams(location.hash.slice(1));
  params.set(query.kind, query.id);
  params.delete(query.kind === 'image' ? 'upload' : 'image');
  if (selection) params.set('inquiry', queryBox(selection.bbox));
  else params.delete('inquiry');
  history.replaceState(null, '', `${location.pathname}${location.search || ''}${params.size ? `#${params}` : ''}`);
}

function resetGeography() {
  const hadArea = !!geographicInquiry.selection;
  geographicInquiry.revision++;
  geographicInquiry.relationshipRevision++;
  geographicInquiry.predictionAbort?.abort();
  geographicInquiry.relationshipAbort?.abort();
  geographicInquiry.predictionAbort = null;
  geographicInquiry.relationshipAbort = null;
  geographicInquiry.query = null;
  geographicInquiry.prediction = null;
  geographicInquiry.selection = null;
  geographicInquiry.nationalRelations = null;
  geographicInquiry.relationStatus = '';
  geographicInquiry.pendingInquiry = null;
  restoreGeographicObservations();
  document.getElementById('geographic-prediction')?.remove();
  document.getElementById('geographic-map-key')?.remove();
  if (hadArea) clearSelection(false);
}

function installGeographicEvents() {
  if (geographicInquiry.installed) return;
  geographicInquiry.installed = true;
  const noteInteraction = () => { geographicInquiry.interactionRevision++; };
  for (const name of ['pointerdown', 'wheel', 'keydown', 'dblclick']) {
    canvas.addEventListener(name, noteInteraction, {passive: true});
  }
  for (const id of ['zoom-in', 'zoom-out', 'national-view']) $(id)?.addEventListener('click', noteInteraction);
  $('observations-layer').addEventListener('change', event => {
    noteInteraction();
    // An explicit checkbox choice supersedes the preference remembered before
    // the prediction temporarily hid the observation layer.
    if (geographicInquiry.observationsBeforeAutomatic != null) {
      geographicInquiry.observationsBeforeAutomatic = event.target.checked;
    }
  });
  $('image-context').addEventListener('click', event => {
    const button = event.target.closest('[data-geographic-action]');
    if (!button) return;
    const action = button.dataset.geographicAction;
    if (action === 'region') {
      const region = geographicInquiry.prediction?.regions?.find(row => String(row.id) === button.dataset.geographicRegion);
      if (region) selectGeographicArea({
        id: String(region.id), bbox: region.bbox.slice(), kind: 'prediction',
        label: region.label || `Suggested area ${geographicInquiry.prediction.regions.indexOf(region) + 1}`,
        mass: region.mass,
      });
    } else if (action === 'national') selectGeographicArea(null);
    else if (action === 'viewport') selectGeographicArea({
      id: 'viewport', bbox: bounds().slice(), kind: 'viewport', label: 'Chosen map area',
    }, {fit: false});
    else if (action === 'retry' && geographicInquiry.query) {
      const query = geographicInquiry.query;
      loadGeography(query.kind, query.id);
    }
  });
  $('image-context').addEventListener('change', event => {
    if (event.target.id !== 'geographic-layer') return;
    noteInteraction();
    geographicInquiry.visible = event.target.checked;
    if (geographicInquiry.visible) setGeographicObservations(false);
    else restoreGeographicObservations(false);
    const key = document.getElementById('geographic-map-key');
    if (key) key.hidden = !geographicInquiry.visible;
    draw();
  });
}

function geographicPanel() {
  let panel = document.getElementById('geographic-prediction');
  if (panel) return panel;
  const anchor = $('image-context')?.querySelector('.image-meta');
  if (!anchor) return null;
  panel = document.createElement('section');
  panel.id = 'geographic-prediction';
  panel.className = 'geographic-prediction';
  panel.setAttribute('aria-label', 'Geographic prediction and regional inquiry');
  anchor.after(panel);
  return panel;
}

async function loadGeography(kind, id) {
  if (!['image', 'upload'].includes(kind) || id == null) return;
  resetGeography();
  installGeographicEvents();
  const query = {kind, id: String(id), key: geographicQueryKey(kind, id)};
  geographicInquiry.query = query;
  const ticket = geographicInquiry.revision;
  const restoredInquiry = geographicHashInquiry(query);
  geographicInquiry.pendingInquiry = restoredInquiry;
  const selectionRevision = geographicInquiry.relationshipRevision;
  const interactionRevision = geographicInquiry.interactionRevision;
  const panel = geographicPanel();
  if (!panel) return;
  panel.innerHTML = '<p class="eyebrow">Location prediction</p><h3>Where could this photograph be?</h3><p class="small-note busy">Evaluating the trained geographic model…</p>';
  geographicInquiry.predictionAbort = new AbortController();
  try {
    const result = await api(`/api/geolocation/${kind}/${encodeURIComponent(query.id)}`, {signal: geographicInquiry.predictionAbort.signal});
    if (ticket !== geographicInquiry.revision || !geographicQueryCurrent(query)) return;
    geographicInquiry.prediction = result;
    if (result.status === 'available') {
      geographicInquiry.visible = interactionRevision === geographicInquiry.interactionRevision
        && selectionRevision === geographicInquiry.relationshipRevision;
      if (geographicInquiry.visible) setGeographicObservations(false);
    }
    renderGeography();
    draw();
    geographicInquiry.pendingInquiry = null;
    if (result.status === 'available' && restoredInquiry
      && selectionRevision === geographicInquiry.relationshipRevision
      && interactionRevision === geographicInquiry.interactionRevision
      && geographicHashInquiry(query)?.raw === restoredInquiry.raw) {
      const region = (result.regions || []).find(row => validGeographicBox(row.bbox)
        && row.bbox.every((value, index) => Math.abs(value - restoredInquiry.box[index]) <= .001));
      await selectGeographicArea(region ? {
        id: String(region.id), bbox: region.bbox.slice(), kind: 'prediction',
        label: region.label || 'Suggested area', mass: region.mass,
      } : {
        id: 'restored', bbox: restoredInquiry.box, kind: 'viewport', label: 'Restored inquiry area',
      });
    }
  } catch (error) {
    if (error.name === 'AbortError' || ticket !== geographicInquiry.revision || !geographicQueryCurrent(query)) return;
    geographicInquiry.pendingInquiry = null;
    geographicInquiry.prediction = {status: 'unavailable', reason: error.message};
    renderGeography();
  }
}

function geographicPercent(value, digits = 1) {
  return Number.isFinite(Number(value)) && value != null ? `${(Number(value) * 100).toFixed(digits)}%` : '—';
}
function geographicPlain(value) {
  if (typeof value === 'string') return value;
  if (Array.isArray(value)) return value.filter(item => typeof item === 'string').join(' ');
  return '';
}
function geographicCalibrationCopy(result) {
  const calibration = result.calibration || {};
  const copy = geographicPlain(calibration.scope);
  const observed = calibration.nominal_90_region_observed_coverage;
  // The endpoint owns the numerical evidence. The module never turns a region's
  // mass or a Monte Carlo precision estimate into a calibrated accuracy claim.
  return [
    copy,
    Number.isFinite(observed) ? `The nominal 90% region contained ${geographicPercent(observed, 2)} of historical held-out captures.` : '',
    geographicPlain(calibration.point_distance_accuracy),
    'Historical capture-level coverage does not establish accuracy for this uploaded or individual photograph.',
  ].filter(Boolean).join(' ');
}

function renderGeography() {
  const panel = geographicPanel(), result = geographicInquiry.prediction;
  if (!panel || !result) return;
  if (result.status !== 'available') {
    panel.innerHTML = `<p class="eyebrow">Location prediction</p><h3>Prediction unavailable</h3><p class="small-note">${esc(result.reason || result.message || 'A compatible geographic prediction was not returned.')}</p><button type="button" data-geographic-action="retry">Try again</button>`;
    return;
  }
  const regions = (result.regions || []).slice(0, 5);
  const selection = geographicInquiry.selection;
  const total = regions.reduce((sum, row) => sum + (Number.isFinite(row.mass) ? row.mass : 0), 0);
  const scope = geographicPlain(result.scope?.summary || result.scope?.note || result.scope);
  const calibration = geographicCalibrationCopy(result);
  const provenance = result.provenance || {};
  const model = provenance.model || provenance.model_id || provenance.engine || provenance.method;
  const sampling = result.sampling || {};
  const samples = sampling.draws;
  const provenanceNote = [
    typeof model === 'string' ? model : '',
    Number.isFinite(samples) ? `${count(samples)} density samples` : '',
    Number.isFinite(result.seconds) ? `${result.seconds.toFixed(2)} s geographic inference` : '',
  ].filter(Boolean).join(' · ');
  panel.innerHTML = `<p class="eyebrow">Location prediction</p><h3>Where could this photograph be?</h3>
    <p class="geographic-intro">The model assigns probability across Switzerland. Choose an area to examine its content and configuration relationships.</p>
    <p class="geographic-validation">${Number.isFinite(result.calibration?.nominal_90_region_observed_coverage) ? `Historical 90% regions covered ${geographicPercent(result.calibration.nominal_90_region_observed_coverage)} of held-out captures. ` : ''}Accuracy for new photographs has not yet been established.</p>
    <label class="geographic-layer-toggle"><input type="checkbox" id="geographic-layer" ${geographicInquiry.visible ? 'checked' : ''}> Show predicted geography <span class="geographic-swatch" aria-hidden="true"></span></label>
    <div class="geographic-regions">${regions.map((region, index) => {
      const chosen = selection?.kind === 'prediction' && selection.id === String(region.id);
      return `<button type="button" class="geographic-region" data-geographic-action="region" data-geographic-region="${esc(region.id)}" aria-pressed="${chosen}">
        <span class="geographic-rank">${index + 1}</span><span class="geographic-region-name">${esc(region.label || `Suggested area ${index + 1}`)}<small>${region.bbox?.length === 4 ? `${metric(region.bbox[2] - region.bbox[0])} inquiry tile` : 'Inquiry area'}</small></span>
        <span class="geographic-mass">${geographicPercent(region.mass)}<small>of Swiss probability</small></span></button>`;
    }).join('')}</div>
    <p class="small-note">These ${regions.length} areas contain ${geographicPercent(total)} of the Swiss-conditional prediction. Other areas retain the remaining probability. Tiles define where to look; they are not landscape classes.</p>
    ${regions.some(region => region.orientation?.qualification) ? '<p class="small-note">Place names orient the inquiry tiles. They do not identify a predicted town or municipal boundary.</p>' : ''}
    <div class="geographic-inquiry-controls"><button type="button" data-geographic-action="national" aria-pressed="${!selection}">Whole Switzerland</button><button type="button" data-geographic-action="viewport" aria-pressed="${selection?.kind === 'viewport'}">Use visible map</button></div>
    <p id="geographic-inquiry-scope" class="geographic-inquiry-scope" role="status"></p>
    <details class="geographic-evidence"><summary>Prediction evidence and limits</summary>
      <p>${esc(calibration)}</p>${scope ? `<p>${esc(scope)}</p>` : ''}
      <p>A selected area constrains the inquiry. It does not confirm the photograph’s location or increase the model’s original probability.</p>
      ${regions.some(row => Number.isFinite(row.mc_se)) ? `<p>Probability estimates use sampling. Area-level sampling standard errors: ${regions.map((row, index) => `${index + 1}: ${geographicPercent(row.mc_se, 3)}`).join(' · ')}. These measure numerical sampling precision, not location-prediction uncertainty.</p>` : ''}
      ${geographicPlain(result.raster?.qualification) ? `<p>${esc(result.raster.qualification)}</p>` : ''}
      ${provenanceNote ? `<p class="geographic-provenance">${esc(provenanceNote)}</p>` : ''}
    </details>`;
  renderGeographicInquiryScope();
  renderGeographicMapKey();
}

function geographicReferenceCount(value = state.relations) {
  const population = value?.geographic_scope?.reference_captures;
  return Number.isFinite(population) ? population : undefined;
}

function renderGeographicInquiryScope() {
  const element = document.getElementById('geographic-inquiry-scope');
  if (!element) return;
  const selection = geographicInquiry.selection, eligible = geographicReferenceCount();
  const label = selection ? `Inquiry: ${selection.label}.` : 'Inquiry: whole Switzerland.';
  const population = eligible != null
    ? ` ${count(eligible)} reference captures in this search.`
    : '';
  element.textContent = `${label}${population}${geographicInquiry.relationStatus ? ` ${geographicInquiry.relationStatus}` : ''}`;
}

function renderGeographicRelationshipScope() {
  // Call after the existing relationship renderer so the three distance tabs and
  // photograph cards retain their behavior.
  renderGeographicInquiryScope();
  const host = $('relationship-section');
  if (!host || !geographicInquiry.query || state.relations?.status !== 'available') return;
  let note = host.querySelector('.geographic-relationship-scope');
  if (!note) {
    note = document.createElement('p');
    note.className = 'small-note geographic-relationship-scope';
    const tabs = host.querySelector('.relationship-tabs');
    if (tabs) tabs.before(note); else host.prepend(note);
  }
  const selection = geographicInquiry.selection, eligible = geographicReferenceCount();
  note.textContent = selection
    ? `Search limited to ${selection.label}${eligible != null ? `: ${count(eligible)} eligible reference captures` : ''}. Geographic conditioning changes the comparison set, not the photo’s measured profile.`
    : `National comparison${eligible != null ? `: ${count(eligible)} reference captures` : ''}.`;
}

function preserveGeographicInquiry() {
  const selection = geographicInquiry.selection;
  if (!selection) return;
  state.selected = null;
  state.photoBox = selection.bbox.slice();
  state.photoOffset = 0;
  $('selected-evidence').hidden = true;
  $('use-viewport').hidden = false;
  text('photo-scope', selection.label);
}

async function selectGeographicArea(selection, options = {}) {
  const query = geographicInquiry.query;
  if (!query || !geographicQueryCurrent(query)) return;
  if (selection && !validGeographicBox(selection.bbox)) return;
  if (!geographicInquiry.selection && state.relations?.status === 'available') geographicInquiry.nationalRelations = state.relations;
  geographicInquiry.selection = selection;
  geographicInquiry.pendingInquiry = null;
  saveGeographicInquiryHash(selection);
  // Switch from predicted geography to observed visual evidence for the inquiry.
  // The prediction remains available via its toggle and is not recomputed.
  geographicInquiry.visible = false;
  setGeographicObservations(true);
  const request = ++geographicInquiry.relationshipRevision;
  geographicInquiry.relationshipAbort?.abort();
  geographicInquiry.relationshipAbort = new AbortController();
  geographicInquiry.relationStatus = 'Updating regional relationships…';
  clearSelection(false);
  if (selection) {
    if (options.fit !== false) {
      const box = selection.bbox;
      state.camera = {
        e: (box[0] + box[2]) / 2, n: (box[1] + box[3]) / 2,
        width: Math.max(40, (box[2] - box[0]) * 1.12, (box[3] - box[1]) * state.w / state.h * 1.12),
      };
      clampCamera();
    }
    preserveGeographicInquiry();
  } else nationalView(false);
  state.relations = null;
  state.neighborObserver?.disconnect();
  prunePhotoQueue('relations');
  const relationshipSection = $('relationship-section');
  if (relationshipSection) relationshipSection.innerHTML = '<p class="small-note busy">Finding relationships within the selected inquiry area…</p>';
  renderGeography();
  draw();
  scheduleMap(0);
  loadPhotos();
  try {
    const params = selection ? `?${new URLSearchParams({bbox: queryBox(selection.bbox)})}` : '';
    const result = !selection && geographicInquiry.nationalRelations
      ? geographicInquiry.nationalRelations
      : await api(`/api/relationships/${query.kind}/${encodeURIComponent(query.id)}${params}`, {signal: geographicInquiry.relationshipAbort.signal});
    if (request !== geographicInquiry.relationshipRevision || !geographicQueryCurrent(query)) return;
    state.relations = result;
    if (!selection && result.status === 'available') geographicInquiry.nationalRelations = result;
    geographicInquiry.relationStatus = result.status === 'available' ? '' : (result.reason || 'No relationships available in this area.');
    renderRelationships();
    renderGeographicRelationshipScope();
    draw();
    if (state.data) updateLegend();
  } catch (error) {
    if (error.name === 'AbortError' || request !== geographicInquiry.relationshipRevision || !geographicQueryCurrent(query)) return;
    geographicInquiry.relationStatus = `Relationships unavailable. ${error.message}`;
    state.relations = {status: 'unavailable', reason: error.message};
    renderRelationships();
    renderGeographicInquiryScope();
  }
}

function renderGeographicMapKey() {
  const result = geographicInquiry.prediction;
  if (result?.status !== 'available') return;
  let key = document.getElementById('geographic-map-key');
  if (!key) {
    key = document.createElement('div');
    key.id = 'geographic-map-key';
    key.className = 'geographic-map-key';
    canvas.parentElement.append(key);
  }
  const rows = result.raster?.items || [];
  let maxMass = 0;
  for (const row of rows) if (Number.isFinite(row.mass)) maxMass = Math.max(maxMass, row.mass);
  key.innerHTML = `<strong>Predicted geography</strong><span><i aria-hidden="true"></i> 0 → ${geographicPercent(maxMass, maxMass < .001 ? 3 : 2)} per ${metric(result.raster?.cell_m || 1000)} cell</span><small>Square-root colour scale · Swiss-conditional probability</small>`;
  key.hidden = !geographicInquiry.visible;
}

function updateGeographicPresentation() {
  const observationsVisible = $('observations-layer').checked;
  const predictionOnly = geographicInquiry.prediction?.status === 'available'
    && geographicInquiry.visible && !observationsVisible;
  const legend = document.querySelector('.map-legend');
  if (legend) legend.hidden = !observationsVisible;
  $('pattern-context').hidden = predictionOnly || !state.pattern;
  if (predictionOnly) {
    text('map-title', 'Predicted geography');
    text('map-subtitle', 'Conditional on a location in Switzerland. Purple shading shows model probability; several areas can remain plausible.');
  } else if (state.pattern) {
    text('map-title', `${state.pattern.id} · observed occurrences`);
    text('map-subtitle', 'Colour is the fraction of observed photographs that meet both measured tail conditions.');
  } else {
    text('map-title', 'Explore the observed landscape.');
    text('map-subtitle', 'Pan from the national view to individual photographed locations.');
  }
}

function drawGeography() {
  updateGeographicPresentation();
  const result = geographicInquiry.prediction;
  if (result?.status !== 'available') return;
  const selected = geographicInquiry.selection;
  ctx.save();
  if (geographicInquiry.visible) {
    const raster = result.raster || {}, cell = raster.cell_m || 1000;
    const rows = raster.items || [], view = bounds();
    let peak = 0;
    for (const row of rows) if (Number.isFinite(row.mass)) peak = Math.max(peak, row.mass);
    if (peak > 0) {
      const size = cell * state.w / state.camera.width;
      for (const row of rows) {
        if (!(row.mass > 0) || row.e + cell < view[0] || row.e > view[2] || row.n + cell < view[1] || row.n > view[3]) continue;
        const [x, y] = project(row.e, row.n + cell), strength = Math.sqrt(row.mass / peak);
        ctx.fillStyle = `rgba(100,49,151,${(.07 + .65 * strength).toFixed(3)})`;
        ctx.fillRect(x, y, Math.max(.7, size + .15), Math.max(.7, size + .15));
      }
    }
    for (const [index, region] of (result.regions || []).slice(0, 5).entries()) {
      if (!Array.isArray(region.bbox) || region.bbox.length !== 4) continue;
      const [x, y] = project(region.bbox[0], region.bbox[3]), [right, bottom] = project(region.bbox[2], region.bbox[1]);
      if (right < 0 || bottom < 0 || x > state.w || y > state.h) continue;
      const chosen = selected?.kind === 'prediction' && selected.id === String(region.id);
      ctx.strokeStyle = chosen ? '#5d2688' : '#7b55a1';
      ctx.lineWidth = chosen ? 2.5 : 1.3;
      ctx.setLineDash(chosen ? [] : [5, 4]);
      ctx.strokeRect(x, y, right - x, bottom - y);
      ctx.setLineDash([]);
      const tx = x + 10, ty = y + 10;
      ctx.fillStyle = '#683793'; ctx.beginPath(); ctx.arc(tx, ty, 9, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#fff'; ctx.font = '10px system-ui'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(String(index + 1), tx, ty);
    }
  }
  // An explicit regional constraint remains visible if the probability layer is
  // hidden. Its boundary is a search choice, not a probability contour.
  if (selected) {
    const [x, y] = project(selected.bbox[0], selected.bbox[3]), [right, bottom] = project(selected.bbox[2], selected.bbox[1]);
    ctx.strokeStyle = '#5d2688'; ctx.lineWidth = 2.5; ctx.setLineDash([]);
    ctx.strokeRect(x, y, right - x, bottom - y);
  }
  ctx.restore();
}
