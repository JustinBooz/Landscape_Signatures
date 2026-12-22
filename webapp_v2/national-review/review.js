/* Local photographic review. No external scripts, analytics, or model fitting. */
'use strict';

(() => {
  const $ = id => document.getElementById(id);
  const state = {
    info: null, mode: 'panel', result: null, searchController: null, epoch: 0,
    photos: new Map(), photoTargets: new Map(), photoPending: new Set(), photoQueue: [], photoBusy: false,
    notes: {}, observer: null, history: [], storageAvailable: true,
  };
  const NOTE_KEY = 'landscape-signatures-national-review-v1';
  const intFormat = new Intl.NumberFormat('en-CH');
  const nearDefaults = { source: 'all', view: 'same', min_km: '0', near_fraction: '0.01' };
  const el = (tag, className, content) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (content !== undefined && content !== null) node.textContent = String(content);
    return node;
  };
  const str = value => value === null || value === undefined ? 'Not available' : String(value);
  const finite = value => value !== null && value !== undefined && Number.isFinite(Number(value));
  const count = value => finite(value) ? intFormat.format(Number(value)) : '—';
  const pct = value => finite(value) ? `${(Number(value) * 100).toFixed(1)}%` : 'Not available';
  const num = value => {
    if (!finite(value)) return '—';
    const v = Number(value);
    return v !== 0 && (Math.abs(v) < 0.0001 || Math.abs(v) >= 10000) ? v.toExponential(3) : v.toFixed(4);
  };
  const pretty = value => JSON.stringify(value, null, 2);
  const sourceName = capture => capture.source || (state.info?.sources || []).find(source => String(source.code) === String(capture.source_code))?.name || `Source ${str(capture.source_code)}`;

  async function api(url, options = {}) {
    const response = await fetch(url, { ...options, headers: { Accept: 'application/json' } });
    let data;
    try { data = await response.json(); } catch (_) { throw new Error(`The local service returned an unreadable response (${response.status}).`); }
    if (!response.ok) {
      const detail = data.error || data.detail || data.message;
      throw new Error(typeof detail === 'string' ? detail : `The local service could not complete this request (${response.status}).`);
    }
    return data;
  }

  function status(message, loading = false) {
    $('status').textContent = message;
    $('status').classList.toggle('loading', loading);
  }

  function showError(message) {
    $('error').replaceChildren(el('p', '', message));
    $('error').hidden = false;
  }

  function setMode(mode, preserveCapture = true) {
    state.mode = mode;
    const panel = mode === 'panel';
    if (!panel && preserveCapture && !$('capture-id').value) $('capture-id').value = $('panel-query').value;
    $('mode-panel').classList.toggle('active', panel);
    $('mode-explore').classList.toggle('active', !panel);
    $('mode-panel').setAttribute('aria-pressed', String(panel));
    $('mode-explore').setAttribute('aria-pressed', String(!panel));
    $('panel-label').hidden = !panel;
    $('capture-label').hidden = panel;
    $('capture-id').required = !panel;
    for (const id of ['source-filter', 'view-filter', 'min-km', 'near-fraction']) $(id).disabled = panel;
    if (panel) {
      $('source-filter').value = nearDefaults.source;
      $('view-filter').value = nearDefaults.view;
      $('min-km').value = nearDefaults.min_km;
      $('near-fraction').value = nearDefaults.near_fraction;
    }
    $('mode-explanation').textContent = panel
      ? 'A fixed review panel with locked primary search settings. All comparisons and unavailable photographs remain in the record.'
      : 'Explore freely and record your choices. Diagnostic restrictions are explicit; discoveries need separate evaluation beyond the examples that inspired them.';
    updatePanelDescription();
  }

  function updatePanelDescription() {
    const panel = state.info?.panel;
    if (!panel) return;
    $('panel-description').textContent = state.mode === 'panel'
      ? `${panel.queries?.length || 0} fixed queries · ${panel.id || 'Registered panel'} · no silent exclusions`
      : 'Exploratory searches are recorded in result and review-note exports.';
  }

  function currentParameters() {
    return {
      capture_id: state.mode === 'panel' ? $('panel-query').value : $('capture-id').value.trim(),
      source: $('source-filter').value,
      view: $('view-filter').value,
      min_km: $('min-km').value,
      near_fraction: $('near-fraction').value,
    };
  }

  async function runSearch() {
    const parameters = currentParameters();
    if (!/^\d+$/.test(parameters.capture_id)) {
      showError('Enter a numeric national capture ID, or choose one of the registered panel queries.');
      $('capture-id').focus();
      return;
    }
    state.searchController?.abort();
    const controller = new AbortController();
    state.searchController = controller;
    const mode = state.mode;
    $('error').hidden = true;
    $('search-button').disabled = true;
    $('export-results').disabled = true;
    status(`Comparing capture ${parameters.capture_id} with the fixed reference bank…`, true);
    try {
      const data = await api(`/api/search?${new URLSearchParams(parameters)}`, { signal: controller.signal });
      if (controller !== state.searchController) return;
      if (!data.query || !Array.isArray(data.lanes)) throw new Error('The local service returned an incomplete comparison. No previous result has been replaced.');
      data.review_context = { mode, panel_id: mode === 'panel' ? state.info.panel.id : null, requested_parameters: parameters };
      state.result = data;
      state.history.push({ at: new Date().toISOString(), query_key: data.query_key, ...data.review_context });
      renderResult(data);
      $('export-results').disabled = false;
      status(`${mode === 'panel' ? 'Registered panel' : 'Exploratory'} comparison ready. Photographs load as their cards enter view.`);
      const next = new URL(location.href);
      next.searchParams.set('capture_id', parameters.capture_id);
      next.searchParams.set('mode', mode);
      history.replaceState(null, '', next);
    } catch (error) {
      if (error.name === 'AbortError') return;
      showError(error.message);
      status('Comparison unavailable. Your saved review notes have been preserved.');
      $('export-results').disabled = !state.result;
    } finally {
      if (controller === state.searchController) $('search-button').disabled = false;
    }
  }

  function metaTokens(capture) {
    const tokens = [sourceName(capture), `${count(capture.supported_views)} supported view${Number(capture.supported_views) === 1 ? '' : 's'}`];
    tokens.push(`${pct(capture.support_fraction)} retained support`);
    return tokens;
  }

  function captureHeading(capture, query = false) {
    const head = el('div', 'card-head');
    const title = el('h3', 'capture-title');
    title.append(el('span', '', query ? 'Query' : 'Capture'), document.createTextNode(str(capture.capture_id)));
    head.append(title, el('span', 'capture-id', !finite(capture.group_id) || Number(capture.group_id) < 0 ? 'Acquisition group unknown' : `Group ${capture.group_id}`));
    const meta = el('div', 'capture-meta');
    metaTokens(capture).forEach(token => meta.append(el('span', '', token)));
    return [head, meta];
  }

  function photoShell(capture) {
    const wrapper = el('div', 'photo-wrapper');
    const stage = el('div', 'photo-stage');
    const placeholder = el('div', 'photo-placeholder');
    placeholder.append(el('span', 'photo-icon', '▧'), el('strong', '', 'Photograph pending'), document.createTextNode('Loads when this comparison enters view.'));
    stage.append(placeholder);
    wrapper.append(stage);
    const toolbar = el('div', 'photo-toolbar', 'Original capture photographs');
    wrapper.append(toolbar);
    const strip = el('div', 'support-strip', 'Photograph support metadata pending.');
    wrapper.append(strip);
    const target = { capture, wrapper, stage, toolbar, strip, epoch: state.epoch };
    const key = String(capture.capture_id);
    if (!state.photoTargets.has(key)) state.photoTargets.set(key, []);
    state.photoTargets.get(key).push(target);
    wrapper.dataset.captureId = key;
    if (state.photos.has(key)) renderPhoto(target, state.photos.get(key));
    else if (state.observer) state.observer.observe(wrapper);
    else queuePhoto(key);
    return wrapper;
  }

  function distanceTable(capture) {
    const table = el('table', 'distance-table');
    table.setAttribute('aria-label', 'Raw coordinate distances and reference-bank ranks');
    const head = el('thead');
    const row = el('tr');
    ['Coordinate block', 'Distance', 'Rank'].forEach(label => row.append(el('th', '', label)));
    head.append(row);
    const body = el('tbody');
    for (const [key, label] of [['full', 'Full profile'], ['content', 'Content'], ['configuration', 'Configuration']]) {
      const item = el('tr');
      item.append(el('td', '', label), el('td', '', num(capture.distances?.[key])), el('td', '', rankLabel(capture.ranks?.[key])));
      body.append(item);
    }
    table.append(head, body);
    return table;
  }

  function rankLabel(rank) {
    if (rank && typeof rank === 'object') return finite(rank.rank) ? count(rank.rank) : (finite(rank.percentile) ? `${num(rank.percentile)} pct` : '—');
    return finite(rank) ? count(rank) : '—';
  }

  function reviewNote(capture, lane) {
    const query = state.result;
    const resultKey = query.query_key || JSON.stringify(query.parameters || query.review_context.requested_parameters);
    const key = `${resultKey}|${capture.capture_id}|${lane}`;
    const existing = state.notes[key];
    const details = el('details', `review-section${existing ? ' has-note' : ''}`);
    const summary = el('summary', '', 'Add a review observation');
    const categoryId = `note-category-${lane}-${capture.capture_id}`;
    const noteId = `note-text-${lane}-${capture.capture_id}`;
    const label = el('label', '', 'How does this comparison bear on the pattern?');
    label.htmlFor = categoryId;
    const select = el('select');
    select.id = categoryId;
    for (const [value, title] of [['', 'No assessment yet'], ['supporting', 'Supporting example'], ['counterexample', 'Counterexample'], ['capture_effect', 'Possible capture / source effect'], ['unclear', 'Unclear']]) {
      const option = el('option', '', title);
      option.value = value;
      select.append(option);
    }
    select.value = existing?.assessment || '';
    const noteLabel = el('label', '', 'What visible relationship repeats or fails?');
    noteLabel.htmlFor = noteId;
    const text = el('textarea');
    text.id = noteId;
    text.rows = 3;
    text.placeholder = 'Describe photograph content, arrangement or a confound…';
    text.value = existing?.text || '';
    const saveStatus = el('span', 'note-save-status', existing ? 'Saved in this browser.' : 'Your observation stays in this browser; export it to keep a copy.');
    function save() {
      if (!select.value && !text.value.trim()) delete state.notes[key];
      else state.notes[key] = {
        query_key: resultKey, query_capture_id: query.query.capture_id, match_capture_id: capture.capture_id,
        lane, assessment: select.value || 'unassessed', text: text.value, updated_at: new Date().toISOString(),
        mode: query.review_context.mode, panel_id: query.review_context.panel_id,
        parameters: query.parameters || query.review_context.requested_parameters,
        match_evidence: { source: sourceName(capture), source_code: capture.source_code, support_fraction: capture.support_fraction,
          supported_views: capture.supported_views, distances: capture.distances, ranks: capture.ranks, geographic_km: capture.geographic_km },
        provenance: query.provenance,
      };
      details.classList.toggle('has-note', Boolean(state.notes[key]));
      try { localStorage.setItem(NOTE_KEY, JSON.stringify(state.notes)); saveStatus.textContent = 'Saved in this browser.'; }
      catch (_) { state.storageAvailable = false; saveStatus.textContent = 'Browser storage unavailable. Export notes before closing this page.'; }
      updateNoteCount();
    }
    select.addEventListener('change', save);
    text.addEventListener('input', save);
    details.append(summary, label, select, noteLabel, text, saveStatus);
    return details;
  }

  function matchCard(capture, lane) {
    const card = el('article', 'match-card');
    card.append(...captureHeading(capture), photoShell(capture), distanceTable(capture), reviewNote(capture, lane));
    const action = el('div', 'card-action');
    const button = el('button', 'text-button', 'Explore from this capture ↗');
    button.type = 'button';
    button.addEventListener('click', () => {
      setMode('explore', false);
      $('capture-id').value = str(capture.capture_id);
      runSearch();
      $('search-title').scrollIntoView({ behavior: 'auto', block: 'start' });
    });
    const geographic = finite(capture.geographic_km) ? `${Number(capture.geographic_km).toFixed(1)} km from query` : 'Geographic separation unavailable';
    action.append(button, el('span', 'geo-distance', geographic));
    card.append(action);
    const parts = el('button', 'parts-button', 'Explain image-part contributions ↗');
    parts.type = 'button';
    const queryId = state.result.query.capture_id;
    parts.addEventListener('click', () => showParts(queryId, capture.capture_id));
    card.append(parts);
    return card;
  }

  function renderResult(data) {
    state.epoch += 1;
    state.observer?.disconnect();
    state.photoTargets.clear();
    state.photoQueue = [];
    state.photoPending.clear();
    $('results').hidden = false;
    $('empty-state').hidden = true;
    $('query-card').replaceChildren(...captureHeading(data.query, true), photoShell(data.query));
    queuePhoto(String(data.query.capture_id));
    $('query-title').textContent = `Capture ${data.query.capture_id}`;
    const d = data.diagnostics || {};
    const stats = [
      [count(d.reference_count ?? state.info.reference_count), 'Reference captures'],
      [count(d.eligible_count), 'Eligible after stated controls'],
      [pct(d.same_source_rate), 'Same source · up to 32 nearest profiles'],
    ];
    $('diagnostic-stats').replaceChildren(...stats.map(([value, label]) => {
      const node = el('div');
      node.append(el('span', 'stat-value', value), el('span', 'stat-label', label));
      return node;
    }));
    const p = data.parameters || data.review_context.requested_parameters;
    $('parameter-summary').textContent = `${data.review_context.mode === 'panel' ? 'Registered primary comparison' : 'Exploratory diagnostic comparison'} · Source: ${p.source || 'all'} · View format: ${p.view || 'same'} · Minimum distance: ${p.min_km || 0} km · Contrast near-set: ${pct(p.near_fraction ?? d.near_fraction)}`;
    $('run-timing').textContent = `${finite(d.seconds) ? `${Number(d.seconds).toFixed(2)} s` : 'Timing unavailable'}${d.cache_hit ? ' · cached result' : ''}`;
    renderDiagnostics(d);
    renderLocator(data);
    $('lanes').replaceChildren();
    $('lane-navigation').replaceChildren();
    for (const [index, lane] of data.lanes.entries()) {
      const id = `comparison-${index}`;
      const section = el('section', 'lane');
      section.id = id;
      section.setAttribute('aria-labelledby', `${id}-title`);
      const heading = el('div', 'lane-heading');
      const text = el('div');
      const title = el('h2', '', lane.title);
      title.id = `${id}-title`;
      text.append(title, el('p', '', lane.description));
      heading.append(text, el('span', 'lane-count', `${lane.matches.length} comparisons`));
      section.append(heading);
      if (lane.matches.length) {
        const cards = el('div', 'card-grid');
        lane.matches.forEach(capture => cards.append(matchCard(capture, lane.id)));
        section.append(cards);
      } else section.append(el('p', 'no-matches', 'No reference captures meet this comparison’s stated criteria. The empty group is retained in the result.'));
      $('lanes').append(section);
      const nav = el('a', '', lane.title);
      nav.href = `#${id}`;
      $('lane-navigation').append(nav);
    }
    $('result-provenance').textContent = pretty({ query_key: data.query_key, review_context: data.review_context, parameters: data.parameters, provenance: data.provenance });
  }

  function renderDiagnostics(d) {
    const holder = $('diagnostic-details');
    holder.replaceChildren();
    if (d.statistics_scope) holder.append(el('p', '', d.statistics_scope));
    holder.append(el('h3', '', 'Source mix of nearest full-profile references'));
    if (d.source_mix && typeof d.source_mix === 'object') {
      const list = el('ul', 'mix-list');
      Object.entries(d.source_mix).forEach(([source, total]) => list.append(el('li', '', `${source}: ${count(total)}`)));
      holder.append(list);
    } else holder.append(el('p', '', 'Source mix unavailable.'));
    holder.append(el('h3', '', 'Retained support'));
    holder.append(el('p', '', `Query: ${pct(d.support?.query)} · Nearest-reference mean: ${pct(d.support?.match_mean)} · ${count(d.excluded_count)} bank captures excluded by the stated controls.`));
    const k = d.k_sensitivity;
    holder.append(el('h3', '', 'Neighbour-count sensitivity'));
    if (Array.isArray(k?.by_k)) {
      holder.append(el('p', '', `Maximum H20 change relative to 32 neighbours: ${num(k.h20_max_change)}. ${k.scope || ''}`));
      holder.append(diagnosticTable(['Neighbours', 'Available', 'H20', 'Same source', 'Mean support', 'Known groups'], k.by_k.map(row => [count(row.k), count(row.available), num(row.h20), pct(row.same_source_rate), pct(row.mean_support), count(row.known_group_count)])));
    } else holder.append(el('p', '', 'Neighbour-count sensitivity unavailable.'));
    holder.append(el('h3', '', 'Contrast near-set sensitivity'));
    if (Array.isArray(d.near_sensitivity)) {
      holder.append(el('p', '', 'Overlap is the fraction of returned contrast examples retained when the near-set changes.'));
      holder.append(diagnosticTable(['Near-set', 'Pool', 'Content-near overlap', 'Configuration-near overlap'], d.near_sensitivity.map(row => [pct(row.near_fraction), count(row.pool_count), pct(row.content_contrast_overlap), pct(row.configuration_contrast_overlap)])));
    } else holder.append(el('p', '', 'Contrast sensitivity unavailable.'));
    holder.append(el('p', '', 'H20 describes the geographic dispersion of visual neighbours at 20 km; it is not a probability of visual equivalence. Reference-bank agreement does not measure exact full-corpus neighbour recall.'));
  }

  function diagnosticTable(headers, rows) {
    const wrapper = el('div', 'diagnostic-table-scroll');
    const table = el('table', 'diagnostic-table');
    const head = el('thead');
    const header = el('tr');
    headers.forEach(title => header.append(el('th', '', title)));
    head.append(header);
    const body = el('tbody');
    for (const values of rows) {
      const row = el('tr');
      values.forEach(value => row.append(el('td', '', value)));
      body.append(row);
    }
    table.append(head, body);
    wrapper.append(table);
    return wrapper;
  }

  function renderLocator(data) {
    const container = $('locator');
    container.replaceChildren();
    const unique = new Map();
    for (const lane of data.lanes) for (const capture of lane.matches) if (finite(capture.e) && finite(capture.n)) unique.set(String(capture.capture_id), capture);
    const points = [...unique.values()];
    if (finite(data.query.e) && finite(data.query.n)) points.push(data.query);
    if (!points.length) { container.append(el('p', 'small-note', 'Coordinates unavailable for the locator.')); return; }
    const es = points.map(point => Number(point.e));
    const ns = points.map(point => Number(point.n));
    const minE = Math.min(...es), maxE = Math.max(...es), minN = Math.min(...ns), maxN = Math.max(...ns);
    const spreadE = Math.max(1000, maxE - minE), spreadN = Math.max(1000, maxN - minN);
    const scale = Math.min(280 / spreadE, 90 / spreadN);
    const project = point => [160 + (Number(point.e) - (minE + maxE) / 2) * scale, 62 - (Number(point.n) - (minN + maxN) / 2) * scale];
    const nsSvg = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(nsSvg, 'svg');
    svg.setAttribute('viewBox', '0 0 320 125');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Relative locations of query and returned reference captures in Swiss LV95 coordinates. Equal axis scale; no geographic basemap.');
    for (const [x1, y1, x2, y2] of [[15, 62, 305, 62], [160, 15, 160, 110]]) {
      const line = document.createElementNS(nsSvg, 'line');
      Object.entries({ x1, y1, x2, y2, stroke: '#d7ddce', 'stroke-width': 1 }).forEach(([key, value]) => line.setAttribute(key, value));
      svg.append(line);
    }
    for (const point of points) {
      const query = String(point.capture_id) === String(data.query.capture_id);
      const [cx, cy] = project(point);
      const circle = document.createElementNS(nsSvg, 'circle');
      Object.entries({ cx, cy, r: query ? 4 : 2.5, fill: query ? '#935332' : '#6d8b62', 'fill-opacity': query ? 1 : 0.7, stroke: '#f5f4ee', 'stroke-width': query ? 1 : 0.4 }).forEach(([key, value]) => circle.setAttribute(key, value));
      const title = document.createElementNS(nsSvg, 'title');
      title.textContent = `${query ? 'Query' : 'Capture'} ${point.capture_id} · E ${Number(point.e).toFixed(0)}, N ${Number(point.n).toFixed(0)}`;
      circle.append(title);
      svg.append(circle);
    }
    const label = document.createElementNS(nsSvg, 'text');
    label.setAttribute('x', '15'); label.setAttribute('y', '119'); label.setAttribute('fill', '#76816e'); label.setAttribute('font-size', '8');
    label.textContent = `LV95 / EPSG:2056 · east → · north ↑ · extent ${(spreadE / 1000).toFixed(1)} × ${(spreadN / 1000).toFixed(1)} km`;
    svg.append(label);
    const legend = el('div', 'locator-legend');
    for (const [type, title] of [['query', 'Query capture'], ['', 'Returned references']]) {
      const text = el('span'); text.append(el('i', `legend-dot ${type}`), document.createTextNode(title)); legend.append(text);
    }
    legend.append(el('span', '', 'Relative locator · no basemap'));
    container.append(svg, legend);
  }

  function queuePhoto(key) {
    if (state.photos.has(key) || state.photoPending.has(key)) return;
    state.photoPending.add(key);
    state.photoQueue.push(key);
    pumpPhotos();
  }

  async function pumpPhotos() {
    if (state.photoBusy || !state.photoQueue.length) return;
    state.photoBusy = true;
    const ids = state.photoQueue.splice(0, 4);
    for (const id of ids) for (const target of state.photoTargets.get(id) || []) {
      photoMissing(target.stage, 'Loading canonical photographs', 'Resolving the local image archive. The coordinate comparison is already complete; this may take a minute.');
      target.toolbar.textContent = 'Local archive lookup in progress…';
    }
    try {
      const data = await api(`/api/photos?ids=${encodeURIComponent(ids.join(','))}`);
      const records = new Map((data.photos || []).map(photo => [String(photo.capture_id), photo]));
      for (const id of ids) {
        const record = records.get(id) || { capture_id: id, status: 'unavailable', views: [], message: 'No photograph record was returned.' };
        state.photos.set(id, record);
        for (const target of state.photoTargets.get(id) || []) if (target.epoch === state.epoch) renderPhoto(target, record);
      }
    } catch (error) {
      for (const id of ids) {
        const record = { capture_id: id, status: 'error', views: [], message: error.message };
        for (const target of state.photoTargets.get(id) || []) if (target.epoch === state.epoch) renderPhoto(target, record);
      }
    } finally {
      ids.forEach(id => state.photoPending.delete(id));
      state.photoBusy = false;
      if (state.photoQueue.length) pumpPhotos();
    }
  }

  function safePhotoUrl(url) {
    if (!url) return null;
    try {
      const parsed = new URL(url, location.href);
      return ['http:', 'https:'].includes(parsed.protocol) ? parsed.href : null;
    } catch (_) { return null; }
  }

  function renderPhoto(target, record, selected = 0) {
    const views = Array.isArray(record.views) ? record.views : [];
    const view = views[selected];
    const url = safePhotoUrl(view?.url);
    target.stage.replaceChildren();
    target.toolbar.replaceChildren();
    target.strip.replaceChildren();
    if (url) {
      const image = el('img');
      image.alt = `Capture ${target.capture.capture_id}, view ${selected + 1}. Review visible content directly.`;
      image.decoding = 'async';
      image.loading = 'lazy';
      image.src = url;
      image.addEventListener('error', () => photoMissing(target.stage, 'Photograph could not be loaded', 'The comparison and support metadata remain in the record.'));
      target.stage.append(image);
      const open = el('a', 'photo-open', 'Open photograph ↗');
      open.href = url; open.target = '_blank'; open.rel = 'noopener noreferrer';
      target.toolbar.append(open);
    } else {
      photoMissing(target.stage, record.status === 'error' ? 'Photograph service unavailable' : 'Photograph unavailable', record.message || view?.status || 'This example remains in the comparison. Missing media is not an exclusion.');
      target.toolbar.append(el('span', '', `Photo status: ${str(view?.status || record.status || 'unavailable')}`));
      const retry = el('button', 'photo-retry', 'Retry photograph lookup');
      retry.type = 'button';
      retry.addEventListener('click', () => {
        const key = String(target.capture.capture_id);
        state.photos.delete(key);
        queuePhoto(key);
      });
      target.stage.firstChild.append(retry);
    }
    if (views.length) {
      const navigation = el('div', 'photo-nav');
      if (views.length > 1) {
        const back = el('button', '', '‹');
        back.type = 'button'; back.disabled = selected === 0; back.setAttribute('aria-label', `Previous view of capture ${target.capture.capture_id}`);
        back.addEventListener('click', () => renderPhoto(target, record, selected - 1));
        navigation.append(back);
      }
      navigation.append(el('span', '', `${selected + 1} / ${views.length} available views`));
      if (views.length > 1) {
        const next = el('button', '', '›');
        next.type = 'button'; next.disabled = selected === views.length - 1; next.setAttribute('aria-label', `Next view of capture ${target.capture.capture_id}`);
        next.addEventListener('click', () => renderPhoto(target, record, selected + 1));
        navigation.append(next);
      }
      target.toolbar.append(navigation);
    }
    const mask = supportMask(view?.usable_bits_hex);
    if (mask) target.strip.append(mask);
    const text = el('div');
    text.append(el('strong', '', mask ? `${finite(view.n_usable) ? `${count(view.n_usable)} / 64 cells · ` : ''}model-crop support` : 'Model-crop support unavailable'));
    text.append(el('div', '', mask ? 'Retained cells, not feature contribution.' : `${pct(target.capture.support_fraction)} capture support · no contribution map shown.`));
    if (record.missing_views?.length) text.append(el('div', 'missing-view-note', `${record.missing_views.length} canonical view${record.missing_views.length === 1 ? '' : 's'} unavailable locally; no substitute used.`));
    if (view?.global_index !== undefined) text.append(el('div', '', `View row ${view.global_index}`));
    target.strip.append(text);
  }

  function photoMissing(stage, title, detail) {
    const placeholder = el('div', 'photo-placeholder');
    placeholder.append(el('span', 'photo-icon', '▧'), el('strong', '', title), document.createTextNode(detail));
    stage.replaceChildren(placeholder);
  }

  function supportMask(hex) {
    if (typeof hex !== 'string' || !/^(0x)?[0-9a-f]+$/i.test(hex)) return null;
    let bits;
    try { bits = BigInt(/^0x/i.test(hex) ? hex : `0x${hex}`); } catch (_) { return null; }
    const grid = el('div', 'support-mask');
    grid.setAttribute('role', 'img');
    grid.setAttribute('aria-label', 'Eight by eight retained-cell support mask for the model crop. Green cells are supported. Not a contribution map.');
    for (let cell = 0; cell < 64; cell += 1) grid.append(el('i', bits & (1n << BigInt(cell)) ? 'supported' : ''));
    return grid;
  }

  function updateNoteCount() { $('note-count').textContent = `(${Object.keys(state.notes).length})`; }

  let partsRequest = 0;

  async function showParts(queryId, matchId) {
    const request = ++partsRequest;
    const dialog = $('parts-dialog');
    $('parts-title').textContent = `Capture ${queryId} / ${matchId}`;
    $('parts-body').replaceChildren(el('p', 'parts-loading', 'Reading the selected captures’ saved atom codes and reconstructing this pair’s direction. No model is being fitted.'));
    if (!dialog.open) dialog.showModal();
    try {
      const data = await api(`/api/parts?${new URLSearchParams({ query_id: queryId, match_id: matchId })}`);
      if (request !== partsRequest || !dialog.open) return;
      renderParts(data);
    } catch (error) {
      if (request !== partsRequest || !dialog.open) return;
      const failure = el('div', 'error-panel');
      failure.append(el('p', '', `Image-part evidence is unavailable. ${error.message}`));
      $('parts-body').replaceChildren(failure, el('p', 'small-note', 'The photographic comparisons and your review notes remain available.'));
    }
  }

  function renderParts(data) {
    const body = $('parts-body');
    body.replaceChildren();
    body.append(el('p', 'parts-explanation', 'These model-crop cells contribute to the separation of this query and match along their shared comparison direction. Green is positive; rust is negative. The same color scale applies to both captures and every view. This is a decomposition of saved model coordinates, not an occlusion experiment or a photograph overlay.'));
    if (data.meaning) body.append(el('p', 'small-note', typeof data.meaning === 'string' ? data.meaning : pretty(data.meaning)));
    const captures = data.captures || [];
    const values = captures.flatMap(capture => (capture.views || []).flatMap(view => (view.cell_values || []).filter(finite).map(Number)));
    const maxAbs = Math.max(1e-12, ...values.map(Math.abs));
    const scale = el('div', 'parts-scale');
    scale.append(el('span', '', `−${num(maxAbs)}`), el('span', 'parts-scale-gradient'), el('span', '', `+${num(maxAbs)}`), el('span', '', 'Hatched cells: unsupported'));
    body.append(scale);
    const hover = el('p', 'parts-hover-value', 'Hover a cell for its signed contribution. Numeric grids are available below each view.');
    body.append(hover);
    const pair = el('div', 'parts-pair');
    for (const capture of captures) {
      const column = el('section', 'parts-capture');
      column.append(el('h3', '', `${capture.role === 'query' ? 'Query' : 'Match'} · ${capture.capture_id}`));
      column.append(el('p', '', `Archived projection ${num(capture.archived_projection)} · reconstructed ${num(capture.reconstructed_projection)}`));
      column.append(el('p', '', `Absolute reconstruction error ${num(capture.projection_error)} · recorded quantization bound ${num(capture.quantization_error_bound)}`));
      const views = el('div', 'parts-views');
      for (const view of capture.views || []) {
        const figure = el('figure', 'parts-view');
        const photo = state.photos.get(String(capture.capture_id))?.views?.find(candidate => String(candidate.global_index) === String(view.global_index));
        const url = safePhotoUrl(photo?.url);
        if (url) {
          const image = el('img', 'parts-caption-image');
          image.src = url;
          image.alt = `Canonical photograph for view row ${view.global_index}; the grid below is model-crop coordinates, not an overlay.`;
          image.loading = 'lazy';
          figure.append(image);
        }
        const grid = el('div', 'parts-grid');
        grid.setAttribute('role', 'img');
        grid.setAttribute('aria-label', `Eight by eight signed cell contributions for ${capture.role} view ${view.global_index}; the complete numeric matrix is available below.`);
        const numbers = [];
        for (let cell = 0; cell < 64; cell += 1) {
          const value = view.cell_values?.[cell];
          const square = el('i', finite(value) ? '' : 'masked');
          const caption = `${capture.role} view ${view.global_index} · row ${Math.floor(cell / 8) + 1}, column ${cell % 8 + 1} · ${finite(value) ? num(value) : 'unsupported'}`;
          if (finite(value)) square.style.backgroundColor = contributionColor(Number(value) / maxAbs);
          square.title = caption;
          square.addEventListener('mouseenter', () => { hover.textContent = caption; });
          grid.append(square);
          numbers.push(finite(value) ? Number(value).toFixed(5).padStart(9) : '   masked');
        }
        figure.append(grid, el('figcaption', '', `View row ${view.global_index} · ${count(view.n_usable)} supported cells · capture weight ${num(view.capture_weight)}`));
        const numeric = el('details');
        numeric.append(el('summary', '', 'Signed values in row order'));
        const rows = Array.from({ length: 8 }, (_, row) => numbers.slice(row * 8, row * 8 + 8).join(' '));
        numeric.append(el('pre', '', rows.join('\n')));
        figure.append(numeric);
        views.append(figure);
      }
      column.append(views);
      pair.append(column);
    }
    body.append(pair);
    const evidence = el('div', 'parts-evidence');
    evidence.append(el('h3', '', 'Reconstruction check'));
    evidence.append(el('p', '', `Full-profile pair distance: ${num(data.distance)} · shared centering offset: ${num(data.offset)}.`));
    evidence.append(el('p', '', 'The view-weighted cell contributions and centering offset reconstruct each capture’s projection along the query-minus-match direction. Rounding of archived per-view scores and capture averages accounts for the reported storage-error bound.'));
    const queryProjection = captures.find(capture => capture.role === 'query')?.reconstructed_projection;
    const matchProjection = captures.find(capture => capture.role === 'match')?.reconstructed_projection;
    if (finite(queryProjection) && finite(matchProjection) && finite(data.distance)) {
      const reconstructedSeparation = Number(queryProjection) - Number(matchProjection);
      evidence.append(el('p', '', `Reconstructed projected separation: ${num(reconstructedSeparation)} · difference from archived pair distance: ${num(Math.abs(reconstructedSeparation - Number(data.distance)))}.`));
    }
    evidence.append(el('p', '', `${finite(data.seconds) ? `Computed in ${Number(data.seconds).toFixed(2)} s.` : ''}${data.cache_hit ? ' Loaded from the evidence cache.' : ''}`));
    body.append(evidence);
    const button = el('button', 'text-button parts-export', 'Export this pair’s contribution evidence ↓');
    button.type = 'button';
    button.addEventListener('click', () => download(`national-parts-${data.query_id}-${data.match_id}.json`, data));
    body.append(button);
    const provenance = el('details');
    provenance.append(el('summary', '', 'Numerical validation and provenance'), el('pre', '', pretty({ direction: data.direction, validation: data.validation, provenance: data.provenance })));
    body.append(provenance);
  }

  function contributionColor(value) {
    const base = [243, 243, 232];
    const destination = value >= 0 ? [46, 97, 67] : [153, 80, 49];
    const t = Math.min(1, Math.max(0, Math.abs(value)));
    return `rgb(${base.map((component, index) => Math.round(component + (destination[index] - component) * t)).join(',')})`;
  }

  let exportFilename = 'national-review.json';

  function download(name, payload) {
    exportFilename = name;
    $('export-filename').textContent = name;
    $('export-json').value = pretty(payload);
    $('export-status').textContent = 'The complete export is ready below. Choose a method to save it.';
    const dialog = $('export-dialog');
    if (!dialog.open) dialog.showModal();
    $('export-copy').focus();
  }

  function selectExportJson() {
    const text = $('export-json');
    text.focus();
    text.select();
    text.setSelectionRange(0, text.value.length);
  }

  async function copyExportJson() {
    try {
      if (!navigator.clipboard?.writeText) throw new Error('Clipboard API unavailable');
      await navigator.clipboard.writeText($('export-json').value);
      $('export-status').textContent = 'Complete JSON copied to the clipboard. Paste it into a text file to save your record.';
    } catch (_) {
      selectExportJson();
      $('export-status').textContent = 'Clipboard access is unavailable in this browser. The complete JSON is selected; press Ctrl+C (Command+C on Mac), then paste it into a text file.';
    }
  }

  function downloadExportJson() {
    const blob = new Blob([$('export-json').value], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = el('a'); link.href = url; link.download = exportFilename;
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    $('export-status').textContent = 'Download requested. If no file appears in this browser, use Copy JSON or Select all text to save the same complete record.';
  }

  function methodsOpen(open) {
    $('methods').hidden = !open;
    $('methods-toggle').setAttribute('aria-expanded', String(open));
    if (open) $('methods').scrollIntoView({ block: 'nearest' });
  }

  async function start() {
    try { state.notes = JSON.parse(localStorage.getItem(NOTE_KEY) || '{}'); if (!state.notes || Array.isArray(state.notes) || typeof state.notes !== 'object') state.notes = {}; }
    catch (_) { state.notes = {}; state.storageAvailable = false; }
    updateNoteCount();
    if ('IntersectionObserver' in window) state.observer = new IntersectionObserver(entries => {
      for (const entry of entries) if (entry.isIntersecting) { queuePhoto(entry.target.dataset.captureId); state.observer.unobserve(entry.target); }
    }, { rootMargin: '220px' });
    $('methods-toggle').addEventListener('click', () => methodsOpen($('methods').hidden));
    $('methods-close').addEventListener('click', () => { methodsOpen(false); $('methods-toggle').focus(); });
    $('parts-close').addEventListener('click', () => { partsRequest += 1; $('parts-dialog').close(); });
    $('export-close').addEventListener('click', () => $('export-dialog').close());
    $('export-copy').addEventListener('click', copyExportJson);
    $('export-download').addEventListener('click', downloadExportJson);
    $('export-select').addEventListener('click', () => {
      selectExportJson();
      $('export-status').textContent = 'Complete JSON selected. Press Ctrl+C (Command+C on Mac) to copy it, then paste it into a text file.';
    });
    $('mode-panel').addEventListener('click', () => setMode('panel'));
    $('mode-explore').addEventListener('click', () => setMode('explore'));
    $('search-form').addEventListener('submit', event => { event.preventDefault(); runSearch(); });
    $('panel-query').addEventListener('change', updatePanelDescription);
    $('export-results').addEventListener('click', () => {
      if (state.result) download(`national-review-capture-${state.result.query.capture_id}.json`, { schema: 'national-photo-review-result-v1', exported_at: new Date().toISOString(), model: state.info.model, result: state.result });
    });
    $('export-notes').addEventListener('click', () => download(`national-review-notes-${new Date().toISOString().slice(0, 10)}.json`, {
      schema: 'national-photo-review-notes-v1', exported_at: new Date().toISOString(), model: state.info?.model,
      release_provenance: state.info?.provenance, panel: state.info?.panel, note_count: Object.keys(state.notes).length,
      notes: Object.values(state.notes), session_search_history: state.history,
      interpretation: 'Human-entered observations. No review assessment has been generated by the instrument.',
    }));
    try {
      state.info = await api('/api/info');
      const info = state.info;
      $('method-bank').textContent = count(info.reference_count);
      $('release-provenance').textContent = pretty({ model: info.model, provenance: info.provenance, panel: info.panel, local_tests: info.local_tests, control: info.control });
      if (info.control) $('control-description').textContent = `Masked-cell error: ${num(info.control.masked_cell_error)}; position-shuffled control: ${num(info.control.shuffled_error)}. This is a model-wide reconstruction comparison, not a test or an intervention on any individual card.`;
      const queries = info.panel?.queries || [];
      $('panel-query').replaceChildren(...queries.map((query, index) => {
        const option = el('option', '', `${String(index + 1).padStart(2, '0')} · ${query.capture_id} · ${sourceName(query)} · ${query.role || 'panel query'}`);
        option.value = str(query.capture_id);
        return option;
      }));
      $('panel-query').disabled = queries.length === 0;
      $('search-button').disabled = false;
      const savedQuery = new URL(location.href).searchParams;
      const id = savedQuery.get('capture_id');
      const requestedMode = savedQuery.get('mode');
      if (id && /^\d+$/.test(id) && requestedMode === 'panel' && queries.some(query => String(query.capture_id) === id)) {
        $('panel-query').value = id; setMode('panel');
      } else if (id && /^\d+$/.test(id)) {
        setMode('explore', false); $('capture-id').value = id;
      } else setMode(queries.length ? 'panel' : 'explore');
      $('empty-state').hidden = false;
      status('Reference instrument ready. Choose a registered query, or explore a capture ID.');
      if (id) runSearch();
    } catch (error) {
      showError(`Could not open the local reference instrument. ${error.message}`);
      status('Start the local review service and reload this page.');
    }
  }

  start();
})();
