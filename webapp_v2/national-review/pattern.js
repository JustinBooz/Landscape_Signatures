'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const make = (tag, cls, text) => { const n = document.createElement(tag); if (cls) n.className = cls; if (text !== undefined && text !== null) n.textContent = String(text); return n; };
  const finite = x => x !== null && x !== undefined && Number.isFinite(Number(x));
  const number = x => finite(x) ? Number(x).toLocaleString('en-CH', { maximumFractionDigits: 0 }) : '—';
  const value = x => finite(x) ? (Math.abs(Number(x)) > 0 && Math.abs(Number(x)) < .0001 ? Number(x).toExponential(3) : Number(x).toFixed(4)) : '—';
  const percent = x => finite(x) ? `${(Number(x) * 100).toFixed(1)}%` : '—';
  const pretty = x => JSON.stringify(x, null, 2);
  const letter = i => String.fromCharCode(65 + i);
  const STORAGE = 'landscape-signatures-pattern-records-v1';
  const state = { catalog: null, axes: new Map(), poles: [], filtered: [], featurePage: 0, conditions: [], suggestionOffset: 0, suggestionToken: 0, analysisToken: 0, result: null, records: {}, history: [], photos: new Map(), targets: new Map(), queue: [], pending: new Set(), photoBusy: false, epoch: 0, observer: null, partsToken: 0 };
  async function api(url, options = {}) {
    const response = await fetch(url, { ...options, headers: { Accept: 'application/json', ...(options.body ? { 'Content-Type': 'application/json' } : {}) } });
    let data; try { data = await response.json(); } catch (_) { throw new Error(`The local service returned an unreadable response (${response.status}).`); }
    if (!response.ok) throw new Error(typeof data.error === 'string' ? data.error : typeof data.detail === 'string' ? data.detail : `Request failed (${response.status}).`);
    return data;
  }
  function status(text, loading = false) { $('app-status').textContent = text; $('app-status').classList.toggle('loading', loading); }
  function error(text) { $('app-error').textContent = text; $('app-error').hidden = false; }
  function axisRecord(axis) { return state.axes.get(Number(axis)); }
  function terms(condition, limit = 5) { return (axisRecord(condition.axis)?.[condition.pole]?.terms || []).slice(0, limit).map(x => x.term).join(' · ') || 'No recorded phrases at this pole'; }
  function axisLabel(condition) { return `Direction ${Number(condition.axis) + 1} · ${condition.pole === 'high' ? 'high' : 'low'} pole`; }
  function selected(axis) { return state.conditions.some(c => c.axis === Number(axis)); }
  function featureText(condition) {
    const record = axisRecord(condition.axis), block = record?.[condition.pole];
    const box = make('div', 'feature-text'); box.append(make('p', 'feature-title', axisLabel(condition)), make('p', 'feature-terms', terms(condition)));
    if (record) box.append(make('p', 'feature-evidence', `Cross-half term support ${percent(block?.cross_half_top_terms_replicated)} · configuration loading ${percent(record.configuration_loading_fraction)}`));
    return box;
  }
  function filterFeatures() {
    const query = $('feature-search').value.trim().toLowerCase();
    const match = query.match(/^(?:(?:axis|direction)\s*)?(\d+)$/);
    state.filtered = state.poles.filter(p => !query || (match ? p.axis + 1 === Number(match[1]) : p.search.includes(query)));
    state.featurePage = 0; renderFeatures();
  }
  function renderFeatures() {
    const pageSize = 12, start = state.featurePage * pageSize;
    $('feature-count').textContent = `${number(state.filtered.length)} measured poles${$('feature-search').value.trim() ? ' matching this search' : ' across all released directions'}`;
    const target = $('feature-results'); target.replaceChildren();
    for (const pole of state.filtered.slice(start, start + pageSize)) {
      const row = make('div', 'feature-row'), button = make('button', 'feature-add', selected(pole.axis) ? 'Selected' : state.conditions.length ? 'Add +' : 'Start →');
      button.type = 'button'; button.disabled = selected(pole.axis) || state.conditions.length >= 4; button.addEventListener('click', () => addCondition(pole)); row.append(featureText(pole), button); target.append(row);
    }
    if (!state.filtered.length) target.append(make('p', 'pattern-empty', 'No measured phrase matches this text. Try another phrase or enter a direction number.'));
    $('feature-prev').disabled = state.featurePage === 0; $('feature-next').disabled = start + pageSize >= state.filtered.length;
    $('feature-page').textContent = state.filtered.length ? `${start + 1}–${Math.min(start + pageSize, state.filtered.length)}` : '';
  }
  function addCondition(condition) {
    if (state.conditions.length >= 4 || selected(condition.axis)) return;
    state.conditions.push({ axis: Number(condition.axis), pole: condition.pole }); renderBuilder();
    if (state.conditions.length === 1) { state.suggestionOffset = 0; loadSuggestions(); } else renderSuggestionButtons();
  }
  function renderBuilder() {
    const box = $('selected-conditions'); box.replaceChildren();
    if (!state.conditions.length) box.append(make('p', 'builder-empty', 'Choose a measured direction on the left. Then add another condition to investigate a recurring combination.'));
    state.conditions.forEach((condition, i) => {
      const chip = make('div', 'condition-chip'), copy = make('div', 'condition-copy'), remove = make('button', 'condition-remove', '×');
      copy.append(make('strong', '', axisLabel(condition)), make('p', '', terms(condition, 4))); remove.type = 'button'; remove.setAttribute('aria-label', `Remove selected condition ${i + 1}, ${axisLabel(condition)}`);
      remove.addEventListener('click', () => { const anchorRemoved = i === 0; state.conditions.splice(i, 1); renderBuilder(); if (anchorRemoved) { state.suggestionOffset = 0; loadSuggestions(); } else renderSuggestionButtons(); });
      chip.append(make('span', 'condition-letter', i + 1), copy, remove); box.append(chip);
    });
    $('analyze-candidate').disabled = state.conditions.length < 2; $('clear-candidate').disabled = !state.conditions.length; renderFeatures();
  }
  function renderSuggestionButtons() {
    for (const button of $('suggestions').querySelectorAll('button[data-axis]')) { const isSelected = selected(button.dataset.axis); button.disabled = isSelected || state.conditions.length >= 4; button.textContent = isSelected ? 'Selected' : 'Add +'; }
  }
  async function loadSuggestions() {
    const token = ++state.suggestionToken, anchor = state.conditions[0], target = $('suggestions'); target.replaceChildren();
    $('suggestion-pagination').hidden = true;
    if (!anchor) { $('suggestion-help').textContent = 'Select a starting condition to see measured co-occurrence nominations.'; return; }
    $('suggestion-help').textContent = `Measuring co-occurrence with ${axisLabel(anchor).toLowerCase()} in discovery data…`;
    try {
      const params = new URLSearchParams({ axis: anchor.axis, pole: anchor.pole, tail: $('candidate-tail').value, offset: state.suggestionOffset });
      const data = await api(`/api/pattern/suggest?${params}`); if (token !== state.suggestionToken) return;
      $('suggestion-help').textContent = 'Ranked by discovery co-occurrence with your starting condition only. Expected counts use marginal frequencies within source-family, supported-view and support strata. Lift is not a significance test or semantic validation.';
      for (const suggestion of data.candidates || []) {
        const row = make('div', 'suggestion-row'), metrics = make('div', 'suggestion-metrics'), button = make('button', 'feature-add', 'Add +');
        metrics.append(make('strong', '', `${finite(suggestion.lift) ? Number(suggestion.lift).toFixed(2) : '—'}× lift`), document.createTextNode(`${number(suggestion.joint_count)} jointly matched`));
        button.type = 'button'; button.dataset.axis = suggestion.axis; button.addEventListener('click', () => addCondition(suggestion)); row.append(featureText(suggestion), metrics, button); target.append(row);
      }
      if (!data.candidates?.length) target.append(make('p', 'pattern-empty', 'No nomination meets the recorded discovery support requirement at this setting. You can still select another measured direction manually.'));
      renderSuggestionButtons(); const end = data.offset + (data.candidates?.length || 0);
      $('suggestion-pagination').hidden = !data.total; $('suggestion-prev').disabled = !data.offset; $('suggestion-next').disabled = end >= data.total;
      $('suggestion-page').textContent = `${number(data.offset + 1)}–${number(end)} of ${number(data.total)}`;
      state.suggestionLimit = data.limit || 20;
    } catch (e) { if (token === state.suggestionToken) $('suggestion-help').textContent = `Co-occurrence nominations unavailable: ${e.message}`; }
  }
  async function analyze() {
    if (state.conditions.length < 2) return;
    const token = ++state.analysisToken, request = { conditions: state.conditions.map(c => ({ ...c })), tail: Number($('candidate-tail').value) };
    $('analyze-candidate').disabled = true; $('app-error').hidden = true; status('Fixing the condition thresholds and measuring the candidate in discovery and separate check data…', true);
    try {
      const data = await api('/api/pattern/analyze', { method: 'POST', body: JSON.stringify(request) }); if (token !== state.analysisToken) return;
      if (!data.definition_hash || !data.definition || !data.examples) throw new Error('Incomplete candidate evidence was returned.');
      state.result = data; state.history.push({ at: new Date().toISOString(), action: 'evaluate', definition_hash: data.definition_hash, request }); renderAnalysis(data, 'evaluate');
      status('Candidate evidence ready. The numerical definition is fixed; photographic interpretation remains yours.'); $('candidate-results').scrollIntoView({ block: 'start' });
    } catch (e) { if (token === state.analysisToken) { error(e.message); status('Candidate analysis did not complete. Previous evidence and saved observations remain available.'); } }
    finally { if (token === state.analysisToken) $('analyze-candidate').disabled = state.conditions.length < 2; }
  }
  function getRecord(hash) {
    if (!state.records[hash] || typeof state.records[hash] !== 'object') state.records[hash] = { name: '', interpretation: '', observations: {} };
    state.records[hash].observations ||= {}; return state.records[hash];
  }
  function conditionTitle(conditions) { return (conditions || []).map(c => `${c.pole === 'high' ? '↑' : '↓'}${Number(c.axis) + 1}`).join(' + '); }
  function renderLibrary(preferred = state.result?.definition_hash) {
    const select = $('saved-candidates'), previous = preferred || select.value;
    const entries = Object.entries(state.records).filter(([hash, r]) => /^[a-f0-9]{16,64}$/i.test(hash) && r && typeof r === 'object').sort((a, b) => String(b[1].last_opened || b[1].updated_at || '').localeCompare(String(a[1].last_opened || a[1].updated_at || '')));
    select.replaceChildren(); const placeholder = make('option', '', entries.length ? 'Choose a saved candidate…' : 'No candidates saved yet'); placeholder.value = ''; select.append(placeholder);
    for (const [hash, record] of entries) {
      const poles = conditionTitle(record.conditions), name = record.name?.trim() || 'Untitled candidate';
      const option = make('option', '', `${name}${poles ? ` · ${poles}` : ''} · ${hash.slice(0, 10)}`); option.value = hash; select.append(option);
    }
    if (entries.some(([hash]) => hash === previous)) select.value = previous;
    $('saved-open').disabled = !select.value;
    $('candidate-history-note').textContent = entries.length ? `${number(entries.length)} locally recorded candidate${entries.length === 1 ? '' : 's'}. Reopening restores fixed evidence and your notes. Repeated looks and revised definitions remain exploratory; this library is not a record of independent confirmations.` : 'Evaluated candidates and your observations stay in this browser. Definitions remain fixed when reopened.';
  }
  async function openSavedCandidate() {
    const hash = $('saved-candidates').value; if (!hash) return;
    const token = ++state.analysisToken; $('saved-open').disabled = true; $('app-error').hidden = true; status('Reopening the fixed candidate and its saved observations…', true);
    try {
      const data = await api(`/api/pattern/result?${new URLSearchParams({ definition_hash: hash })}`); if (token !== state.analysisToken) return;
      if (data.definition_hash !== hash || !data.definition?.conditions || !data.examples) throw new Error('The saved candidate returned an inconsistent definition.');
      state.result = data; state.conditions = data.definition.conditions.map(c => ({ axis: c.axis, pole: c.pole })); $('candidate-tail').value = String(data.definition.tail); renderBuilder(); state.suggestionOffset = 0; loadSuggestions();
      state.history.push({ at: new Date().toISOString(), action: 'reopen', definition_hash: hash }); renderAnalysis(data, 'reopen');
      status('Saved candidate reopened. Notes and previously viewed examples are restored; changing the builder creates a separate definition.'); $('candidate-results').scrollIntoView({ block: 'start' });
    } catch (e) { if (token === state.analysisToken) { error(`Could not reopen this candidate: ${e.message}`); status('Your local notes are retained. The immutable result must be available on the local service to reopen its evidence.'); } }
    finally { if (token === state.analysisToken) { $('saved-open').disabled = !$('saved-candidates').value; $('analyze-candidate').disabled = state.conditions.length < 2; } }
  }
  function saveRecords(label) {
    try { localStorage.setItem(STORAGE, JSON.stringify(state.records)); if (label) label.textContent = 'Saved in this browser. Export the candidate to keep a copy.'; }
    catch (_) { if (label) label.textContent = 'Browser storage unavailable. Export your candidate before closing this page.'; }
  }
  function renderAnalysis(data, action = 'inspect') {
    state.epoch++; state.observer?.disconnect(); state.targets.clear(); state.queue = []; state.pending.clear(); $('candidate-results').hidden = false;
    const conditions = data.definition.conditions, record = getRecord(data.definition_hash), now = new Date().toISOString();
    record.definition_hash = data.definition_hash; record.conditions = conditions.map(c => ({ axis: c.axis, pole: c.pole, threshold: c.threshold })); record.tail = data.definition.tail;
    record.first_seen ||= now; record.last_opened = now; record.open_count = (record.open_count || 0) + 1; record.review_history ||= []; record.review_history.push({ at: now, action });
    saveRecords(); renderLibrary(data.definition_hash);
    $('candidate-title').textContent = record.name || `${conditions.map((c, i) => `${letter(i)} ${c.pole === 'high' ? '↑' : '↓'}${c.axis + 1}`).join('  +  ')}`;
    $('definition-summary').textContent = `${conditions.map((c, i) => `${letter(i)}: direction ${c.axis + 1} ${c.pole}, threshold ${value(c.threshold)}`).join(' · ')} · outer ${percent(data.definition.tail)} · candidate ${data.definition_hash.slice(0, 12)}`;
    $('result-status').textContent = typeof data.meaning === 'string' ? data.meaning : 'Discovery and new-place/acquisition-disjoint check. Exploratory evidence, not sealed confirmation.';
    $('split-summaries').replaceChildren(...['discovery', 'check'].map(key => splitSummary(key, data.splits?.[key] || {})));
    renderMap(data.geographic_blocks || []); renderDiagnostics(data);
    $('candidate-name').value = record.name || ''; $('candidate-interpretation').value = record.interpretation || ''; $('interpretation-save').textContent = record.name || record.interpretation ? 'Saved in this browser.' : 'No interpretation entered.';
    $('evidence-groups').replaceChildren(); $('evidence-navigation').replaceChildren();
    const specs = { joint_discovery: ['Joint matches · discovery', 'All conditions pass in the capture profile. These examples come from the population used to define and nominate the combination.'], joint_check: ['Joint matches · separate check', 'All conditions pass in different places and known acquisition groups. Review the same visible relationship, including failures.'], a_only: ['A present, B absent', 'A passes and B fails; every additional condition is held present. Check examples appear first, with discovery fallback explicitly labelled on each capture.'], b_only: ['B present, A absent', 'B passes and A fails; every additional condition is held present. Check examples appear first, with discovery fallback explicitly labelled on each capture.'] };
    for (const [key, captures] of Object.entries(data.examples)) {
      if (!Array.isArray(captures)) continue;
      const [title, description] = specs[key] || [key.replaceAll('_', ' '), 'A recorded partial-match control. Read the condition-pass table for its exact relationship to the conjunction.'];
      const section = make('section', 'lane'), id = `evidence-${key.replace(/[^a-z0-9_-]/gi, '')}`; section.id = id;
      const restored = [...new Map([...captures, ...(record.additional_viewed_examples?.[key] || [])].map(c => [String(c.capture_id), c])).values()];
      const heading = make('div', 'lane-heading'), text = make('div'); text.append(make('h2', '', title), make('p', '', description)); heading.append(text, make('span', 'lane-count', `${restored.length} displayed`)); section.append(heading);
      const grid = make('div', 'card-grid pattern-card-grid'); restored.forEach(capture => grid.append(captureCard(capture, key, data))); section.append(grid);
      if (!restored.length) section.append(make('p', 'pattern-empty', 'No example is available in this initial evidence page. The group remains available for inspection.'));
      const moreRow = make('div', 'evidence-more'), more = make('button', 'secondary-button', 'More examples →'), moreInfo = make('span', 'small-note', restored.length > captures.length ? 'Previously viewed examples restored. Continue through the remaining browsing groups.' : 'Examples are paged, not limited to this first display.');
      more.type = 'button'; const savedPage = record.example_paging?.[key]; let offset = savedPage?.next_offset ?? restored.length; const displayed = new Set(restored.map(c => String(c.capture_id)));
      if (savedPage?.has_more === false) { more.disabled = true; more.textContent = 'All available browsing groups shown'; }
      more.addEventListener('click', async () => {
        more.disabled = true; moreInfo.textContent = 'Loading the next deterministic, group-diverse page…';
        try {
          const page = await api(`/api/pattern/examples?${new URLSearchParams({ definition_hash: data.definition_hash, role: key, offset, limit: 8 })}`);
          const extra = page.examples || []; for (const capture of extra) if (!displayed.has(String(capture.capture_id))) { displayed.add(String(capture.capture_id)); grid.append(captureCard(capture, key, data)); }
          offset = page.next_offset ?? ((page.offset ?? offset) + extra.length);
          const record = getRecord(data.definition_hash); record.additional_viewed_examples ||= {}; record.additional_viewed_examples[key] ||= []; record.additional_viewed_examples[key] = [...new Map([...record.additional_viewed_examples[key], ...extra].map(c => [String(c.capture_id), c])).values()]; record.example_paging ||= {}; record.example_paging[key] = { next_offset: offset, has_more: page.has_more, total_eligible: page.total_eligible, available_distinct_groups: page.available_distinct_groups }; saveRecords();
          moreInfo.textContent = `${number(displayed.size)} displayed · ${number(page.total_eligible)} eligible captures · ${number(page.available_distinct_groups)} distinct browsing groups`;
          more.disabled = !page.has_more; if (!page.has_more) more.textContent = 'All available browsing groups shown';
          heading.lastChild.textContent = `${number(displayed.size)} displayed`;
        } catch (e) { more.disabled = false; moreInfo.textContent = `Could not load another page: ${e.message}`; }
      }); moreRow.append(more, moreInfo); section.append(moreRow);
      $('evidence-groups').append(section); const nav = make('a', '', title); nav.href = `#${id}`; $('evidence-navigation').append(nav);
    }
    $('analysis-provenance').textContent = pretty({ definition_hash: data.definition_hash, definition: data.definition, split: data.split, splits: data.splits, sensitivity: data.sensitivity, provenance: data.provenance, timing: data.timing, meaning: data.meaning });
  }
  function splitSummary(key, s) {
    const box = make('article', `split-summary ${key}`); box.append(make('h3', '', key === 'check' ? 'Separate check' : 'Discovery'));
    const stats = make('div', 'split-stats');
    for (const [v, label] of [[number(s.joint_count), 'captures match all conditions'], [s.n ? percent(s.joint_count / s.n) : '—', 'of eligible captures in this split'], [finite(s.lift) ? `${Number(s.lift).toFixed(2)}×` : '—', 'observed / stratified expectation']]) { const d = make('div'); d.append(make('strong', '', v), make('span', '', label)); stats.append(d); }
    box.append(stats, make('p', 'small-note', `${number(s.n)} eligible captures · ${number(s.blocks_matched)} matched blocks · ${number(s.known_groups_matched)} known acquisition groups · ${number(s.unknown_group_matches)} matches with unresolved groups`)); return box;
  }
  function table(headers, rows) {
    const wrap = make('div', 'diagnostic-table-scroll'), t = make('table', 'diagnostic-table'), h = make('thead'), hr = make('tr'), b = make('tbody'); headers.forEach(x => hr.append(make('th', '', x))); h.append(hr);
    rows.forEach(values => { const row = make('tr'); values.forEach(v => row.append(make('td', '', v))); b.append(row); }); t.append(h, b); wrap.append(t); return wrap;
  }
  function dataTable(records, field, label) {
    if (!Array.isArray(records) || !records.length) return make('p', 'small-note', 'No available estimates.');
    const bands = ['Lowest support band', 'Lower-middle support band', 'Upper-middle support band', 'Highest support band'];
    return table([label, 'Eligible', 'Joint', 'Matched %', 'Lift', 'Known groups', 'Blocks'], records.map(r => [field === 'by_support' ? bands[Number(r.value)] || r.value : r.value, number(r.n), number(r.joint_count), percent(r.joint_fraction), finite(r.lift) ? `${Number(r.lift).toFixed(2)}×` : '—', number(r.known_groups_matched), number(r.blocks_matched)]));
  }
  function renderDiagnostics(data) {
    const target = $('pattern-diagnostics'); target.replaceChildren();
    for (const key of ['discovery', 'check']) for (const [field, title] of [['by_source', 'Source'], ['by_view', 'Supported-view count'], ['by_support', 'Retained support']]) {
      target.append(make('h3', '', `${key === 'check' ? 'Separate check' : 'Discovery'} · ${title}`), dataTable(data.splits?.[key]?.[field], field, field === 'by_view' ? 'Views' : field === 'by_support' ? 'Support band' : 'Source'));
    }
    target.append(make('h3', '', 'Sensitivity to the extent of each pole'));
    target.append(table(['Outer tail', 'Discovery matches', 'Discovery lift', 'Check matches', 'Check lift'], (data.sensitivity || []).map(s => [percent(s.tail), number(s.discovery?.joint_count), value(s.discovery?.lift), number(s.check?.joint_count), value(s.check?.lift)])));
    target.append(make('p', 'small-note', 'These are descriptive conditional counts. Groups and blocks count those containing joint matches. Support bands use discovery quartile boundaries; tied edges can create empty bands. Unequal source coverage, support and capture format can influence the combination. No displayed lift is a significance probability.'));
  }
  function renderMap(blocks) {
    const target = $('pattern-map'); target.replaceChildren(); $('map-scale').replaceChildren(); const points = blocks.filter(b => finite(b.e) && finite(b.n_coordinate));
    if (!points.length) { target.append(make('p', '', 'No geographic block estimates are available.')); $('map-note').textContent = ''; return; }
    const es = points.map(p => Number(p.e)), ns = points.map(p => Number(p.n_coordinate)), west = Math.min(...es), east = Math.max(...es), south = Math.min(...ns), north = Math.max(...ns);
    const scale = Math.min(600 / Math.max(east - west, 1000), 205 / Math.max(north - south, 1000)), project = p => [330 + (p.e - (west + east) / 2) * scale, 122 - (p.n_coordinate - (south + north) / 2) * scale];
    const svgNS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(svgNS, 'svg'); svg.setAttribute('viewBox', '0 0 660 275'); svg.setAttribute('role', 'img'); svg.setAttribute('aria-label', 'Reference-bank block match fractions in Swiss LV95 coordinates; squares discovery, circles separate check. No basemap or national prevalence estimate.');
    for (const b of points) {
      const [x, y] = project(b), fraction = b.n ? b.matched / b.n : 0, check = b.split === 'check', shape = document.createElementNS(svgNS, check ? 'circle' : 'rect');
      const attrs = check ? { cx: x, cy: y, r: 3.3 } : { x: x - 3, y: y - 3, width: 6, height: 6 };
      for (const [k, v] of Object.entries({ ...attrs, fill: check ? '#935332' : '#345b40', 'fill-opacity': .13 + .87 * Math.min(1, fraction), stroke: '#ffffff', 'stroke-width': .2 })) shape.setAttribute(k, v);
      const title = document.createElementNS(svgNS, 'title'); title.textContent = `${b.split}: ${number(b.matched)} / ${number(b.n)} reference captures (${percent(fraction)}) · E ${number(b.e)}, N ${number(b.n_coordinate)}`; shape.append(title); svg.append(shape);
    }
    const caption = document.createElementNS(svgNS, 'text'); caption.setAttribute('x', '18'); caption.setAttribute('y', '259'); caption.setAttribute('font-size', '10'); caption.setAttribute('fill', '#667069'); caption.textContent = '■ Discovery   ● Separate check   ·   Swiss LV95 coordinates'; svg.append(caption); target.append(svg);
    $('map-scale').append(make('span', '', 'Matched fraction:'));
    for (const fraction of [0, .5, 1]) { const label = make('span', 'map-scale-step'), swatch = make('i'); swatch.style.opacity = String(.13 + .87 * fraction); label.append(swatch, document.createTextNode(`${Math.round(fraction * 100)}%`)); $('map-scale').append(label); }
    $('map-scale').append(make('span', '', 'Darker = larger fraction; the same scale applies to both splits.'));
    $('map-note').textContent = `${number(points.length)} recorded blocks. Each block’s denominator is available reference-bank captures, not all photographs or the landscape population. Hover for support and matched counts; empty geography is unmeasured.`;
  }
  function captureCard(capture, role, analysis) {
    const card = make('article', 'match-card pattern-card'), head = make('div', 'card-head'); head.append(make('h3', 'capture-title', `Capture ${capture.capture_id}`), make('span', 'capture-id', capture.split || role));
    const meta = make('div', 'capture-meta'); [capture.source || `Source ${capture.source_code}`, `${number(capture.supported_views)} supported views`, `${percent(capture.support_fraction)} retained support`, finite(capture.group_id) && capture.group_id >= 0 ? `Group ${capture.group_id}` : 'Acquisition group unknown'].forEach(t => meta.append(make('span', '', t)));
    card.append(head, meta, photoShell(capture));
    const t = make('table', 'condition-table'), h = make('thead'), hr = make('tr'), body = make('tbody'); ['Condition', 'Score', 'Pass'].forEach(s => hr.append(make('th', '', s))); h.append(hr);
    analysis.definition.conditions.forEach((condition, i) => { const row = make('tr'); row.append(make('td', '', `${letter(i)} · ${condition.axis + 1} ${condition.pole === 'high' ? '↑' : '↓'}`), make('td', '', value(capture.scores?.[i])), make('td', capture.condition_passes?.[i] ? 'condition-pass' : 'condition-fail', capture.condition_passes?.[i] === undefined ? '—' : capture.condition_passes[i] ? 'Yes' : 'No')); body.append(row); }); t.append(h, body); card.append(t);
    const views = make('div', 'views-section'), button = make('button', 'text-button', 'Do the conditions occur in the same view? ↗'); button.type = 'button'; button.addEventListener('click', () => loadViews(capture, analysis, views, button)); views.append(button); card.append(views);
    const parts = make('div', 'card-parts'), select = make('select'); select.setAttribute('aria-label', `Direction to explain for capture ${capture.capture_id}`); analysis.definition.conditions.forEach((condition, i) => { const o = make('option', '', `${letter(i)} · direction ${condition.axis + 1} ${condition.pole}`); o.value = condition.axis; select.append(o); });
    const explain = make('button', '', 'Explain cells ↗'); explain.type = 'button'; explain.addEventListener('click', () => loadParts(capture.capture_id, Number(select.value))); parts.append(select, explain); card.append(parts, noteEditor(capture, role, analysis)); return card;
  }
  function noteEditor(capture, role, analysis) {
    const key = `${role}:${capture.capture_id}`, record = getRecord(analysis.definition_hash), saved = record.observations[key], details = make('details', `pattern-note${saved ? ' has-note' : ''}`), summary = make('summary', '', 'Record a photographic observation');
    const select = make('select'); select.setAttribute('aria-label', 'Visible pattern assessment'); [['', 'No assessment yet'], ['visible_support', 'Visible relationship supports candidate'], ['counterexample', 'Counterexample / relationship absent'], ['capture_effect', 'Capture or source effect'], ['unclear', 'Unclear from this photograph']].forEach(([v, label]) => { const o = make('option', '', label); o.value = v; select.append(o); }); select.value = saved?.assessment || '';
    const text = make('textarea'); text.rows = 3; text.placeholder = 'What repeats or fails in the visible landscape?'; text.setAttribute('aria-label', 'Photographic observation'); text.value = saved?.text || '';
    const status = make('span', 'note-save-status', saved ? 'Saved in this browser.' : 'Human observation; no assessment is prefilled.');
    const save = () => { if (!select.value && !text.value.trim()) delete record.observations[key]; else record.observations[key] = { capture_id: capture.capture_id, selection_role: role, assessment: select.value || 'unassessed', text: text.value, updated_at: new Date().toISOString() }; details.classList.toggle('has-note', Boolean(record.observations[key])); saveRecords(status); };
    select.addEventListener('change', save); text.addEventListener('input', save); details.append(summary, select, text, status); return details;
  }
  async function loadViews(capture, analysis, target, button) {
    button.disabled = true; button.textContent = 'Reading this capture’s saved views…';
    try {
      const data = await api(`/api/pattern/views?${new URLSearchParams({ capture_id: capture.capture_id, definition_hash: analysis.definition_hash })}`);
      const views = data.views || [], ambiguous = view => Boolean(view.any_threshold_ambiguous || view.score_details?.some(s => s.threshold_ambiguous)), clearJoint = views.some(view => view.all_conditions_pass && !ambiguous(view)), hasAmbiguity = views.some(ambiguous);
      const summary = clearJoint ? 'At least one supported view meets every condition without threshold ambiguity.' : hasAmbiguity ? 'View-level concurrence is uncertain at one or more thresholds. Archived float16 scores are too close to the boundary to resolve every pass/fail decision.' : views.length ? 'No single supported view meets every condition. The capture mean may combine conditions across different views.' : 'View-level concurrence was not established.';
      target.replaceChildren(make('p', 'views-summary', summary));
      target.append(table(['View row', ...analysis.definition.conditions.map((c, i) => letter(i)), 'All'], views.map(view => [view.global_index, ...analysis.definition.conditions.map((_, i) => `${value(view.scores?.[i])} ${view.score_details?.[i]?.threshold_ambiguous ? '?' : view.condition_passes?.[i] === undefined ? '—' : view.condition_passes[i] ? '✓' : '×'}`), ambiguous(view) ? 'Ambiguous' : view.all_conditions_pass ? 'Yes' : 'No'])));
      target.append(make('p', 'views-summary', `${hasAmbiguity ? '? marks a threshold within the stored score’s float16 rounding bound. ' : ''}The original reference-bank scores and capture membership above remain unchanged. This is a separate view-level diagnostic.`));
      const detail = make('details'); detail.append(make('summary', '', 'View-score evidence'), make('pre', '', pretty(data))); target.append(detail);
      const record = getRecord(analysis.definition_hash); record.view_checks ||= {}; record.view_checks[capture.capture_id] = data; saveRecords();
    } catch (e) { button.disabled = false; button.textContent = `View check unavailable · retry`; const msg = make('p', 'views-summary', e.message); target.append(msg); }
  }
  function photoShell(capture) {
    const wrapper = make('div', 'photo-wrapper'), stage = make('div', 'photo-stage'), toolbar = make('div', 'photo-toolbar', 'Canonical photographs'), strip = make('div', 'support-strip', 'Support metadata pending.');
    const target = { capture, wrapper, stage, toolbar, strip, epoch: state.epoch }; wrapper.dataset.captureId = String(capture.capture_id); missingPhoto(stage, 'Photograph pending', 'Loads when this evidence card enters view.'); wrapper.append(stage, toolbar, strip);
    const key = String(capture.capture_id); if (!state.targets.has(key)) state.targets.set(key, []); state.targets.get(key).push(target);
    if (state.photos.has(key)) renderPhoto(target, state.photos.get(key)); else if (state.observer) state.observer.observe(wrapper); else queuePhoto(key); return wrapper;
  }
  function missingPhoto(stage, title, detail) { const box = make('div', 'photo-placeholder'); box.append(make('span', 'photo-icon', '▧'), make('strong', '', title), document.createTextNode(detail)); stage.replaceChildren(box); }
  function queuePhoto(id) { if (state.pending.has(id) || state.photos.has(id)) return; state.pending.add(id); state.queue.push(id); pumpPhotos(); }
  async function pumpPhotos() {
    if (state.photoBusy || !state.queue.length) return; state.photoBusy = true; const ids = state.queue.splice(0, 4);
    for (const id of ids) for (const t of state.targets.get(id) || []) { missingPhoto(t.stage, 'Loading canonical photographs', 'Resolving the local archive; numerical evidence is already available.'); t.toolbar.textContent = 'Local archive lookup in progress…'; }
    try {
      const data = await api(`/api/photos?ids=${encodeURIComponent(ids.join(','))}`), records = new Map((data.photos || []).map(p => [String(p.capture_id), p]));
      for (const id of ids) { const record = records.get(id) || { status: 'unavailable', views: [] }; state.photos.set(id, record); for (const t of state.targets.get(id) || []) if (t.epoch === state.epoch) renderPhoto(t, record); }
    } catch (e) { for (const id of ids) for (const t of state.targets.get(id) || []) if (t.epoch === state.epoch) renderPhoto(t, { status: 'error', message: e.message, views: [] }); }
    finally { ids.forEach(id => state.pending.delete(id)); state.photoBusy = false; if (state.queue.length) pumpPhotos(); }
  }
  function safeUrl(url) { if (!url) return null; try { const u = new URL(url, location.href); return ['http:', 'https:'].includes(u.protocol) ? u.href : null; } catch (_) { return null; } }
  function renderPhoto(target, record, selectedView = 0) {
    const views = record.views || [], view = views[selectedView], url = safeUrl(view?.url); target.stage.replaceChildren(); target.toolbar.replaceChildren(); target.strip.replaceChildren();
    if (url) {
      const image = make('img'); image.src = url; image.loading = 'lazy'; image.decoding = 'async'; image.alt = `Capture ${target.capture.capture_id}, canonical view ${selectedView + 1}.`; image.addEventListener('error', () => missingPhoto(target.stage, 'Photograph unavailable', 'This example remains in the evidence record.')); target.stage.append(image);
      const link = make('a', 'photo-open', 'Open photograph ↗'); link.href = url; link.target = '_blank'; link.rel = 'noopener noreferrer'; target.toolbar.append(link);
    } else {
      missingPhoto(target.stage, 'Photograph unavailable', record.message || 'No verified local photograph was returned. No substitute is shown.');
      const retry = make('button', 'photo-retry', 'Retry photograph'); retry.type = 'button'; retry.addEventListener('click', () => { state.photos.delete(String(target.capture.capture_id)); queuePhoto(String(target.capture.capture_id)); }); target.stage.firstChild.append(retry); target.toolbar.append(make('span', '', record.status || 'unavailable'));
    }
    if (views.length) {
      const nav = make('div', 'photo-nav');
      for (const [delta, label] of [[-1, '‹'], [0, `${selectedView + 1}/${views.length} views`], [1, '›']]) {
        if (!delta) { nav.append(make('span', '', label)); continue; } if (views.length < 2) continue;
        const b = make('button', '', label); b.type = 'button'; b.disabled = selectedView + delta < 0 || selectedView + delta >= views.length; b.setAttribute('aria-label', `${delta < 0 ? 'Previous' : 'Next'} canonical view`); b.addEventListener('click', () => renderPhoto(target, record, selectedView + delta)); nav.append(b);
      } target.toolbar.append(nav);
    }
    if (view?.usable_bits_hex && /^[0-9a-f]+$/i.test(view.usable_bits_hex)) {
      const mask = make('div', 'support-mask'), bits = BigInt(`0x${view.usable_bits_hex}`); mask.setAttribute('role', 'img'); mask.setAttribute('aria-label', 'Eight by eight retained-cell support mask, not a contribution map.'); for (let i = 0; i < 64; i++) mask.append(make('i', bits & (1n << BigInt(i)) ? 'supported' : '')); target.strip.append(mask);
    }
    const text = make('div'); text.append(make('strong', '', view ? `${number(view.n_usable)} / 64 retained cells` : 'View support unavailable'), make('div', '', view ? `Model crop · view row ${view.global_index}` : 'Unavailable photographs stay in this evidence group.'));
    if (record.missing_views?.length) text.append(make('div', 'missing-view-note', `${record.missing_views.length} canonical views unavailable locally.`)); target.strip.append(text);
  }
  async function loadParts(captureId, axis) {
    const token = ++state.partsToken, dialog = $('parts-dialog'), candidateHash = state.result?.definition_hash; $('parts-title').textContent = `Direction ${axis + 1} · capture ${captureId}`;
    $('parts-body').replaceChildren(make('p', 'parts-loading', 'Reading selected saved atom codes and explaining this fixed direction. No model fitting.')); if (!dialog.open) dialog.showModal();
    try { const data = await api(`/api/pattern/parts?${new URLSearchParams({ capture_id: captureId, axis })}`); if (token !== state.partsToken || !dialog.open) return; renderParts(data, axis); if (candidateHash) { const record = getRecord(candidateHash); record.inspected_cell_evidence ||= {}; record.inspected_cell_evidence[`${captureId}:${axis}`] = data; saveRecords(); } }
    catch (e) { if (token === state.partsToken && dialog.open) $('parts-body').replaceChildren(make('p', 'error-panel', `Cell evidence unavailable: ${e.message}`)); }
  }
  function renderParts(data, axis) {
    const target = $('parts-body'); target.replaceChildren();
    target.append(make('p', 'parts-explanation', `The same frozen direction ${axis + 1} is explained wherever you inspect it. These retained model-crop cells add to the direction’s score. They are not an occlusion experiment, a correspondence between photographs, or a contribution to landscape meaning.`));
    const captures = data.captures || [], all = captures.flatMap(c => (c.views || []).flatMap(v => (v.cell_values || []).filter(finite).map(Number))), max = Math.max(1e-12, ...all.map(Math.abs));
    const scale = make('div', 'parts-scale'); scale.append(make('span', '', `−${value(max)}`), make('span', 'parts-scale-gradient'), make('span', '', `+${value(max)}`), make('span', '', 'Color range for this capture · compare signed values across captures')); target.append(scale);
    const hover = make('p', 'parts-hover-value', 'Hover a cell for its value; numeric grids are available below each view.'); target.append(hover);
    for (const capture of captures) {
      const section = make('section', 'parts-capture'); section.append(make('h3', '', `Capture ${capture.capture_id}`), make('p', '', `Archived score ${value(capture.archived_projection)} · reconstructed ${value(capture.reconstructed_projection)} · difference ${value(capture.projection_error)} · storage bound ${value(capture.quantization_error_bound)}`));
      const views = make('div', 'parts-views');
      for (const view of capture.views || []) {
        const figure = make('figure', 'parts-view'), photo = state.photos.get(String(capture.capture_id))?.views?.find(v => String(v.global_index) === String(view.global_index)), url = safeUrl(photo?.url);
        if (url) { const img = make('img', 'parts-caption-image'); img.src = url; img.alt = `Canonical photograph at view row ${view.global_index}. The grid below refers to model-crop positions.`; figure.append(img); }
        const grid = make('div', 'parts-grid'); grid.setAttribute('role', 'img'); grid.setAttribute('aria-label', `Eight by eight signed direction-${axis + 1} cell contributions; numeric values below.`); const numbers = [];
        for (let i = 0; i < 64; i++) { const v = view.cell_values?.[i], square = make('i', finite(v) ? '' : 'masked'); if (finite(v)) square.style.backgroundColor = contributionColor(Number(v) / max); square.title = `Row ${Math.floor(i / 8) + 1}, column ${i % 8 + 1}: ${finite(v) ? value(v) : 'unsupported'}`; square.addEventListener('mouseenter', () => { hover.textContent = `View ${view.global_index} · ${square.title}`; }); grid.append(square); numbers.push(finite(v) ? Number(v).toFixed(5).padStart(9) : '   masked'); }
        figure.append(grid, make('figcaption', '', `View row ${view.global_index} · ${number(view.n_usable)} cells · capture weight ${value(view.capture_weight)}`)); const raw = make('details'); raw.append(make('summary', '', 'Signed values in row order'), make('pre', '', Array.from({ length: 8 }, (_, i) => numbers.slice(i * 8, i * 8 + 8).join(' ')).join('\n'))); figure.append(raw); views.append(figure);
      } section.append(views); target.append(section);
    }
    target.append(make('p', 'small-note', `View-weighted cell sums plus centering offset ${value(data.offset)} reconstruct this capture’s score. Hatched cells have no retained support.`));
    const exportButton = make('button', 'text-button', 'Export this direction’s cell evidence ↓'); exportButton.type = 'button'; exportButton.addEventListener('click', () => openExport(`direction-${axis + 1}-capture-${captures[0]?.capture_id}.json`, data)); target.append(exportButton);
    const proof = make('details'); proof.append(make('summary', '', 'Numerical checks and provenance'), make('pre', '', pretty(data))); target.append(proof);
  }
  function contributionColor(v) { const base = [243, 243, 232], end = v >= 0 ? [46, 97, 67] : [153, 80, 49], t = Math.min(1, Math.abs(v)); return `rgb(${base.map((x, i) => Math.round(x + (end[i] - x) * t)).join(',')})`; }
  let exportFilename = 'candidate.json';
  function openExport(name, payload) { exportFilename = name; $('export-filename').textContent = name; $('export-json').value = pretty(payload); $('export-status').textContent = 'The complete record is ready. Choose how to save it.'; if (!$('export-dialog').open) $('export-dialog').showModal(); $('export-copy').focus(); }
  function selectExport() { $('export-json').focus(); $('export-json').select(); $('export-json').setSelectionRange(0, $('export-json').value.length); }
  async function copyExport() { try { if (!navigator.clipboard?.writeText) throw Error(); await navigator.clipboard.writeText($('export-json').value); $('export-status').textContent = 'Complete JSON copied. Paste it into a text file to save the record.'; } catch (_) { selectExport(); $('export-status').textContent = 'Clipboard access is unavailable. The complete JSON is selected; press Ctrl+C (Command+C on Mac) and paste it into a text file.'; } }
  function downloadExport() { const u = URL.createObjectURL(new Blob([$('export-json').value], { type: 'application/json' })), a = make('a'); a.href = u; a.download = exportFilename; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 10000); $('export-status').textContent = 'Download requested. If no file appears, copy or select the complete JSON instead.'; }
  function exportCandidate() { const data = state.result; if (!data) return; openExport(`landscape-candidate-${data.definition_hash.slice(0, 12)}.json`, { schema: 'national-pattern-reviewed-candidate-v1', exported_at: new Date().toISOString(), analysis: data, human_interpretation: getRecord(data.definition_hash), session_analysis_history: state.history, meaning: 'Exploratory measured conjunction and human-entered photographic interpretation; not a confirmed landscape signature.' }); }
  function updateInterpretation() { if (!state.result) return; const record = getRecord(state.result.definition_hash); record.name = $('candidate-name').value; record.interpretation = $('candidate-interpretation').value; record.updated_at = new Date().toISOString(); saveRecords($('interpretation-save')); renderLibrary(state.result.definition_hash); $('candidate-title').textContent = record.name.trim() || conditionTitle(state.result.definition.conditions); }
  async function start() {
    try { const saved = JSON.parse(localStorage.getItem(STORAGE) || '{}'); state.records = saved && typeof saved === 'object' && !Array.isArray(saved) ? saved : {}; } catch (_) { state.records = {}; }
    renderLibrary(); $('saved-candidates').addEventListener('change', () => { $('saved-open').disabled = !$('saved-candidates').value; }); $('saved-open').addEventListener('click', openSavedCandidate);
    if ('IntersectionObserver' in window) state.observer = new IntersectionObserver(entries => { for (const entry of entries) if (entry.isIntersecting) { queuePhoto(entry.target.dataset.captureId); state.observer.unobserve(entry.target); } }, { rootMargin: '160px' });
    let searchTimer; $('feature-search').addEventListener('input', () => { clearTimeout(searchTimer); searchTimer = setTimeout(filterFeatures, 150); });
    $('feature-prev').addEventListener('click', () => { state.featurePage = Math.max(0, state.featurePage - 1); renderFeatures(); $('feature-results').scrollTop = 0; }); $('feature-next').addEventListener('click', () => { state.featurePage++; renderFeatures(); $('feature-results').scrollTop = 0; });
    $('suggestion-prev').addEventListener('click', () => { state.suggestionOffset = Math.max(0, state.suggestionOffset - (state.suggestionLimit || 20)); loadSuggestions(); }); $('suggestion-next').addEventListener('click', () => { state.suggestionOffset += state.suggestionLimit || 20; loadSuggestions(); });
    $('clear-candidate').addEventListener('click', () => { state.conditions = []; renderBuilder(); loadSuggestions(); }); $('candidate-tail').addEventListener('change', () => { state.suggestionOffset = 0; loadSuggestions(); }); $('analyze-candidate').addEventListener('click', analyze);
    $('candidate-name').addEventListener('input', updateInterpretation); $('candidate-interpretation').addEventListener('input', updateInterpretation); $('export-candidate').addEventListener('click', exportCandidate);
    $('methods-toggle').addEventListener('click', () => { $('methods').hidden = !$('methods').hidden; $('methods-toggle').setAttribute('aria-expanded', String(!$('methods').hidden)); }); $('methods-close').addEventListener('click', () => { $('methods').hidden = true; $('methods-toggle').setAttribute('aria-expanded', 'false'); $('methods-toggle').focus(); });
    $('parts-close').addEventListener('click', () => { state.partsToken++; $('parts-dialog').close(); }); $('export-close').addEventListener('click', () => $('export-dialog').close()); $('export-copy').addEventListener('click', copyExport); $('export-download').addEventListener('click', downloadExport); $('export-select').addEventListener('click', () => { selectExport(); $('export-status').textContent = 'Complete JSON selected. Press Ctrl+C (Command+C on Mac) to copy.'; });
    try {
      state.catalog = await api('/api/pattern/catalog'); state.axes = new Map(state.catalog.axes.map(a => [a.axis, a]));
      for (const axis of state.catalog.axes) for (const pole of ['high', 'low']) state.poles.push({ axis: axis.axis, pole, search: (axis[pole]?.terms || []).map(t => t.term.toLowerCase()).join(' ') });
      $('catalog-provenance').textContent = pretty({ meaning: state.catalog.meaning, split: state.catalog.split, provenance: state.catalog.provenance }); filterFeatures();
      status(`${number(state.catalog.axes.length)} measured directions available. Search the recorded phrases to begin; no candidate or interpretation has been selected for you.`);
    } catch (e) { error(`Could not load measured feature evidence. ${e.message}`); status('The local pattern service is unavailable. Saved observations remain in this browser.'); }
  }
  start();
})();
