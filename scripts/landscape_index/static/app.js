/* Local Landscape Index. All evidence comes from the frozen national API. */
(() => {
  'use strict';
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
  const finite = value => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));
  const integer = value => finite(value) ? Math.round(Number(value)).toLocaleString('en-CH') : '—';
  const decimal = (value, places = 3) => finite(value) ? Number(value).toLocaleString('en-CH', {maximumFractionDigits: places}) : '—';
  const percent = value => finite(value) ? `${decimal(Number(value) * 100, 2)}%` : '—';
  const signed = value => finite(value) ? `${Number(value) > 0 ? '+' : ''}${integer(value)}` : '—';
  const pp = value => finite(value) ? `${Number(value) > 0 ? '+' : ''}${decimal(Number(value) * 100, 2)} pp` : '—';
  const termText = (terms, limit = 4) => (Array.isArray(terms) ? terms : []).slice(0, limit).map(t => typeof t === 'string' ? t : (t.term ?? t.word ?? t.label ?? '')).filter(Boolean).join(' · ');
  const categoryLabels = {
    residual_tail_dependence: 'Positive extra recurrence',
    no_resolved_extra_recurrence: 'No resolved extra recurrence',
    no_resolved_residual: 'No resolved extra recurrence',
    no_resolved_tail_dependence: 'No resolved extra recurrence',
    no_resolved_tail_excess: 'No resolved extra recurrence',
    less_joint_tail_than_copula: 'Less recurrence than reference',
    negative_residual: 'Less recurrence than reference',
    less_than_copula_reference: 'Less recurrence than reference',
    negative_tail_dependence: 'Less recurrence than reference'
  };
  const categoryLabel = category => categoryLabels[category] || String(category || 'Unclassified').replaceAll('_', ' ');
  const categoryTone = category => /negative|less_than|less_joint|below/.test(category || '') ? 'negative' : category === 'residual_tail_dependence' ? '' : 'weak';
  const sourceColors = ['#2d5646','#74926e','#a98028','#826d9b','#9eaaa0','#686961'];
  const state = {summary: null, patterns: [], offset: 0, limit: 30, listVersion: 0, recordVersion: 0, current: null, geography: null, mapMode: 'inspect', left: new Set(), right: new Set(), selectedBlocks: new Set(), photoCache: new Map(), photoQueue: [], photoActive: 0, example: null};
  let toastTimer;

  async function api(path, timeout = 120000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(path, {signal: controller.signal, headers: {'Accept': 'application/json'}});
      let result;
      try { result = await response.json(); } catch { throw new Error(`The server returned an unreadable response (${response.status}).`); }
      if (!response.ok || result.error) throw new Error(typeof result.error === 'string' ? result.error : result.message || `Request failed (${response.status}).`);
      return result;
    } catch (error) {
      if (error.name === 'AbortError') throw new Error('This request is taking longer than expected. Its result has not been displayed. Please retry.');
      throw error;
    } finally { clearTimeout(timer); }
  }
  function toast(message) {
    clearTimeout(toastTimer);
    $('#toast').textContent = message;
    $('#toast').hidden = false;
    toastTimer = setTimeout(() => { $('#toast').hidden = true; }, 6500);
  }
  function scopeText(scope) {
    if (!scope) return '';
    if (typeof scope === 'string') return scope;
    if (Array.isArray(scope)) return scope.filter(v => typeof v === 'string').join(' ');
    return Object.values(scope).filter(v => typeof v === 'string').join(' ');
  }
  function recordError(error) {
    $('#record').innerHTML = `<div class="error-state"><p class="eyebrow">Record unavailable</p><h2>The evidence could not be opened.</h2><p>${escape(error.message)}</p><button type="button" id="retry-record">Retry this record</button></div>`;
    $('#retry-record').addEventListener('click', route);
  }
  function metric(value, label) { return `<div class="metric"><strong>${integer(value)}</strong><span>${escape(label)}</span></div>`; }
  function axisLabel(item, key) {
    const number = item[`axis_${key}_number`] ?? (finite(item[`axis_${key}`]) ? Number(item[`axis_${key}`]) + 1 : '—');
    return `Axis ${number} · ${item[`pole_${key}`] || '—'}`;
  }
  function patternTerms(item) {
    return `${termText(item.terms_a, 3) || axisLabel(item, 'a')} / ${termText(item.terms_b, 3) || axisLabel(item, 'b')}`;
  }
  function patternLink(item, stat = '') {
    return `<a class="related-link" href="#pattern=${encodeURIComponent(item.id)}"><span class="mono">${escape(item.id)}</span><span class="related-terms">${escape(patternTerms(item))}</span><span class="related-stat">${escape(stat || `${integer(item.joint_views)} photos`)} ↗</span></a>`;
  }
  function relatedWithOverlap(item, current, stat = '') {
    return `<div class="relationship-row">${patternLink(item, stat)}<button type="button" data-overlap="${escape(item.id)}" aria-label="Calculate exact photograph overlap of ${escape(current)} and ${escape(item.id)}">Overlap</button></div>`;
  }
  async function loadOverlap(left, right) {
    const target = $('#overlap-result');
    if (!target) return;
    target.innerHTML = '<div class="loading">Calculating the exact photograph intersection…</div>';
    target.dataset.pair = `${left}/${right}`;
    try {
      const result = await api(`/api/overlap?${new URLSearchParams({left, right})}`);
      if (state.current?.type !== 'pattern' || state.current?.id !== left || target.dataset.pair !== `${left}/${right}`) return;
      target.innerHTML = `<div class="overlap-result"><p class="eyebrow">Shared photographs / ${escape(left)} × ${escape(right)}</p><div class="metric-row">${metric(result.intersection, 'photographs in both')}${metric(result.union, 'photographs in either')}<div class="metric"><strong>${percent(result.jaccard)}</strong><span>intersection / union</span></div></div><p class="scope-note">${percent(result.left_fraction)} of ${escape(left)} belongs to ${escape(right)}; ${percent(result.right_fraction)} of ${escape(right)} belongs to ${escape(left)}.</p><p class="scope-note">${escape(scopeText(result.scope))}</p></div>`;
    } catch (error) { target.innerHTML = `<div class="error-state">${escape(error.message)}</div>`; }
  }
  function tablePager(offset, total, prefix, size = 20) {
    return `<div class="table-pagination"><button type="button" id="${prefix}-prev" ${offset === 0 ? 'disabled' : ''}>← Previous</button><span>${total ? `${integer(offset + 1)}–${integer(Math.min(offset + size, total))} of ${integer(total)}` : '0 records'}</span><button type="button" id="${prefix}-next" ${offset + size >= total ? 'disabled' : ''}>Next →</button></div>`;
  }
  function renderPlacePatterns(patterns, offset) {
    const container = $('#place-pattern-table'); if (!container) return;
    container.innerHTML = `<div class="table-scroll"><table class="measure-table"><thead><tr><th>Pattern / measured constituents</th><th>Local photos</th><th>Local rate</th><th>National rate</th></tr></thead><tbody>${patterns.slice(offset, offset + 20).map(item => `<tr><td><a href="#pattern=${encodeURIComponent(item.id)}"><span class="mono">${escape(item.id)}</span><br>${escape(patternTerms(item))}</a></td><td>${integer(item.local_views)}</td><td>${percent(item.local_rate)}</td><td>${percent(item.national_rate)}</td></tr>`).join('')}</tbody></table></div>${tablePager(offset, patterns.length, 'place-table')}`;
    $('#place-table-prev').addEventListener('click', () => renderPlacePatterns(patterns, Math.max(0, offset - 20)));
    $('#place-table-next').addEventListener('click', () => renderPlacePatterns(patterns, offset + 20));
  }
  function renderComparisonPatterns(patterns, offset, left, right) {
    const container = $('#comparison-pattern-table'); if (!container) return;
    container.innerHTML = `<div class="table-scroll"><table class="measure-table"><thead><tr><th>Pattern / measured constituents</th><th>A</th><th>B</th><th>Difference</th></tr></thead><tbody>${patterns.slice(offset, offset + 20).map(item => `<tr><td><a href="#pattern=${encodeURIComponent(item.id)}"><span class="mono">${escape(item.id)}</span><br>${escape(patternTerms(item))}</a><br><button type="button" class="sensitivity-button" data-sensitivity="${escape(item.id)}">Inspect sensitivity</button></td><td>${percent(item.left_rate)}<br><span class="muted">${integer(item.left_views)} photos</span></td><td>${percent(item.right_rate)}<br><span class="muted">${integer(item.right_views)} photos</span></td><td>${pp(item.difference)}</td></tr>`).join('')}</tbody></table></div>${tablePager(offset, patterns.length, 'compare-table')}`;
    $('#compare-table-prev').addEventListener('click', () => renderComparisonPatterns(patterns, Math.max(0, offset - 20), left, right));
    $('#compare-table-next').addEventListener('click', () => renderComparisonPatterns(patterns, offset + 20, left, right));
    $$('[data-sensitivity]', container).forEach(button => button.addEventListener('click', () => loadContrast(button.dataset.sensitivity, left, right)));
  }
  async function loadContrast(id, left, right) {
    const target = $('#comparison-sensitivity'); if (!target) return;
    const selection = `${id}/${left.join(',')}/${right.join(',')}`;
    target.dataset.selection = selection;
    target.innerHTML = `<div class="loading">Assembling source and support sensitivity for ${escape(id)}…</div>`;
    $$('[data-sensitivity]').forEach(button => { button.classList.toggle('active', button.dataset.sensitivity === id); });
    try {
      const result = await api(`/api/contrast/${encodeURIComponent(id)}?${new URLSearchParams({left: left.join(','), right: right.join(',')})}`);
      if (state.current?.type !== 'compare' || target.dataset.selection !== selection) return;
      const rows = [['Observed photographs', result.raw], ['Equal total weight per capture', result.capture_balanced], ['Common source / support strata', result.common_strata]];
      target.innerHTML = `<p class="eyebrow">Comparison sensitivity / ${escape(id)}</p><h4>Does the contrast depend on coverage?</h4><div class="table-scroll"><table class="measure-table"><thead><tr><th>Comparison</th><th>Area A</th><th>Area B</th><th>A − B</th></tr></thead><tbody>${rows.map(([label, row]) => `<tr><td>${escape(label)}</td><td>${percent(row?.left_rate)}</td><td>${percent(row?.right_rate)}</td><td>${pp(row?.difference)}</td></tr>`).join('')}</tbody></table></div><p class="scope-note">The common-strata calculation covers ${percent(result.common_strata?.left_coverage)} of area A and ${percent(result.common_strata?.right_coverage)} of area B across ${integer(result.common_strata?.strata)} shared strata. Unshared strata are omitted from that calculation.</p><details><summary>Source-specific rates and denominators</summary><div class="table-scroll"><table class="measure-table"><thead><tr><th>Source</th><th>A rate / photos</th><th>B rate / photos</th></tr></thead><tbody>${(result.sources || []).map(row => `<tr><td>${escape(row.source)}</td><td>${percent(row.left_rate)} / ${integer(row.left_n)}</td><td>${percent(row.right_rate)} / ${integer(row.right_n)}</td></tr>`).join('')}</tbody></table></div></details><p class="scope-note">${escape(scopeText(result.scope))}</p>`;
    } catch (error) { if (target.dataset.selection === selection) target.innerHTML = `<div class="error-state">${escape(error.message)}</div>`; }
  }
  function listPattern(item) {
    const selected = state.current?.type === 'pattern' && state.current.id === item.id;
    return `<a class="pattern-item${selected ? ' selected' : ''}" href="#pattern=${encodeURIComponent(item.id)}"${selected ? ' aria-current="true"' : ''}><div class="item-top"><span class="mono">${escape(item.id)}</span><span class="mono" title="${escape(categoryLabel(item.category))}"><span class="status-dot ${categoryTone(item.category)}"></span>${item.prior_pair ? 'Prior inventory' : 'New orientation'}</span></div><div class="item-terms">${escape(termText(item.terms_a, 3) || axisLabel(item, 'a'))}<span class="term-separator"> ∩ </span>${escape(termText(item.terms_b, 3) || axisLabel(item, 'b'))}</div><div class="item-axes">${escape(axisLabel(item, 'a'))} / ${escape(axisLabel(item, 'b'))}</div><div class="item-count">${integer(item.joint_views)} photographs · ${integer(item.blocks)} blocks</div></a>`;
  }
  async function loadPatterns(reset = false) {
    if (reset) state.offset = 0;
    const version = ++state.listVersion;
    const params = new URLSearchParams({q: $('#pattern-search').value.trim(), category: $('#category-filter').value, sort: $('#sort-filter').value, offset: state.offset, limit: state.limit});
    $('#pattern-list').setAttribute('aria-busy', 'true');
    try {
      const data = await api(`/api/patterns?${params}`);
      if (version !== state.listVersion) return;
      state.patterns = data.items || [];
      $('#pattern-list').innerHTML = state.patterns.length ? state.patterns.map(listPattern).join('') : '<div class="empty-state">No patterns match this search. Try a measured term, axis number or pattern ID, or choose all outcomes.</div>';
      $('#pattern-list').scrollTop = 0;
      $('#inventory-total').textContent = integer(data.total);
      $('#page-status').textContent = data.total ? `${state.offset + 1}–${Math.min(state.offset + state.limit, data.total)} / ${integer(data.total)}` : '0 records';
      $('#previous-page').disabled = state.offset === 0;
      $('#next-page').disabled = state.offset + state.limit >= data.total;
    } catch (error) {
      if (version === state.listVersion) $('#pattern-list').innerHTML = `<div class="error-state">${escape(error.message)}<button type="button" id="retry-list">Retry inventory</button></div>`;
      $('#retry-list')?.addEventListener('click', () => loadPatterns());
    } finally { if (version === state.listVersion) $('#pattern-list').removeAttribute('aria-busy'); }
  }
  function updateSelectedPattern() {
    $$('.pattern-item').forEach(link => {
      const selected = state.current?.type === 'pattern' && new URLSearchParams(link.hash.slice(1)).get('pattern') === state.current.id;
      link.classList.toggle('selected', selected);
      if (selected) link.setAttribute('aria-current', 'true'); else link.removeAttribute('aria-current');
    });
  }
  function photoCard(item, large = false) {
    const id = item.global_index;
    if (!finite(id)) return '';
    const source = item.source || 'Source unavailable';
    const cells = item.n_usable ?? (finite(item.support) ? Number(item.support) * 64 : null);
    const support = finite(cells) ? `${integer(cells)}/64 supported cells` : 'Support unavailable';
    return `<figure class="photo-card${large ? ' image-main' : ''}"><a class="photo-link" href="#image=${encodeURIComponent(id)}" data-photo-id="${escape(id)}" aria-label="Open photograph ${escape(id)}"><span class="photo-loading">Resolving exact photograph</span></a><figcaption><span class="photo-id"><span>Image ${escape(id)}</span><span>${escape(source)}</span></span>${escape(support)}${item.block !== undefined ? ` · Block ${escape(item.block)}` : ''}<span class="photo-identity" data-identity-id="${escape(id)}"></span></figcaption></figure>`;
  }
  function photoURL(url) {
    try { const resolved = new URL(url, location.href); return resolved.origin === location.origin && ['http:', 'https:'].includes(resolved.protocol) ? resolved.href : null; } catch { return null; }
  }
  function applyPhoto(id, result) {
    const url = result.url ? photoURL(result.url) : null;
    $$('[data-photo-id]').filter(el => el.dataset.photoId === String(id)).forEach(el => {
      el.replaceChildren();
      if (url) {
        const img = document.createElement('img');
        img.src = url; img.alt = `Exact corpus photograph ${id}`; img.loading = 'lazy';
        img.addEventListener('error', () => { el.innerHTML = '<span class="photo-unavailable"><span class="unavailable-symbol" aria-hidden="true">↗</span>Photograph could not be loaded.<br>Its record remains available.</span>'; });
        el.appendChild(img);
      } else {
        const placeholder = document.createElement('span'); placeholder.className = 'photo-unavailable';
        const symbol = document.createElement('span'); symbol.className = 'unavailable-symbol'; symbol.textContent = '↗'; symbol.setAttribute('aria-hidden', 'true');
        const message = document.createElement('span'); message.textContent = result.reason || 'The exact photograph is not currently available. Its record remains accessible.';
        placeholder.append(symbol, message); el.appendChild(placeholder);
      }
    });
    $$('[data-identity-id]').filter(el => el.dataset.identityId === String(id)).forEach(el => {
      const notes = [];
      if (result.identity_status && result.identity_status !== 'identical') notes.push(String(result.identity_status).replaceAll('_', ' '));
      if (result.support_note) notes.push(result.support_note);
      el.textContent = notes.join(' · ');
    });
  }
  async function resolvePhoto(id, attempts = 0) {
    const result = await api(`/api/photo/${encodeURIComponent(id)}`);
    if (['pending','queued','processing'].includes(result.status) && attempts < 8) {
      await new Promise(resolve => setTimeout(resolve, 2500));
      return resolvePhoto(id, attempts + 1);
    }
    if (['pending','queued','processing'].includes(result.status)) return {...result, reason: 'Photograph recovery is still in progress. Reopen this record to check again.'};
    return result;
  }
  function pumpPhotos() {
    while (state.photoActive < 3 && state.photoQueue.length) {
      const job = state.photoQueue.shift(); state.photoActive++;
      resolvePhoto(job.id).then(result => { state.photoCache.set(job.id, result); applyPhoto(job.id, result); }).catch(error => {
        state.photoCache.delete(job.id); applyPhoto(job.id, {reason: error.message});
      }).finally(() => { state.photoActive--; pumpPhotos(); });
    }
  }
  function prunePhotoQueue() {
    for (const job of state.photoQueue) {
      if (state.photoCache.get(job.id) === 'pending') state.photoCache.delete(job.id);
    }
    state.photoQueue = [];
  }
  function loadPhotos(items) {
    for (const item of items || []) {
      const id = String(item.global_index);
      if (!finite(item.global_index)) continue;
      const cached = state.photoCache.get(id);
      if (cached && cached !== 'pending') {
        if (['pending','queued','processing'].includes(cached.status)) state.photoCache.delete(id); else { applyPhoto(id, cached); continue; }
      }
      if (state.photoCache.get(id) === 'pending') continue;
      state.photoCache.set(id, 'pending'); state.photoQueue.push({id});
    }
    pumpPhotos();
  }
  function overview() {
    const data = state.summary;
    state.geography = null; state.selectedBlocks.clear(); renderMap();
    if (!data) return;
    const images = (data.starter_images || []).slice(0, 6);
    $('#record').innerHTML = `<div class="record-topline"><p class="eyebrow">National evidence / overview</p><span class="mono">Existing model · no new fit</span></div><h2 class="record-heading">Follow the structure.<br>Keep the photographs.</h2><p class="record-deck">The atlas connects measured visual directions to their recurring combinations, exact photographs and observed places. Begin with a pattern on the left, a block on the map, or an image ID.</p><div class="record-grid"><div class="overview-stat"><div class="overview-number">${integer(data.patterns)}</div><p>Controlled pattern records, including uncertain and negative outcomes.</p></div><div class="overview-stat"><div class="overview-number">${integer(data.population?.rows)}</div><p>Supported photographs available to the membership index.</p></div></div><div class="overview-entry"><span class="step-number">01</span><div><h3>Investigate a pattern</h3><p>See its measured definition, examples, constituent-only contrasts and geographic recurrence.</p></div></div><div class="overview-entry"><span class="step-number">02</span><div><h3>Open an observation</h3><p>Follow the combinations expressed in a photograph and find evidence from other acquisitions and places.</p></div></div><div class="overview-entry"><span class="step-number">03</span><div><h3>Compare photographed places</h3><p>Select observed 10 km blocks for areas A and B. Compare measured rates with source composition visible.</p></div></div><div class="evidence-notice"><strong>Recurring combinations, not a catalogue of proven landscape types.</strong> Statistical recurrence, visual coherence and human relevance are different questions. The reference model admits many combinations, so a positive result alone gives little assurance of landscape meaning.</div>${images.length ? `<section class="record-section"><div class="section-heading"><h3>Existing photographic entry points</h3><small>Exact corpus records</small></div><p class="small muted">${escape(data.starter_selection_rule || 'Available photographs from the previously fixed illustration records. These are entry points, not a representative overview or a new selection of landscape types.')}</p><div class="photo-grid">${images.map(x => photoCard(x)).join('')}</div></section>` : ''}<details class="record-section"><summary>Population and representation scope</summary><p class="scope-note">${escape(scopeText(data.scope) || 'All supported canonical photographs in the frozen national score release. Unequal acquisition and source coverage are retained in the evidence.')}</p><pre>${escape(JSON.stringify({model: data.model, population: data.population, capabilities: data.capabilities}, null, 2))}</pre></details>`;
    loadPhotos(images);
  }
  function renderConditions(conditions, summary, record) {
    const fallback = ['a','b'].map((key, i) => ({axis_number: summary[`axis_${key}_number`] ?? (Number(summary[`axis_${key}`]) + 1), pole: summary[`pole_${key}`], terms: summary[`terms_${key}`], threshold: record.thresholds?.[i]}));
    return `<div class="conditions">${(conditions?.length ? conditions : fallback).slice(0, 2).map((condition, i) => `${i ? '<div class="intersection" aria-label="and">∩</div>' : ''}<div class="condition"><div class="condition-label">Constituent ${i === 0 ? 'A' : 'B'} · Axis ${escape(condition.axis_number ?? '—')} ${escape(condition.pole || '')}</div><h3>${escape(termText(condition.terms, 5) || 'No measured terms available')}</h3><div class="measured-label">Measured term associations</div><div class="formula">Score ${condition.pole === 'low' ? '≤' : '≥'} ${decimal(condition.threshold, 6)}</div></div>`).join('')}</div>`;
  }
  function renderChecks(record) {
    const flags = record.controls?.descriptive_sensitivity_flags;
    if (!flags) return '<p class="small muted">Sensitivity flags are not available in this record.</p>';
    const labels = {positive_residual_all_three_tails: 'Positive at all three tail thresholds', positive_residual_every_source_omission: 'Positive after each source omission', positive_residual_both_geographic_halves: 'Positive in both geographic halves'};
    return `<div class="checks">${Object.entries(labels).map(([key, label]) => `<div class="check"><span class="${flags[key] === true ? 'yes' : 'no'}">${flags[key] === true ? '✓' : flags[key] === false ? '○' : '—'}</span>${escape(label)}</div>`).join('')}</div>`;
  }
  function sourceChart(sources) {
    if (!Array.isArray(sources) || !sources.length) return '<p class="small muted">Source composition is not available in this record.</p>';
    const total = sources.reduce((sum, item) => sum + Number(item.views || item.count || 0), 0);
    const share = item => finite(item.share) ? Number(item.share) : total ? Number(item.views || item.count || 0) / total : 0;
    return `<div class="source-bars" aria-hidden="true">${sources.map((item, i) => `<span style="width:${share(item) * 100}%;background:${sourceColors[i % sourceColors.length]}"></span>`).join('')}</div><div class="source-list">${sources.map((item, i) => `<span><span class="source-key" style="background:${sourceColors[i % sourceColors.length]}"></span><strong>${escape(item.source)}</strong> ${percent(share(item))} · ${integer(item.views ?? item.count)}</span>`).join('')}</div>`;
  }
  function patternComposition(record) {
    const population = state.summary?.population || {}, families = population.family_names || [], values = population.strata_raw_values || [];
    const primary = (record.tails || []).find(tail => Math.abs(Number(tail.tail) - .1) < 1e-9);
    if (!primary?.strata || !families.length || !values.length) return '<p class="small muted">The bound source/support counts are not available for this record.</p>';
    const sources = families.map(source => ({source, n: 0, views: 0})), support = Array.from({length: 4}, () => ({n: 0, views: 0}));
    for (const stratum of primary.strata) {
      const raw = values[Number(stratum.stratum)], family = Math.floor(Number(raw) / 4), bin = Number(raw) % 4;
      if (!finite(raw) || !sources[family] || !support[bin]) return '<p class="small muted">The source/support stratum map could not be resolved.</p>';
      sources[family].n += Number(stratum.n); sources[family].views += Number(stratum.joint);
      support[bin].n += Number(stratum.n); support[bin].views += Number(stratum.joint);
    }
    const edges = population.support_edges || [], labels = [`1–${decimal(edges[0], 2)}`, `>${decimal(edges[0], 2)} to ${decimal(edges[1], 2)}`, `>${decimal(edges[1], 2)} to ${decimal(edges[2], 2)}`, `>${decimal(edges[2], 2)} to 64`];
    const total = sources.reduce((sum, row) => sum + row.views, 0);
    return `${sourceChart(sources)}<div class="table-scroll" style="margin-top:12px"><table class="measure-table"><thead><tr><th>Source</th><th>Member photos</th><th>All source photos</th><th>Within-source rate</th></tr></thead><tbody>${sources.map(row => `<tr><td>${escape(row.source)}</td><td>${integer(row.views)}</td><td>${integer(row.n)}</td><td>${percent(row.n ? row.views / row.n : null)}</td></tr>`).join('')}</tbody></table></div><details><summary>Retained-support composition</summary><div class="table-scroll"><table class="measure-table"><thead><tr><th>Retained cells / 64</th><th>Member photos</th><th>Share of membership</th><th>Within-bin rate</th></tr></thead><tbody>${support.map((row, i) => `<tr><td>${escape(labels[i])}</td><td>${integer(row.views)}</td><td>${percent(total ? row.views / total : null)}</td><td>${percent(row.n ? row.views / row.n : null)}</td></tr>`).join('')}</tbody></table></div></details><p class="scope-note">The largest acquisition group supplies ${percent(record.largest_group_fraction)} of this pattern’s membership (${integer(record.largest_group_views)} photographs). Source shares describe members; within-source rates use every supported photograph from that source as the denominator.</p>`;
  }
  async function openPattern(id, version) {
    const data = await api(`/api/pattern/${encodeURIComponent(id)}`);
    if (version !== state.recordVersion) return;
    const record = data.record || {}, item = data.summary || {};
    state.current = {type: 'pattern', id, data}; state.geography = data.geography || null; state.selectedBlocks.clear();
    const related = data.related || {};
    $('#record').innerHTML = `<div class="record-topline"><p class="eyebrow">Pattern evidence / ${escape(id)}</p><a href="/api/export/pattern/${encodeURIComponent(id)}" download>Export evidence JSON ↓</a></div><h2 class="record-heading">Two directions.<br>One measured combination.</h2><p class="record-deck">${item.prior_pair ? 'This axis/pole orientation also occurs in the earlier reference-bank inventory.' : 'This axis/pole orientation was nominated by the full-population search and was absent from the earlier inventory.'} Membership is defined at the primary 10% tails of the individual-photograph scores.</p>${renderConditions(data.conditions, item, record)}<div class="metric-row">${metric(item.joint_views ?? record.joint_count, 'member photographs')}${metric(item.captures ?? record.unique_captures, 'distinct captures')}${metric(item.groups ?? record.unique_acquisition_groups, 'acquisition groups')}${metric(item.blocks ?? record.blocks_with_matches, 'observed 10 km blocks')}</div><div class="outcome"><span class="status-dot ${categoryTone(item.category)}"></span>${escape(categoryLabel(item.category))}</div><p class="small muted">${signed(item.residual)} photographs relative to the conditional reference. 95% interval: ${signed(item.interval_low)} to ${signed(item.interval_high)}.</p><section class="record-section"><div class="section-heading"><h3>Photographs and contrasts</h3><small>Full membership / paginated examples</small></div><div class="role-tabs" role="group" aria-label="Photographic membership role"><button type="button" data-role="joint" class="active" aria-pressed="true">A and B</button><button type="button" data-role="a_only" aria-pressed="false">A without B</button><button type="button" data-role="b_only" aria-pressed="false">B without A</button></div><div id="examples-content"><div class="loading">Assembling exact memberships…</div></div></section><section class="record-section"><div class="section-heading"><h3>Source, support and acquisition</h3></div>${patternComposition(record)}</section><section class="record-section"><div class="section-heading"><h3>Recurrence and sensitivity</h3><small>Descriptive checks</small></div>${renderChecks(record)}<p class="scope-note">${escape(record.controls?.interval_scope || 'The same exposed population was used for discovery and controls. These checks do not provide independent confirmation or certify landscape meaning.')}</p>${record.tails ? `<details><summary>Thresholds, expected counts and residuals</summary><div class="table-scroll"><table class="measure-table"><thead><tr><th>Tail</th><th>Observed</th><th>Conditional reference</th><th>Residual</th></tr></thead><tbody>${record.tails.map(t => `<tr><td>${percent(t.tail)}</td><td>${integer(t.joint)}</td><td>${integer(t.copula_expected)}</td><td>${signed(t.residual)}</td></tr>`).join('')}</tbody></table></div></details>` : ''}</section><section class="record-section"><div class="section-heading"><h3>Related patterns</h3></div><p class="small muted">These relationships describe different aspects of the evidence. Shared terms or geography do not imply identical photographs or perceptual equivalence.</p><div class="relationship-label">Shared constituents</div><div class="related-list">${related.constituents?.length ? related.constituents.slice(0, 8).map(x => relatedWithOverlap(x, id)).join('') : '<p class="small muted">No constituent relationships are available.</p>'}</div><div class="relationship-label">Similar geographic rate profiles</div><div class="related-list">${related.geography?.length ? related.geography.slice(0, 6).map(x => relatedWithOverlap(x, id, finite(x.geographic_similarity) ? `Cosine ${decimal(x.geographic_similarity, 3)}` : '')).join('') : '<p class="small muted">No geographic relationship has been returned.</p>'}</div><p class="scope-note">Shared-photograph overlap is a separate relationship. Use “Overlap” beside a related record to calculate the exact intersection with this pattern.</p><div id="overlap-result" aria-live="polite"></div></section><details class="record-section"><summary>Complete computational evidence and scope</summary><p class="scope-note">${escape(scopeText(data.scope))}</p><pre>${escape(JSON.stringify(record, null, 2))}</pre></details>`;
    state.example = {id, role: 'joint', offset: 0, limit: 6, version: 0};
    $$('[data-role]', $('#record')).forEach(button => button.addEventListener('click', () => {
      state.example.role = button.dataset.role; state.example.offset = 0;
      $$('[data-role]', $('#record')).forEach(tab => { tab.classList.toggle('active', tab === button); tab.setAttribute('aria-pressed', String(tab === button)); });
      loadExamples();
    }));
    $$('[data-overlap]', $('#record')).forEach(button => button.addEventListener('click', () => loadOverlap(id, button.dataset.overlap)));
    updateSelectedPattern(); renderMap(); loadExamples();
  }
  async function loadExamples() {
    if (!state.example || state.current?.type !== 'pattern') return;
    prunePhotoQueue();
    const spec = {...state.example}; const version = ++state.example.version;
    const container = $('#examples-content'); if (!container) return;
    container.setAttribute('aria-busy', 'true');
    try {
      const params = new URLSearchParams({role: spec.role, offset: spec.offset, limit: spec.limit});
      const data = await api(`/api/examples/${encodeURIComponent(spec.id)}?${params}`);
      if (state.current?.id !== spec.id || state.current?.type !== 'pattern' || state.example?.version !== version) return;
      container.innerHTML = `${data.items?.length ? `<div class="photo-grid">${data.items.map(x => photoCard(x)).join('')}</div>` : '<p class="empty-state">No photographs belong to this membership selection.</p>'}<div class="examples-footer"><button type="button" id="example-previous" ${spec.offset === 0 ? 'disabled' : ''}>← Previous</button><span>${data.total ? `${integer(spec.offset + 1)}–${integer(Math.min(spec.offset + spec.limit, data.total))} of ${integer(data.total)}` : '0 observations'}</span><button type="button" id="example-next" ${spec.offset + spec.limit >= data.total ? 'disabled' : ''}>Next →</button></div><p class="selection-rule">${escape(scopeText(data.selection_rule) || 'Exact membership, returned in the server’s recorded order. Missing photographs retain their positions.')}</p>`;
      $('#example-previous').addEventListener('click', () => { state.example.offset = Math.max(0, state.example.offset - state.example.limit); loadExamples(); });
      $('#example-next').addEventListener('click', () => { state.example.offset += state.example.limit; loadExamples(); });
      loadPhotos(data.items);
    } catch (error) { if (state.example?.version === version) container.innerHTML = `<div class="error-state">${escape(error.message)}<button type="button" id="retry-examples">Retry examples</button></div>`; $('#retry-examples')?.addEventListener('click', loadExamples); }
    finally { container.removeAttribute('aria-busy'); }
  }
  async function openImage(id, version) {
    const data = await api(`/api/image/${encodeURIComponent(id)}`);
    if (version !== state.recordVersion) return;
    const image = data.image || {}; const profile = data.profile || [], patterns = data.patterns || [];
    state.current = {type: 'image', id, data}; state.geography = null; state.selectedBlocks = new Set(image.block !== undefined ? [String(image.block)] : []);
    $('#record').innerHTML = `<div class="record-topline"><p class="eyebrow">Photograph evidence / ${escape(id)}</p><a href="/api/export/image/${encodeURIComponent(id)}" download>Export evidence JSON ↓</a><button type="button" class="text-button" id="copy-image-link">Copy record link ↗</button></div><h2 class="record-heading">One observation.<br>A network of relationships.</h2>${photoCard({...image, global_index: Number(id)}, true)}<dl class="metadata-list"><dt>Capture</dt><dd>${escape(image.capture_id ?? 'Unavailable')}</dd><dt>Source</dt><dd>${escape(image.source || 'Unavailable')}</dd><dt>Retained support</dt><dd>${finite(image.n_usable ?? image.support) ? `${integer(image.n_usable ?? Number(image.support) * 64)} of 64 cells` : 'Unavailable'}</dd><dt>Acquisition</dt><dd>${escape(image.group_id ?? 'Unavailable')}</dd><dt>LV95 location</dt><dd>${finite(image.e) && finite(image.n) ? `${decimal(image.e, 1)} E / ${decimal(image.n, 1)} N` : 'Unavailable'}</dd><dt>Observed block</dt><dd>${image.block !== undefined ? `<a href="#place=${encodeURIComponent(image.block)}">${escape(image.block)} ↗</a>` : 'Unavailable'}</dd></dl><section class="record-section"><div class="section-heading"><h3>Measured visual profile</h3><small>Existing axis scores</small></div><p class="small muted">Terms are associations with a signed direction, not a literal caption of this photograph. A tail flag identifies the primary membership threshold.</p><p class="scope-note">${escape(data.profile_order || '')}</p><div id="profile-content">${renderProfile(profile.slice(0, 12))}</div>${profile.length > 12 ? `<button type="button" id="more-profile" class="text-button">Show all ${integer(profile.length)} returned directions ↓</button>` : ''}</section><section class="record-section"><div class="section-heading"><h3>Patterns expressed here</h3><small>${integer(data.pattern_count ?? patterns.length)} memberships</small></div><p class="small muted">Open a combination to inspect other member photographs and constituent-only contrasts. These are shared memberships, not a claim of nearest-image similarity.</p><div id="image-patterns" class="related-list">${patterns.length ? patterns.slice(0, 12).map(x => patternLink(x)).join('') : '<p class="empty-state">This photograph does not express any pattern returned by the current inventory.</p>'}</div>${patterns.length > 12 ? `<button type="button" id="more-image-patterns" class="text-button">Show all ${integer(patterns.length)} returned memberships ↓</button>` : ''}</section><section class="record-section"><div class="section-heading"><h3>Where the axis score comes from</h3><small>On-demand additive cell contributions</small></div><p class="small muted">Inspect one direction across the model’s retained 8 × 8 crop cells. This preserves the observed crop footprint and does not simulate hiding image parts.</p><div class="attribution-controls"><label for="attribution-axis">Measured direction<select id="attribution-axis" aria-label="Measured direction">${profile.map(row => `<option value="${escape(row.axis)}">Axis ${escape(row.axis_number ?? Number(row.axis) + 1)} · ${escape(termText(row.terms, 3))}</option>`).join('')}</select></label><button type="button" id="calculate-attribution">Calculate contributions</button></div><div id="attribution-result" aria-live="polite"><p class="scope-note">Calculated locally on request from the existing model and this capture’s sparse evidence. The cell grid is shown separately from the photograph.</p></div></section><p class="scope-note">${escape(scopeText(data.scope))}</p>`;
    $('#copy-image-link').addEventListener('click', copyLink);
    $('#calculate-attribution').addEventListener('click', () => loadAttribution(id, $('#attribution-axis').value));
    $('#attribution-axis').addEventListener('change', () => { $('#attribution-result').innerHTML = '<p class="scope-note">Direction changed. Calculate contributions for the selected axis.</p>'; });
    $('#more-profile')?.addEventListener('click', event => { $('#profile-content').innerHTML = renderProfile(profile); event.currentTarget.remove(); });
    $('#more-image-patterns')?.addEventListener('click', event => { $('#image-patterns').innerHTML = patterns.map(x => patternLink(x)).join(''); event.currentTarget.remove(); });
    loadPhotos([{...image, global_index: Number(id)}]); updateSelectedPattern(); renderMap();
  }
  function renderProfile(profile) {
    return profile.length ? profile.map(row => `<div class="profile-row"><span class="mono">Axis ${escape(row.axis_number ?? (Number(row.axis) + 1))}<br><span class="muted">${escape(row.pole || '')}</span></span><span class="profile-terms">${escape(termText(row.terms, 5) || 'No measured terms available')}</span><span class="profile-score">${decimal(row.score, 4)}${row.tail_active ? '<br><small class="muted">10% tail</small>' : ''}</span></div>`).join('') : '<p class="small muted">No axis profile was returned.</p>';
  }
  async function loadAttribution(id, axis) {
    const target = $('#attribution-result'), button = $('#calculate-attribution');
    if (!target || !button) return;
    const selection = `${id}/${axis}`; target.dataset.selection = selection;
    button.disabled = true; button.textContent = 'Calculating…';
    target.innerHTML = '<div class="loading">Reading this capture’s sparse evidence and checking the additive score…</div>';
    try {
      const result = await api(`/api/attribution/${encodeURIComponent(id)}?${new URLSearchParams({axis})}`);
      if (state.current?.type !== 'image' || String(state.current.id) !== String(id) || target.dataset.selection !== selection || $('#attribution-axis')?.value !== String(axis)) return;
      const cells = result.view?.cell_values;
      if (result.status !== 'available' || !Array.isArray(cells) || cells.length !== 64) {
        target.innerHTML = `<div class="evidence-notice"><strong>${result.status === 'busy' ? 'The calculation is busy.' : 'Cell contributions are unavailable.'}</strong> ${escape(result.reason || result.message || 'No verified contribution grid was returned. No substitute explanation is shown.')}</div>`;
        return;
      }
      const admitted = cells.filter(finite), sum = admitted.reduce((a, b) => a + Number(b), 0), max = Math.max(...admitted.map(v => Math.abs(Number(v))), 1e-12);
      const exact = result.view.projection, offset = result.offset;
      const cellColor = value => {
        const t = Math.sqrt(Math.abs(Number(value)) / max), base = [244,242,235], end = Number(value) >= 0 ? [45,86,70] : [168,76,55];
        return `rgb(${base.map((v, i) => Math.round(v + (end[i] - v) * t)).join(',')})`;
      };
      target.innerHTML = `<div class="attribution-layout"><div><div class="cell-grid" role="img" aria-label="Signed additive cell contributions to axis ${escape(result.axis_number)}; gray hatched cells are outside retained support">${cells.map((value, index) => {
        const label = `Row ${Math.floor(index / 8) + 1}, column ${index % 8 + 1}: ${finite(value) ? decimal(value, 8) : 'not retained'}`;
        return finite(value) ? `<span style="background:${cellColor(value)};color:${Math.abs(Number(value)) / max > .35 ? '#fff' : '#666d62'}" title="${escape(label)}">${Number(value) >= 0 ? '+' : '−'}</span>` : `<span class="omitted" title="${escape(label)}">·</span>`;
      }).join('')}</div><div class="cell-legend"><span class="negative">− lowers score</span><span class="positive">+ raises score</span></div><p class="attribution-caption">Axis ${escape(result.axis_number)} · ${integer(result.view.n_usable)} retained cells. Rows run top to bottom in the model crop; this is not a photographic overlay.</p></div><div><dl class="attribution-values"><dt>Cell sum</dt><dd>${decimal(sum, 7)}</dd><dt>Axis offset</dt><dd>${decimal(offset, 7)}</dd><dt class="total">Recomputed score</dt><dd class="total">${decimal(exact, 7)}</dd><dt>Stored score (float16)</dt><dd>${decimal(result.stored_score, 7)}</dd><dt>Additive check error</dt><dd>${finite(result.validation?.additive_max_error) ? Number(result.validation.additive_max_error).toExponential(2) : '—'}</dd><dt>Calculation</dt><dd>${decimal(result.seconds, 2)} s${result.cache_hit ? ' · cached' : ''}</dd></dl></div></div><p class="scope-note">${escape(result.meaning || 'Signed additive retained-cell score with the observed crop footprint fixed. It is not occlusion importance.')}</p><details><summary>Exact cell values and numerical checks</summary><div class="table-scroll"><table class="measure-table"><thead><tr><th>Crop row / column</th><th>Contribution</th></tr></thead><tbody>${cells.map((value, index) => `<tr><td>${Math.floor(index / 8) + 1} / ${index % 8 + 1}</td><td>${finite(value) ? decimal(value, 10) : 'Not retained'}</td></tr>`).join('')}</tbody></table></div><pre>${escape(JSON.stringify({validation: result.validation, model: result.provenance?.model}, null, 2))}</pre></details>`;
    } catch (error) { if (target.dataset.selection === selection) target.innerHTML = `<div class="error-state">${escape(error.message)}</div>`; }
    finally { if (button.isConnected) { button.disabled = false; button.textContent = 'Calculate contributions'; } }
  }
  async function copyLink() {
    try { await navigator.clipboard.writeText(location.href); toast('Record link copied.'); } catch { toast('Copy the address from the browser to preserve this record.'); }
  }
  function placeHeading(blocks) { return blocks.length === 1 ? `Observed block ${blocks[0]}` : `${integer(blocks.length)} observed blocks`; }
  function blockIDs(blocks) { return (blocks || []).map(block => String(typeof block === 'object' ? block.id : block)); }
  async function openPlace(ids, version) {
    const data = await api(`/api/place?${new URLSearchParams({blocks: ids.join(',')})}`);
    if (version !== state.recordVersion) return;
    const selected = blockIDs(data.blocks?.length ? data.blocks : ids);
    state.current = {type: 'place', ids: selected, data}; state.geography = null; state.selectedBlocks = new Set(selected);
    const patterns = data.patterns || [], examples = data.examples || [];
    $('#record').innerHTML = `<div class="record-topline"><p class="eyebrow">Place evidence / 10 km observation scale</p><button type="button" class="text-button" id="copy-place-link">Copy record link ↗</button></div><h2 class="record-heading">${escape(placeHeading(selected))}</h2><p class="record-deck">A description of photographs observed in the selected LV95 blocks. These block boundaries are an explicit reporting scale, not inferred landscape boundaries.</p><div class="metric-row">${metric(data.views, 'supported photographs')}${metric(data.captures, 'distinct captures')}${metric(data.groups, 'acquisition groups')}${metric(selected.length, 'selected blocks')}</div><div class="place-actions"><button type="button" id="place-to-a">Use as area A</button><button type="button" id="place-to-b">Use as area B</button></div><section class="record-section"><div class="section-heading"><h3>Photographic coverage</h3></div>${sourceChart(data.sources)}<p class="scope-note">Rates below use photographed observations, so source, route and capture support can influence a place’s profile.</p></section><section class="record-section"><div class="section-heading"><h3>Patterns observed here</h3><small>Local and national rates</small></div><div id="place-pattern-table"></div><p class="scope-note">All returned pattern records are available through these pages. Rates use all supported photographs in the selected area.</p></section>${examples.length ? `<section class="record-section"><div class="section-heading"><h3>Photographs in this area</h3></div><div class="photo-grid">${examples.map(x => photoCard(x)).join('')}</div><p class="selection-rule">${escape(scopeText(data.selection_rule) || 'Reproducible corpus entry points, not a representative landscape sample. Source and support remain visible.')}</p></section>` : ''}<details class="record-section"><summary>Selected blocks and scope</summary><p class="scope-note">${escape(scopeText(data.scope))}</p><pre>${escape(JSON.stringify({blocks: selected, views: data.views, captures: data.captures, groups: data.groups, sources: data.sources}, null, 2))}</pre></details>`;
    $('#copy-place-link').addEventListener('click', copyLink);
    $('#place-to-a').addEventListener('click', () => { state.left = new Set(selected); updateTray(); renderMap(); toast('Place added as area A.'); });
    $('#place-to-b').addEventListener('click', () => { state.right = new Set(selected); updateTray(); renderMap(); toast('Place added as area B.'); });
    renderPlacePatterns(patterns, 0); loadPhotos(examples); updateSelectedPattern(); renderMap();
  }
  async function openComparison(left, right, version) {
    const data = await api(`/api/compare?${new URLSearchParams({left: left.join(','), right: right.join(',')})}`);
    if (version !== state.recordVersion) return;
    state.left = new Set(left); state.right = new Set(right); state.selectedBlocks.clear(); state.geography = null;
    state.current = {type: 'compare', left, right, data};
    const differences = data.differences || [], l = data.left || {}, r = data.right || {};
    $('#record').innerHTML = `<div class="record-topline"><p class="eyebrow">Comparison evidence / two observed areas</p><button type="button" class="text-button" id="copy-compare-link">Copy comparison link ↗</button></div><h2 class="record-heading">What differs between<br>these observations?</h2><p class="record-deck">Pattern membership rates in two sets of observed 10 km blocks. The comparison retains each area’s coverage and source composition.</p><div class="comparison-head"><div class="comparison-area"><p class="eyebrow">Area A / ${integer(left.length)} blocks</p><strong>${integer(l.views)}</strong><p>photographs · ${integer(l.captures)} captures</p><a class="text-button" href="#place=${encodeURIComponent(left.join(','))}">Open area A ↗</a></div><div class="comparison-area b"><p class="eyebrow">Area B / ${integer(right.length)} blocks</p><strong>${integer(r.views)}</strong><p>photographs · ${integer(r.captures)} captures</p><a class="text-button" href="#place=${encodeURIComponent(right.join(','))}">Open area B ↗</a></div></div><section class="record-section"><div class="section-heading"><h3>Coverage before interpretation</h3></div><p class="small">Area A</p>${sourceChart(l.sources)}<p class="small" style="margin-top:17px">Area B</p>${sourceChart(r.sources)}</section><section class="record-section"><div class="section-heading"><h3>Measured rate differences</h3><small>A minus B · percentage points</small></div><div id="comparison-pattern-table"></div><div id="comparison-sensitivity" class="sensitivity-panel" aria-live="polite"><div class="loading">Assembling source and support sensitivity…</div></div></section><div class="evidence-notice"><strong>A descriptive comparison of photographed observations.</strong> The main table gives raw rates. The sensitivity record separately changes capture weights and shared source/support composition. Neither provides a land-area prevalence estimate, causal effect or place-specific confidence interval.</div><section class="record-section"><div class="section-heading"><h3>Photographic entry points</h3></div><p class="small">Area A</p><div class="photo-grid">${(l.examples || []).map(x => photoCard(x)).join('') || '<p class="small muted">No examples returned.</p>'}</div><p class="small" style="margin-top:20px">Area B</p><div class="photo-grid">${(r.examples || []).map(x => photoCard(x)).join('') || '<p class="small muted">No examples returned.</p>'}</div><p class="selection-rule">These are place entry points. Open a pattern for its membership definition and exact contrasts.</p></section><details class="record-section"><summary>Selection and comparison scope</summary><p class="scope-note">${escape(scopeText(data.scope))}</p><pre>${escape(JSON.stringify({area_a: left, area_b: right, shared_blocks: left.filter(x => right.includes(x))}, null, 2))}</pre></details>`;
    $('#copy-compare-link').addEventListener('click', copyLink); renderComparisonPatterns(differences, 0, left, right); if (differences.length) loadContrast(differences[0].id, left, right); else $('#comparison-sensitivity').innerHTML = '<p class="small muted">No pattern is available for comparison sensitivity.</p>'; updateTray(); updateSelectedPattern(); renderMap(); loadPhotos([...(l.examples || []), ...(r.examples || [])]);
  }
  function renderMap() {
    const blocks = state.summary?.blocks || [];
    if (!blocks.length) { $('#map-container').innerHTML = '<div class="empty-state">No geographic coverage was returned.</div>'; return; }
    const valid = blocks.filter(block => finite(block.e) && finite(block.n));
    if (!valid.length) { $('#map-container').innerHTML = '<div class="empty-state">No valid LV95 block locations are available.</div>'; return; }
    const overlay = new Map((state.geography || []).map(row => [String(row.id), row]));
    const isPattern = state.current?.type === 'pattern';
    const minE = Math.min(...valid.map(b => Number(b.e))) - 12000, maxE = Math.max(...valid.map(b => Number(b.e))) + 12000;
    const minN = Math.min(...valid.map(b => Number(b.n))) - 12000, maxN = Math.max(...valid.map(b => Number(b.n))) + 12000;
    const width = 420, height = 320, pad = 18;
    const scale = Math.min((width - 2 * pad) / (maxE - minE), (height - 2 * pad) / (maxN - minN));
    const xOffset = (width - (maxE - minE) * scale) / 2, yOffset = (height - (maxN - minN) * scale) / 2;
    const x = e => xOffset + (Number(e) - minE) * scale;
    const y = n => height - yOffset - (Number(n) - minN) * scale;
    const values = valid.map(block => isPattern ? Number(overlay.get(String(block.id))?.rate || 0) : Number(block.views || 0));
    const maxValue = Math.max(...values, 1e-9);
    const color = value => { const t = isPattern ? Math.sqrt(value / maxValue) : Math.log1p(value) / Math.log1p(maxValue); const start = [223,232,215], end = [45,86,70]; return `rgb(${start.map((v, i) => Math.round(v + (end[i] - v) * t)).join(',')})`; };
    const grid = [];
    for (let e = Math.ceil(minE / 50000) * 50000; e < maxE; e += 50000) grid.push(`<line class="map-gridline" x1="${x(e)}" x2="${x(e)}" y1="12" y2="${height - 12}"/>`);
    for (let n = Math.ceil(minN / 50000) * 50000; n < maxN; n += 50000) grid.push(`<line class="map-gridline" y1="${y(n)}" y2="${y(n)}" x1="12" x2="${width - 12}"/>`);
    const radius = Math.max(2.5, Math.min(4.6, scale * 4300));
    const dots = valid.map((block, i) => {
      const id = String(block.id), overlayBlock = overlay.get(id);
      const description = `Block ${id}: ${integer(block.views)} observed photographs${isPattern ? `, ${integer(overlayBlock?.matches || 0)} pattern members (${percent(overlayBlock?.rate || 0)})` : ''}`;
      return `<circle class="map-block${state.selectedBlocks.has(id) ? ' selected' : ''}${state.left.has(id) ? ' area-left' : ''}${state.right.has(id) ? ' area-right' : ''}" cx="${x(block.e)}" cy="${y(block.n)}" r="${radius}" fill="${color(values[i])}" tabindex="0" role="button" data-block="${escape(id)}" aria-label="${escape(description)}"><title>${escape(description)}</title></circle>`;
    }).join('');
    $('#map-container').innerHTML = `<svg viewBox="0 0 ${width} ${height}" aria-label="${isPattern ? 'Pattern membership rates' : 'Photographic coverage'} across observed Swiss 10 kilometre blocks"><g aria-hidden="true">${grid.join('')}<text class="map-label" x="14" y="20">LV95 · EPSG:2056</text><text class="map-label" x="${width - 35}" y="20">N ↑</text><line x1="20" x2="${20 + 50000 * scale}" y1="${height - 23}" y2="${height - 23}" stroke="#78856e" stroke-width="1"/><text class="map-label" x="20" y="${height - 10}">50 km</text></g>${dots}</svg>`;
    $('#map-description').textContent = isPattern ? `Within-block photograph membership rate for ${state.current.id}. Select a block to inspect its observations.` : 'Photographic coverage in Swiss LV95 coordinates. Select a block to open its place record.';
    $('#map-legend').innerHTML = `<span>${isPattern ? '0%' : 'Fewer'}</span><span class="legend-ramp" aria-hidden="true"></span><span>${isPattern ? `${percent(maxValue)} members` : 'More photographs · log scale'}</span>`;
    $('#map-status').textContent = state.selectedBlocks.size ? `Selected: ${[...state.selectedBlocks].join(', ')}` : `${integer(valid.length)} observed blocks. ${state.mapMode === 'inspect' ? 'Select one to inspect.' : `Select blocks for area ${state.mapMode === 'left' ? 'A' : 'B'}.`}`;
    $$('.map-block').forEach(dot => {
      dot.addEventListener('click', () => selectBlock(dot.dataset.block));
      dot.addEventListener('keydown', event => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); selectBlock(dot.dataset.block); } });
      dot.addEventListener('mouseenter', () => { $('#map-status').textContent = dot.getAttribute('aria-label'); });
      dot.addEventListener('focus', () => { $('#map-status').textContent = dot.getAttribute('aria-label'); });
    });
  }
  function selectBlock(id) {
    if (state.mapMode === 'inspect') { location.hash = `place=${encodeURIComponent(id)}`; return; }
    const target = state[state.mapMode];
    const other = state[state.mapMode === 'left' ? 'right' : 'left'];
    if (!target.has(id) && other.has(id)) { toast('This block is already in the other area. Remove it there before adding it here.'); return; }
    if (target.has(id)) target.delete(id); else target.add(id);
    updateTray(); renderMap();
  }
  function updateTray() {
    for (const key of ['left', 'right']) {
      const ids = [...state[key]];
      $(`#${key}-selection`).textContent = ids.length ? `${ids.length} block${ids.length === 1 ? '' : 's'} · ${ids.slice(0, 3).join(', ')}${ids.length > 3 ? '…' : ''}` : 'No blocks selected';
      $(`#${key}-selection`).title = ids.join(', ');
    }
    const shared = [...state.left].some(id => state.right.has(id));
    $('#compare-button').disabled = !state.left.size || !state.right.size || shared;
    $('#compare-button').title = shared ? 'Remove shared blocks: areas A and B must be disjoint.' : '';
    if (shared) toast('Areas A and B share blocks. Remove the overlap before comparing them.');
  }
  async function route() {
    if (!state.summary) return;
    prunePhotoQueue();
    const version = ++state.recordVersion;
    const params = new URLSearchParams(location.hash.slice(1));
    const pattern = params.get('pattern'), image = params.get('image'), place = params.get('place');
    state.example = null;
    if (!pattern && image === null && !place && !params.has('left')) {
      state.current = {type: 'overview'}; overview(); updateSelectedPattern(); return;
    }
    $('#record').innerHTML = '<div class="loading record-loading">Assembling the evidence record…</div>';
    try {
      if (pattern) await openPattern(pattern, version);
      else if (image !== null) { if (!/^\d+$/.test(image)) throw new Error('A global image ID must be a non-negative integer.'); await openImage(image, version); }
      else if (place) await openPlace(place.split(',').filter(Boolean), version);
      else if (params.has('left')) {
        const left = (params.get('left') || '').split(',').filter(Boolean), right = (params.get('right') || '').split(',').filter(Boolean);
        if (!left.length || !right.length) throw new Error('Select at least one observed block in each area.');
        await openComparison(left, right, version);
      }
    } catch (error) { if (version === state.recordVersion) recordError(error); }
  }
  function bindEvents() {
    let searchTimer;
    $('#pattern-search').addEventListener('input', () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => loadPatterns(true), 220); });
    $('#category-filter').addEventListener('change', () => loadPatterns(true));
    $('#sort-filter').addEventListener('change', () => loadPatterns(true));
    $('#previous-page').addEventListener('click', () => { state.offset = Math.max(0, state.offset - state.limit); loadPatterns(); });
    $('#next-page').addEventListener('click', () => { state.offset += state.limit; loadPatterns(); });
    $('#open-photo').addEventListener('click', () => $('#photo-dialog').showModal());
    $('#about-button').addEventListener('click', () => $('#about-dialog').showModal());
    $$('[data-close]').forEach(button => button.addEventListener('click', () => document.getElementById(button.dataset.close).close()));
    $$('dialog').forEach(dialog => dialog.addEventListener('click', event => { if (event.target === dialog) { const rect = dialog.getBoundingClientRect(); if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close(); } }));
    $('#photo-form').addEventListener('submit', event => { event.preventDefault(); const id = $('#photo-id').value.trim(); if (!/^\d+$/.test(id)) { toast('Enter a non-negative global image ID.'); return; } $('#photo-dialog').close(); location.hash = `image=${encodeURIComponent(id)}`; });
    $('#block-form').addEventListener('submit', event => { event.preventDefault(); const id = $('#block-id').value.trim(); if (!(state.summary?.blocks || []).some(block => String(block.id) === id)) { toast('That block ID is not in the observed geographic inventory.'); return; } location.hash = `place=${encodeURIComponent(id)}`; });
    $$('[data-mode]').forEach(button => button.addEventListener('click', () => { state.mapMode = button.dataset.mode; $$('[data-mode]').forEach(other => { other.classList.toggle('active', other === button); other.setAttribute('aria-pressed', String(other === button)); }); renderMap(); }));
    $$('[data-clear]').forEach(button => button.addEventListener('click', () => { state[button.dataset.clear].clear(); updateTray(); renderMap(); }));
    $('#compare-button').addEventListener('click', () => { if (!state.left.size || !state.right.size) return; location.hash = new URLSearchParams({left: [...state.left].join(','), right: [...state.right].join(',')}).toString(); });
    window.addEventListener('hashchange', () => { route(); if (window.innerWidth <= 720) $('#record').scrollIntoView({behavior: 'smooth', block: 'start'}); });
  }
  async function start() {
    bindEvents();
    try {
      const summary = await api('/api/summary'); state.summary = summary;
      $('#population-strip').innerHTML = `<span><strong>${integer(summary.population?.rows)}</strong> supported photographs</span><span><strong>${integer(summary.population?.captures)}</strong> captures</span><span><strong>${integer(summary.patterns)}</strong> pattern records</span><span><strong>${integer(summary.population?.geographic_blocks ?? summary.blocks?.length)}</strong> observed 10 km blocks</span>`;
      const categories = Array.isArray(summary.categories) ? summary.categories.map(item => typeof item === 'string' ? {id: item} : {id: item.id ?? item.category, count: item.count}) : Object.entries(summary.categories || {}).map(([id, count]) => ({id, count}));
      categories.forEach(category => { const option = document.createElement('option'); option.value = category.id; option.textContent = `${categoryLabel(category.id)}${finite(category.count) ? ` (${integer(category.count)})` : ''}`; $('#category-filter').appendChild(option); });
      await Promise.all([loadPatterns(), route()]);
      if (location.hash && window.innerWidth <= 720) $('#record').scrollIntoView({block: 'start'});
    } catch (error) {
      $('#population-strip').textContent = 'The national index is unavailable.';
      $('#record').innerHTML = `<div class="error-state"><h2>The index could not be loaded.</h2><p>${escape(error.message)}</p><button type="button" id="reload-app">Reload the workspace</button></div>`;
      $('#reload-app').addEventListener('click', () => location.reload());
      $('#pattern-list').innerHTML = '<p class="empty-state">The inventory requires a connection to the local index server.</p>';
      $('#map-container').innerHTML = '<p class="empty-state">Geographic coverage is unavailable.</p>';
    }
  }
  start();
})();
