/* Exact-capture photographic evidence; independent from the national score pool. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const state = {manifest: null, photos: new Map(), gallery: [], galleryMetrics: new Map(),
    national: null, nationalRecords: new Map(), nationalIssue: null,
    bundles: new Map(), capture: null, tau: 4, radius: 1, request: 0};
  const number = (x, digits = 1) => Number(x).toLocaleString(undefined, {maximumFractionDigits: digits});
  const node = (tag, text, className) => {
    const e = document.createElement(tag);
    if (text !== undefined) e.textContent = text;
    if (className) e.className = className;
    return e;
  };
  const queryName = r => `Capture ${r.capture_id}`;
  function indexValue(value, fallback, max) {
    const n = Number(value);
    return value !== null && Number.isInteger(n) && n >= 0 && n <= max ? n : fallback;
  }
  async function fetchJSON(url) {
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Could not load ${url} (${response.status}).`);
    return response.json();
  }
  function imageElement(photo) {
    if (photo.panorama) {
      const img = node('img');
      img.src = photo.panorama.url;
      img.alt = `Stitched views from capture ${photo.capture_id}`;
      img.loading = 'lazy';
      img.width = photo.panorama.width;
      img.height = photo.panorama.height;
      return img;
    }
    const t = photo.thumbnail;
    const e = node('span', undefined, 'sprite');
    e.setAttribute('role', 'img');
    e.setAttribute('aria-label', `Photograph from capture ${photo.capture_id}`);
    e.style.backgroundImage = `url("${t.url}")`;
    e.style.backgroundSize = `${100 * t.sheet_width / t.width}% ${100 * t.sheet_height / t.height}%`;
    e.style.backgroundPosition = `${t.sheet_width > t.width ? 100 * t.x / (t.sheet_width - t.width) : 0}% ${t.sheet_height > t.height ? 100 * t.y / (t.sheet_height - t.height) : 0}%`;
    return e;
  }
  function photoButton(photo) {
    const button = node('button', undefined, 'photo');
    button.type = 'button';
    button.setAttribute('aria-label', `Enlarge photograph from capture ${photo.capture_id}`);
    button.append(imageElement(photo));
    button.addEventListener('click', () => {
      const figure = $('photo-dialog').querySelector('figure');
      const visual = node('div', undefined, 'photo');
      visual.append(imageElement(photo));
      figure.replaceChildren(visual, node('figcaption', `${queryName(photo)}. ${photo.panorama ? 'Four stitched views from this capture; orientation is not guaranteed. ' : ''}${identityText(photo)}`));
      $('photo-dialog').showModal();
    });
    return button;
  }
  function identityText(photo) {
    const identity = photo.identity_status === 'equivalent_not_identical'
      ? 'The catalog identifies equivalent corrected imagery, rather than identical original embedding pixels.'
      : 'The photograph is linked to this exact recorded capture.';
    return identity + (!photo.panorama && photo.supported_views > 1
      ? ` This single image illustrates a profile averaged across ${photo.supported_views} supported views of the capture.` : '');
  }
  function mapURL(photo) {
    const p = new URLSearchParams({e: photo.e.toFixed(1), n: photo.n.toFixed(1), width: '15',
      layers: 'imagery,current-recurrence', v_tau: String(state.tau), v_radius: String(state.radius)});
    return `/#/atlas?${p}`;
  }
  function renderCard(match, weighted = false) {
    const photo = state.photos.get(match.capture_id);
    if (!photo) throw new Error(`Missing photograph identity for capture ${match.capture_id}.`);
    const tau = state.manifest.tau[state.tau];
    const affinity = match.affinity ?? Math.exp(-Math.LN2 * match.native_distance ** 2 / tau ** 2);
    const card = node('article', undefined, 'match-card');
    const metrics = node('div', undefined, 'metrics');
    metrics.append(node('strong', `Affinity ${number(100 * affinity)} / 100`),
      node('span', `${number(match.geographic_distance_km, 0)} km away`));
    const source = node('p', queryName(photo), 'source');
    const actions = node('div', undefined, 'actions');
    const compare = node('button', 'Compare from here');
    compare.type = 'button';
    compare.addEventListener('click', () => { state.capture = photo.capture_id; render(); });
    const map = node('a', 'Map ↗'); map.href = mapURL(photo);
    actions.append(compare, map);
    const detail = node('details'); detail.append(node('summary', 'Measurement and image details'));
    detail.append(node('p', `Full-profile distance ${number(match.native_distance, 5)}. ${identityText(photo)}`));
    if (weighted) detail.append(node('p', `Illustration selected near cumulative weight quantile ${number(100 * match.target_quantile)}%. ${match.quantile_displacement > 0 ? 'A repeated selection was replaced by the closest unused weight interval.' : ''}`));
    card.append(photoButton(photo), metrics, source, actions, detail);
    return card;
  }
  function selectOptions() {
    const select = $('query-select');
    const featured = new Set(state.gallery.map(x => x.capture_id));
    for (const [label, rows] of [
      ['Existing 24-photograph comparison', state.gallery.map(x => state.photos.get(x.capture_id))],
      ['Other available photographs', [...state.photos.values()].filter(x => !featured.has(x.capture_id))]
    ]) {
      const group = node('optgroup'); group.label = label;
      for (const r of rows) {
        if (!r || !state.manifest.query_files[String(r.capture_id)]) continue;
        const option = node('option', queryName(r)); option.value = r.capture_id; group.append(option);
      }
      select.append(group);
    }
    const gallery = $('gallery');
    for (const [i, row] of state.gallery.entries()) {
      const photo = state.photos.get(row.capture_id);
      if (!photo || !state.manifest.query_files[String(photo.capture_id)]) continue;
      const button = node('button', undefined, 'gallery-card'); button.type = 'button';
      button.dataset.capture = photo.capture_id;
      button.setAttribute('aria-label', `Compare illustration ${i + 1}, ${queryName(photo)}`);
      const visual = node('span', undefined, 'gallery-image'); visual.append(imageElement(photo));
      button.append(visual, node('span', `${String(i + 1).padStart(2, '0')} · Capture ${photo.capture_id}`));
      button.addEventListener('click', () => {state.capture = photo.capture_id; render(); window.scrollTo({top: 0, behavior: 'smooth'});});
      gallery.append(button);
    }
  }
  function updateURL() {
    const u = new URL(location.href);
    u.searchParams.set('capture', state.capture);
    u.searchParams.set('tau', state.tau);
    u.searchParams.set('radius', state.radius);
    history.replaceState(null, '', u);
  }
  function nationalScore(photo) {
    const box = $('national-score');
    const r = state.nationalRecords.get(photo.capture_id);
    if (!r) {
      box.replaceChildren(node('p', state.nationalIssue
        ? 'The national-reference score could not be loaded here. The photograph comparisons below remain a separate illustration pool.'
        : 'This photograph is outside the fixed gallery score panel. Use the map to inspect its area’s national-reference results; the photograph-pool average below does not replace them.'));
      return;
    }
    const score = r.affinity?.[state.tau]?.[state.radius];
    if (!r.inside_domain || !Number.isFinite(score)) {
      box.replaceChildren(node('p', 'No national-reference score is available for this capture and setting.'));
      return;
    }
    const title = node('p', 'National-reference visual resemblance');
    const value = node('strong', `${Number(score).toPrecision(4)} / 1`);
    value.style.fontSize = '23px'; value.style.color = 'var(--accent)';
    const line = node('p'); line.append(value);
    const detail = node('details'); detail.append(node('summary', 'Reference support and calculation'));
    const count = r.reference_count[state.radius];
    const ess = r.ess[state.tau][state.radius];
    const se = r.se[state.tau][state.radius];
    detail.append(node('p', `${number(count, 0)} of the ${number(state.national.reference_captures, 0)} statistical reference captures remain beyond ${state.manifest.radii_km[state.radius]} km after self and known-group exclusions. This is the same per-capture calculation used by the national map, not the photograph-pool average.`));
    detail.append(node('p', `Effective weighted reference support: ${Number.isFinite(ess) ? number(ess, 1) : 'unavailable'} captures. Reference-sampling standard error: ${Number.isFinite(se) ? Number(se).toPrecision(3) : 'unavailable'}. These describe numerical support, not independent landscapes or confidence in perceived sameness.`));
    box.replaceChildren(title, line, detail);
  }
  async function render() {
    const request = ++state.request;
    $('status').classList.remove('error');
    $('status').textContent = 'Loading the measured photographic alternatives…';
    $('query-select').value = state.capture;
    $('tau').value = state.tau;
    $('radius').value = state.radius;
    const tau = state.manifest.tau[state.tau];
    const radius = state.manifest.radii_km[state.radius];
    $('tau-label').textContent = `${number(tau / state.manifest.sigma, 3)} × reference distance`;
    $('radius-label').textContent = `${radius} km apart`;
    updateURL();
    try {
      const file = state.manifest.query_files[String(state.capture)];
      if (!file) {
        const requested = state.photos.get(Number(state.capture));
        throw new Error(requested?.inside_switzerland === false
          ? `Capture ${state.capture} falls outside the official Swiss boundary and has no comparison here. Choose another photograph to continue.`
          : `Requested capture ${state.capture} has no comparison in this illustration collection. Choose another photograph to continue.`);
      }
      if (!state.bundles.has(file)) state.bundles.set(file, fetchJSON(file));
      const bundle = await state.bundles.get(file);
      if (bundle.identity !== state.manifest.identity) throw new Error('Photograph comparison version mismatch. Reload this page.');
      if (request !== state.request) return;
      const comparison = bundle.queries[String(state.capture)];
      const photo = state.photos.get(state.capture);
      const row = comparison.radii[state.radius];
      const tolerance = row.tolerances[state.tau];
      $('query-photo').replaceChildren(photoButton(photo), node('figcaption', `${photo.panorama ? 'Four stitched views from the same capture. ' : ''}${identityText(photo)}`));
      $('query-title').textContent = `Capture ${photo.capture_id}`;
      $('query-source').textContent = `Swiss coordinates E ${number(photo.e, 0)}, N ${number(photo.n, 0)}`;
      $('query-detail').textContent = `${number(row.eligible_photo_count, 0)} available comparison photographs remain beyond ${radius} km after excluding this capture and its known acquisition group.`;
      $('query-map').href = mapURL(photo);
      nationalScore(photo);
      const old = state.galleryMetrics.get(photo.capture_id);
      $('old-score').hidden = !old;
      if (old) {
        const p = node('p'); p.append(node('strong', `${number(old.effective_area_km2, 0)} km²`), document.createTextNode(' effective area in the location-uncertainty model.'));
        $('old-score').replaceChildren(p, node('p', 'That model asks where this profile could occur. Here, the photographs show which measured appearances recur elsewhere.'));
      }
      $('nearest').replaceChildren(...row.nearest.map(m => renderCard(m)));
      $('weighted').replaceChildren(...tolerance.examples.map(m => renderCard(m, true)));
      if (!row.nearest.length) $('nearest').append(node('p', 'No available photograph meets this distance and acquisition exclusion.', 'empty'));
      if (!tolerance.examples.length) $('weighted').append(node('p', 'No weighted examples are available for this comparison.', 'empty'));
      const score = tolerance.photo_pool_mean_affinity;
      $('measurement').replaceChildren(node('p', `At this setting, profile distance ${number(tau, 5)} receives affinity 50. The mean affinity within this selected photograph pool is ${score === null ? 'unavailable' : `${number(100 * score, 2)} / 100`}. This is not the national map score.`));
      $('status').textContent = `${number(state.manifest.query_count, 0)} in-country photographs available · all ${number(state.manifest.axes, 0)} visual coordinates compared · six examples per view where available`;
      document.querySelectorAll('.gallery-card').forEach(b => b.setAttribute('aria-pressed', String(Number(b.dataset.capture) === state.capture)));
      $('comparison').hidden = false;
    } catch (error) {
      if (request !== state.request) return;
      $('status').classList.add('error'); $('status').textContent = error.message;
      $('comparison').hidden = true;
    }
  }
  async function init() {
    try {
      const [photos, matches, gallery, national] = await Promise.all([
        fetchJSON('PHOTOS.json'), fetchJSON('MATCHES.json'), fetchJSON('PLONK_GALLERY_COMPARISON.json'),
        fetchJSON('NATIONAL_GALLERY.json').catch(error => {state.nationalIssue = error.message; return null;})]);
      if (!matches.complete || photos.identity !== matches.identity || gallery.identity !== matches.identity)
        throw new Error('Photographic evidence is incomplete or comes from inconsistent versions.');
      state.manifest = matches;
      state.photos = new Map(photos.records.map(r => [r.capture_id, r]));
      state.gallery = gallery.records;
      state.galleryMetrics = new Map(gallery.records.filter(r => r.localizability_model_statistics)
        .map(r => [r.capture_id, r.localizability_model_statistics]));
      if (national) {
        const sameTolerances = national.curves?.tau_half_similarity?.length === matches.tau.length &&
          national.curves.tau_half_similarity.every((v, i) => Math.abs(v - matches.tau[i]) < 1e-12);
        const sameRadii = national.curves?.geographic_radii_km?.length === matches.radii_km.length &&
          national.curves.geographic_radii_km.every((v, i) => v === matches.radii_km[i]);
        if (national.metric_id !== 'native-visual-tolerance-recurrence-v1' ||
            national.reference_captures !== 8192 || !sameTolerances || !sameRadii) {
          state.nationalIssue = 'The national gallery metric or settings do not match this comparison.';
        } else {
          state.national = national;
          state.nationalRecords = new Map(national.records.map(r => [r.capture_id, r]));
        }
      }
      const galleryCount = gallery.records.filter(r => matches.query_files[String(r.capture_id)]).length;
      $('gallery-scope').textContent = `These are ${galleryCount} in-country photographs from the original ${gallery.records.length}-photograph location-uncertainty comparison. ${gallery.records.length - galleryCount} falls outside the official Swiss boundary and is omitted from this comparison.`;
      const url = new URL(location.href);
      state.tau = indexValue(url.searchParams.get('tau'), 4, matches.tau.length - 1);
      state.radius = indexValue(url.searchParams.get('radius'), 1, matches.radii_km.length - 1);
      const requestedCapture = url.searchParams.get('capture');
      const capture = Number(requestedCapture);
      state.capture = requestedCapture !== null
        ? (Number.isSafeInteger(capture) && requestedCapture.trim() !== '' ? capture : requestedCapture)
        : gallery.records.find(r => matches.query_files[String(r.capture_id)]).capture_id;
      selectOptions();
      if (!matches.query_files[String(state.capture)]) {
        const unavailable = node('option', `Requested capture ${state.capture || '(empty)'} · unavailable`);
        unavailable.value = String(state.capture);
        unavailable.disabled = true;
        $('query-select').prepend(unavailable);
      }
      $('tau').addEventListener('input', e => {state.tau = Number(e.target.value); render();});
      $('radius').addEventListener('input', e => {state.radius = Number(e.target.value); render();});
      $('query-select').addEventListener('change', e => {state.capture = Number(e.target.value); render();});
      $('photo-dialog').querySelector('.close').addEventListener('click', () => $('photo-dialog').close());
      $('photo-dialog').addEventListener('click', e => {if (e.target === $('photo-dialog')) $('photo-dialog').close();});
      await render();
    } catch (error) {
      $('status').classList.add('error'); $('status').textContent = error.message;
    }
  }
  init();
})();
