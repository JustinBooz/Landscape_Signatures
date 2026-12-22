/* Presentation only: consumes a reviewed release, never selects or scores sites. */
(() => {
  'use strict';
  const data = window.STUDY_SET_RELEASE;
  const el = id => document.getElementById(id);
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = (v, digits=0) => Number.isFinite(v) ? v.toLocaleString('en-GB',{maximumFractionDigits:digits,minimumFractionDigits:digits}) : 'Not available';
  const imageCaption = value => String(value ?? '')
    .replace(/\b(?:Apple(?: Look Around)?|Google(?: Street View)?|Mapillary|Flickr|Wikimedia Commons)\b/gi, 'recorded')
    .replace(/\bExact recorded panorama\b/gi, 'Recorded panorama');
  const table = (headers, rows) => `<table><thead><tr>${headers.map(h=>`<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(x=>`<td>${esc(x)}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  if (!data || !Array.isArray(data.sets)) { el('release-status').textContent = 'The selection record could not be loaded. No recommendations are shown.'; return; }
  const draft = !data.readiness?.ready_for_publication;
  el('release-status').textContent = draft ? 'LOCAL LAYOUT PREVIEW. These are historical engineering proposals, not completed selections. Review and sensitivity checks are still in progress. This page has not replaced the public tool.' : data.status_text;
  const key = 'landscape-study-sets:' + data.release_id;
  let notes = {};
  try { notes = JSON.parse(localStorage.getItem(key) || '{}'); } catch (_) {}
  if (!notes || typeof notes !== 'object' || Array.isArray(notes)) notes = {};
  function persist() { try { localStorage.setItem(key, JSON.stringify(notes)); } catch (_) {} }
  el('set-links').innerHTML = data.sets.map(s=>`<a href="#${esc(s.id)}">${esc(s.label)}</a>`).join('');
  el('comparison').innerHTML = table(['Option','Six single-scene places','Design score','Review status'], data.sets.map(s=>[s.label,s.singles.map(x=>x.name).join(' · '),fmt(s.score,4),s.review_status]));
  function media(scene) {
    const panorama = scene.media.kind === 'panorama';
    const files = scene.media.files;
    const label = panorama ? 'Stitched source panorama. Open to inspect the full image.' : `${files.length} original camera views. These are not a stitched panorama.`;
    return `<div class="scene-media ${panorama?'panorama':'original'}">${files.map((f,i)=>`<button class="open-image" data-src="${esc(f.file)}" data-title="${esc(scene.name)}" data-caption="${esc(imageCaption(f.caption || label))}" aria-label="Enlarge ${esc(scene.name)}, ${panorama?'panorama':`camera view ${i+1}`}"><img src="${esc(f.file)}" alt="${esc(scene.name)}: ${panorama?'stitched panorama':`original camera view ${i+1}`}" loading="lazy" decoding="async"></button>`).join('')}</div><div class="media-label">${esc(label)}</div>`;
  }
  function originalViews(scene) {
    if (scene.media.kind !== 'panorama' || !scene.original_views?.length) return '';
    return `<details><summary>Show the original camera views used in scoring</summary>${media({...scene,media:{kind:'original_views',files:scene.original_views}})}</details>`;
  }
  const mapLink = scene => { const u = new URL('https://map.geo.admin.ch/'); ['E','N'].forEach((k,i)=>u.searchParams.set(k,[scene.e,scene.n][i])); u.searchParams.set('lang','en'); u.searchParams.set('zoom','11'); u.searchParams.set('crosshair','marker'); return u.href; };
  function sceneCard(scene, ordinal) {
    return `<article class="scene"><div class="scene-title"><span class="number">${esc(ordinal)}</span><h3>${esc(scene.name)}</h3></div>${media(scene)}${originalViews(scene)}<div class="scene-body"><p class="meta">${esc(scene.date || 'Date unavailable')} · ${esc(scene.morphology || 'Morphology review pending')}</p><p>${esc(scene.study_role || 'The site’s contribution will be stated after the complete selection is verified.')}</p><p class="small coords">EPSG:2056 · E ${fmt(scene.e,1)} / N ${fmt(scene.n,1)} · <a href="${esc(mapLink(scene))}" target="_blank" rel="noopener">Official map</a></p><details><summary>Identity, support and field recording</summary><p>Capture / scene: ${esc(scene.capture_id ?? scene.scene_id)}${scene.pano_id ? `<br>Panorama: ${esc(scene.pano_id)}` : ''}<br>Supported camera views: ${esc(scene.supported_views ?? 'Not yet checked')}<br>Mean retained exterior cells: ${fmt(scene.usable_cells,1)} / 64</p><p>${esc(scene.access_note || 'Current access has not been verified. A photograph alone does not establish permission or a safe recording position.')}</p>${(scene.limits || []).map(x=>`<p>${esc(x)}</p>`).join('')}</details></div></article>`;
  }
  function pairCard(pair) {
    return `<div class="pair"><div class="pair-head"><h3>${esc(pair.name)} · before and after</h3><span class="meta">Approved temporal pair · retained in every option</span></div><p class="pair-note">${esc(pair.rationale)}</p><details><summary>How this construction change was identified</summary><p>${esc(pair.screening_method)}</p>${(pair.construction_sources || []).map(x=>`<p><a href="${esc(x.url)}" target="_blank" rel="noopener">${esc(x.label)}</a>: ${esc(x.finding)}</p>`).join('')}</details><div class="scene-grid">${sceneCard(pair.before,'Before')}${sceneCard(pair.after,'After')}</div><p class="small">${esc(pair.limits)}</p></div>`;
  }
  const comparisons = s => !s.comparisons?.length ? '' : `<details><summary>Comparisons this whole set makes possible</summary><div class="table-wrap">${table(['Comparison','Content','Configuration','Environment','Geographic prediction'],s.comparisons.map(x=>[x.label,...x.values.map(v=>fmt(v,3))]))}</div><p class="small">Scaled distances. These examples describe the selected set; they were not separate site quotas or a guarantee of independent human effects.</p></details>`;
  el('sets').innerHTML = data.sets.map(s=>`<section id="${esc(s.id)}" class="whole-set"><div class="set-heading"><div><p class="eyebrow">Complete ten-image option</p><h2>${esc(s.label)}</h2><p>${esc(s.rationale || 'Selection explanation pending completed review.')}</p></div><div class="score"><strong>${fmt(s.score,4)}</strong>Whole-set design score<br>${esc(s.review_status)}</div></div><p class="set-summary">${esc(s.comparison_note || 'Compare these six singles with the two temporal pairs below as one complete set.')}</p>${comparisons(s)}<div class="scene-grid">${s.singles.map((x,i)=>sceneCard(x,String(i+1).padStart(2,'0'))).join('')}</div>${s.temporal_pairs.map(pairCard).join('')}<label class="notes" for="note-${esc(s.id)}">Notes about ${esc(s.label)}<textarea id="note-${esc(s.id)}" data-notes="${esc(s.id)}" placeholder="Record your observations or questions about this complete set."></textarea></label><div class="save-row"><button data-save="${esc(s.id)}">${notes[s.id]?.saved?'Saved for discussion':'Save this option for discussion'}</button><span>Saved on this browser only. Export to keep a copy.</span></div></section>`).join('');
  data.sets.forEach(s=>{const input=el('note-'+s.id); input.value=notes[s.id]?.text || ''; input.addEventListener('input',()=>{notes[s.id]={...notes[s.id],text:input.value};persist();});});
  document.querySelectorAll('[data-save]').forEach(b=>b.addEventListener('click',()=>{const id=b.dataset.save;notes[id]={...notes[id],saved:!notes[id]?.saved};b.textContent=notes[id].saved?'Saved for discussion':'Save this option for discussion';persist();}));
  if (el('coverage-method')) el('coverage-method').innerHTML = (data.coverage_method || []).map(p=>`<p>${esc(p)}</p>`).join('');
  el('population').innerHTML = table(['Stage','Captures'],data.population.map(x=>[x.label,fmt(x.count)]));
  el('eligibility').innerHTML = table(['Rule','Reason and limitation','Remaining'],data.eligibility.map(x=>[x.rule,x.reason,fmt(x.remaining)]));
  el('scales').innerHTML = table(['Measurement','Distance before scaling','Divide by'],data.scales.map(x=>[x.label,x.definition,fmt(x.value,9)]));
  const ex=data.worked_example;
  if(ex) {
    el('worked-example').innerHTML=`<div class="worked"><h4>A calculation from ${esc(ex.label)}</h4><p>${esc(ex.explanation)}</p><div class="table-wrap">${table(['Comparison','Content','Configuration','Environment','Geographic prediction'],ex.pair_rows.map(x=>[x.label,...x.values.map(v=>fmt(v,3))]))}</div><p>These are distances after scaling. The program uses all comparisons, not just these examples.</p><div class="table-wrap">${table(['Design','Covariance ratio','Smallest eigenvalue'],ex.scenarios.map(x=>[x.design,fmt(x.ratio,1),fmt(x.value,6)]))}</div><p>The lowest of these six results is <b>${fmt(ex.score,6)}</b>. That is this set's balanced score.</p><p class="small">${esc(ex.limit)}</p></div>`;
  }
  el('checks').innerHTML=`<div class="checks">${data.checks.map(c=>`<article class="check"><span class="status-badge">${esc(c.status)}</span><h3>${esc(c.title)}</h3><p>${esc(c.detail)}</p></article>`).join('')}</div>`;
  el('sensitivities').innerHTML=`<h3>What happens when the operating choices change?</h3><div class="table-wrap">${table(['Comparison','Result','What it tells us'],data.sensitivities.map(x=>[x.label,x.result,x.interpretation]))}</div>`;
  const dialog=el('image-dialog');
  document.querySelectorAll('.open-image').forEach(b=>b.addEventListener('click',()=>{el('image-full').src=b.dataset.src;el('image-full').alt=b.dataset.title;el('image-title').textContent=b.dataset.title;el('image-caption').textContent=b.dataset.caption;dialog.showModal();}));
  el('close-image').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('click',e=>{if(e.target===dialog)dialog.close();});
  el('export').addEventListener('click',()=>{const exportData={release_id:data.release_id,selection_status:draft?'unfinished_layout_preview':'reviewed_candidate_options',exported_at:new Date().toISOString(),notes,sets:data.sets.map(s=>({id:s.id,label:s.label,singles:s.singles.map(x=>x.capture_id),temporal_pairs:s.temporal_pairs.map(p=>p.pair_id)}))};const url=URL.createObjectURL(new Blob([JSON.stringify(exportData,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='human-study-set-notes.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
})();
