/* Live Biel extension. Visual design adapted from the user's approved viewer. */
(() => {
'use strict';
const DATA={layers:[6,12,18,24]};
// These are inherited DINO.txt associations, including imperfect caption phrases;
// keep the full rankings supplied by the measured visualization payload.
// Flickr and Commons contain non-photographic material; Mapillary/Commons
// Creative Commons images may require per-image credits. Keep those entries in
// the unchanged research ranking and maps, but do not publish them as image cards.
const DISPLAY_PROVIDERS=new Set(['apple','google']);
const escapeHTML=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const NS = 'http://www.w3.org/2000/svg', LEVELNAME = {1: 'coarse part', 2: 'middle part', 3: 'fine part', 4: 'region'};
const dec = b => { const s = atob(b), a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i); return a; };
const el = (tag, attrs = {}, parent) => { const e = tag.startsWith('svg:') ? document.createElementNS(NS, tag.slice(4)) : document.createElement(tag); for (const [k, v] of Object.entries(attrs)) { if (k === 'text') e.textContent = v; else if (k === 'html') e.innerHTML = v; else e.setAttribute(k, v); } if (parent) parent.appendChild(e); return e; };
const pct = v => (v * 100).toFixed(v < 0.1 ? 1 : 0) + '%', attentionPct = v => v > 0 && v < .0005 ? '<0.1%' : (v * 100).toFixed(1) + '%', third = (v, a, b, c) => v < 518 / 3 ? a : (v < 1036 / 3 ? b : c);
function turbo(t) { t = Math.max(0, Math.min(1, t));
  const r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))));
  const g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))));
  const b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))));
  return [255 * Math.max(0, Math.min(1, r)), 255 * Math.max(0, Math.min(1, g)), 255 * Math.max(0, Math.min(1, b))]; }
const LUT = [...Array(256).keys()].map(i => turbo(0.1 + 0.9 * i / 255));   // low end starts in the blue, as a tint over the whole photo
function paint(canvas, f, alpha = 0.55) {
  const off = document.createElement('canvas'); off.width = 33; off.height = 33; const c = off.getContext('2d'), im = c.createImageData(33, 33);
  if (f) for (let i = 0; i < 1089; i++) { const [r, g, b] = LUT[f[i]]; im.data[4 * i] = r; im.data[4 * i + 1] = g; im.data[4 * i + 2] = b; im.data[4 * i + 3] = 255 * alpha; }
  c.putImageData(im, 0, 0); const mid = document.createElement('canvas'); mid.width = 132; mid.height = 132; const mc = mid.getContext('2d'); mc.imageSmoothingEnabled = true; mc.imageSmoothingQuality = 'high'; mc.drawImage(off, 0, 0, 132, 132);
  canvas.width = 518; canvas.height = 518; const ctx = canvas.getContext('2d'); ctx.clearRect(0, 0, 518, 518); ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high'; ctx.drawImage(mid, 0, 0, 518, 518);
}
const side = n => 7 + 22 * Math.sqrt(n.share);

function attentionRankings(nodes, A) {
  // A.mass[i][j] is the attention from a source area's query patches to a target area.
  // Weight sources by their patch counts; rank total received mass separately from area.
  if (!nodes.length || !Array.isArray(A?.mass) || A.mass.length !== nodes.length) return {nodes:[], links:[], byNode:{}, byLink:{}};
  const cells=nodes.map(n=>Math.max(0,Number(n.cells)||0)), total=cells.reduce((a,b)=>a+b,0);
  if (!total) return {nodes:[], links:[], byNode:{}, byLink:{}};
  const incoming=nodes.map(()=>0), links=[];
  for(let i=0;i<nodes.length;i++) for(let j=0;j<nodes.length;j++) {
    const m=Number(A.mass[i]?.[j]);if(!Number.isFinite(m)||m<0)continue;
    const flow=cells[i]/total*m;incoming[j]+=flow;
    if(i!==j&&flow>0)links.push({from:nodes[i].id,to:nodes[j].id,flow,sourceMass:m});
  }
  const rankedNodes=nodes.map((n,i)=>({id:n.id,received:incoming[i],area:cells[i]/1089,perPatch:cells[i]?incoming[i]/(cells[i]/1089):0}))
    .sort((a,b)=>b.received-a.received||String(a.id).localeCompare(String(b.id)));
  rankedNodes.forEach((n,i)=>n.rank=i+1);
  links.sort((a,b)=>b.flow-a.flow||String(a.from).localeCompare(String(b.from))||String(a.to).localeCompare(String(b.to)));
  links.forEach((link,i)=>link.rank=i+1);
  return {nodes:rankedNodes,links,byNode:Object.fromEntries(rankedNodes.map(n=>[n.id,n])),byLink:Object.fromEntries(links.map(link=>[link.from+'\u0000'+link.to,link]))};
}

function buildViewer(photoPanel, detailPanel, settingsPanel, ex) {
  const Q = ex.q, state = {level: 4, layer: 1, field: 'received', word: null, focus: null, pinned: null, tree: true};
  const rankCache=new Map();
  const rankings=()=>{const key=state.level+'-'+state.layer;if(!rankCache.has(key))rankCache.set(key,attentionRankings(Q.levels[state.level].nodes,Q.levels[state.level].att[state.layer]));return rankCache.get(key);};
  Q.received = Q.received.map(dec); Q.words.forEach(w => w.f = dec(w.heat)); for (const L of [1, 2, 3, 4]) Q.levels[L].nodes.forEach(n => n.sentF = n.sent.map(dec));
  const left=photoPanel, card=el('aside',{class:'card','aria-live':'polite'},detailPanel), controls=el('div',{class:'controls'},left);
  const seg = (label, key, opts, help) => { const group=el('div',{class:'control-group'},controls),s = el('div', {class: 'seg', role: 'group', 'aria-label': label}, group); el('span', {text: label}, s); const btns = {};
    for (const [v, t] of opts) { const b = el('button', {type: 'button', text: t}, s); b.onclick = () => { state[key] = v; if (key !== 'field') { state.focus = state.pinned = null; } if (key === 'field' && v !== 'word') state.word = null; sync(); }; btns[JSON.stringify(v)] = [b, v]; }
    el('small',{class:'control-hint',text:help},group);
    return () => { for (const [b, v] of Object.values(btns)) b.setAttribute('aria-pressed', String(state[key] === v)); }; };
  const syncs = [seg('Nodes', 'level', [[1, 'Coarse'], [2, 'Middle'], [3, 'Fine'], [4, 'Regions']], 'Choose the size of the image areas: Coarse groups large areas; Regions shows the smallest connected areas.'), seg('Layer', 'layer', DATA.layers.map((L, i) => [i, String(L)]), 'Choose which pass through the fixed vision model to view. Higher numbers combine information from more of the image; they are not confidence scores.'), seg('Field', 'field', [['received', 'Attention'], ['off', 'Photo']], 'Attention colours where image areas look. Photo removes the colour so you can see the original image.'), seg('Hierarchy', 'tree', [[true, 'Show'], [false, 'Hide']], 'Show or hide dotted links between a small area and the larger area containing it.')];
  const stage = el('div', {class: 'stage'}, left); el('img', {src: Q.crop, alt: Q.label}, stage); const heat = el('canvas', {class: 'heat'}, stage);
  const svg = el('svg:svg', {viewBox: '0 0 518 518', role: 'img', 'aria-label': 'region graph drawn on the photograph'}, stage); const tip = el('div', {class: 'tip', hidden: ''}, stage);
  const scale = el('div', {class: 'scale'}, left); scale.innerHTML = `<span>low</span><i style="background:linear-gradient(90deg,${[0, .2, .4, .6, .8, 1].map(t => 'rgb(' + turbo(0.1 + 0.9 * t).map(Math.round).join(',') + ')').join(',')})"></i><span>high</span><span class="fieldname"></span>`;
  el('h3',{text:'Optional word-field probes'},settingsPanel);
  el('p',{class:'cap',text:'All word fields supplied for this photograph are shown, without a term or contrast filter. They probe inherited DINO.txt visual associations, including caption-like phrases that may be wrong. Selecting a field shows its relative pattern within this photograph; it does not identify an object.'},settingsPanel);
  const ws = el('div', {class: 'wordstrip', role: 'group', 'aria-label': 'word association fields'}, settingsPanel);
  Q.words.forEach(w => { const b = el('button', {type: 'button', text: w.t, 'aria-pressed': 'false'}, ws); w.btn = b;
    b.addEventListener('mouseenter', () => { if (!state.word) { state.hoverWord = w; drawHeat(); } }); b.addEventListener('mouseleave', () => { state.hoverWord = null; drawHeat(); });
    b.addEventListener('click', () => { state.word = state.word === w ? null : w; state.field = state.word ? 'word' : 'received'; sync(); }); });
  if(!Q.words.length)el('p',{class:'cap',text:'No word field was supplied for this photograph. Spatial and attention measurements remain available.'},settingsPanel);
  el('p', {class: 'cap', text: 'Reading the drawing: each square is a measured image area, not a named object. Solid and dashed lines show stronger and weaker visual attention between areas; dotted lines show which small areas belong to larger ones. The colour field is measured on a 33 × 33 patch grid and smoothed for display. Select a square to see where its attention goes.'}, left);

  const nodesOf = () => Q.levels[state.level].nodes;
  function sync() { syncs.forEach(f => f()); Q.words.forEach(w => w.btn.setAttribute('aria-pressed', String(state.word === w))); drawHeat(); drawGraph(); drawCard(); }
  function currentField() {
    const f = state.pinned || state.focus, n = f && nodesOf().find(x => x.id === f);
    if (state.hoverWord) return [state.hoverWord.f, `word: ${state.hoverWord.t}`];
    if (state.word) return [state.word.f, `word: ${state.word.t}`];
    if (state.field === 'off') return [null, ''];
    if (n) return [n.sentF[state.layer], `attention sent by ${n.id}, layer ${DATA.layers[state.layer]}`];
    return [Q.received[state.layer], `attention received, layer ${DATA.layers[state.layer]}`];
  }
  function drawHeat() { const [f, name] = currentField(); paint(heat, f); scale.querySelector('.fieldname').textContent = name; }
  function drawGraph() {
    svg.innerHTML = ''; const nodes = nodesOf(), A = Q.levels[state.level].att[state.layer], ranked=rankings(), ids = nodes.map(n => n.id), f = state.pinned || state.focus;
    const gl = el('svg:g', {}, svg), gn = el('svg:g', {}, svg), linked = (a, b) => !f || a === f || b === f;
    if (state.tree && state.level > 1) { const par = Object.fromEntries(Q.levels[state.level - 1].nodes.map(p => [p.id, p]));
      for (const n of nodes) { const p = par[n.parent]; if (p) el('svg:line', {x1: n.x, y1: n.y, x2: p.x, y2: p.y, class: 'ln tree' + (linked(n.id, '') ? '' : ' dim'), opacity: .75}, gl); }
      for (const p of Object.values(par)) { const s = side(p) + 6; el('svg:rect', {x: p.x - s / 2, y: p.y - s / 2, width: s, height: s, fill: 'none', stroke: '#fff', 'stroke-width': .6, 'stroke-dasharray': '2 3', opacity: f ? .3 : .8}, gl); } }
    const seen = new Set(), K = state.level === 4 ? [2, 2] : [1, 2];
    ids.forEach((a, i) => { const ranked = ids.map((b, j) => [j, A.density[i][j]]).filter(([j]) => j !== i).sort((x, y) => y[1] - x[1]);
      ranked.slice(0, K[0] + K[1]).forEach(([j, d], r) => { const key = i < j ? i + '-' + j : j + '-' + i; if (seen.has(key)) return; seen.add(key);
        const B = nodes[j], ln = el('svg:line', {x1: nodes[i].x, y1: nodes[i].y, x2: B.x, y2: B.y, class: 'ln' + (r >= K[0] ? ' weak' : '') + (linked(a, B.id) ? '' : ' dim'), 'stroke-width': r >= K[0] ? .6 : .85, opacity: .9}, gl);
        el('svg:title', {text: `${a} sends ${attentionPct(A.mass[i][j])} of its attention to ${B.id}; ${B.id} sends ${attentionPct(A.mass[j][i])} to ${a}. The line is selected by attention concentration per area.`}, ln); }); });
    for (const n of nodes) { const s = side(n), place=ranked.byNode[n.id], g = el('svg:g', {class: 'nd' + (f && n.id !== f ? ' dim' : '') + (n.id === f ? ' on' : ''), tabindex: 0, role: 'button', 'aria-label': `${LEVELNAME[state.level]} ${n.id}${place?', attention received rank '+place.rank+' of '+ranked.nodes.length:''}`}, gn);
      el('svg:rect', {x: n.x - s / 2, y: n.y - s / 2, width: s, height: s}, g);
      const enter = () => { if (!state.pinned) { state.focus = n.id; g.classList.add('on'); drawHeat(); drawCard(); } showTip(n); }, leave = () => { if (!state.pinned) { state.focus = null; g.classList.remove('on'); drawHeat(); drawCard(); } tip.hidden = true; };
      g.addEventListener('mouseenter', enter); g.addEventListener('mouseleave', leave); g.addEventListener('focus', enter); g.addEventListener('blur', leave);
      const pin = e => { e.stopPropagation(); state.pinned = state.pinned === n.id ? null : n.id; state.focus = null; drawHeat(); drawGraph(); drawCard(); };
      g.addEventListener('click', pin); g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pin(e); } }); }
  }
  function showTip(n) { const place=rankings().byNode[n.id];tip.hidden = false; tip.textContent = `Area ${n.id} · ${pct(n.share)} of analysed image${place?' · attention rank #'+place.rank:''}${n.depth_m != null ? ' · estimated distance ' + Math.round(n.depth_m) + ' m' : ''}`; tip.style.left = (n.x / 518 * 100) + '%'; tip.style.top = ((n.y - side(n) / 2) / 518 * 100) + '%'; }
  svg.addEventListener('click', () => { if (state.pinned) { state.pinned = null; drawHeat(); drawGraph(); drawCard(); } });
  const bar = (obj, colors) => { if (!obj) return '<span class="hint">not known for this photograph</span>'; const ks = Object.keys(obj);
    return `<div class="bar">${ks.map((k, i) => `<i style="width:${obj[k] * 100}%;background:${colors[i]}" title="${k} ${pct(obj[k])}"></i>`).join('')}</div><span class="hint">${ks.map(k => `${k} ${pct(obj[k])}`).join(' · ')}</span>`; };
  function drawCard() {
    const id = state.pinned || state.focus, L = state.level, nodes = nodesOf(), n = nodes.find(x => x.id === id);
    const ranked=rankings();
    if (!n) { const c = Q.counts;
      const topNodes=ranked.nodes.slice(0,5).map(x=>`<li><span>#${x.rank} <code>${escapeHTML(x.id)}</code></span><b>${attentionPct(x.received)}</b></li>`).join('');
      const topLinks=ranked.links.slice(0,4).map(x=>`<li><span>#${x.rank} <code>${escapeHTML(x.from)}</code> → <code>${escapeHTML(x.to)}</code></span><b>${attentionPct(x.flow)}</b></li>`).join('');
      card.innerHTML = `<h4>What this scene graph shows</h4><p class="hint">The photograph is divided into measured visual areas. Squares show where those areas sit; lines show visual attention and how smaller areas belong to larger ones. Comparing these patterns helps find Biel photographs with similar visual content and spatial arrangement. These are associations, not complete object names or semantic relationships.</p><div class="facts"><span class="fact">image patches analysed <b>${c.retained}</b>/1089</span><span class="fact">fine parts <b>${Q.levels[3].nodes.length}</b></span><span class="fact">connected regions <b>${c.components}</b></span></div>
      <div class="sect">Areas ranked by attention received · layer ${DATA.layers[state.layer]}</div><ol class="attention-ranks">${topNodes||'<li>No measured areas at this level.</li>'}</ol>
      <div class="sect">Directed links ranked by attention flow</div><ol class="attention-ranks">${topLinks||'<li>No links between measured areas.</li>'}</ol>
      <p class="hint">These percentages count attention from the areas shown at this scale, weighted by their patch counts. The listed directed links are ranked by total flow; the white lines in the photograph are selected separately by attention concentration. Ranks can change with layer or area scale. Attention is not a test of what removing an area would do to a match or the geographic model.</p><p class="hint">Each code, such as c5.0, is an automatic area ID. Select a square for its rank, relationships and supplied word associations.</p>`; return; }
    const A = Q.levels[L].att[state.layer], place=ranked.byNode[n.id], i = nodes.indexOf(n), others = nodes.map((b, j) => j).filter(j => j !== i);
    const out = others.map(j => [nodes[j].id, A.mass[i][j], A.density[i][j]]).sort((a, b) => b[2] - a[2]).slice(0, 3), inn = others.map(j => [nodes[j].id, A.mass[j][i]]).sort((a, b) => b[1] - a[1]).slice(0, 3);
    const linkRank=(from,to)=>ranked.byLink[from+'\u0000'+to]?.rank;
    let rel = '';
    if (L === 3) { const rs = Q.rel.filter(r => r.a === n.id || r.b === n.id).map(r => { const o = r.a === n.id ? r.b : r.a, mine = r.a === n.id, bits = [];
        if (r.depth === 'a_nearer' || r.depth === 'b_nearer') bits.push(((r.depth === 'a_nearer') === mine) ? 'nearer than' : 'farther than'); if (r.occl === 'a_occludes_b' || r.occl === 'b_occludes_a') bits.push(((r.occl === 'a_occludes_b') === mine) ? 'occludes' : 'occluded by'); if (r.touch) bits.push('touches');
        return bits.length ? `${bits.join(', ')} <code>${o}</code>` : null; }).filter(Boolean);
      rel = `<div class="sect">Estimated spatial relationships</div><p class="hint">${rs.length ? rs.join('<br>') : 'no supported near/far, covering or touching relationship'}</p><p class="hint">“Occludes” means this area appears to cover part of another. These relationships are estimated from one photograph.</p>`; }
    const tierNames={metric:'distance estimate',rough:'rough near/far estimate',order_only:'near/far ordering only',no_depth:'no usable depth'};
    const tiers = Object.entries(n.tiers||{}).filter(([, v]) => v > 0).map(([k, v]) => `${v} patches with ${tierNames[k]||k.replaceAll('_',' ')}`).join(' · ');
    const wordTokens=(items,scoreKey)=>`<div class="node-words">${(items||[]).map(w=>{const term=String(w.t||''),s=Number(w[scoreKey]);if(!term)return '';const label=`${escapeHTML(term)}${Number.isFinite(s)?` <small>${s.toFixed(3)}</small>`:''}`;return Q.words.some(f=>f.t===term)?`<button type="button" class="word-link" data-word="${escapeHTML(term)}" title="Show the supplied word field">${label}</button>`:`<span class="word-token">${label}</span>`;}).join('')}</div>`;
    const wordLine=`<div class="sect">Highest inherited word associations</div>${(n.words||[]).length?wordTokens(n.words,'s'):'<p class="hint">No word ranking was supplied for this area.</p>'}<p class="hint">Every top-ranked term supplied for this area is shown. The decimals are visual/text cosine similarities, not probabilities or verified object names. Caption-like phrases can be misleading. Click a term when its photograph-wide field is available.</p><div class="sect">Terms more distinctive to this area</div>${(n.specific||[]).length?wordTokens(n.specific,'d'):'<p class="hint">No distinctive-term ranking was supplied.</p>'}<p class="hint">These decimals measure relative distinctiveness within this image, not confidence in the word.</p>`;
    card.innerHTML = `<h4>Area <code>${n.id}</code> · ${LEVELNAME[L]}${n.parent && L > 1 ? ` <span class="hint">inside area <code>${n.parent}</code></span>` : ''}</h4><p class="hint">Codes such as <code>c5.0</code> are automatic area IDs, not object names. All percentages below describe measured visual attention or the portion of the analysed image, not a probability that an object is present.</p>
      <div class="sect">Spatial</div><dl><dt>position</dt><dd>${third(n.y, 'upper', 'middle', 'lower')} ${third(n.x, 'left', 'centre', 'right')} · x ${pct(n.x / 518)}, y ${pct(n.y / 518)}</dd>
      <dt>extent</dt><dd>${pct((n.bbox[2] - n.bbox[0]) / 518)} wide × ${pct((n.bbox[3] - n.bbox[1]) / 518)} tall</dd><dt>area</dt><dd>${pct(n.share)} of analysed image (${n.cells} patches)${n.pieces ? ` · ${n.pieces} connected piece${n.pieces > 1 ? 's' : ''}` : ''}</dd>
      <dt>estimated distance</dt><dd>${n.depth_m != null ? 'median ' + n.depth_m + ' m' : 'not available'}${tiers?`<br><span class="hint">${tiers}</span>`:''}</dd>
      <dt>horizon</dt><dd>${bar(n.horizon, ['#5598e7', '#1baf7a', '#eda100'])}</dd><dt>surfaces face</dt><dd>${bar(n.facing, ['#e87ba4', '#1baf7a', '#6250d6', '#eb6834'])}</dd></dl><p class="hint">Horizon shows how much of this area is above or below the estimated skyline. Surface facing estimates whether visible surfaces point upward, downward, sideways or toward the camera.</p>
      <div class="sect">Visual attention · model layer ${DATA.layers[state.layer]}</div><dl><dt>received rank</dt><dd>${place?'#'+place.rank+' of '+ranked.nodes.length:'unavailable'} at this scale</dd><dt>attention received</dt><dd>${place?attentionPct(place.received):'unavailable'} from shown areas</dd><dt>per patch</dt><dd>${place?place.perPatch.toFixed(2)+'× uniform attention':'unavailable'}</dd><dt>stays within area</dt><dd>${attentionPct(A.mass[i][i])}</dd><dt>looks toward</dt><dd>${out.map(([b, m]) => `<code>${escapeHTML(b)}</code> ${attentionPct(m)}${linkRank(n.id,b)?` · link #${linkRank(n.id,b)}`:''}`).join(' · ')||'no other area'}</dd><dt>looked at by</dt><dd>${inn.map(([b, m]) => `<code>${escapeHTML(b)}</code> ${attentionPct(m)}${linkRank(b,n.id)?` · link #${linkRank(b,n.id)}`:''}`).join(' · ')||'no other area'}</dd></dl>
      <p class="hint">Received rank compares total attention sent from the areas shown here, weighted by their patch counts. Link ranks compare directed flows across all areas at this scale; the percentages beside them show the source area's own attention, which is a different measure. “Per patch” divides received attention by this area's share of the 1,089 patch keys; 1× is uniform attention. A value such as 0.501 in downloaded evidence means 50.1% of one area's measured attention lands in the named area. This is descriptive attention, not a measured effect on the Biel comparison or geographic model. The number 6, 12, 18 or 24 identifies a vision-model layer, not a score.</p>
      ${rel}${wordLine}<p class="hint">Distance, horizon and surface direction are estimates from one photograph; they are not surveyed measurements.</p>`;
    card.querySelectorAll('.word-link').forEach(b=>b.addEventListener('click',()=>{state.word=Q.words.find(w=>w.t===b.dataset.word)||null;state.field=state.word?'word':'received';sync();}));
  }
  sync();
  return () => ({level:state.level, layer:state.layer, field:state.field, selectedNode:state.pinned||state.focus, attentionRanks:rankings().nodes.map(({id,rank,received})=>({id,rank,received}))});
}

const host=document.getElementById('biel-results'), button=document.getElementById('biel-start'), headerReportButton=document.getElementById('biel-download-report'), headerReportStatus=document.getElementById('biel-report-status');
const shadow=host.attachShadow({mode:'open'});el('link',{rel:'stylesheet',href:'/biel-local.css?v=f4a47b5d12d0'},shadow);const root=el('div',{class:'biel-frames'},shadow);
let selected=null, epoch=0, active=null, graph=null, crop=null, manifest=null, search=null, objectURLs=[], controller=null;
const message=(text)=>{root.replaceChildren(el('p',{class:'status',text,role:'status'}));};
function waitingMessage(job,started){
 const seconds=Math.floor((Date.now()-started)/1000), elapsed=Math.floor(seconds/60)+':'+String(seconds%60).padStart(2,'0');
 const phase=job.status==='queued'?'Waiting for the analysis service.':'Waiting for GPU capacity, starting the models, or analysing the photograph.';
 return `${phase} Elapsed ${elapsed}. First use can take several minutes; this request is bounded to six minutes on the GPU service. Keep this page open. Results will appear here automatically.`;
}
function isCurrent(e){if(e!==epoch)throw new DOMException('Image changed','AbortError');}
async function request(path,options={},key=active?.key){
 const headers=new Headers(options.headers||{});headers.set('X-Requested-With','XMLHttpRequest');if(key)headers.set('X-Upload-Key',key);
 let res;try{res=await fetch('/api/biel/v1'+path,{...options,headers,signal:options.signal===null?undefined:controller?.signal,credentials:'same-origin'});}
 catch(error){if(error.name==='AbortError')throw error;window.LandscapeIndexAuth?.require('The connection failed. If your school-email session expired, use “Sign in / renew access” above.');throw Error('Could not reach Biel analysis. Sign in again if your session expired, then retry.');}
 if(res.status===401||res.redirected||res.headers.get('Content-Type')?.includes('text/html')){window.LandscapeIndexAuth?.require();throw Error('School-email sign-in required. Use “Sign in / renew access” above.');}
 if(!res.ok){let d;try{d=await res.json()}catch{}if(res.status===403)window.LandscapeIndexAuth?.require('Access was denied. Use “Sign in / renew access” above to choose an eligible school email.');throw Error(d?.error?.message||d?.error||`Biel analysis unavailable (${res.status}).`)}
 window.LandscapeIndexAuth?.clear();
 return res;
}
async function json(path,body){return (await request(path,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})).json();}
async function picture(path){const b=await (await request(path)).blob();const url=URL.createObjectURL(b);objectURLs.push(url);return url;}
function adapt(v,g){
 const levels=structuredClone(v.levels);for(const l of Object.values(levels)){l.att=l.links_by_layer;for(const n of l.nodes){n.words=n.words_strongest;n.specific=n.words_specific;n.teacher=n.teacher_part;}}
 return {crop,label:'Spatial, visual and linguistic associations',sub:'Hover or tap a square; compare coarse parts and fine regions. These are measured feature groups, not named objects.',
  levels,received:v.fields.received.by_layer,words:v.fields.words.map(w=>({t:w.term,heat:w.field})),counts:{...v.counts,single:v.counts.single_cell_components},
  graphCells:Object.fromEntries([...g.parts,...g.nodes].map(n=>[n.id,n.cells])),rel:v.relations.items.map(r=>({...r,depth:r.relative_depth,occl:r.occlusion}))};
}
async function drawMatch(container,row,e,sid){
 const [detail,image]=await Promise.allSettled([json(`/matches/${sid}/${row.rank}/fields`),picture(`/images/${row.image.reference_id}/crop.jpg`)]);isCurrent(e);
 if(image.status!=='fulfilled')throw image.reason;
 if(detail.status==='fulfilled'&&!detail.value.reproduces_ranking_score)throw Error('This match could not be verified.');
 if(detail.status==='rejected'&&/sign.in|access was denied/i.test(detail.reason?.message||''))throw detail.reason;
 const ev=detail.status==='fulfilled'?detail.value:null,ref=image.value;
 const box=el('article',{class:'match'},container),head=el('div',{class:'mh'},box);
 el('span',{class:'rank',text:'#'+row.rank},head);
 for(const k of ['combined','content','arrangement'])el('span',{class:'chip',text:`${k} ${row.scores[k].toFixed(3)}`,title:'Similarity score from 0 to 1; higher means more similar, not a probability.'},head);
 const stage=el('div',{class:'pairstage'},box);el('img',{class:'L',src:crop,alt:'Selected photograph'},stage);el('img',{class:'R',src:ref,alt:'Comparable photograph recorded in Biel'},stage);
 if(!ev){el('p',{class:'cap',text:'Photographic comparison is available. Detailed region correspondence is temporarily unavailable for this result.'},box);return;}
 const lc=el('canvas',{class:'L'},stage),rc=el('canvas',{class:'R'},stage),svg=el('svg:svg',{viewBox:'0 0 1050 518',preserveAspectRatio:'none'},stage);
 const pairs=ev.pairs,qfield=dec(ev.query_field),rfield=dec(ev.reference_field);
 function draw(focus=null){paint(lc,focus?dec(focus.query_blob):qfield,.48);paint(rc,focus?dec(focus.reference_blob):rfield,.48);svg.replaceChildren();
  for(const [i,p]of pairs.entries()){
   const g=el('svg:g',{opacity:!focus||focus===p?1:.12},svg);const [x,y]=p.query_xy,[rx,ry]=p.reference_xy;
   el('svg:line',{x1:x,y1:y,x2:rx+532,y2:ry,class:'ln'+(i>2?' weak':''),'stroke-width':i<3?.9:.6},g);
   for(const [a,b,share] of [[x,y,p.query_share],[rx+532,ry,p.reference_share]]){const size=7+22*Math.sqrt(share);el('svg:rect',{x:a-size/2,y:b-size/2,width:size,height:size,fill:'none',stroke:'#fff','stroke-width':.8},g);}
  }}
 const list=el('div',{class:'tbl'},box),table=el('table',{class:'corr'},list);table.innerHTML='<thead><tr><th>Rank</th><th>Your image area</th><th>Biel image area</th><th>Appearance</th><th>Position</th><th>Match weight</th><th>Position score share</th></tr></thead>';
 const tbody=el('tbody',{},table);for(const [i,p] of pairs.entries()){const tr=el('tr',{tabindex:0},tbody);for(const x of ['#'+(i+1),p.query_node,p.reference_node,p.content_similarity.toFixed(3),p.position_agreement.toFixed(3),p.mass.toFixed(3),p.score_share!=null&&Number.isFinite(Number(p.score_share))?attentionPct(Number(p.score_share)):'unavailable'])el('td',{text:x},tr);
 for(const event of ['mouseenter','focus'])tr.addEventListener(event,()=>draw(p));for(const event of ['mouseleave','blur'])tr.addEventListener(event,()=>draw());}
 el('p',{class:'cap',text:'Pairs are ranked by their contribution to the position part of this particular photographic match. Position score share is the fraction of that score supplied by a pair; only the leading pairs are shown, so these shares need not add to 100%. Match weight is the amount of graph correspondence assigned to the pair. Appearance and position range from 0 to 1, not probabilities. Hover a row to isolate it. This explains the graph match, not the geographic model’s reasoning.'},box);draw();
}

function mapPanel(box,data,coverage,model){
 box.replaceChildren();el('h3',{text:model?'Modelled comparable conditions':'Observed comparable photographs'},box);
 el('p',{class:'cap',text:model?'The model spreads comparison weight across the 16 closest reference patterns. Stronger colour means more weight among supported places in this view; it is not the chance that your photograph came from there. Outlined locations lack enough comparable evidence.':'Each coloured cell shows how many recorded photographs in that area appear among the matches. Grey cells have recorded photographs but no match; uncoloured areas have no photographic coverage.'},box);
 const zoomBar=el('div',{class:'map-zoom',role:'group','aria-label':model?'Modelled map zoom controls':'Observed map zoom controls'},box);
 const zoomOut=el('button',{type:'button',text:'−','aria-label':model?'Zoom out modelled map':'Zoom out observed map',title:'Zoom out'},zoomBar);
 const zoomIn=el('button',{type:'button',text:'+','aria-label':model?'Zoom in modelled map':'Zoom in observed map',title:'Zoom in'},zoomBar);
 const zoomReadout=el('output',{class:'zoom-readout',text:'1×','aria-live':'polite'},zoomBar);
 const zoomReset=el('button',{type:'button',text:'Reset to 15 km','aria-label':model?'Reset modelled map to 15 kilometre view':'Reset observed map to 15 kilometre view'},zoomBar);
 const svg=el('svg:svg',{viewBox:'0 0 600 600',role:'group','aria-label':model?'Modelled comparison within the 15 kilometre Biel frame':'Observed photographic matches within the 15 kilometre Biel frame'},box);
 // Pan/zoom changes the view only; the registered geographic frame, cells and
 // support masks are untouched. Each map has its own independent viewport.
 const viewport={zoom:1,x:0,y:0};
 const modelDots=[];let drawnZoom=1,selectedMark=null;
 const applyView=()=>{const size=600/viewport.zoom;svg.setAttribute('viewBox',`${viewport.x} ${viewport.y} ${size} ${size}`);zoomReadout.textContent=`${Number(viewport.zoom.toFixed(1))}×`;zoomOut.disabled=viewport.zoom<=1;zoomIn.disabled=viewport.zoom>=8;zoomReset.disabled=viewport.zoom<=1;
  if(drawnZoom!==viewport.zoom){for(const dot of modelDots){dot.setAttribute('r',(2/viewport.zoom).toFixed(3));dot.setAttribute('stroke-width',(.8/viewport.zoom).toFixed(3));}drawnZoom=viewport.zoom;}if(selectedMark){selectedMark.setAttribute('r',(8/viewport.zoom).toFixed(3));selectedMark.setAttribute('stroke-width',(1.5/viewport.zoom).toFixed(3));}};
 const clampView=()=>{if(viewport.zoom<=1){viewport.zoom=1;viewport.x=viewport.y=0;return;}const size=600/viewport.zoom,max=580-size;viewport.x=Math.max(20,Math.min(max,viewport.x));viewport.y=Math.max(20,Math.min(max,viewport.y));};
 const zoomTo=(next,clientX,clientY)=>{const rect=svg.getBoundingClientRect(),fx=clientX==null?.5:Math.max(0,Math.min(1,(clientX-rect.left)/rect.width)),fy=clientY==null?.5:Math.max(0,Math.min(1,(clientY-rect.top)/rect.height));const oldSize=600/viewport.zoom,worldX=viewport.x+fx*oldSize,worldY=viewport.y+fy*oldSize;viewport.zoom=Math.max(1,Math.min(8,next));const size=600/viewport.zoom;viewport.x=worldX-fx*size;viewport.y=worldY-fy*size;clampView();applyView();};
 zoomIn.onclick=()=>zoomTo(viewport.zoom*2);zoomOut.onclick=()=>zoomTo(viewport.zoom/2);zoomReset.onclick=()=>{viewport.zoom=1;viewport.x=viewport.y=0;applyView();};
 svg.addEventListener('wheel',event=>{event.preventDefault();zoomTo(viewport.zoom*(event.deltaY<0?1.4:1/1.4),event.clientX,event.clientY);},{passive:false});
 let drag=null;
 svg.addEventListener('pointerdown',event=>{if(viewport.zoom===1||event.button!==0)return;drag={id:event.pointerId,x:event.clientX,y:event.clientY,startX:event.clientX,startY:event.clientY,moved:false};svg.setPointerCapture(event.pointerId);});
 svg.addEventListener('pointermove',event=>{if(!drag||drag.id!==event.pointerId)return;const rect=svg.getBoundingClientRect(),size=600/viewport.zoom,dx=event.clientX-drag.x,dy=event.clientY-drag.y;if(Math.abs(event.clientX-drag.startX)+Math.abs(event.clientY-drag.startY)>5)drag.moved=true;viewport.x-=dx/rect.width*size;viewport.y-=dy/rect.height*size;drag.x=event.clientX;drag.y=event.clientY;clampView();applyView();});
 const endDrag=event=>{if(drag?.id===event.pointerId){if(drag.moved){svg.addEventListener('click',suppressClick,{capture:true,once:true});setTimeout(()=>svg.removeEventListener('click',suppressClick,true),0);}drag=null;}};
 const suppressClick=event=>{event.stopPropagation();event.preventDefault();};
 svg.addEventListener('pointerup',endDrag);svg.addEventListener('pointercancel',endDrag);
 applyView();
 const [e0,n0,e1,n1]=manifest.frame.footprint_lv95;
 const base=new URLSearchParams({SERVICE:'WMS',VERSION:'1.3.0',REQUEST:'GetMap',LAYERS:'ch.swisstopo.swissimage',STYLES:'',CRS:'EPSG:2056',BBOX:[e0,n0,e1,n1].join(','),WIDTH:'900',HEIGHT:'900',FORMAT:'image/jpeg'});
 el('svg:image',{href:'https://wms.geo.admin.ch/?'+base,x:20,y:20,width:560,height:560,opacity:.35,style:'filter:grayscale(1)'},svg);
 el('p',{class:'cap',text:'Use +/− or scroll to zoom, drag to move, and Reset to return to the full 15 km Biel/Bienne frame. Zoom changes only the display, not the model’s resolution. North ↑ · imagery © swisstopo.'},box);
 const xy=(e,n)=>[20+560*(e-e0)/(e1-e0),580-560*(n-n0)/(n1-n0)];
 const clipID='biel-map-'+(model?'model':'observed');const defs=el('svg:defs',{},svg),cp=el('svg:clipPath',{id:clipID},defs);el('svg:rect',{x:20,y:20,width:560,height:560},cp);const marks=el('svg:g',{'clip-path':`url(#${clipID})`},svg);
 for(let i=0;i<=3;i++){const x=20+560*i/3;el('svg:line',{x1:x,y1:20,x2:x,y2:580,stroke:'#ddd','stroke-width':.6},svg);el('svg:line',{x1:20,y1:x,x2:580,y2:x,stroke:'#ddd','stroke-width':.6},svg)}
 const tip=el('p',{class:'map-tip',text:'Select a photographed match, map cell or model node to see its Swiss LV95 coordinates.'},box);let selection=null;
 const showLocation=(label,[e,n],kind)=>{if(!Number.isFinite(e)||!Number.isFinite(n))return;selection={coords:[e,n],model,kind};tip.replaceChildren(document.createTextNode(`${label} · ${kind} · LV95 / EPSG:2056: E ${e.toFixed(1)}, N ${n.toFixed(1)}. `));const url=new URL('https://map.geo.admin.ch/');url.search=new URLSearchParams({lang:'en',E:String(e),N:String(n),zoom:'11',crosshair:'marker'}).toString();el('a',{href:url.toString(),target:'_blank',rel:'noopener noreferrer',text:'Open official map ↗'},tip);};
 const poly=(cell,color,label)=>{const coords=cell.polygon.lv95,pts=coords.map(([e,n])=>xy(e,n).join(',')).join(' '),centre=[coords.reduce((s,p)=>s+p[0],0)/coords.length,coords.reduce((s,p)=>s+p[1],0)/coords.length];const p=el('svg:polygon',{points:pts,fill:color,tabindex:0,role:'button','aria-label':label+'; cell centre coordinates available'},marks);const select=event=>{event?.stopPropagation();showLocation(label,centre,'approximate cell centre, not a photograph position');};p.addEventListener('click',select);p.addEventListener('focus',select);p.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();select(event);}});el('svg:title',{text:label},p);};
 if(!model){for(const c of coverage.cells||[])poly(c,'rgba(105,121,125,.40)',`${c.reference_captures} reference captures`);
  const max=Math.max(...data.cells.map(c=>c.share||0),.000001);for(const c of data.cells){const a=.2+.8*c.share/max;poly(c,`rgba(28,105,190,${a})`,`${c.matched_captures} matched / ${c.reference_captures} recorded captures (${pct(c.share)})`);}
  for(const p of data.points||[]){const [x,y]=xy(...p.lv95);const dot=el('svg:circle',{cx:x,cy:y,r:2,fill:'#d7d7d9',tabindex:0,role:'button','aria-label':`Ranked photograph ${p.rank}, coordinates available`},marks);dot.addEventListener('focus',()=>showLocation(`Ranked photograph ${p.rank}`,p.lv95,'recorded camera position'));el('svg:title',{text:`Ranked match ${p.rank}`},dot);}
 }else{const eligible=data.nodes.filter(n=>n.rankable&&!n.withheld);const max=Math.max(...eligible.map(n=>n.shared?.mass||0),1e-10);for(const n of data.nodes){const [x,y]=xy(...n.lv95),supported=n.rankable&&!n.withheld, mass=n.shared?.mass;
  const label=supported?`Relative model comparison weight ${Number(mass).toPrecision(3)}; supported by ${n.captures} recorded photographs from ${n.campaigns} capture groups; ${n.comparability}; ${n.bridge}; ${n.prior_sensitive?'sensitive to modelling assumptions':'not flagged as sensitive to modelling assumptions'}`:n.withheld_reason||`Not comparable: ${n.comparability}`;
  const dot=el('svg:circle',{cx:x,cy:y,r:2,fill:supported?`rgba(203,77,38,${.22+.78*(mass||0)/max})`:'none',stroke:supported?(n.prior_sensitive?'#593000':'none'):'#66777b','stroke-width':.8,'stroke-dasharray':supported?'':'2 2',tabindex:0,role:'button','aria-label':label+'; coordinates available'},marks);modelDots.push(dot);dot.addEventListener('focus',()=>showLocation(label,n.lv95,'modelled node centre, not a camera position'));el('svg:title',{text:label},dot);}}
 selectedMark=el('svg:circle',{cx:0,cy:0,r:8,fill:'none',stroke:'#fff','stroke-width':1.5,'pointer-events':'none',visibility:'hidden'},marks);
 svg.addEventListener('click',event=>{if(event.target.closest('polygon'))return;const rect=svg.getBoundingClientRect(),size=600/viewport.zoom,x=viewport.x+(event.clientX-rect.left)/rect.width*size,y=viewport.y+(event.clientY-rect.top)/rect.height*size;
  const candidates=model?data.nodes:(data.points||[]),maxDist=9/rect.width*size;let nearest=null,best=maxDist*maxDist;
  for(const candidate of candidates){const [cx,cy]=xy(...candidate.lv95),dist=(cx-x)**2+(cy-y)**2;if(dist<best){best=dist;nearest=candidate;}}
  if(!nearest)return;const [cx,cy]=xy(...nearest.lv95);selectedMark.setAttribute('cx',cx);selectedMark.setAttribute('cy',cy);selectedMark.setAttribute('visibility','visible');showLocation(model?`Modelled node: ${nearest.rankable&&!nearest.withheld?'supported':'limited support'}; ${nearest.captures||0} reference photographs, ${nearest.campaigns||0} capture groups`:`Ranked photograph ${nearest.rank}`,nearest.lv95,model?'modelled node centre, not a camera position':'recorded camera position');});
 el('svg:rect',{x:20,y:20,width:560,height:560,fill:'none',stroke:'#738084','stroke-width':1},svg);
 el('p',{class:'cap',text:model?'Colour scales to the supported nodes in this view. Small changes to a photograph can change its nearest prototypes. This is neither a probability of origin nor a graph-match probability.':'Colour scales to the largest observed share in this view. Sampling gaps remain uncoloured. Locations are camera positions, not every object visible in a photograph.'},box);
 return ()=>selection;
}
async function drawResults(e){
 const v=await json(`/uploads/${active.id}/visualization`);isCurrent(e);
 graph=await json(`/uploads/${active.id}/graph`);crop=await picture(`/uploads/${active.id}/crop.png`);manifest=await json('/manifest');isCurrent(e);
 root.replaceChildren();const title=el('header',{},root);el('p',{class:'eyebrow',text:'Local analysis · Biel/Bienne'},title);el('h2',{text:'Relationships within the photograph, comparable conditions within Biel'},title);
 el('p',{class:'biel-intro',text:'A scene graph turns a photograph into visual areas and links between them: where each area lies, which areas draw visual attention, and how smaller areas form larger ones. It helps find similar combinations and arrangements in recorded Biel photographs. It is a visual comparison, not a complete description of objects or a claim about why a place looks this way.'},title);
 const dashboard=el('div',{class:'dashboard'},root);
 const panel=(name,title)=>{const p=el('section',{class:'biel-panel biel-'+name},dashboard);el('h3',{text:title},p);return p;};
 const photoPanel=panel('photo','Photograph and attention'),detailPanel=panel('details','Region measurements'),observedPanel=panel('observed','Observed matches'),modelPanel=panel('model','Modelled conditions'),matchesPanel=panel('matches','Comparable photographs'),settingsPanel=panel('settings','Comparison settings');
 const viewerState=v.attention.status==='measured'?buildViewer(photoPanel,detailPanel,settingsPanel,{q:adapt(v,graph)}):()=>({level:4,layer:1});if(v.attention.status!=='measured')el('p',{class:'status',text:'Patch attention is unavailable for this result. Graph comparisons and maps remain separate below.'},photoPanel);
 const tools=el('div',{class:'toolbar'},settingsPanel);const compare=el('div',{class:'setting'},tools);el('label',{for:'biel-mode',text:'Compare'},compare);const mode=el('select',{id:'biel-mode'},compare);for(const [value,label] of [['combined','Content + arrangement'],['content','Content'],['arrangement','Arrangement']])el('option',{value,text:label},mode);el('small',{text:'Content compares visual features. Arrangement compares where corresponding regions sit. Combined uses both.'},compare);
 const neighbourhood=el('div',{class:'setting'},tools);el('label',{for:'biel-scale',text:'Neighbourhood'},neighbourhood);const scale=el('select',{id:'biel-scale'},neighbourhood);for(const s of [50,200,800])el('option',{value:s,text:s+' m',...(s===200?{selected:''}:{})},scale);el('small',{text:'Map cell width. Smaller cells show local variation but have fewer reference photographs.'},neighbourhood);
 const depth=el('button',{type:'button',text:'Deeper search · 1,000 candidates'},settingsPanel);el('p',{class:'control-hint',text:'Re-rank a longer shortlist. This may take longer and is still not an exhaustive search.'},settingsPanel);
 const reportButton=headerReportButton||el('button',{type:'button',text:'Download Biel A4 report · PNG'},settingsPanel);reportButton.hidden=false;reportButton.disabled=true;el('p',{class:'control-hint',text:'The A4 download above saves the current photograph, measured regions and words, both Biel maps, comparable photographs and interpretation notes in one landscape page at 300 dpi.'},settingsPanel);const reportStatus=headerReportStatus||el('p',{class:'control-hint',role:'status'},settingsPanel);
 const download=el('button',{type:'button',text:'Download comparison evidence'},settingsPanel);el('p',{class:'control-hint',text:'Full numerical evidence retains source metadata and the unchanged research ranking.'},settingsPanel);
 let k=300,revision=0,reportData={observed:null,model:null,coverage:null},observedSelection=()=>null,modelSelection=()=>null;
 async function update(){const run=++revision;download.disabled=true;reportButton.disabled=true;reportStatus.textContent='Preparing Biel comparisons for the A4 report…';reportData={observed:null,model:null,coverage:null};observedSelection=()=>null;modelSelection=()=>null;
  matchesPanel.replaceChildren(el('h3',{text:'Comparable photographs'}),el('p',{class:'status',text:'Finding comparable arrangements…'}));
  observedPanel.replaceChildren(el('h3',{text:'Observed matches'}),el('p',{class:'status',text:'Loading observed comparison…'}));
  modelPanel.replaceChildren(el('h3',{text:'Modelled conditions'}),el('p',{class:'status',text:'Loading model map…'}));
  let currentSearch;
  try{currentSearch=await json('/search',{query:{upload:active.id},mode:mode.value,k,page_size:50,presentation:'capture_diverse'});isCurrent(e);if(run!==revision)return;search=currentSearch;}
  catch(error){if(error.name!=='AbortError'&&e===epoch&&run===revision){matchesPanel.replaceChildren(el('p',{class:'status',text:error.message}));reportStatus.textContent='The Biel comparison could not load, so the A4 report is not ready. Try changing a comparison setting.';}return;}
  download.disabled=false;
  // Maps and photographic evidence are independent views. A map or one missing
  // archive image must never erase otherwise valid comparison photographs.
  const maps=Promise.allSettled([json('/map/observed',{search_id:currentSearch.search_id,scale:Number(scale.value)}),json('/map/model',{query:{upload:active.id},scale:Number(scale.value)}),json('/coverage?scale='+scale.value)]);
  matchesPanel.replaceChildren();el('h3',{text:'Comparable photographs'},matchesPanel);
  el('p',{class:'cap',text:'The scores are similarities from 0 to 1, not probabilities. Content compares visual appearance; arrangement compares where matching areas sit; combined uses both. Displayed examples use photographic providers; the research ranking and maps retain all eligible sources.'},matchesPanel);
  const matches=el('div',{class:'matches'},matchesPanel);let shown=0,failed=0,page=currentSearch;
  try{
   for(let p=1;p<=Math.min(currentSearch.pages||1,6)&&shown<3;p++){
    if(p>1)page=await json(`/searches/${currentSearch.search_id}?page=${p}&page_size=50&presentation=capture_diverse`);
    isCurrent(e);if(run!==revision)return;
    for(const row of page.results.filter(r=>DISPLAY_PROVIDERS.has(String(r.image.provider).toLowerCase()))){
     if(shown>=3)break;
     try{await drawMatch(matches,row,e,currentSearch.search_id);shown++;}
     catch(error){if(error.name==='AbortError')throw error;failed++;}
     isCurrent(e);if(run!==revision)return;
    }
   }
   if(!shown)el('p',{class:'status',text:failed?'Comparable photographs were found, but their images or graph details could not be loaded. Retry the comparison.':'No eligible photographic example appears in the ranked shortlist. The full ranking remains in the evidence download.'},matches);
   else if(failed)el('p',{class:'cap',text:`${failed} other comparison${failed===1?'':'s'} could not be displayed.`},matchesPanel);
  }catch(error){if(error.name!=='AbortError'&&e===epoch&&run===revision)el('p',{class:'status',text:`Photo comparison interrupted: ${error.message}`},matchesPanel);}
  const [observed,model,coverage]=await maps;isCurrent(e);if(run!==revision)return;
  reportData={observed:observed.status==='fulfilled'&&observed.value.status==='complete'?observed.value:null,model:model.status==='fulfilled'&&model.value.status==='complete'?model.value:null,coverage:coverage.status==='fulfilled'&&coverage.value.status==='complete'?coverage.value:null};
  try{
   if(reportData.observed&&reportData.coverage)observedSelection=mapPanel(observedPanel,observed.value,coverage.value,false);
   else observedPanel.replaceChildren(el('p',{class:'status',text:observed.status==='fulfilled'&&observed.value.reason?observed.value.reason:'The observed map is temporarily unavailable; photograph comparisons remain available.'}));
  }catch(error){observedPanel.replaceChildren(el('p',{class:'status',text:'The observed map could not be drawn; photograph comparisons remain available.'}));}
  try{
   if(reportData.model)modelSelection=mapPanel(modelPanel,model.value,null,true);
   else modelPanel.replaceChildren(el('p',{class:'status',text:model.status==='fulfilled'&&model.value.reason?model.value.reason:'The model map is temporarily unavailable; photograph comparisons remain available.'}));
  }catch(error){modelPanel.replaceChildren(el('p',{class:'status',text:'The model map could not be drawn; photograph comparisons remain available.'}));}
  reportButton.disabled=false;reportStatus.textContent='';
 }
 mode.onchange=update;scale.onchange=update;depth.onclick=()=>{k=1000;depth.disabled=true;update()};download.onclick=async()=>{try{const res=await request(`/evidence/${search.search_id}.json`);const url=URL.createObjectURL(await res.blob());objectURLs.push(url);const a=el('a',{href:url,download:'biel-comparison-evidence.json'},root);a.click();a.remove()}catch(error){message(error.message)}};
 reportButton.onclick=async()=>{if(!window.BielReport){reportStatus.textContent='The report renderer is unavailable. Reload the page and try again.';return;}const reportRevision=revision;reportButton.disabled=true;reportStatus.textContent='Preparing A4 report…';try{const result=await window.BielReport.download({uploadId:active.id,crop,visualization:v,viewer:viewerState(),heat:photoPanel.querySelector('canvas.heat'),graphSvg:photoPanel.querySelector('.stage svg'),frame:manifest.frame.footprint_lv95,observed:reportData.observed,coverage:reportData.coverage,model:reportData.model,observedSelection:observedSelection(),modelSelection:modelSelection(),matchCards:[...matchesPanel.querySelectorAll('.match')],mode:mode.value,scale:Number(scale.value),k},()=>e===epoch&&revision===reportRevision);reportStatus.textContent=`A4 report downloaded (${(result.blob.size/1048576).toFixed(1)} MB).`;}catch(error){reportStatus.textContent=`Report could not be prepared: ${error.message}`;}finally{if(e===epoch&&revision===reportRevision)reportButton.disabled=false;}};
 await update();isCurrent(e);el('p',{class:'foot',text:'All supplied word rankings are shown without a display filter. They are inherited DINO.txt associations, not verified names, and can include irrelevant caption phrases. Word heat fields are independently scaled. Depth and surface directions are monocular estimates. The finished Biel model is a development comparison; its primary joint-training mechanism claim was not established. The sealed outer test is excluded.'},root);
}
function reset(){epoch++;controller?.abort();controller=null;if(active){fetch('/api/biel/v1/jobs/'+active.id,{method:'DELETE',headers:{'X-Upload-Key':active.key},credentials:'same-origin'}).catch(()=>{});}active=null;selected=null;button.disabled=true;button.setAttribute('aria-busy','false');if(headerReportButton){headerReportButton.disabled=true;headerReportButton.hidden=true;}if(headerReportStatus)headerReportStatus.textContent='';host.hidden=true;root.replaceChildren();for(const u of objectURLs)URL.revokeObjectURL(u);objectURLs=[];}
window.addEventListener('pagehide',()=>{if(active)fetch('/api/biel/v1/jobs/'+active.id,{method:'DELETE',headers:{'X-Upload-Key':active.key},credentials:'same-origin',keepalive:true}).catch(()=>{});});
window.BielLocalAnalysis={reset,setImage(value){selected=value;button.disabled=false;}};
button.addEventListener('click',async()=>{
 if(!selected||button.disabled)return;const e=epoch,started=Date.now();button.setAttribute('aria-busy','true');controller=new AbortController();button.disabled=true;host.hidden=false;message('Preparing local analysis on the Biel GPU. The first request after idle time may need a few minutes to start the model…');host.scrollIntoView({behavior:'smooth',block:'start'});
 let terminal=false;
 try{if(!active){const file=await selected.getBlob();isCurrent(e);if(file.size>20*1024*1024)throw Error('Biel analysis accepts photographs up to 20 MiB. Choose a smaller image.');
   const headers={'Content-Type':file.type||'image/jpeg'};if(selected.nationalUploadId)headers['X-Landscape-National-Upload-Id']=selected.nationalUploadId;
   const accepted=await(await request('/uploads',{method:'POST',headers,body:file,signal:null},null)).json();if(e!==epoch){await fetch('/api/biel/v1/jobs/'+accepted.job_id,{method:'DELETE',headers:{'X-Upload-Key':accepted.upload_key},credentials:'same-origin'});isCurrent(e);}active={id:accepted.job_id,key:accepted.upload_key};}
  for(let i=0;i<220;i++){isCurrent(e);const job=await json('/jobs/'+active.id);isCurrent(e);if(job.status==='complete'){message('Image analysis complete. Finding comparable conditions within Biel…');await drawResults(e);button.setAttribute('aria-busy','false');return;}if(['failed','unsupported','cancelled','expired'].includes(job.status)){terminal=true;throw Error(job.error?.message||`Biel analysis ${job.status}.`);}
   message(waitingMessage(job,started));await new Promise(resolve=>setTimeout(resolve,2000));}
  throw Error('Biel analysis is still running. Retry will check this same upload without using another upload slot.');
 }catch(error){if(error.name!=='AbortError'&&e===epoch){if(terminal)active=null;message(error.message+(active?' Retry continues the same upload.':''));button.disabled=false;button.setAttribute('aria-busy','false');}}
});
})();
