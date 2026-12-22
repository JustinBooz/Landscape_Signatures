(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const make = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
  const format = (n, digits = 0) => Number(n).toLocaleString(undefined, {maximumFractionDigits: digits});
  const params = new URLSearchParams(location.search);
  let data, outline, current, radius = ['0','1','2'].includes(params.get('radius')) ? Number(params.get('radius')) : 1;
  const mapURL = p => '/#/atlas?' + new URLSearchParams({e:p.e.toFixed(1),n:p.n.toFixed(1),width:'15',layers:'imagery,current-profile'});
  function image(p) {
    if (p.panorama) { const el = make('img'); el.src = p.panorama.url; el.alt = `Stitched views of capture ${p.capture_id}`; el.loading = 'lazy'; return el; }
    const t = p.thumbnail, el = make('span',undefined,'sprite');
    el.setAttribute('role','img'); el.setAttribute('aria-label',`Photograph of capture ${p.capture_id}`);
    el.style.backgroundImage = `url("${t.url}")`;
    el.style.backgroundSize = `${100*t.sheet_width/t.width}% ${100*t.sheet_height/t.height}%`;
    el.style.backgroundPosition = `${t.sheet_width>t.width ? 100*t.x/(t.sheet_width-t.width):0}% ${t.sheet_height>t.height ? 100*t.y/(t.sheet_height-t.height):0}%`;
    return el;
  }
  function description(p) {
    let text = p.identity_status === 'equivalent_not_identical' ? 'Equivalent corrected imagery; not claimed to be identical original encoding pixels.' : 'Linked to the exact recorded capture.';
    if (p.panorama) text += ' Stitched views; orientation is not guaranteed.';
    else if (p.supported_views > 1) text += ` This image shows only one of ${p.supported_views} supported views averaged in the profile.`;
    return text;
  }
  function photo(p) {
    const b = make('button',undefined,'photo'); b.type='button'; b.setAttribute('aria-label',`Enlarge capture ${p.capture_id}`); b.append(image(p));
    b.onclick=()=> { const v=make('div',undefined,'photo');v.append(image(p));$('large-photo').replaceChildren(v,make('figcaption',`Capture ${p.capture_id}. ${description(p)}`));$('enlarged').showModal();};return b;
  }
  function card(m, mode, others) {
    const el=make('article',undefined,'card');el.append(photo(m.photo),make('p',`${format(m.geographic_distance_km)} km away`,'distance'),make('p',`Capture ${m.capture_id}`,'caption'));
    const shared=others.has(m.capture_id);el.append(make('p',shared?'In both selections':'Only in this selection',shared?'same':'same new'));
    const a=make('a','Map ↗');a.href=mapURL(m.photo);a.style.fontSize='12px';el.append(a);
    const detail=make('details');detail.append(make('summary','Distances and image details'));
    detail.append(make('p',`Full-profile distance ${format(m.full_distance,4)} (rank ${m.full_rank}); content distance ${format(m.content_distance,4)} (rank ${m.content_rank}). Arrangement contributes ${format(100*m.configuration_fraction,1)}% of squared full-profile distance. These distances are not probabilities of sameness.`),make('p',description(m.photo)));
    el.append(detail); return el;
  }
  function drawMap(q,r) {
    const svg=$('map'), ns='http://www.w3.org/2000/svg';svg.replaceChildren();
    const bounds=[2480000,1070000,2840000,1300000], scale=Math.min(610/(bounds[2]-bounds[0]),390/(bounds[3]-bounds[1]));
    const pt=(e,n)=>[15+(e-bounds[0])*scale,405-(n-bounds[1])*scale];
    const add=(tag,attrs,title)=>{const e=document.createElementNS(ns,tag);for(const [k,v]of Object.entries(attrs))e.setAttribute(k,v);if(title){const t=document.createElementNS(ns,'title');t.textContent=title;e.append(t);}svg.append(e);return e;};
    const polygons=outline.type==='Polygon'?[outline.coordinates]:outline.coordinates;
    for(const polygon of polygons) add('path',{d:polygon.map(ring=>'M'+ring.map(([e,n])=>pt(e,n).join(',')).join('L')+'Z').join(''),'fill-rule':'evenodd'});
    const [qx,qy]=pt(q.photo.e,q.photo.n);
    for(const [key,color] of [['nearest_full','#e6ba75'],['nearest_content','#83cad5']]) for(const m of r[key]) {const [x,y]=pt(m.photo.e,m.photo.n);add('line',{x1:qx,y1:qy,x2:x,y2:y,stroke:color});add('circle',{cx:x,cy:y,r:key==='nearest_full'?5:2.6,fill:color},`Capture ${m.capture_id}, ${format(m.geographic_distance_km)} km`);}
    add('line',{x1:qx-6,y1:qy,x2:qx+6,y2:qy,stroke:'#fff','stroke-width':2});add('line',{x1:qx,y1:qy-6,x2:qx,y2:qy+6,stroke:'#fff','stroke-width':2});
  }
  function render() {
    const q=data.queries.find(q=>q.capture_id===current);if(!q)throw new Error(`No measured comparison exists for requested capture ${current}. Choose one of the listed starting scenes.`);
    const r=q.radii[radius];$('query').value=String(current);$('radius').value=radius;$('radius-value').textContent=`${r.minimum_distance_km} km`;
    $('query-photo').replaceChildren(photo(q.photo),make('figcaption',description(q.photo)));
    $('query-title').textContent=`Capture ${current}`;$('query-details').textContent=`E ${format(q.photo.e)}, N ${format(q.photo.n)}`;$('query-map').href=mapURL(q.photo);
    $('coverage').textContent=`${format(r.eligible_photos)} eligible comparison captures beyond ${r.minimum_distance_km} km. Self and known acquisition group excluded.`;
    $('agreement').textContent=`${r.top6_overlap_count} of the six displayed matches occur in both selections.`;
    const f=new Set(r.nearest_full.map(m=>m.capture_id)),c=new Set(r.nearest_content.map(m=>m.capture_id));
    $('full').replaceChildren(...r.nearest_full.map(m=>card(m,'full',c)));$('content').replaceChildren(...r.nearest_content.map(m=>card(m,'content',f)));drawMap(q,r);
    document.querySelectorAll('.gallery button').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.capture)===current)));
    const url=new URL(location.href);url.searchParams.set('capture',current);url.searchParams.set('radius',radius);history.replaceState(null,'',url);
    $('comparison').hidden=false;$('status').textContent='Same photographs, same geographic exclusions, one clearly defined change to the comparison.';
  }
  function safeRender(){try{render();}catch(e){$('comparison').hidden=true;$('status').textContent=e.message;}}
  async function init(){
    const fetchJSON=async path=>{const r=await fetch(path);if(!r.ok)throw new Error(`Could not load ${path} (${r.status})`);return r.json();};
    [data,outline]=await Promise.all([fetchJSON('MATCHES.json'),fetchJSON('outline.json')]);if(data.schema!=='appearance-match-ablation-v1'||!data.complete)throw new Error('This comparison generation is incomplete.');
    for(const [i,q]of data.queries.entries()){
      const option=make('option',`${String(i+1).padStart(2,'0')} · Capture ${q.capture_id}`);option.value=q.capture_id;$('query').append(option);
      const b=make('button');b.type='button';b.dataset.capture=q.capture_id;b.setAttribute('aria-label',`Compare capture ${q.capture_id}`);b.append(image(q.photo),make('span',`${String(i+1).padStart(2,'0')} · Capture ${q.capture_id}`,'label'));b.onclick=()=>{current=q.capture_id;safeRender();$('comparison').scrollIntoView({behavior:'smooth',block:'start'});};$('gallery').append(b);
    }
    current=params.has('capture')?Number(params.get('capture')):data.queries[0].capture_id;
    $('query').onchange=e=>{current=Number(e.target.value);safeRender();};$('radius').oninput=e=>{radius=Number(e.target.value);safeRender();};$('close').onclick=()=>$('enlarged').close();safeRender();
  }
  init().catch(e=>{$('status').textContent=e.message;});
})();
