'use strict';
const BASE='/graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/';
const REPORT=BASE+'campaign_findings_20260927/';
const CITY=BASE+'spatial_regions_city_core_v2_20260928/atlas_public_50m/';
const FIELD=REPORT+'manifold/';
const AXES=BASE+'axis_overlay_v1style_20260928/';
const REGIONS=BASE+'spatial_regions_r1024/profile_colours/';
const $=id=>document.getElementById(id), frame=$('result-frame');
let roster=[], cityLoadError='', currentView='', currentCity='', requestedURL='', lastURL='', frameLoading=false;
let readyTimer;const enhancedDocuments=new WeakSet();
const normalize=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase();
const slug=c=>c.slug||c.scope||c.url?.split('/')[1];
function markCurrent(element,active){if(active)element.setAttribute('aria-current','page');else element.removeAttribute('aria-current')}
function displayedURL(){
  const u=new URL(frame.contentWindow.location.href);
  const other=frame.contentDocument.getElementById('otherView');
  if((u.pathname.startsWith(FIELD)||u.pathname.startsWith('/atlas/'))&&other){
    const link=new URL(other.href),hashQuery=link.hash.indexOf('?');
    const q=link.search||(hashQuery>=0?link.hash.slice(hashQuery):'');
    if(q)u.search=q;
  }
  return u;
}
function routeFor(url,preserveCity=false){
  const p=url.pathname;
  if(p==='/atlas/'||p==='/atlas/index.html'){
    if(preserveCity&&currentView==='cities'&&currentCity){const q=new URLSearchParams(url.search);q.set('city',currentCity);return '#/cities?'+q;}
    return '#/atlas'+url.search;
  }
  if(p==='/research.html'||p==='/research'||p==='/discoveries/'||p==='/discoveries/index.html')return '#/findings'+(url.hash?'?section='+encodeURIComponent(url.hash.slice(1)):'');
  if(p.startsWith('/discoveries/')){const topic=p.split('/').pop().replace(/\.html$/,'');if(['character','geography','scale','resemblance'].includes(topic))return '#/findings?topic='+topic}
  if(p===FIELD||p===FIELD+'index.html')return '#/manifold'+url.search;
  if(p===FIELD+'map.html'||p===FIELD+'map')return '#/atlas?layer=field'+(url.search?'&'+url.search.slice(1):'');
  if(p===AXES||p===AXES+'index.html')return '#/atlas?layer=axes'+(url.search?'&'+url.search.slice(1):'');
  if(p===REGIONS||p===REGIONS+'index.html'){
    const q=new URLSearchParams(url.search);q.delete('layer');q.set('layers','imagery,current-regions');q.set('m_region','national/gaussian_00001');
    return '#/atlas?'+q;
  }
  if(p===CITY||p===CITY+'index.html')return '#/cities';
  if(p.startsWith(CITY+'cities/'))return '#/cities?city='+p.slice((CITY+'cities/').length).split('/')[0]+(url.search?'&'+url.search.slice(1):'');
  if(p===REPORT+'methods.html'||p===REPORT+'methods')return '#/methods';
  if(p===REPORT||p===REPORT+'index.html')return '#/evidence'+(url.hash?'?section='+encodeURIComponent(url.hash.slice(1)):'');
  return null;
}
function frameURL(view,params){
  const q=new URLSearchParams(params);
  if(view==='manifold')return FIELD+(q.size?'?'+q:'');
  if(view==='atlas'){
    const oldLayer=q.get('layer');
    if(oldLayer==='axes'||(!oldLayer&&q.has('axis'))){if(!q.has('layers'))q.set('layers','imagery,axis');if(!q.has('points'))q.set('points','off')}
    if(oldLayer==='regions'){if(!q.has('layers'))q.set('layers','imagery,current-regions');if(!q.has('m_region'))q.set('m_region','national/gaussian_00001');}
    q.delete('layer');
    return '/atlas/'+(q.size?'?'+q:'');
  }
  if(view==='cities'){
    const city=q.get('city');q.delete('city');
    const row=roster.find(c=>slug(c)===city&&c.ready);if(!row)return null;
    currentCity=city;$('city-jump').value=city;
    if(!['15','10','5'].includes(q.get('width')))q.set('width','15');
    const width=q.get('width');
    for(const [key,value] of Object.entries({e:row.centre[0],n:row.centre[1],ce:row.centre[0],cn:row.centre[1],cw:width,
      layers:'imagery,current-regions',m_region:row.region_id,m_cut:500,oi:70,ocr:95}))if(!q.has(key))q.set(key,String(value));
    document.querySelectorAll('[data-width]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.width===q.get('width'))));
    return '/atlas/?'+q;
  }
  if(view==='methods')return REPORT+'methods.html';
  if(view==='examples')return REPORT+'global_axis_pairs/examples/';
  if(view==='findings'){const raw=q.get('section')||q.get('topic'),section=({character:'directions',contrast:'directions',pairs:'directions',questions:'resemblance',local:'scale'})[raw]||raw;return '/discoveries/'+(section?'#'+encodeURIComponent(section):'');}
  if(view==='evidence')return '/discoveries/'+(q.has('section')?'#'+encodeURIComponent(q.get('section')):'');
  return null;
}
function adjustHeight(){document.documentElement.style.setProperty('--mast',document.querySelector('.masthead').getBoundingClientRect().height+'px')}
new ResizeObserver(adjustHeight).observe(document.querySelector('.masthead'));
function setView(view){
  currentView=view;
  document.querySelectorAll('nav [data-view]').forEach(a=>markCurrent(a,a.dataset.view===(view==='evidence'?'findings':view)));
  $('overview').hidden=view!=='finding';$('landscape-index').hidden=view!=='landscape-index';$('city-picker').hidden=true;$('explorer').hidden=view==='finding'||view==='landscape-index';
  $('atlas-tabs').hidden=true;$('city-toolbar').hidden=view!=='cities';
  const titles={finding:'Landscape Signatures',manifold:'Swiss Manifold',atlas:'Atlas','landscape-index':'Landscape Index',cities:'Cities',methods:'Methods',findings:'Discoveries',examples:'Visual direction examples',evidence:'Research evidence'};
  document.title=(titles[view]||'Landscape Signatures')+(view==='finding'?'':' · Landscape Signatures');
}
function renderCities(){
  if(cityLoadError){$('city-list').replaceChildren();$('city-count').textContent=cityLoadError;$('city-missing').textContent='Earlier city maps are not used as a fallback. Please reload to fetch the current catalogue.';return;}
  const query=normalize($('city-search').value);
  const matching=roster.filter(c=>normalize(c.name).includes(query));
  $('city-list').replaceChildren(...matching.map(c=>{
    const a=document.createElement(c.ready?'a':'div');a.className='city-card';
    if(c.ready)a.href='#/cities?city='+slug(c)+'&width=15';else a.setAttribute('aria-disabled','true');
    const h=document.createElement('h2');h.textContent=c.name;
    const text=document.createElement('span');text.textContent=c.ready?'15 / 10 / 5 km · Current regions':'Current regionalization awaiting verification';
    a.append(h,text);if(c.ready){const arrow=document.createElement('strong');arrow.textContent='↗';a.append(arrow);}return a;
  }));
  $('city-count').textContent=query?matching.length+' matching cities · '+matching.filter(c=>c.ready).length+' current maps available':roster.filter(c=>c.ready).length+' current regionalizations available across '+roster.length+' named cities';
  $('city-missing').textContent=roster.some(c=>!c.ready)?'Cities marked as awaiting verification will appear here when their current regionalizations are ready. Earlier model results are not substituted.':'';
}
function loadFrame(url){
  const absolute=new URL(url,location.origin).href;
  if(frame.src===absolute&&enhancedDocuments.has(frame.contentDocument)&&!frameLoading)return;
  requestedURL=absolute;lastURL=absolute;frameLoading=true;$('frame-loading').hidden=false;frame.hidden=false;frame.style.visibility='hidden';frame.src=absolute;
  clearInterval(readyTimer);
  readyTimer=setInterval(()=>{
    try{const doc=frame.contentDocument;if(doc&&doc.readyState!=='loading'&&doc.URL!== 'about:blank'&&new URL(doc.URL).pathname===new URL(absolute).pathname){clearInterval(readyTimer);enhanceFrame()}}catch{}
  },100);
}
async function navigate(){
  if(location.hash&& !location.hash.startsWith('#/'))return;
  let [view,query='']=(location.hash.replace(/^#\//,'')||'finding').split('?');
  if(view==='communities'||view==='predict'){location.replace('/archive/v1/#/'+view+(query?'?'+query:''));return}
  if(view==='docs')view='methods';
  if(!['finding','manifold','atlas','landscape-index','cities','methods','findings','examples','evidence'].includes(view))view='finding';
  setView(view);
  if(view==='finding'){clearInterval(readyTimer);return}
  if(view==='landscape-index'){clearInterval(readyTimer);indexOpen();return}
  if(view==='cities'){
    await citiesReady;
    if(cityLoadError||!new URLSearchParams(query).has('city')){$('explorer').hidden=true;$('city-picker').hidden=false;renderCities();return}
  }
  const url=frameURL(view,new URLSearchParams(query));
  if(url)loadFrame(url);else{location.hash='#/cities'}
}
function enhanceFrame(){
  try{
    if($('explorer').hidden)return;
    const doc=frame.contentDocument,win=frame.contentWindow;
    if(!doc||!doc.body)return;
    if(enhancedDocuments.has(doc))return;enhancedDocuments.add(doc);
    // Keep the authoritative explorers and their controls, inside one site shell.
    if(!doc.querySelector('link[href^="/explorer-theme.css"]')){const theme=doc.createElement('link');theme.rel='stylesheet';theme.href='/explorer-theme.css';doc.head.append(theme)}
    const css=doc.createElement('style');css.textContent=`
      .research-topnav,body>nav,body>header nav{display:none!important}
      :root{font-family:Areal,Arial,sans-serif!important}
      body{font-family:Areal,Arial,sans-serif!important}
      h1,h2,h3{font-family:Areal,Arial,sans-serif!important}
      body>header:not(.hero){display:none!important}
      .app{height:100vh!important}
      @media(max-width:780px){.app{height:auto!important}}
    `;doc.head.append(css);
    if(win.location.pathname.startsWith(AXES)){
      const s=doc.createElement('style');s.textContent='@media(min-width:801px){body>main{height:100vh!important}}';doc.head.append(s);
    }
    if(win.location.pathname.startsWith(CITY)){
      const first=doc.body.querySelector(':scope > a');if(first&&first.textContent.includes('cities'))first.hidden=true;
    }
    if(win.location.pathname===FIELD||win.location.pathname===FIELD+'index.html'){
      const title=doc.querySelector('aside h1');if(title)title.textContent='The Swiss Manifold';
    }
    doc.addEventListener('click',event=>{
      const a=event.target.closest('a[href]');if(!a||event.button!==0||event.metaKey||event.ctrlKey||event.shiftKey||a.hasAttribute('download'))return;
      const u=new URL(a.href,win.location.href);
      if(u.origin!==location.origin)return;
      if(u.pathname===win.location.pathname&&u.search===win.location.search&&u.hash&&!u.hash.startsWith('#/'))return;
      const route=routeFor(u);
      if(route){event.preventDefault();if(location.hash!==route)location.hash=route;return}
      if(u.pathname==='/'||u.pathname==='/index.html'){event.preventDefault();location.hash=u.hash.startsWith('#/')?u.hash:'#/finding';return}
      // Preserve local section navigation and photographs; unsupported data links open normally.
    });
    $('frame-loading').hidden=true;frame.hidden=false;frame.style.visibility='visible';frameLoading=false;lastURL=win.location.href;
    win.requestAnimationFrame(()=>win.dispatchEvent(new Event('resize')));
    const route=routeFor(new URL(win.location.href),true);
    if(route&&location.hash!==route){history.replaceState(null,'',route)}
  }catch(error){$('frame-loading').textContent='Open this explorer in its own page.';const a=document.createElement('a');a.href=requestedURL;a.textContent=' Open explorer ↗';$('frame-loading').append(a)}
}
frame.addEventListener('load',enhanceFrame);
// Preserve explorer state in the outer address so bookmarked city/axis/scale views work.
setInterval(()=>{
  if($('explorer').hidden||frame.hidden||frameLoading)return;
  try{const u=displayedURL(),url=u.href;if(url===lastURL)return;lastURL=url;const route=routeFor(u,true);if(route)history.replaceState(null,'',route)}catch{}
},700);
$('city-search').addEventListener('input',renderCities);
$('city-jump').addEventListener('change',()=>{const q=new URLSearchParams(location.hash.split('?')[1]);q.set('city',$('city-jump').value);for(const key of ['e','n','ce','cn','cw','m_region'])q.delete(key);location.hash='#/cities?'+q});
$('city-widths').addEventListener('click',e=>{const b=e.target.closest('[data-width]');if(!b)return;const q=new URLSearchParams(location.hash.split('?')[1]);q.set('width',b.dataset.width);for(const key of ['e','n','ce','cn','cw','m_region'])q.delete(key);location.hash='#/cities?'+q});
const citiesReady=fetch('/cities.json',{cache:'no-store'}).then(r=>{if(!r.ok)throw Error('City list unavailable');return r.json()}).then(data=>{
  if(data.generation!=='current-model-verified-region-navigation'||!Array.isArray(data.cities))throw Error('Earlier or invalid city catalogue');
  for(const c of data.cities){
    if(c.ready===true&&(!Array.isArray(c.centre)||c.centre.length!==2||!c.centre.every(Number.isFinite)||
      typeof c.scope!=='string'||typeof c.region_id!=='string'||!c.region_id.startsWith(c.scope+'/')))throw Error('Current city map metadata incomplete');
  }
  roster=data.cities.map(c=>({...c,ready:c.ready===true}));$('city-jump').replaceChildren();
  for(const c of roster.filter(c=>c.ready)){const o=document.createElement('option');o.value=slug(c);o.textContent=c.name;$('city-jump').append(o)}
}).catch(()=>{roster=[];cityLoadError='The current verified city catalogue could not load.';renderCities();});
window.addEventListener('hashchange',navigate);
document.querySelector('nav[aria-label="Main navigation"]').addEventListener('click',event=>{
  const a=event.target.closest('[data-view]');if(!a||!['manifold','atlas'].includes(a.dataset.view)||event.metaKey||event.ctrlKey||event.shiftKey)return;
  try{
    const u=displayedURL();if(!u.pathname.startsWith(FIELD)&&!u.pathname.startsWith('/atlas/'))return;
    const q=new URLSearchParams(u.search);q.delete('layer');
    event.preventDefault();location.hash='#/'+a.dataset.view+(q.size?'?'+q:'');
  }catch{}
});

// The Landscape Index separates measured occurrences from the optional national
// model's conditional visual-context layer. Neither map locates the query image.
const INDEX_BOX=[2450000,1070000,2840000,1310000];
const indexState={ready:false,connecting:false,summary:null,result:null,queryToken:0,preview:null,
  atoms:[],atomId:null,atomIncidence:new Map(),patterns:[],patternId:null,map:null,mapKind:'coverage',mapTicket:0,selectedCell:null,photoTicket:0,
  mapCamera:{e:2645000,n:1190000,width:430000},mapGeneration:0,mapLoadedGeneration:-1,mapTimer:null,mapDue:0,mapRunning:false,mapQueued:false,
  mapDrag:null,mapTouches:new Map(),mapPinch:null,mapBaseBox:null,mapBaseTicket:0,mapBaseTimer:null,
  prediction:null,predictionTicket:0,predictionKind:null,predictionId:null,relations:null,relationTab:'joint',expandedPatterns:false,uploaded:false,profileSupported:true,currentKey:null,
  cellLayer:{kind:'support'},cellDirections:[],reportPredictionDone:false,reportRelationsDone:false,boundary:null};
fetch('/atlas/swiss-boundary-2056.json').then(response=>{
  if(!response.ok)throw Error('Swiss map boundary unavailable');return response.json();
}).then(feature=>{indexState.boundary=feature.geometry;indexDrawMap();}).catch(()=>{});
const indexCount=value=>Number.isFinite(Number(value))?Math.round(Number(value)).toLocaleString('en-CH'):'—';
const indexPercent=value=>Number.isFinite(Number(value))?`${(Number(value)*100).toFixed(1)}%`:'—';
function indexNode(tag,className='',value=''){
  const node=document.createElement(tag);if(className)node.className=className;
  if(value!==undefined&&value!==null)node.textContent=String(value);return node;
}
function indexEmpty(id){const node=$(id);node.replaceChildren();return node}
function indexMessage(id,message){$(id).textContent=message}
function indexStatus(message,error=false){
  const node=$('li-upload-status');node.textContent=message;node.classList.toggle('li-error',error);
}
function indexAuthPrompt(message='Your school-email session may have expired. Use “Sign in / renew access” above, then choose your photograph again if needed.'){
  const note=$('li-access-note');note.textContent=message;note.hidden=false;
}
function indexAuthClear(){ $('li-access-note').hidden=true; }
window.LandscapeIndexAuth={require:indexAuthPrompt,clear:indexAuthClear};
document.querySelectorAll('.li-renew-access,.li-signin').forEach(link=>link.addEventListener('click',()=>{
  if(/^#\/landscape-index(?:\?(?:image=\d+|upload=[0-9a-f]{32}))?$/.test(location.hash)){
    try{sessionStorage.setItem('landscape-index:return',location.hash)}catch{}
  }
}));
async function indexApi(path,options={}){
  let response;
  try{response=await fetch(path,{cache:'no-store',credentials:'same-origin',...options,headers:{'X-Requested-With':'XMLHttpRequest',...(options.headers||{})}})}
  catch{indexAuthPrompt('The connection failed. If your school-email session expired, use “Sign in / renew access” above.');throw Error('The connection failed. Sign in again if your session expired, then retry.')}
  const contentType=response.headers.get('content-type')||'';
  if(response.status===401||response.redirected||contentType.includes('text/html')){
    indexAuthPrompt();throw Error('School-email sign-in required. Use “Sign in / renew access” above.');
  }
  if(!contentType.includes('application/json'))throw Error('The national visual service returned an unexpected response.');
  let body;try{body=await response.json()}catch{throw Error('The national visual service returned an unreadable response.')}
  if(!response.ok){if(response.status===403)indexAuthPrompt('Access was denied. Use “Sign in / renew access” above to choose an eligible school email.');throw Error(body.error||body.message||`The service returned ${response.status}.`)}
  indexAuthClear();
  return body;
}
function indexOpen(){
  if(indexState.ready){indexLoadRoute();if(indexState.result)requestAnimationFrame(()=>{indexDrawMap();indexScheduleMap(100)});return}
  if(indexState.connecting)return;
  indexConnect();
}
function indexBlankAnalysis(){
  window.BielLocalAnalysis?.reset();indexState.bielFile=null;
  $('landscape-index').classList.remove('li-has-result');
  indexState.result=null;indexState.prediction=null;indexState.relations=null;
  indexState.reportPredictionDone=false;indexState.reportRelationsDone=false;
  indexState.predictionTicket++;indexState.map=null;indexState.mapQueued=false;
  clearTimeout(indexState.mapTimer);indexUpdateReportButton();
}
function indexLoadRoute(){
  const query=new URLSearchParams(location.hash.split('?')[1]||'');
  const image=query.get('image')||'',upload=query.get('upload')||'';
  if(/^\d+$/.test(image)){
    if(indexState.currentKey!==`image:${image}`)indexOpenExisting(image);
  }else if(/^[0-9a-f]{32}$/.test(upload)){
    if(indexState.currentKey!==`upload:${upload}`)indexOpenUpload(upload);
  }else if(indexState.currentKey){
    indexState.queryToken++;indexState.currentKey=null;indexBlankAnalysis();
    indexStatus(image||upload?'The image link is invalid. Choose a photograph to start.':'Choose a photograph to start, or open an existing image ID.',!!(image||upload));
  }
}
async function indexConnect(){
  indexState.connecting=true;$('li-unavailable').hidden=true;
  indexMessage('li-service','Connecting to the national visual service…');
  try{
    const summary=await indexApi('/api/summary');
    if(!Number.isFinite(Number(summary?.population?.rows))||!Number.isFinite(Number(summary?.patterns)))throw Error('The connected service does not have a compatible national visual index.');
    indexState.summary=summary;indexState.ready=true;
    indexMessage('li-service',`Connected · ${indexCount(summary.population.rows)} supported photographs · ${indexCount(summary.patterns)} measured combinations`);
    $('li-file').disabled=false;$('li-sample').disabled=false;$('li-existing-id').disabled=false;
    $('li-existing-form').querySelector('button').disabled=false;
    indexStatus('Choose a photograph to start, or open an existing image ID.');
    indexLoadMap();
    indexLoadRoute();
  }catch(error){
    indexState.ready=false;$('li-unavailable').hidden=false;
    indexMessage('li-service',$('li-access-note').hidden?'Landscape Index service unavailable':'School sign-in may be required');
    indexStatus(error.message,true);
    indexMessage('li-map-counts','No national observation data loaded.');
  }finally{indexState.connecting=false}
}
function indexMapSize(){const rect=$('li-map').getBoundingClientRect();return [Math.max(1,rect.width),Math.max(1,rect.height)]}
function indexMapBox(){
  const [width,height]=indexMapSize(),half=indexState.mapCamera.width/2,vertical=half*height/width;
  return [indexState.mapCamera.e-half,indexState.mapCamera.n-vertical,indexState.mapCamera.e+half,indexState.mapCamera.n+vertical];
}
function indexMapProject(e,n){const [width,height]=indexMapSize(),scale=width/indexState.mapCamera.width;
  return [width/2+(e-indexState.mapCamera.e)*scale,height/2-(n-indexState.mapCamera.n)*scale]}
function indexMapUnproject(x,y){const [width,height]=indexMapSize(),scale=indexState.mapCamera.width/width;
  return [indexState.mapCamera.e+(x-width/2)*scale,indexState.mapCamera.n-(y-height/2)*scale]}
function indexClampMapCamera(){const camera=indexState.mapCamera;
  camera.width=Math.max(30,Math.min(900000,camera.width));camera.e=Math.max(2300000,Math.min(3000000,camera.e));
  camera.n=Math.max(900000,Math.min(1450000,camera.n));
}
function indexMapBboxParam(box){return box.map(value=>value.toFixed(3)).join(',')}
function indexPositionBaseMap(){
  const box=indexState.mapBaseBox,img=$('li-map-base');if(!box)return;
  const [x,y]=indexMapProject(box[0],box[3]),[right,bottom]=indexMapProject(box[2],box[1]);
  img.style.left=`${x}px`;img.style.top=`${y}px`;img.style.width=`${right-x}px`;img.style.height=`${bottom-y}px`;
}
function indexSetBaseMap(box=indexMapBox()){
  const ticket=++indexState.mapBaseTicket,[width,height]=indexMapSize(),imageWidth=Math.min(1800,Math.round(width*Math.min(devicePixelRatio||1,1.5)));
  const params=new URLSearchParams({SERVICE:'WMS',VERSION:'1.3.0',REQUEST:'GetMap',LAYERS:'ch.swisstopo.swissimage',STYLES:'',CRS:'EPSG:2056',BBOX:indexMapBboxParam(box),WIDTH:String(imageWidth),HEIGHT:String(Math.max(1,Math.round(imageWidth*height/width))),FORMAT:'image/jpeg'});
  const image=new Image();image.onload=()=>{if(ticket!==indexState.mapBaseTicket)return;
    indexState.mapBaseBox=box;$('li-map-base').src=image.src;indexPositionBaseMap()};
  image.src=`https://wms.geo.admin.ch/?${params}`;
}
function indexNavigateMap(){
  if(indexState.selectedCell){indexEmpty('li-map-photos').append(indexNode('p','li-note',indexState.mapKind==='prediction'?
    'This is a modelled visual-context layer. Switch to observed photographs to inspect recorded evidence.':
    'Select a mapped area or recorded point to inspect original photographs.'))}
  indexState.selectedCell=null;++indexState.photoTicket;$('li-map-tooltip').hidden=true;
  indexDrawMap();if(indexState.mapKind==='prediction'){
    clearTimeout(indexState.mapBaseTimer);indexState.mapBaseTimer=setTimeout(()=>indexSetBaseMap(),300);
  }else indexScheduleMap(350);
}
function indexZoomMap(factor,x,y){
  const [width,height]=indexMapSize(),before=indexMapUnproject(x??width/2,y??height/2);
  indexState.mapCamera.width*=factor;indexClampMapCamera();const after=indexMapUnproject(x??width/2,y??height/2);
  indexState.mapCamera.e+=before[0]-after[0];indexState.mapCamera.n+=before[1]-after[1];indexClampMapCamera();indexNavigateMap();
}
function indexHomeMap(){const [width,height]=indexMapSize();indexState.mapCamera={e:2645000,n:1190000,width:Math.max(430000,260000*width/height)};indexNavigateMap()}
function indexScheduleMap(delay=350){
  if(!indexState.ready||indexState.mapKind==='prediction')return;
  ++indexState.mapGeneration;indexState.mapQueued=true;indexState.mapDue=Date.now()+delay;
  clearTimeout(indexState.mapTimer);indexState.mapTimer=setTimeout(indexRequestMap,delay);
}
function indexRenderQuery(data,uploaded){
  const image=data?.image||{};const root=indexEmpty('li-query-content');
  const photo=data?.preview_url||image.image_url||indexState.preview;
  if(photo){
    if(uploaded&&data?.preview_url){
      const compare=indexNode('div','li-image-comparison');
      const original=indexNode('figure','li-cell-photo');
      const originalImage=indexNode('img','li-query-photo');originalImage.src=photo;originalImage.alt='Unshaded scored crop of the photograph';
      original.append(originalImage,indexNode('figcaption','','Scored photograph'));
      const mapped=indexNode('figure','li-cell-photo');
      const visual=indexNode('div','li-query-visual li-query-visual--grid');
      const mappedImage=indexNode('img','li-query-photo');mappedImage.src=photo;mappedImage.alt='Same scored crop beneath a measured eight by eight cell map';visual.append(mappedImage);
      const grid=indexNode('div','li-query-grid');grid.id='li-query-grid';grid.setAttribute('role','img');grid.setAttribute('aria-label','Measured cell map');visual.append(grid);
      mapped.append(visual,indexNode('figcaption','','Measured cell map'));
      compare.append(original,mapped);root.append(compare);
      const controls=indexNode('div','li-cell-controls');controls.id='li-cell-controls';root.append(controls);
      const note=indexNode('p','li-note');note.id='li-query-grid-note';root.append(note);
    }else{
      const visual=indexNode('div','li-query-visual');const img=indexNode('img','li-query-photo');
      img.src=photo;img.alt='Recorded photograph';visual.append(img);root.append(visual);
    }
  }
  root.append(indexNode('p','li-query-meta',uploaded?'Measured from this photograph':`Recorded image ${image.global_index??'—'}`));
  const support=image.n_usable??data?.n_usable;
  if(Number.isFinite(Number(support)))root.append(indexNode('p','li-note',`${indexCount(support)} of 64 image cells retained by the analysis.`));
  if(uploaded&&data?.compatibility){const details=indexNode('details','li-technical-note');
    details.append(indexNode('summary','','Measurement limitations'),indexNode('p','li-note',data.compatibility.summary||data.compatibility.limitation||'New-image pattern matches are provisional.'));root.append(details)}
  $('li-query').hidden=false;indexRenderCellControls();indexDrawAtomOverlay();
}
function indexRenderCellControls(){
  const controls=$('li-cell-controls');if(!controls)return;
  controls.replaceChildren(indexNode('span','li-cell-control-label','View cell map:'));
  const add=(label,kind,id)=>{const button=indexNode('button','li-cell-button',label);button.type='button';
    button.dataset.cellKind=kind;button.dataset.cellId=String(id??'');
    button.setAttribute('aria-pressed',String(indexState.cellLayer.kind===kind&&String(indexState.cellLayer.id??'')===String(id??'')));
    controls.append(button)};
  add('Retained cells','support','');
  for(const [position,direction] of indexState.cellDirections.slice(0,8).entries())add(`Direction ${position+1}`,'direction',direction.axis);
  if(indexState.atoms.some(row=>Array.isArray(row.cell_activations)))controls.append(indexNode('span','li-cell-control-hint','Select an image feature below for its activation map.'));
}
function indexDrawAtomOverlay(){
  const grid=$('li-query-grid'),note=$('li-query-grid-note');if(!grid||!note)return;
  const layer=indexState.cellLayer||{kind:'support'};
  const atom=layer.kind==='atom'?indexState.atoms.find(row=>indexAtomId(row)===layer.id):null;
  const direction=layer.kind==='direction'?indexState.cellDirections.find(row=>String(row.axis)===String(layer.id)):null;
  const values=atom?.cell_activations||direction?.cell_contributions||null;
  const statuses=indexState.result?.support?.cell_status||[];
  const supported=Array.from({length:64},(_,i)=>statuses[i]==='retained');
  const mapped=Array.isArray(values)&&values.length===64?values:supported.map(ok=>ok?0:null);
  const max=Math.max(0,...mapped.filter(v=>v!==null&&Number.isFinite(Number(v))).map(v=>Math.abs(Number(v))));
  const cells=document.createDocumentFragment();
  for(let i=0;i<64;i++){
    const value=mapped[i],cell=indexNode('span',value===null?'li-query-grid-missing':'li-query-grid-cell');
    const location=`Row ${Math.floor(i/8)+1}, column ${i%8+1}`;
    if(value===null)cell.title=`${location}: excluded from analysis`;
    else if(layer.kind==='support'){cell.style.backgroundColor='rgba(244,244,244,.25)';cell.title=`${location}: retained`}
    else if(direction){const t=max>0?Math.min(1,Math.abs(Number(value))/max):0;
      cell.style.backgroundColor=Number(value)>=0?`rgba(238, 97, 70, ${(.06+.78*t).toFixed(3)})`:`rgba(42, 139, 205, ${(.06+.78*t).toFixed(3)})`;
      cell.title=`${location}: ${Number(value).toPrecision(3)} contribution`;
    }else if(atom){const t=max>0?Math.min(1,Number(value)/max):0;
      cell.style.backgroundColor=`rgba(246, 199, 74, ${(.04+.83*t).toFixed(3)})`;
      cell.title=`${location}: ${Number(value).toPrecision(3)} activation`;
    }else cell.title=`${location}: retained`;
    cells.append(cell);
  }
  const directionRank=direction?indexState.cellDirections.indexOf(direction)+1:null;
  grid.replaceChildren(cells);grid.setAttribute('aria-label',direction?`Signed cell contributions for visual direction ${directionRank}`:atom?`Activation map for ${indexAtomName(atom.id)}`:'Operationally retained image cells');
  if(direction)note.textContent=`Visual direction ${directionRank}: red cells raise this score, blue cells lower it; stronger colour means a larger signed contribution. Hatched cells were excluded. The map is calculated for this photograph, not a location prediction.`;
  else if(atom)note.textContent=`${indexAtomName(atom.id)}: brighter gold marks a stronger response in this photograph. Hatched cells were excluded. The colour is a measured response, not an object outline.`;
  else note.textContent=layer.kind==='atom'?'This feature’s exact cell map is unavailable from the current service. Retained cells are shown instead.':'Pale cells were retained for measurement; hatched cells were excluded.';
  indexRenderCellControls();
  for(const button of $('li-directions-content').querySelectorAll('[data-cell-kind=direction]'))
    button.setAttribute('aria-pressed',String(layer.kind==='direction'&&String(layer.id)===button.dataset.cellId));
}
function indexAtomId(row){
  if(/^a[0-9]+$/i.test(String(row?.id??'')))return String(row.id);
  if(row?.atom_id!==null&&row?.atom_id!==undefined&&Number.isInteger(Number(row.atom_id))&&Number(row.atom_id)>=0)return `a${Number(row.atom_id)}`;
  return null;
}
// Presentation-only vocabulary: retain measured terms verbatim, never synthesize labels.
// Domain categories admit measured phrases, not just individually listed spellings.
const indexWordDomains={
  land:'mountain mountains mountainous mountainface mountainside peak peaks valley ridge massif hill hillside hilly cliff craggy scree talus moraine glacier glacial alpine altitude elevation high-altitude terrain topography geology geological rock rocky boulder outcrop outcropping stone bedrock limestone dolomite granite sediment sedimentary metamorphic mineral soil earth dirt mud clay sand silt gravel pebble erosion landslide rockfall crevasse crevice fissure fracture stratification basin gully island shore shoreline coastline coastal beach tundra',
  waterWeather:'water waterfall river riverbank riverbed stream creek lake pond reservoir canal channel waterfront sea ocean wetland marsh aquatic ice snow snowy snowfield frost frozen melt melting meltwater thaw rain rainy storm cloud clouds cloudy cloudless sky fog foggy mist misty haze hazy overcast wind weather climate sunset sunrise sun sunlight twilight dawn dusk winter summer spring autumn autumnal wintry drought moisture damp wet dry arid vapor condensation foam frothy ripple wave flow turbulent cirrus cirrostratus cumulus inversion',
  vegetation:'tree trees trunk branch branches leaf leaves leaflet foliage forest forested woodland wooded wood canopy undergrowth groundcover vegetation greenery plant flora ecosystem habitat biodiversity biological genus specie species native invasive organic grass grassy meadow pasture field farm farmland farming agriculture agricultural cropland crop corn cornfield wheat sunflower vineyard grape grapevine vine orchard garden lawn landscaping hedge bush shrub thicket fern moss mossy lichen bark root stem stalk needle frond flower wildflower blossom bloom petal fruit berry seed grain hay straw stubble mulch log stump firewood fallen deciduous evergreen conifer coniferous pine fir spruce larch oak beech birch maple willow poplar cedar cypress palm boxwood privet ligustrum arborvitae picea cupressus acer locust fescue buttercup dandelion reed weed ivy broadleaf palmate lobed leafy leafless leaved ornamental cultivated harvest harvested plowed terraced animal bird cow sheep goat horse',
  architecture:'architecture architectural building buildings house apartment complex chalet cabin hut barn farmhouse outbuilding lodge hotel church chapel steeple spire cemetery memorial monument castle medieval historic historical contemporary traditional modern rustic industrial commercial residential urban suburban rural city cityscape town village settlement habitation neighborhood facility factory warehouse office shop store storefront restaurant resort park playground courtyard backyard yard terrace patio porch balcony roof roofing tiled tile shingle shingled slate skylight chimney smokestack facade wall siding stucco plaster masonry brick mortar concrete cement glass steel iron metal timber wooden window shutter dormer door doorway entrance arch archway arched column pillar beam foundation floor story staircase stair step tower skyscraper dome gabled awning downspout gutter drain drainage fence gate railing guardrail barrier retaining trellis lattice wire mesh chain-link wrought wrought-iron construction crane scaffolding excavator infrastructure structure structural exterior interior property housing',
  infrastructure:'road roadway roadside highway motorway street alley alleyway path pathway trail walkway sidewalk pavement paving paver paved unpaved asphalt cobblestone curb embankment crossing crosswalk intersection overpass bridge tunnel lane two-lane single-lane railway railroad rail track catenary ballast station platform tram transport transportation traffic parking driveway garage sign signpost signal manhole grate delineator marking dashed line post pole pylon mast antenna cable utility power electricity electrical high-voltage voltage transmission telecommunication pipeline pipe dam hydroelectric turbine solar panel windbreak dock pier fountain pool well bench planter pot potted flowerbox lamp lamppost streetlight mailbox bin dumpster waste trash silo greenhouse chairlift gondola lift ski',
  appearance:'blue green brown gray grey white black red yellow orange pink purple silver golden turquoise emerald burgundy tan bluish greenish grayish yellowish reddish pinkish dark light pale bright muted colorful color hue tone texture textured rough smooth cracked crack corroded corrosion rust weathered weathering aged old ancient new young mature tall short high low large small narrow wide broad thin thick dense sparse bare barren overgrown lush verdant leafy rugged jagged steep flat rolling rounded curved winding straight angular horizontal vertical diagonal circular rectangular triangular symmetrical symmetry patterned corrugated decorative ornate minimalist minimalistic design form shape formation layer layering surface contour gradient shadow shade shaded dappled reflection reflective clear cold warm cool soft hard loose coarse fine shallow deep elevated remote open sheltered exposed dry wet natural tropical subtropical mediterranean rural urban suburban seasonal geological agricultural architectural historic historical traditional contemporary modern industrial residential commercial paved unpaved dormant healthy dead fresh early late autumnal'
};
const indexDomainWords=new Set(Object.values(indexWordDomains).join(' ').split(/\s+/));
const indexExcludedWords=new Set('person people man woman child face eye arm hand head hair body shirt jacket pant pants jean jeans clothing coat dress sleeve vest short shorts cap hat helmet beanie sunglass sunglasses backpack bag boot shoe fashion wear wearing smile pose hiker climber skier cyclist biker motorcyclist mountaineer tourist visitor passenger driver viewer camera photograph photo image screenshot watermark logo google text letter json disclaimer blurry blur bokeh pixel resolution overexposed exposure flare lens capture shot frame selfie aerial drone copyright mercedes benz car van truck motorcycle bicycle bike vehicle airplane aircraft helicopter boat ship train tractor suv bus sedan hatchback trailer scooter beauty beautiful breathtaking picturesque stunning majestic awe grandeur charming serene serenity tranquil tranquility peaceful ethereal mesmerizing captivating idyllic iconic pristine wonderful wonderland adventure dramatic striking impressive harmonious harmony cozy inviting mysterious mysteriousness mystery somber melancholic eerie gloomy spiritual famous perfect pleasant scenic'.split(' '));
function indexLandscapeTerms(values){
  return [...new Set((Array.isArray(values)?values:[]).map(t=>typeof t==='string'?t:t?.term).filter(t=>{
    if(typeof t!=='string')return false;
    const words=t.toLowerCase().trim().split(/[\s/]+/);
    if(words.some(w=>indexExcludedWords.has(w)))return false;
    return words.some(w=>indexDomainWords.has(w));
  }))].slice(0,4);
}
function indexAssociationText(values){
  const terms=indexLandscapeTerms(values);
  return terms.length?'Associated words: '+terms.join(' · '):'';
}
function indexAtomName(id){
  const position=indexState.atoms.findIndex(row=>indexAtomId(row)===id);
  return position>=0?`Image feature ${position+1}`:'Image feature';
}
function indexAtomRows(data){
  if(!indexState.profileSupported)return null;
  const candidates=[data?.atoms,data?.visual_atoms,data?.atom_evidence?.atoms,data?.image?.atoms];
  for(const candidate of candidates){if(Array.isArray(candidate))return candidate;if(Array.isArray(candidate?.items))return candidate.items}
  return null;
}
function indexRenderAtoms(data){
  const root=indexEmpty('li-atoms-content'),atoms=indexAtomRows(data);
  indexState.atoms=atoms||[];
  if(!atoms){root.append(indexNode('p','li-empty','Image-part atom measurements are not available from the connected service for this photograph.'));}
  else if(!atoms.length){root.append(indexNode('p','li-empty','The service returned no supported atom measurements for this photograph.'));}
  else{
    const list=indexNode('div','li-atom-list');
    for(const [position,atom] of atoms.slice(0,24).entries()){
      const id=indexAtomId(atom);
      const item=indexNode('button','li-atom');item.type='button';item.dataset.atom=String(id??'');
      item.setAttribute('aria-pressed',String(String(id)===indexState.atomId));
      if(id)item.title=`Measurement reference ${id}`;
      item.append(indexNode('strong','',`Image feature ${position+1}`));
      item.append(indexNode('span','li-note',indexAssociationText(atom.terms)));
      if(Array.isArray(atom.cell_activations)&&atom.cell_activations.length===64){
        const mini=indexNode('span','li-atom-mini');mini.setAttribute('aria-hidden','true');
        const max=Math.max(0,...atom.cell_activations.filter(v=>v!==null).map(v=>Number(v)||0));
        for(const value of atom.cell_activations){const cell=indexNode('i',value===null?'missing':'');
          if(value!==null&&max>0&&Number(value)>0)cell.style.backgroundColor=`rgba(246,199,74,${(.08+.82*Number(value)/max).toFixed(3)})`;
          mini.append(cell)}item.append(mini);
      }
      if(Number.isFinite(Number(atom.active_cells)))item.append(indexNode('small','',`Responds in ${indexCount(atom.active_cells)} retained cells`));
      const incidence=indexState.atomIncidence.get(id);
      if(incidence)item.append(indexNode('small','li-atom-incidence',`${indexPercent(incidence.matches/incidence.views)} of photographed views in current map area`));
      list.append(item);
    }
    root.append(list);
    if(atoms.length>24)root.append(indexNode('p','li-note',`Showing 24 of ${indexCount(atoms.length)} returned atoms.`));
  }
  $('li-atoms').hidden=false;
}
function indexPatternLabel(row){
  if(!row)return 'Measured visual combination';
  const a=indexLandscapeTerms(row.terms_a),b=indexLandscapeTerms(row.terms_b);
  return [a.length?`Direction ${Number(row.axis_a)+1}: ${a.join(' · ')}`:'',b.length?`Direction ${Number(row.axis_b)+1}: ${b.join(' · ')}`:''].filter(Boolean).join(' / ');
}
function indexPatternName(row){
  const position=indexState.patterns.findIndex(item=>item.id===row?.id);
  return position>=0?`Combination ${position+1}`:'Visual combination';
}
function indexRenderPatterns(){
  const root=indexEmpty('li-patterns-content'),patterns=indexState.patterns;
  if(!patterns.length){root.append(indexNode('p','li-empty','No measured combination was returned for this photograph. The map shows photographic coverage.'));}
  else{
    root.append(indexNode('p','li-note',`${indexCount(patterns.length)} combinations met their measured thresholds. Listed by the number of recorded members; this order does not rank their importance to this image.`));
    const list=indexNode('div','li-pattern-list');
    for(const [position,row] of patterns.slice(0,indexState.expandedPatterns?patterns.length:8).entries()){
      const button=indexNode('button','li-pattern');button.type='button';button.dataset.pattern=row.id;
      button.setAttribute('aria-pressed',String(row.id===indexState.patternId));
      button.title=`Catalog reference ${row.id}; visual directions ${Number(row.axis_a)+1} and ${Number(row.axis_b)+1}`;
      button.append(indexNode('strong','',`Combination ${position+1}`),indexNode('span','',indexPatternLabel(row)),indexNode('small','',`${indexCount(row.joint_views)} recorded member photographs`));
      list.append(button);
    }
    root.append(list);
    if(patterns.length>8&&!indexState.expandedPatterns){const more=indexNode('button','li-more',`Show all ${indexCount(patterns.length)} combinations ↓`);more.type='button';more.addEventListener('click',()=>{indexState.expandedPatterns=true;indexRenderPatterns()});root.append(more)}
  }
  $('li-patterns').hidden=false;
}
function indexRenderDirections(data){
  const root=indexEmpty('li-directions-content'),directions=indexState.cellDirections;
  if(directions.length){
    root.append(indexNode('p','li-note','Each small map shows how the photograph’s cells contribute to a measured visual direction. Associated words are measured links, not verified object labels; only environmental and architectural terms are shown.'));
    const list=indexNode('div','li-direction-list');
    for(const [position,row] of directions.entries()){
      const button=indexNode('button','li-direction');button.type='button';button.dataset.cellKind='direction';button.dataset.cellId=String(row.axis);
      button.setAttribute('aria-pressed',String(indexState.cellLayer.kind==='direction'&&String(indexState.cellLayer.id)===String(row.axis)));
      const mini=indexNode('span','li-direction-mini');mini.setAttribute('aria-hidden','true');
      const values=row.cell_contributions,max=Math.max(0,...values.filter(v=>v!==null).map(v=>Math.abs(Number(v))));
      for(const value of values){const cell=indexNode('i',value===null?'missing':'');
        if(value!==null){const strength=max>0?Math.min(1,Math.abs(Number(value))/max):0;
          cell.style.backgroundColor=Number(value)>=0?`rgba(238,97,70,${(.08+.82*strength).toFixed(3)})`:`rgba(42,139,205,${(.08+.82*strength).toFixed(3)})`}
        mini.append(cell)}
      const measured=(data.profile||[]).find(item=>Number(item.axis)===Number(row.axis));
      button.append(mini,indexNode('strong','',`Visual direction ${position+1}`),indexNode('span','',indexAssociationText(measured?.terms)),indexNode('small','',`${measured?.pole==='low'?'Low':'High'} score association. Red raises the score; blue lowers it.`));
      list.append(button)
    }
    root.append(list);
  }else root.append(indexNode('p','li-empty','Cell-level embedding maps are not available from the connected service for this photograph.'));
  $('li-directions').hidden=false;
}
function indexApplyResult(data,uploaded,queryId){
  const bielFile=indexState.bielFile;
  const bielURL=uploaded?(data.preview_url||`/uploads/${queryId}/preview.jpg`):(data.image?.image_url||`/photos/${queryId}.jpg`);
  window.BielLocalAnalysis?.setImage({nationalUploadId:uploaded?queryId:null,getBlob:async()=>{if(bielFile)return bielFile;const response=await fetch(bielURL,{credentials:'same-origin'});if(!response.ok||!response.headers.get('Content-Type')?.startsWith('image/'))throw Error('The selected photograph is unavailable. Choose the original file again.');return response.blob();}});

  $('landscape-index').classList.add('li-has-result');
  indexState.reportPredictionDone=false;indexState.reportRelationsDone=false;indexUpdateReportButton();
  indexState.result=data;indexState.uploaded=uploaded;indexState.profileSupported=!uploaded||data.status==='complete';
  indexState.cellDirections=uploaded&&Array.isArray(data.cell_directions)?data.cell_directions.filter(row=>Array.isArray(row.cell_contributions)&&row.cell_contributions.length===64).slice(0,8):[];
  indexState.cellLayer={kind:'support'};
  indexState.patterns=indexState.profileSupported&&Array.isArray(data.patterns)?data.patterns:[];
  indexState.expandedPatterns=false;indexState.atomIncidence.clear();indexState.relations=data.relationships||{status:'loading'};
  indexState.atomId=null;indexState.prediction=null;indexState.predictionTicket++;
  $('li-predictor-retry').hidden=true;
  indexState.mapKind='prediction';indexState.map=null;indexState.selectedCell=null;
  $('li-map-legend').hidden=true;indexEmpty('li-map-photos');
  indexMessage('li-map-title','Modelled visual context');
  indexMessage('li-map-description','Loading the distribution of similar visual contexts…');
  indexMessage('li-map-counts','');indexMessage('li-map-resolution','');indexMessage('li-map-scope','');indexDrawMap();
  $('li-predictor-mode').disabled=true;$('li-predictor-mode').setAttribute('aria-pressed','false');
  indexMessage('li-predictor-status','Checking the national modelled visual context…');
  indexRenderQuery(data,uploaded);indexRenderAtoms(data);indexRenderDirections(data);
  indexState.patternId=null;
  indexRenderPatterns();
  const retained=Number(data.n_usable)||64;
  const illustrative=indexState.atoms.find(row=>row.role==='landscape-consistent'&&row.active_cells>=3&&
    row.active_cells<=Math.ceil(retained*.55)&&Array.isArray(row.cell_activations));
  const firstAtom=indexAtomId(illustrative)||indexState.atoms.map(indexAtomId).find(Boolean);
  if(firstAtom)indexSetAtom(firstAtom);
  else if(indexState.patterns.length)indexSetPattern(indexState.patterns[0].id);
  indexRenderSimilar();indexLoadPrediction(uploaded?'upload':'image',queryId);
}
async function indexChooseDefaultAtom(queryKey,fallback){
  // Presentation choice only: use observed incidence to avoid an almost uniform example map.
  // This does not select a model, checkpoint, or final-evaluation outcome.
  const retained=Number(indexState.result?.n_usable)||64;
  const candidates=indexState.atoms.filter(row=>row.role==='landscape-consistent'&&
    row.active_cells>=3&&row.active_cells<=Math.ceil(retained*.75)&&
    Array.isArray(row.cell_activations)&&row.cell_activations.length===64&&indexAtomId(row)).slice(0,8);
  let choice=fallback;
  try{
    const box='2450000,1070000,2840000,1310000';
    const maps=await Promise.allSettled(candidates.map(row=>
      indexApi(`/api/atom/${encodeURIComponent(indexAtomId(row))}/map?bbox=${box}&pixels=100`)));
    const informative=maps.findIndex((entry,i)=>{
      if(entry.status!=='fulfilled'||String(entry.value.atom_id)!==indexAtomId(candidates[i]).slice(1))return false;
      const views=Number(entry.value.totals?.views),matches=Number(entry.value.totals?.matches);
      return views>0&&matches/views>=.01&&matches/views<=.3;
    });
    if(informative>=0)choice=indexAtomId(candidates[informative]);
  }catch(_error){}
  if(queryKey===indexState.currentKey&&!indexState.atomId&&!indexState.patternId){
    if(indexState.cellLayer.kind==='support')indexSetAtom(choice);
    else indexLoadMap();
  }
}
async function indexOpenExisting(value){
  if(!indexState.ready||!/^\d+$/.test(String(value)))return indexStatus('Enter a non-negative image ID.',true);
  indexBlankAnalysis();
  const token=++indexState.queryToken;indexState.currentKey=`image:${value}`;indexStatus(`Opening recorded image ${value}…`);
  if(indexState.preview){URL.revokeObjectURL(indexState.preview);indexState.preview=null}
  try{
    const data=await indexApi(`/api/image/${encodeURIComponent(value)}`);
    if(token!==indexState.queryToken)return;
    indexApplyResult(data,false,value);indexStatus('Recorded visual profile loaded.');
    history.replaceState(null,'',`#/landscape-index?image=${value}`);
    indexLoadRelations('image',value,token);
  }catch(error){if(token===indexState.queryToken){indexState.currentKey=null;indexStatus(error.message,true)}}
}
async function indexLoadRelations(kind,id,token){
  try{
    const path=kind==='upload'?`/api/relationships/upload/${id}`:`/api/relationships/${id}`;
    const relations=await indexApi(path);
    if(token!==indexState.queryToken)return;
    indexState.relations=relations;indexRenderSimilar();indexDrawMap();
    indexState.reportRelationsDone=true;indexUpdateReportButton();
  }catch(error){
    if(token!==indexState.queryToken)return;
    indexState.relations={status:'unavailable',reason:`Similar photographs unavailable: ${error.message}`};
    indexRenderSimilar();indexState.reportRelationsDone=true;indexUpdateReportButton();
  }
}
async function indexOpenUpload(id){
  if(!indexState.ready||!/^[0-9a-f]{32}$/.test(String(id)))return indexStatus('Enter a completed upload ID.',true);
  indexBlankAnalysis();
  const token=++indexState.queryToken;indexState.currentKey=`upload:${id}`;
  if(indexState.preview){URL.revokeObjectURL(indexState.preview);indexState.preview=null}
  indexStatus('Opening measured photograph…');
  try{await indexLoadUploaded(id,token)}catch(error){if(token===indexState.queryToken){indexState.currentKey=null;indexStatus(error.message,true)}}
}
async function indexLoadUploaded(id,token,response){
  response=response||await indexApi(`/api/uploads/${id}`);
  for(let attempt=0;attempt<150&&['queued','processing'].includes(response.status);attempt++){
    indexStatus(response.status==='queued'?'Waiting for the image worker…':'Measuring visual features…');
    await new Promise(resolve=>setTimeout(resolve,1500));
    if(token!==indexState.queryToken)return;
    response=await indexApi(`/api/uploads/${id}`);
  }
  if(token!==indexState.queryToken)return;
  if(['queued','processing'].includes(response.status)){
    indexStatus('Your photograph is still being processed. You can reload this page to check it again; there is no need to upload it twice.');
    return;
  }
  if(response.status!=='complete'||!response.result)throw Error(response.message||response.reason||'The photograph could not be measured.');
  indexApplyResult(response.result,true,id);
  history.replaceState(null,'',`#/landscape-index?upload=${id}`);
  indexStatus(indexState.profileSupported?'Visual profile ready. Choose an image feature or combination to explore where it recurs.':'This photograph has no supported visual profile; feature and combination measurements are unavailable.',!indexState.profileSupported);
  indexLoadRelations('upload',id,token);
}
async function indexUpload(file){
  if(!indexState.ready)return indexStatus('The national visual service is unavailable.',true);
  if(!['image/jpeg','image/png','image/webp'].includes(file?.type))return indexStatus('Choose a JPEG, PNG or WebP photograph.',true);
  if(file.size>24*1024*1024)return indexStatus('Choose a photograph smaller than 24 MiB.',true);
  indexBlankAnalysis();
  const token=++indexState.queryToken;
  if(indexState.preview)URL.revokeObjectURL(indexState.preview);
  indexState.bielFile=file;
  indexState.preview=URL.createObjectURL(file);
  const preview=indexEmpty('li-query-content');const img=indexNode('img','li-query-photo');img.src=indexState.preview;img.alt='Your selected photograph';preview.append(img);
  $('li-query').hidden=false;indexStatus('Measuring this photograph…');
  try{
    let response=await indexApi('/api/uploads',{method:'POST',headers:{'Content-Type':file.type},body:file});
    if(token!==indexState.queryToken)return;
    const id=response.id;if(!/^[0-9a-f]{32}$/.test(String(id)))throw Error('The upload did not receive a valid processing ID.');
    indexState.currentKey=`upload:${id}`;
    history.replaceState(null,'',`#/landscape-index?upload=${id}`);
    await indexLoadUploaded(id,token,response);
  }catch(error){if(token===indexState.queryToken)indexStatus(error.message,true)}
}
function indexSetPattern(id){
  if(!indexState.patterns.some(row=>row.id===id))return;
  const keepPrediction=indexState.mapKind==='prediction';
  indexState.patternId=id;indexState.atomId=null;
  if(!keepPrediction)indexState.selectedCell=null;
  indexRenderPatterns();indexRenderAtoms(indexState.result);
  indexDrawAtomOverlay();
  if(!keepPrediction)indexLoadMap(id);
}
function indexObservedMode(){
  $('li-observed-mode').setAttribute('aria-pressed','true');
  $('li-predictor-mode').setAttribute('aria-pressed','false');
  $('li-map-legend').dataset.mode='observed';
  $('li-map').setAttribute('aria-label','Map of recorded Swiss photographs. Select a shaded area or numbered place to inspect its evidence.');
  indexMessage('li-map-scope','Colours describe recorded photographic observations. An atom map reports sampled image-part activity; a pattern map reports exact member views. Neither estimates land-area prevalence or the origin of the submitted photograph.');
}
function indexSetAtom(id){
  if(!/^a[0-9]+$/i.test(id)||!indexState.atoms.some(row=>indexAtomId(row)===id))return;
  const keepPrediction=indexState.mapKind==='prediction';
  indexState.atomId=id;indexState.patternId=null;
  indexState.cellLayer={kind:'atom',id};
  if(!keepPrediction)indexState.selectedCell=null;
  indexRenderAtoms(indexState.result);indexRenderPatterns();
  indexDrawAtomOverlay();
  if(!keepPrediction)indexLoadAtomMap(id);
}
function indexLoadAtomMap(id){
  return; // Coarse observed-frequency layer withdrawn; image-cell analysis remains available.
  if(!indexState.ready)return;
  ++indexState.mapTicket;++indexState.photoTicket;
  indexState.mapKind='atom';indexState.map=null;indexState.selectedCell=null;indexObservedMode();indexDrawMap();
  indexMessage('li-map-title',`Where does ${indexAtomName(id).toLowerCase()} recur?`);
  indexMessage('li-map-description','Share of analyzed Swiss photographs showing the selected visual feature at each photographed place.');
  indexMessage('li-map-counts','Loading observed feature geography…');
  indexEmpty('li-map-photos');$('li-map-tooltip').hidden=true;
  $('li-map-legend').hidden=false;$('li-map-legend').dataset.kind='atom';
  const labels=$('li-map-legend').querySelectorAll('span');labels[1].textContent='Seen less often';labels[2].textContent='Seen more often';
  indexScheduleMap(0);
}
async function indexLoadPrediction(kind,id){
  if(!/^(image|upload)$/.test(kind)||!id)return;
  const ticket=++indexState.predictionTicket,queryToken=indexState.queryToken;
  indexState.predictionKind=kind;indexState.predictionId=id;
  $('li-predictor-retry').hidden=true;
  indexMessage('li-predictor-status','Checking the national modelled visual context…');
  try{
    let result;
    for(let attempt=0;attempt<45;attempt++){
      result=await indexApi(`/api/geolocation/${kind}/${encodeURIComponent(id)}?predictor=national`);
      if(ticket!==indexState.predictionTicket||queryToken!==indexState.queryToken)return;
      const profilePending=result.arm==='raw_fallback_unqualified'&&(['queued','processing'].includes(result.query?.profile_status)||/rebuild queued/.test(result.query?.profile_contract||''));
      const nativePending=['queued','running','stale','pending'].includes(result.native_stage)||/native 7B stage.*(?:queued|running|pending|stale)/i.test(result.predictor?.fallback_reason||result.reason||'');
      if(profilePending||nativePending){
        indexMessage('li-predictor-status',profilePending?'Preparing the photograph’s visual profile for the national map. The map will appear when it is ready…':`Preparing the national model’s image features (${result.native_stage}). Checking again…`);
        await new Promise(resolve=>setTimeout(resolve,2000));
        if(ticket!==indexState.predictionTicket||queryToken!==indexState.queryToken)return;
        continue;
      }
      break;
    }
    if(result?.status==='unavailable'&&['queued','running'].includes(result.native_stage))throw Error('The native model stage is still running. Check the model again shortly.');
    if(result.schema!=='swiss-national-prediction-v2'||result.status!=='available'||result.predictor?.name!=='national'||
      result.continuous?.schema!=='weighted-lv95-samples-v1'||!Array.isArray(result.continuous?.items)||!result.continuous.items.length)throw Error('The national model did not return a verified conditional visual-context map.');
    if(result.arm!=='hybrid')throw Error(result.arm==='raw_fallback_unqualified'?
      'Only an unqualified raw fallback was returned; no qualified national hybrid layer is shown.':'The national hybrid layer is not available for this photograph.');
    if(result.continuous.items.some(row=>!Number.isFinite(Number(row.e))||!Number.isFinite(Number(row.n))||!Number.isFinite(Number(row.weight))||Number(row.weight)<0))throw Error('The national model returned invalid map cells.');
    indexState.prediction=result;$('li-predictor-mode').disabled=false;$('li-predictor-retry').hidden=true;
    const experimental=result.identity?.kind==='development'||result.predictor.kind==='development'||result.uncertainty?.kind==='nominal_uncalibrated';
    $('li-predictor-mode').textContent=experimental?'Modelled visual context · experimental':'Modelled visual context';
    indexMessage('li-predictor-status',experimental?
      'The national predictor returned an experimental, uncalibrated distribution of similar visual contexts. This does not locate the photograph or measure atom prevalence.':
      'The national predictor returned a conditional distribution of similar visual contexts. It does not locate the photograph or measure atom prevalence.');
    indexShowPrediction();
    indexState.reportPredictionDone=true;indexUpdateReportButton();
  }catch(error){
    if(ticket!==indexState.predictionTicket||queryToken!==indexState.queryToken)return;
    indexState.prediction=null;$('li-predictor-mode').disabled=true;
    $('li-predictor-retry').hidden=false;
    indexMessage('li-predictor-status',`Modelled visual context unavailable. Observed atom and pattern maps still work. ${error.message}`);
    indexState.reportPredictionDone=true;indexUpdateReportButton();
  }
}
function indexFitPrediction(){
  const samples=indexState.prediction?.continuous?.items||[];
  const points=samples.filter(p=>p.weight>0).filter(p=>Number.isFinite(p.e)&&Number.isFinite(p.n));
  if(!points.length)return;
  const es=points.map(p=>p.e),ns=points.map(p=>p.n),loE=Math.min(...es),hiE=Math.max(...es),loN=Math.min(...ns),hiN=Math.max(...ns);
  const [width,height]=indexMapSize();
  indexState.mapCamera={e:(loE+hiE)/2,n:(loN+hiN)/2,width:Math.max(2000,hiE-loE,(hiN-loN)*width/height)*1.18};
  indexClampMapCamera();indexSetBaseMap();indexDrawMap();
}
function indexShowPrediction(){
  const prediction=indexState.prediction;if(!prediction)return;
  ++indexState.mapTicket;++indexState.photoTicket;
  indexState.mapKind='prediction';indexState.map={...prediction.continuous,cell_m:0};indexState.selectedCell=null;
  $('li-observed-mode').setAttribute('aria-pressed','false');$('li-predictor-mode').setAttribute('aria-pressed','true');
  $('li-map-legend').dataset.mode='prediction';
  $('li-map').setAttribute('aria-label','National modelled distribution of similar visual contexts. This map does not show the photograph’s origin.');
  indexMessage('li-map-title','Where might similar visual contexts occur?');
  indexMessage('li-map-description','Modelled distribution of similar visual contexts across Switzerland, conditional on a Swiss photograph. This map stays fixed when you select an atom or pattern.');
  const experimental=prediction.identity?.kind==='development'||prediction.predictor.kind==='development'||prediction.uncertainty?.kind==='nominal_uncalibrated';
  indexMessage('li-map-resolution','Continuous model samples · zoom-adaptive density shading');
  indexMessage('li-map-counts',`Shaded relative likelihood.${experimental?' Experimental, uncalibrated result.':''}`);
  indexMessage('li-map-scope','Shading is rendered directly from weighted continuous model samples, using a three-screen-pixel smoothing radius that follows zoom. It is a relative density display, not a calibrated probability region. It is not the observed frequency of an atom or pattern, land-area prevalence, or an estimate of where this photograph was taken.');
  $('li-map-legend').hidden=false;
  const labels=$('li-map-legend').querySelectorAll('span');labels[1].textContent='Lower relative likelihood';labels[2].textContent='Higher relative likelihood';
  indexEmpty('li-map-photos').append(indexNode('p','li-note','Explore actual recorded photographs in Similar recorded views below.'));
  $('li-map-tooltip').hidden=true;indexFitPrediction();
}
function indexShowObserved(){
  if(indexState.atomId)indexLoadAtomMap(indexState.atomId);
  else indexLoadMap(indexState.patternId);
}
function indexLoadMap(id=null){
  return; // Observed-frequency map withdrawn.
  if(!indexState.ready)return;
  ++indexState.photoTicket;++indexState.mapTicket;
  indexState.mapKind=id?'pattern':'coverage';indexState.map=null;indexObservedMode();indexDrawMap();
  indexState.selectedCell=null;
  const selected=indexState.patterns.find(row=>row.id===id);
  indexMessage('li-map-description',selected?`${indexPatternName(selected)}: ${indexPatternLabel(selected)}. Loading recorded examples…`:'Loading recorded photographic coverage across Switzerland…');
  indexMessage('li-map-title',selected?`Where does ${indexPatternName(selected).toLowerCase()} recur?`:'Where are photographs recorded?');
  indexMessage('li-map-counts','Loading observed photographic geography…');
  $('li-map-tooltip').hidden=true;
  $('li-map-legend').hidden=false;$('li-map-legend').dataset.kind=id?'pattern':'coverage';
  const labels=$('li-map-legend').querySelectorAll('span');labels[1].textContent=selected?'Lower observed share':'Fewer photographs';labels[2].textContent=selected?'Higher observed share':'More photographs';
  indexEmpty('li-map-photos').append(indexNode('p','li-note','Select a mapped area or recorded point to inspect original photographs.'));
  indexScheduleMap(0);
}
async function indexRequestMap(){
  return; // Do not request the withdrawn observed-frequency layer.
  // A cancelled browser request can leave a national scan running on the server.
  // Keep one request in flight and coalesce navigation to the latest viewport.
  if(indexState.mapRunning){indexState.mapQueued=true;return}
  if(!indexState.ready||indexState.mapKind==='prediction')return;
  indexState.mapRunning=true;indexState.mapQueued=false;
  const ticket=indexState.mapTicket,generation=indexState.mapGeneration,kind=indexState.mapKind,
    id=kind==='atom'?indexState.atomId:kind==='pattern'?indexState.patternId:null,box=indexMapBox(),[width]=indexMapSize();
  const params=new URLSearchParams({bbox:indexMapBboxParam(box),pixels:String(Math.round(Math.max(100,Math.min(3000,width))))});
  const path=kind==='atom'?`/api/atom/${encodeURIComponent(id)}/map`:'/api/map';
  if(kind==='pattern')params.set('pattern',id);
  indexSetBaseMap(box);
  indexMessage('li-map-counts',indexState.map?'Updating recorded geography for this view…':'Loading recorded geography for this view…');
  try{
    const result=await indexApi(`${path}?${params}`);
    if(ticket!==indexState.mapTicket||generation!==indexState.mapGeneration||kind!==indexState.mapKind||
      (kind==='atom'&&id!==indexState.atomId)||(kind==='pattern'&&id!==indexState.patternId))return;
    if(!Array.isArray(result.items)||!result.totals||!(Number(result.cell_m)>=0)||
      (kind==='atom'&&(String(result.atom_id)!==id.slice(1)||result.mode!=='observed_cells'||!(Number(result.cell_m)>=1000))))
      throw Error('The observed map response is incomplete.');
    indexState.map=result;indexState.mapLoadedGeneration=generation;
    if(kind==='atom'){
      indexMessage('li-map-counts',`${indexCount(result.totals.matches)} of ${indexCount(result.totals.views)} analyzed photographs show this feature (${indexPercent(result.totals.views?result.totals.matches/result.totals.views:null)}) in this map view.`);
      indexMessage('li-map-scope','Only photographed places are measured. Shading smoothly interpolates photographed evidence; unshaded areas are not evidence of absence. This map does not estimate how much land contains the feature.');
    }else{
      indexMessage('li-map-description',kind==='pattern'?`${indexPatternName(indexState.patterns.find(row=>row.id===id))}: colour shows the share of recorded photographs meeting both measured visual conditions.`:'Photograph counts at recorded locations across Switzerland. Zoom to explore original recorded places.');
      indexMessage('li-map-counts',`${indexCount(result.totals.matches)} ${kind==='pattern'?'pattern members':'photographs'} / ${indexCount(result.totals.views)} supported photographs${kind==='pattern'&&result.totals.views?` (${indexPercent(result.totals.matches/result.totals.views)})`:''} in this map view.`);
      indexMessage('li-map-scope',result.scope||'Recorded photograph locations, not the locations of every visible object. Unshaded places may lack observations.');
    }
    indexMessage('li-map-resolution',kind==='atom'?`Smoothed observed share · source detail ${indexMetric(result.cell_m)} · numbered pins are closest visual matches`:
      result.mode==='points'?'Recorded points · no display aggregation':`Smoothed photographic evidence · numbered pins are closest visual matches`);
    requestAnimationFrame(indexDrawMap);
  }catch(error){if(ticket===indexState.mapTicket&&generation===indexState.mapGeneration&&kind===indexState.mapKind){
    indexMessage('li-map-counts',`Observed map unavailable: ${error.message}`);indexDrawMap()}}
  finally{
    indexState.mapRunning=false;
    if(indexState.mapQueued&&indexState.mapKind!=='prediction'){
      clearTimeout(indexState.mapTimer);indexState.mapTimer=setTimeout(indexRequestMap,Math.max(0,indexState.mapDue-Date.now()));
    }
  }
}
function indexMapColor(fraction){
  const stops=[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
  const position=Math.max(0,Math.min(1,Number(fraction)||0))*(stops.length-1),i=Math.min(stops.length-2,Math.floor(position));
  return `rgb(${stops[i].map((value,j)=>Math.round(value+(stops[i+1][j]-value)*(position-i))).join(',')})`;
}
function indexModelMapColor(fraction){
  const stops=[[77,45,18],[160,93,24],[240,165,52],[255,224,153]];
  const position=Math.max(0,Math.min(1,Number(fraction)||0))*(stops.length-1),i=Math.min(stops.length-2,Math.floor(position));
  return `rgb(${stops[i].map((value,j)=>Math.round(value+(stops[i+1][j]-value)*(position-i))).join(',')})`;
}
function indexNiceStep(raw){const base=10**Math.floor(Math.log10(Math.max(raw,1e-9)));return [1,2,5,10].find(value=>value*base>=raw)*base}
function indexMetric(value){return value>=1000?`${Number((value/1000).toPrecision(3))} km`:`${Number(value.toPrecision(3))} m`}
function indexMaskMap(ctx,project,width,height){
  const geometry=indexState.boundary;
  if(!geometry)return; // A missing boundary must never hide a valid model map.
  const exterior=new Path2D();exterior.rect(0,0,width,height);
  const polygons=geometry.type==='Polygon'?[geometry.coordinates]:geometry.coordinates;
  for(const polygon of polygons)for(const ring of polygon){
    ring.forEach(([e,n],i)=>{const [x,y]=project(e,n);if(i)exterior.lineTo(x,y);else exterior.moveTo(x,y);});
    exterior.closePath();
  }
  ctx.fillStyle='#000';ctx.fill(exterior,'evenodd');
}
function indexDrawMap(){
  const canvas=$('li-map');if(!canvas||$('landscape-index').hidden)return;
  const rect=canvas.getBoundingClientRect(),width=Math.max(1,rect.width),height=Math.max(1,rect.height),dpr=Math.min(devicePixelRatio||1,2);
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);indexPositionBaseMap();
  const scale=width/indexState.mapCamera.width,barMeters=indexNiceStep(85/scale),bar=$('li-map-scale');
  const project=(e,n)=>[width/2+(e-indexState.mapCamera.e)*scale,height/2-(n-indexState.mapCamera.n)*scale];
  if(bar){bar.querySelector('i').style.width=`${barMeters*scale}px`;bar.querySelector('span').textContent=indexMetric(barMeters)}
  if(!indexState.map){indexMaskMap(ctx,project,width,height);return;}
  const data=indexState.map;
  // Smooth weighted field: retain source measurements, never draw their storage cells.
  const sw=Math.min(1600,Math.ceil(width*dpr)),sh=Math.max(1,Math.round(height*sw/width));
  const values=new Float32Array(sw*sh),support=new Float32Array(sw*sh),footprint=new Float32Array(sw*sh),ratio=sw/width;
  const model=indexState.mapKind==='prediction',coverage=indexState.mapKind==='coverage';
  const cell=Number(data.cell_m)||0;
  const sigma=model?3*ratio:Math.max(cell*.5*scale*ratio,1),radius=Math.ceil(sigma*3);
  for(const row of data.items){
    const [px,py]=project(Number(row.e)+cell/2,Number(row.n)+cell/2),cx=px*ratio,cy=py*ratio;
    const weight=model?Number(row.weight)||0:coverage?Number(row.views)||0:Number(row.matches)||0;
    const denom=model||coverage?1:Number(row.views)||0;
    if(cx < -radius || cy < -radius || cx > sw+radius || cy > sh+radius)continue;
    for(let y=Math.max(0,Math.floor(cy-radius));y<Math.min(sh,Math.ceil(cy+radius));y++){
      for(let x=Math.max(0,Math.floor(cx-radius));x<Math.min(sw,Math.ceil(cx+radius));x++){
        const k=Math.exp(-((x-cx)**2+(y-cy)**2)/(2*sigma*sigma)),i=y*sw+x;
        values[i]+=weight*k;support[i]+=denom*k;footprint[i]=Math.max(footprint[i],k);
      }
    }
  }
  let peak=0;for(let i=0;i<values.length;i++){
    if(!model&&!coverage)values[i]=support[i]>0?values[i]/support[i]:0;
    peak=Math.max(peak,values[i]);
  }
  const layer=document.createElement('canvas');layer.width=sw;layer.height=sh;
  const lc=layer.getContext('2d'),pixels=lc.createImageData(sw,sh);
  for(let i=0;i<values.length;i++){
    if(!(values[i]>0)||!(peak>0))continue;
    const t=Math.sqrt(values[i]/peak),rgb=(model?indexModelMapColor(t):indexMapColor(t)).match(/\d+/g).map(Number);
    pixels.data[i*4]=rgb[0];pixels.data[i*4+1]=rgb[1];pixels.data[i*4+2]=rgb[2];
    pixels.data[i*4+3]=Math.round((model?255:210)*Math.min(1,t*1.5)*Math.min(1,footprint[i]*2));
  }
  lc.putImageData(pixels,0,0);ctx.imageSmoothingEnabled=true;ctx.drawImage(layer,0,0,width,height);
  indexMaskMap(ctx,project,width,height);

}
function indexHitMap(x,y){
  const data=indexState.map;if(!data||(indexState.mapKind!=='prediction'&&indexState.mapLoadedGeneration!==indexState.mapGeneration))return null;
  const [e,n]=indexMapUnproject(x,y),[width]=indexMapSize();
  const cell=Number(data.cell_m)||0;
  if(cell)return data.items.find(row=>e>=row.e&&e<row.e+cell&&n>=row.n&&n<row.n+cell)||null;
  let best=null,distance=Infinity;for(const row of data.items){const d=(row.e-e)**2+(row.n-n)**2;if(d<distance){distance=d;best=row}}
  return distance<(indexState.mapCamera.width/width*14)**2?best:null;
}
async function indexSelectCell(row,x,y){
  if(row.placeRank){
    const root=indexEmpty('li-map-photos');root.append(indexNode('p','li-note',`Closest visual match ${row.placeRank}. Recorded place, ranked by ${indexState.mapKind==='prediction'?'the national model’s native 7B':indexState.relationTab} similarity.`));
    const grid=indexNode('div','li-photo-grid');root.append(grid);indexLoadPhotoCards(grid,[row]);return;
  }
  indexState.selectedCell=row;indexDrawMap();
  const tip=$('li-map-tooltip');tip.hidden=false;
  if(indexState.mapKind==='prediction')tip.textContent='Continuous model sample; shading shows relative density, not a probability at this point.';
  else tip.textContent=indexState.mapKind==='atom'?`${indexCount(row.matches)} of ${indexCount(row.views)} analyzed photographs show this feature · ${indexPercent(row.rate)}`:
    `${indexCount(row.matches)} ${indexState.mapKind==='pattern'?'matching photographs':'photographs'} of ${indexCount(row.views)} recorded here${indexState.mapKind==='pattern'?` · ${indexPercent(row.rate)}`:''}`;
  tip.style.left=`${Math.min(x+12,$('li-map').clientWidth-220)}px`;tip.style.top=`${Math.max(8,y-44)}px`;
  if(indexState.mapKind==='prediction')return;
  const photos=indexEmpty('li-map-photos');photos.append(indexNode('p','li-note','Loading original photographs from this area…'));
  const ticket=++indexState.photoTicket,cell=Number(indexState.map?.cell_m)||0,view=indexMapBox();
  const bbox=cell?[Math.max(row.e,view[0]),Math.max(row.n,view[1]),Math.min(row.e+cell,view[2]),Math.min(row.n+cell,view[3])]:
    [row.e-.01,row.n-.01,row.e+.01,row.n+.01];
  const params=new URLSearchParams({bbox:indexMapBboxParam(bbox),limit:'6',offset:'0'});
  if(indexState.mapKind==='pattern'&&indexState.patternId)params.set('pattern',indexState.patternId);
  if(!cell)params.set('point',`${row.e},${row.n}`);
  try{
    const result=await indexApi(`/api/map/photos?${params}`);
    if(ticket!==indexState.photoTicket)return;
    const intro=indexState.mapKind==='atom'?`${indexCount(result.total)} photographs recorded in this area. These show the place; individual photographs have not been checked for ${indexAtomName(indexState.atomId).toLowerCase()}.`:
      `${indexCount(result.total)} ${indexState.mapKind==='pattern'?'verified pattern-member':'recorded'} photographs ${cell?'in this visible area':'at this recorded coordinate'}.`;
    photos.replaceChildren(indexNode('p','li-note',`${intro} Showing up to six original photographs.`));
    if(cell){const zoom=indexNode('button','li-map-zoom-cell','Zoom into this area');zoom.type='button';zoom.addEventListener('click',()=>{
      indexState.mapCamera.e=row.e+cell/2;indexState.mapCamera.n=row.n+cell/2;
      indexState.mapCamera.width=Math.max(30,Math.min(indexState.mapCamera.width,cell*1.7));indexClampMapCamera();indexNavigateMap();
    });photos.append(zoom)}
    const grid=indexNode('div','li-photo-grid');photos.append(grid);
    indexLoadPhotoCards(grid,result.items);
  }catch(error){if(ticket===indexState.photoTicket)photos.replaceChildren(indexNode('p','li-empty',`Photographs unavailable: ${error.message}`))}
}
async function indexPhotoCard(container,row){
  const id=row.global_index;if(!Number.isInteger(Number(id)))return;
  const card=indexNode('button','li-photo');card.type='button';
  const image=indexNode('div','li-photo-image','Original photograph loading…');
  const support=Number.isFinite(Number(row.n_usable))?`${indexCount(row.n_usable)} retained cells`:
    Number.isFinite(Number(row.support))?`${indexPercent(row.support)} mean retained support`:'support unavailable';
  card.append(image,indexNode('strong','',`Image ${id}`),indexNode('small','',support));
  card.addEventListener('click',()=>indexOpenExisting(String(id)));
  container.append(card);
  try{
    const result=await indexApi(`/api/photo/${encodeURIComponent(id)}`);
    if(!card.isConnected)return;
    if(result.status==='available'&&/^\/(photos|seed-photos)\/[0-9]+\.jpg$/.test(result.url||'')){
      const img=indexNode('img');img.src=result.url;img.loading='lazy';img.alt=`Recorded image ${id}`;image.replaceChildren(img);
    }else image.textContent='Original photograph unavailable';
  }catch{if(card.isConnected)image.textContent='Original photograph unavailable'}
}
async function indexLoadPhotoCards(grid,rows){
  for(let offset=0;offset<rows.length;offset+=2){
    if(!grid.isConnected)return;
    await Promise.all(rows.slice(offset,offset+2).map(row=>indexPhotoCard(grid,row)));
  }
}
function indexRenderSimilar(){
  const root=indexEmpty('li-similar-content'),tabs=indexEmpty('li-similar-tabs'),result=indexState.relations;
  if(!indexState.result){$('li-similar').hidden=true;return}
  $('li-similar').hidden=false;
  if(result?.status==='loading'){root.append(indexNode('p','li-note','Finding similar photographs in the reference bank…'));return}
  if(result?.status!=='available'||!result.neighbors){root.append(indexNode('p','li-empty',result?.reason||'Comparable reference photographs are unavailable for this image.'));return}
  for(const [key,label] of Object.entries({joint:'Whole profile',content:'Content',configuration:'Arrangement'})){
    const button=indexNode('button','',label);button.type='button';button.dataset.relation=key;
    button.setAttribute('aria-pressed',String(indexState.relationTab===key));tabs.append(button);
  }
  const rows=result.neighbors[indexState.relationTab]||[];
  if(!rows.length){root.append(indexNode('p','li-empty','No compatible reference photographs were returned.'));return}
  root.append(indexNode('p','li-note',`Closest ${indexState.relationTab} profiles among ${indexCount(result.geographic_scope?.reference_captures??result.provenance?.reference_captures)} reference captures. Similarity is measured from visual profiles, not inferred image origin.`));
  const grid=indexNode('div','li-photo-grid');root.append(grid);
  indexLoadPhotoCards(grid,rows.slice(0,6));
}
function indexUpdateReportButton(){
  const button=$('li-download-report');
  button.hidden=!indexState.result;
  button.disabled=!(indexState.result&&indexState.reportPredictionDone&&indexState.reportRelationsDone);
  button.title=button.disabled?'Waiting for the map and similar photographs to finish loading.':'Download one landscape A4 PNG summarising this photograph’s analysis.';
}
async function indexReportSnapshot(){
  const key=indexState.currentKey,queryToken=indexState.queryToken;
  const rows=(indexState.relations?.neighbors?.[indexState.relationTab]||[]).slice(0,6);
  const cards=[...$('li-similar-content').querySelectorAll('.li-photo')];
  const similar=await Promise.all(rows.map(async(row,position)=>{
    let photoUrl=cards[position]?.querySelector('img')?.currentSrc||cards[position]?.querySelector('img')?.src||'';
    const id=Number(row.global_index);
    if(!photoUrl&&Number.isInteger(id)){
      try{
        const photo=await indexApi(`/api/photo/${id}`);
        if(photo.status==='available'&&/^\/(photos|seed-photos)\/[0-9]+\.jpg$/.test(photo.url||''))photoUrl=photo.url;
      }catch(_error){}
    }
    return {...row,photoUrl};
  }));
  if(key!==indexState.currentKey||queryToken!==indexState.queryToken)throw Error('The selected photograph changed while preparing the report.');
  const photo=$('li-query-content').querySelector('.li-cell-photo .li-query-photo, .li-query-photo');
  const experimental=indexState.prediction?.identity?.kind==='development'||
    indexState.prediction?.predictor?.kind==='development'||
    indexState.prediction?.uncertainty?.kind==='nominal_uncalibrated';
  return {
    photoUrl:photo?.currentSrc||photo?.src||indexState.result?.preview_url||indexState.result?.image?.image_url,
    mapCanvas:$('li-map'),mapBase:$('li-map-base'),
    atoms:indexState.atoms.map(row=>({...row,associatedWords:indexLandscapeTerms(row.terms).join(' · ')})),
    directions:indexState.cellDirections,
    profile:(indexState.result?.profile||[]).map(row=>({...row,associatedWords:indexLandscapeTerms(row.terms).join(' · ')})),
    patterns:indexState.patterns.map(row=>({...row,terms_a:indexLandscapeTerms(row.terms_a),terms_b:indexLandscapeTerms(row.terms_b)})),
    similar,prediction:indexState.prediction,relations:indexState.relations,
    relationTab:indexState.relationTab,result:indexState.result,
    uploadId:indexState.uploaded?key?.slice(7):undefined,
    imageId:!indexState.uploaded?Number(key?.slice(6)):undefined,
    selectedCellLayer:indexState.cellLayer,selectedAtomId:indexState.atomId,mapCamera:indexState.mapCamera,
    calibration:experimental?'Experimental, uncalibrated relative-density display.':
      indexState.prediction?'National model calibrated separately; display shading is relative density.':
      'The national modelled map was unavailable for this photograph.',
  };
}
$('li-retry').addEventListener('click',indexConnect);
$('li-file').addEventListener('change',event=>indexUpload(event.target.files?.[0]));
$('li-download-report').addEventListener('click',async()=>{
  const button=$('li-download-report');
  if(button.disabled)return;
  if(!window.LandscapeIndexReport)return indexStatus('The A4 report renderer could not be loaded. Reload the page and try again.',true);
  const key=indexState.currentKey,queryToken=indexState.queryToken;
  const isCurrent=()=>key===indexState.currentKey&&queryToken===indexState.queryToken;
  button.disabled=true;button.textContent='Preparing A4 image…';
  try{
    const snapshot=await indexReportSnapshot();
    const report=await window.LandscapeIndexReport.download(snapshot,isCurrent);
    if(isCurrent())indexStatus(`Downloaded ${report.filename}.`);
  }catch(error){if(isCurrent())indexStatus(`Could not prepare the A4 image: ${error.message}`,true)}
  finally{button.textContent='Download landscape A4 · PNG';indexUpdateReportButton()}
});
$('li-sample').addEventListener('click',async()=>{
  const button=$('li-sample');button.disabled=true;indexStatus('Opening the mountain ridge example…');
  try{const response=await fetch('/graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/campaign_findings_20260927/methods_assets/ridge_original.jpg');
    if(!response.ok)throw Error('The example photograph is unavailable.');
    const file=new File([await response.blob()],'mountain-ridge.jpg',{type:'image/jpeg'});await indexUpload(file);
  }catch(error){indexStatus(error.message,true)}finally{button.disabled=!indexState.ready}
});
$('li-existing-form').addEventListener('submit',event=>{event.preventDefault();indexOpenExisting($('li-existing-id').value)});
$('li-query-content').addEventListener('click',event=>{const button=event.target.closest('[data-cell-kind]');if(!button)return;
  indexState.cellLayer={kind:button.dataset.cellKind,id:button.dataset.cellId};indexDrawAtomOverlay()});
$('li-directions-content').addEventListener('click',event=>{const button=event.target.closest('[data-cell-kind]');if(!button)return;
  indexState.cellLayer={kind:button.dataset.cellKind,id:button.dataset.cellId};indexDrawAtomOverlay();$('li-query').scrollIntoView({behavior:'smooth',block:'start'})});
$('li-atoms-content').addEventListener('click',event=>{const button=event.target.closest('[data-atom]');if(button)indexSetAtom(button.dataset.atom)});
$('li-patterns-content').addEventListener('click',event=>{const button=event.target.closest('[data-pattern]');if(button)indexSetPattern(button.dataset.pattern)});
$('li-observed-mode').addEventListener('click',indexShowObserved);
$('li-predictor-mode').addEventListener('click',indexShowPrediction);
$('li-predictor-retry').addEventListener('click',()=>indexLoadPrediction(indexState.predictionKind,indexState.predictionId));
$('li-similar-tabs').addEventListener('click',event=>{const button=event.target.closest('[data-relation]');if(button){indexState.relationTab=button.dataset.relation;indexRenderSimilar();indexDrawMap()}});
function indexCanvasPoint(event){const rect=$('li-map').getBoundingClientRect();return [event.clientX-rect.left,event.clientY-rect.top]}
function indexInspectMap(x,y){const row=indexHitMap(x,y);if(row)indexSelectCell(row,x,y)}
$('li-map').addEventListener('pointerdown',event=>{
  if(event.pointerType==='mouse'&&event.button!==0)return;
  const canvas=$('li-map'),point=indexCanvasPoint(event);canvas.setPointerCapture(event.pointerId);
  indexState.mapTouches.set(event.pointerId,point);canvas.classList.add('dragging');
  if(indexState.mapTouches.size===1)indexState.mapDrag={id:event.pointerId,x:point[0],y:point[1],e:indexState.mapCamera.e,n:indexState.mapCamera.n,moved:false};
  if(indexState.mapTouches.size===2){
    if(indexState.mapDrag)indexState.mapDrag.moved=true;
    const values=[...indexState.mapTouches.values()];indexState.mapPinch={distance:Math.hypot(values[1][0]-values[0][0],values[1][1]-values[0][1])};
  }
});
$('li-map').addEventListener('pointermove',event=>{
  const point=indexCanvasPoint(event);if(indexState.mapTouches.has(event.pointerId))indexState.mapTouches.set(event.pointerId,point);
  if(indexState.mapPinch&&indexState.mapTouches.size===2){
    const values=[...indexState.mapTouches.values()],distance=Math.hypot(values[1][0]-values[0][0],values[1][1]-values[0][1]);
    if(distance>0&&indexState.mapPinch.distance>0){
      const factor=indexState.mapPinch.distance/distance;indexState.mapPinch.distance=distance;
      if(Math.abs(factor-1)>.005)indexZoomMap(factor,(values[0][0]+values[1][0])/2,(values[0][1]+values[1][1])/2);
    }
    return;
  }
  const drag=indexState.mapDrag;if(drag?.id!==event.pointerId)return;
  const dx=point[0]-drag.x,dy=point[1]-drag.y;
  if(Math.hypot(dx,dy)>4)drag.moved=true;
  if(drag.moved){const [width]=indexMapSize(),meters=indexState.mapCamera.width/width;
    indexState.mapCamera.e=drag.e-dx*meters;indexState.mapCamera.n=drag.n+dy*meters;
    indexClampMapCamera();indexNavigateMap();
  }
});
function indexEndMapPointer(event){
  const point=indexCanvasPoint(event),drag=indexState.mapDrag;
  const clicked=drag?.id===event.pointerId&&!drag.moved&&!indexState.mapPinch&&event.type!=='pointercancel';
  indexState.mapTouches.delete(event.pointerId);
  if(indexState.mapTouches.size<2)indexState.mapPinch=null;
  if(drag?.id===event.pointerId)indexState.mapDrag=null;
  if(!indexState.mapTouches.size)$('li-map').classList.remove('dragging');
  if(clicked)indexInspectMap(...point);else if(indexState.mapKind!=='prediction')indexScheduleMap(100);
}
$('li-map').addEventListener('pointerup',indexEndMapPointer);
$('li-map').addEventListener('pointercancel',indexEndMapPointer);
$('li-map').addEventListener('wheel',event=>{event.preventDefault();indexZoomMap(Math.exp(Math.max(-180,Math.min(180,event.deltaY))*.003),...indexCanvasPoint(event))},{passive:false});
$('li-map').addEventListener('dblclick',event=>{event.preventDefault();indexZoomMap(.5,...indexCanvasPoint(event))});
$('li-map').addEventListener('keydown',event=>{
  if(!['+','=','-','Home','Enter','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(event.key))return;
  event.preventDefault();
  if(event.key==='+'||event.key==='=')return indexZoomMap(.5);
  if(event.key==='-')return indexZoomMap(2);
  if(event.key==='Home')return indexHomeMap();
  if(event.key==='Enter'){const [width,height]=indexMapSize();return indexInspectMap(width/2,height/2)}
  const move=indexState.mapCamera.width*.15;
  if(event.key==='ArrowUp')indexState.mapCamera.n+=move;
  if(event.key==='ArrowDown')indexState.mapCamera.n-=move;
  if(event.key==='ArrowLeft')indexState.mapCamera.e-=move;
  if(event.key==='ArrowRight')indexState.mapCamera.e+=move;
  indexClampMapCamera();indexNavigateMap();
});
$('li-map-zoom-in').addEventListener('click',()=>indexZoomMap(.5));
$('li-map-zoom-out').addEventListener('click',()=>indexZoomMap(2));
$('li-map-home').addEventListener('click',indexHomeMap);

window.addEventListener('resize',()=>{if(!$('landscape-index').hidden){indexDrawMap();if(indexState.mapKind==='prediction')indexSetBaseMap();else indexScheduleMap(200)}});
navigate();

$('li-fit-results').addEventListener('click',()=>{if(indexState.prediction)indexShowPrediction()});
