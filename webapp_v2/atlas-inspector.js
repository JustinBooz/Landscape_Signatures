/* Clicked-place evidence. Photographs are illustrations, never a replacement for scores. */
'use strict';
window.AtlasInspector=(()=>{
  let callbacks={},panel=null,viewport=null,selection=null,result=null,scope='area',ticket=0,refreshTimer=null,photosPromise=null,photoTicket=0;
  let layer='',resultKey='';
  const fmt=(n,d=0)=>Number.isFinite(n)?Number(n).toLocaleString(undefined,{maximumFractionDigits:d}):'Unavailable';
  const probabilityText=p=>!Number.isFinite(p)?'Unavailable':p>0&&p<0.001?'<0.001':p<1&&p>0.999?'>0.999':p.toFixed(3);
  const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
  const layers=()=>callbacks.layers?.()||[];
  const settings=()=>layers().find(item=>item.id===layer)?.params||{};
  const stateKey=()=>JSON.stringify([layers().map(item=>item.id),layer,settings(),scope,scope==='view'?viewport?.bbox:null]);
  function cancel(){for(const provider of ['HomogeneityField','AxisField','RegionExplorer'])window[provider]?.cancelInspection?.();}
  function attach(config={}){callbacks=config;}
  function ensurePanel(){
    if(panel)return;
    panel=document.createElement('section');panel.id='atlas-inspector';panel.hidden=true;panel.setAttribute('role','dialog');panel.setAttribute('aria-modal','false');panel.setAttribute('aria-labelledby','atlas-inspector-title');
    panel.innerHTML='<header><div><span class="inspector-eyebrow">Place evidence</span><h2 id="atlas-inspector-title">This area</h2></div><button type="button" class="inspector-close" aria-label="Close area information">×</button></header><div class="inspector-scope" role="group" aria-label="Area to summarize"><button type="button" data-scope="area" aria-pressed="true">Clicked area</button><button type="button" data-scope="view" aria-pressed="false">Visible map</button></div><div class="inspector-body" aria-live="polite"></div>';
    document.querySelector('main').append(panel);
    const tabs=document.createElement('div');tabs.className='inspector-layers';tabs.setAttribute('role','group');tabs.setAttribute('aria-label','Active layer information');panel.querySelector('header').after(tabs);
    panel.querySelector('.inspector-close').onclick=close;
    for(const button of panel.querySelectorAll('[data-scope]'))button.onclick=()=>{scope=button.dataset.scope;refresh();};
    document.addEventListener('keydown',event=>{if(event.key==='Escape'&&!panel.hidden){event.preventDefault();close();}});
    let drag=null;const header=panel.querySelector('header');
    header.onpointerdown=event=>{if(event.button!==0||event.target.closest('button'))return;const r=panel.getBoundingClientRect();drag={x:event.clientX,y:event.clientY,left:r.left,top:r.top};header.setPointerCapture(event.pointerId);event.preventDefault();};
    header.onpointermove=event=>{if(!drag)return;const parent=panel.parentElement.getBoundingClientRect();const left=Math.max(0,Math.min(parent.width-panel.offsetWidth,drag.left-parent.left+event.clientX-drag.x));const top=Math.max(0,Math.min(parent.height-60,drag.top-parent.top+event.clientY-drag.y));panel.style.left=left+'px';panel.style.top=top+'px';panel.style.right='auto';panel.style.bottom='auto';};
    header.onpointerup=()=>{drag=null;};header.onpointercancel=()=>{drag=null;};
  }
  function close(){if(panel)panel.hidden=true;result=null;++ticket;++photoTicket;clearTimeout(refreshTimer);cancel();callbacks.redraw?.();document.getElementById('field')?.focus({preventScroll:true});}
  function syncLayers(){
    const list=layers();if(!list.length){close();return false;}
    if(!list.some(item=>item.id===layer))layer=list[list.length-1].id;
    const tabs=panel.querySelector('.inspector-layers');tabs.replaceChildren();tabs.hidden=list.length<2;
    for(const item of list){const b=document.createElement('button');b.type='button';b.textContent=item.label;b.setAttribute('aria-pressed',String(item.id===layer));b.onclick=()=>{layer=item.id;refresh();};tabs.append(b);}
    return true;
  }
  function select(request){if(!layers().length)return false;ensurePanel();selection={e:request.e,n:request.n};scope='area';viewport=request;panel.hidden=false;refresh();return true;}
  function update(view){
    const before=viewport;viewport=view;
    if(!panel||panel.hidden||!selection)return;
    if(!layers().some(item=>item.id===layer)){++ticket;++photoTicket;cancel();refresh();return;}
    const changed=result&&resultKey!==stateKey();
    const moved=scope==='view'&&before?.bbox?.some((v,i)=>Math.abs(v-view.bbox[i])>.1);
    if(changed||moved){clearTimeout(refreshTimer);refreshTimer=setTimeout(refresh,180);}
  }
  async function refresh(){
    if(!selection||!viewport||panel.hidden||!syncLayers())return;
    cancel();const id=++ticket,s=settings(),key=stateKey(),request={...selection,bbox:[...viewport.bbox],scope,...s};result=null;++photoTicket;
    for(const b of panel.querySelectorAll('[data-scope]'))b.setAttribute('aria-pressed',String(b.dataset.scope===scope));
    panel.querySelector('#atlas-inspector-title').textContent=layers().find(item=>item.id===layer).label;
    const body=panel.querySelector('.inspector-body');body.innerHTML='<p class="inspector-loading" role="status">Loading measured area statistics…</p>';callbacks.redraw?.();
    try{
      let data;
      if(layer==='current-resemblance')data=await window.HomogeneityField.inspect(request);
      else if(layer==='current-axis')data=await window.AxisField.inspect(request);
      else if(layer==='current-regions')data=await window.RegionExplorer.inspect(request);
      else data={supported:true,bounds:scope==='view'?request.bbox:[selection.e-250,selection.n-250,selection.e+250,selection.n+250]};
      if(id!==ticket||panel.hidden)return;
      const stale=key!==stateKey()||!layers().some(item=>item.id===layer);
      if(stale){clearTimeout(refreshTimer);refreshTimer=setTimeout(refresh,180);return;}
      result={...data,_radius:s.radius,_rank:s.rank};resultKey=key;
      if(layer==='current-resemblance')render();else renderLayer();callbacks.redraw?.();
    }catch(error){if(id===ticket&&!error.cancelled)body.innerHTML='<p role="alert">'+esc(error.message)+'</p>';}
  }
  function renderLayer(){
    const d=result,view=scope==='view',bounds=d.bounds||d.footprint?.bounds||(view?viewport.bbox:[selection.e-250,selection.n-250,selection.e+250,selection.n+250]);
    let html='';
    if(layer==='current-axis'){
      html=`<p class="inspector-footprint">Direction ${d.axis} · ${d.mode==='predicted'?'Geographic model estimate':'Photographed views'}. ${view?'Capture-weighted mean of saved 50 m profiles whose centres fall within this view; counts include those complete areas.':'Saved profile of the selected 50 × 50 m area. Displayed photograph positions inherit this area value.'}</p>`;
      html+=d.supported?`<div class="inspector-scores"><div><span>${view?'Mean direction score':'Direction score'}</span><strong>${fmt(d.score,5)}</strong></div></div><dl class="inspector-stats"><div><dt>Recorded captures</dt><dd>${fmt(d.captures)}</dd></div>${view?`<div><dt>Photographed areas</dt><dd>${fmt(d.areas)}</dd></div><div><dt>Area score range</dt><dd>${fmt(d.min,4)} to ${fmt(d.max,4)}</dd></div>`:''}</dl>`:'<p class="inspector-empty">No measured profile at this location. No nearby score has been substituted.</p>';
      html+=`<p class="inspector-explanation">${d.mode==='predicted'?'The geographic model estimates the visual direction from location. It is not a direct photograph measurement.':'This score averages measurements of the retained exterior parts of photographs here.'} Low and high describe opposite ends of this direction, not better and worse landscapes.</p><div class="inspector-direction-evidence"></div>`;
    }else if(layer==='current-regions'){
      html='<p class="inspector-footprint">Geographic regions group neighbouring places by their measured visual profiles at the selected scale.</p>';
      if(d.status==='ok'){
        const reg=typeof d.region==='object'?d.region?.id:d.region;
        html+=`<dl class="inspector-stats">${view?'':`<div><dt>Region in this partition</dt><dd>${esc(reg??'Unavailable')}</dd></div>`}<div><dt>Partition</dt><dd>${fmt(d.cut)} regions</dd></div><div><dt>Study area</dt><dd>${esc(d.name||'')}</dd></div></dl>`;
        html+=`<p class="inspector-explanation">Region numbers identify groups within this map setting. They are not landscape names or scores.</p>`;
        if(d.support)html+=`<p class="inspector-footprint">${esc(d.support.meaning||'')} ${Number.isFinite(d.support.captures)?fmt(d.support.captures)+' recorded captures.':''}</p>`;
        if(d.settings)html+=`<p class="inspector-footprint">${esc(d.settings.scaleLabel||'')}. Region estimates also use surrounding photographs; the count above covers only the selected area.</p>`;
        if(view&&d.regions?.length)html+=`<dl class="inspector-stats">${d.regions.slice().sort((a,b)=>b.captures-a.captures).slice(0,8).map(r=>`<div><dt>${esc(r.label)}</dt><dd>${fmt(r.captures)} captures</dd></div>`).join('')}</dl><p class="inspector-footprint">${d.regions.length>8?'Showing the eight most photographed regions in this view. ':''}Counts describe available captures, not geographic area.</p>`;
      }else html+=`<p class="inspector-empty">${esc(d.reason||d.message||'No saved region assignment is available here at this setting.')}</p>`;
      if(!view&&d.settings?.analysisSpacingM)html+=`<p class="inspector-footprint">The saved assignment uses a ${fmt(d.settings.analysisSpacingM)} m analysis spacing. The outlined square is its lookup footprint, not the boundary of the whole region.</p>`;
      html+=`<a target="_blank" rel="noopener" href="${esc(d.evidenceUrl||'/atlas/region-evidence/')}">How these regions were checked ↗</a>`;
    }else if(['field','regions','axis'].includes(layer)){
      html=`<p class="inspector-explanation">This is the earlier sparse-atom analysis. Its coordinates and region numbers are separate from the current model.</p><p class="inspector-footprint">${esc(settings().description||'')} ${view?'Photos below are within the visible map.':'Photos below are inside a 500 m search square around your click; no current-model score is substituted.'}</p>`;
    }else{
      html=`<p class="inspector-explanation">${layer==='current-profile'?'Colours summarize visual-profile similarities at photographed locations. At close scales the colour frame adapts to this view; the same hue in another view need not mean the same landscape. A colour is not a uniqueness score.':'Aerial imagery provides geographic orientation. Ground-level examples below show available photographs near the selected location.'}</p><p class="inspector-footprint">${view?'Examples are restricted to the visible map.':'Photo search: a 500 m square centred on your click. This is a search window, not a new statistical estimate.'}</p><p class="inspector-footprint">Swiss coordinates: E ${fmt(selection.e)}, N ${fmt(selection.n)}.</p>`;
    }
    panel.querySelector('.inspector-body').innerHTML=html;
    if(layer==='current-axis')window.DirectionProfiles?.render(d.axis,panel.querySelector('.inspector-direction-evidence'));
    addPhotos(bounds);
  }
  function addPhotos(bounds){
    const body=panel.querySelector('.inspector-body');body.insertAdjacentHTML('beforeend','<section class="inspector-photos"><h3>Photographs here</h3><p class="inspector-photo-status"></p><div class="inspector-photo-grid"></div><button type="button" class="inspector-nearby" hidden>Look nearby (within 5 km)</button><p class="inspector-photo-note">Available direction-score examples, not a representative local sample. Full photographs retain context outside the analysis mask.</p></section>');
    panel.querySelector('.inspector-nearby').onclick=()=>showPhotos(bounds,true);showPhotos(bounds,false);
  }
  function render(){
    const d=result,s=settings(),radius=Number(d.radius_km??s.radiusKm),unique=s.mode==='uniqueness';
    if(d.metric_id!=='visual-analogue-dispersion-v1')throw Error('The analogue-dispersion result has a different instrument identity.');
    const score=unique?1-d.mean_index:d.mean_index;
    let html=`<p class="inspector-footprint">${scope==='area'?'Photographs inside a 500 m search square around your click. This is a selection window, not a scoring grid.':'Photographs inside the visible map.'} Statistics average individual capture scores.</p>`;
    if(!d.supported)html+=`<p class="inspector-empty">${esc(d.reason||'No supported scores here. No neighbouring value has been substituted.')}</p>`;
    else{
      html+=`<div class="inspector-scores"><div><span>${unique?'Uniqueness':'Homogeneity'} · ${fmt(radius)} km</span><strong>${fmt(score,3)}<small> / 1</small></strong></div></div>`;
      html+=`<p class="inspector-explanation">${unique?`The closest photographic look-alikes are more geographically concentrated when this index is high.`:`The closest photographic look-alikes are more geographically dispersed when this index is high.`} This is a weighted share of analogue pairs ${unique?'within':'beyond'} ${fmt(radius)} km, not a probability of visual equivalence.</p>`;
      html+=`<dl class="inspector-stats"><div><dt>Mean distance between analogues</dt><dd>${fmt(d.mean_mean_pair_distance_km,1)} km</dd></div><div><dt>Squared-distance match gain</dt><dd>${fmt(100*d.mean_match_gain,1)}%</dd></div><div><dt>Acquisition groups / unresolved captures</dt><dd>${fmt(d.mean_effective_groups,1)}</dd></div><div><dt>Retained image support</dt><dd>${fmt(100*d.mean_support_fraction,1)}%</dd></div><div><dt>Analogue retained support</dt><dd>${fmt(100*d.mean_reference_support_fraction,1)}%</dd></div><div><dt>Scored captures here</dt><dd>${fmt(d.scored_captures)}</dd></div><div><dt>Unavailable estimates</dt><dd>${fmt(d.missing_captures)}</dd></div></dl>`;
      html+='<h3>Dispersion across distances</h3><dl class="inspector-stats">'+d.curve.map(c=>`<div><dt>${unique?'Within':'Beyond'} ${fmt(c.radius_km)} km</dt><dd>${fmt(unique?1-c.index:c.index,3)}</dd></div>`).join('')+'</dl>';
      if(d.nearest_capture){const q=d.nearest_capture;html+=`<details class="inspector-method"><summary>Nearest scored capture</summary><p>Capture ${fmt(q.capture_id)}, ${fmt(q.distance_m)} m from the click: index ${fmt(unique?1-q.score:q.score,3)} with ${fmt(q.n_supported_views)} supported views and ${fmt(100*q.support_fraction,1)}% retained image support. Closest analogue: capture ${fmt(q.closest_id)} at profile distance ${fmt(q.closest_distance,4)}. The headline averages all scored captures in the selection.</p></details>`;}
      html+=`<details class="inspector-method"><summary>Calculation and support</summary><p>All 2,112 coordinates of the existing visual representation identify the 32 closest reference captures with the same number of supported views. Acquisition groups receive balanced influence. The index describes the geographic separation of pairs of these look-alikes. No extra geographic predictor is trained.</p><p>Match gain compares their weighted mean squared visual distance with the same-format reference population: a larger gain means more specific resemblance. It does not certify sameness. Query support, analogue support and group evidence remain separate from the index. Lower query support reduces map opacity in direct proportion to the retained fraction, without changing the score.</p><p>Mean change at 20 km when using 16 or 64 instead of 32 analogues: ${fmt(d.mean_k_sensitivity,3)} index units. This is a sensitivity check, not a confidence interval. Known-group share: ${fmt(100*d.mean_known_group_fraction,1)}%. Missing group identities do not establish independent captures.</p><p>View-count matching reduces one capture-format mismatch. Mask coverage, viewpoints, sources and seasons can still influence comparisons. The index does not establish human-perceived equivalence or change through time.</p><p><a href="${esc(d.provenance_url)}" target="_blank" rel="noopener">Calculation record ↗</a> · <a href="/atlas/visual_analogue_dispersion/evidence/" target="_blank" rel="noopener">How it is calculated ↗</a> · <a href="/atlas/visual_analogue_dispersion/examples/" target="_blank" rel="noopener">Inspect photographed examples ↗</a></p></details>`;
    }
    panel.querySelector('.inspector-body').innerHTML=html;
    addPhotos(d.bounds);
  }

  async function showPhotos(bounds,nearby){
    const id=++photoTicket,box=panel.querySelector('.inspector-photo-grid'),status=panel.querySelector('.inspector-photo-status'),button=panel.querySelector('.inspector-nearby');
    const center=scope==='area'?[selection.e,selection.n]:[(bounds[0]+bounds[2])/2,(bounds[1]+bounds[3])/2];
    box.replaceChildren();status.textContent='Loading available photo examples…';button.hidden=true;
    try{
      if(!photosPromise)photosPromise=fetch('/atlas/area_photos/index.json').then(r=>{if(!r.ok)throw Error('Photo collection unavailable');return r.json();}).catch(e=>{photosPromise=null;throw e;});
      const data=await photosPromise;if(id!==photoTicket||panel.hidden)return;
      const available=(data.photos||data.records).filter(p=>nearby?distance([p.e,p.n],center)<=5000:p.e>=bounds[0]&&p.e<bounds[2]&&p.n>=bounds[1]&&p.n<bounds[3]);
      available.sort((a,b)=>distance([a.e,a.n],center)-distance([b.e,b.n],center)||String(a.capture_id).localeCompare(String(b.capture_id)));
      const selected=available.slice(0,6);
      status.textContent=selected.length?`${nearby?'Nearby examples, outside the selected area may be included. ':''}Showing ${selected.length} of ${fmt(available.length)} available captures, nearest the ${scope==='area'?'click':'view centre'} first.`:nearby?'No available example photographs within 5 km of this point.':'No example photographs in this selected area. The statistical profile can have much greater coverage than this image collection.';
      button.hidden=nearby||scope!=='area'||available.length>=6;
      for(const p of selected){
        const fig=document.createElement('figure'),image=document.createElement('a');image.className='inspector-photo';image.target='_blank';image.rel='noopener';
        const metres=distance([p.e,p.n],center);const panorama=typeof p.panorama==='string'?p.panorama:p.panorama?.url,sp=p.thumbnail||p.sprite;
        image.href=panorama||p.image||sp?.url||sp?.file;
        image.setAttribute('aria-label',`Photograph ${p.capture_id}, ${fmt(metres)} metres from selected point`);
        if(panorama||p.image){const img=document.createElement('img');img.src=panorama||p.image;if(panorama){fig.style.gridColumn='1 / -1';image.style.aspectRatio=String((p.panorama.width||1024)/(p.panorama.height||192));}img.alt='Photograph near this location';img.loading='lazy';image.append(img);}
        else if(sp){image.style.aspectRatio=String(sp.width/sp.height);image.style.backgroundImage=`url("${sp.url||sp.file}")`;image.style.backgroundSize=`${sp.sheet_width/sp.width*100}% ${sp.sheet_height/sp.height*100}%`;image.style.backgroundPosition=`${sp.sheet_width===sp.width?0:sp.x/(sp.sheet_width-sp.width)*100}% ${sp.sheet_height===sp.height?0:sp.y/(sp.sheet_height-sp.height)*100}%`;image.setAttribute('role','img');image.onclick=event=>{event.preventDefault();const preview=document.createElement('dialog');preview.className='inspector-photo-preview';const large=document.createElement('div');large.className='inspector-photo';large.style.cssText=image.style.cssText;const caption=document.createElement('p');caption.textContent=`Capture ${p.capture_id} · ${fmt(metres)} m from selected point`;const closeButton=document.createElement('button');closeButton.textContent='Close photograph';closeButton.onclick=()=>preview.close();preview.append(large,caption,closeButton);document.body.append(preview);preview.addEventListener('close',()=>preview.remove());preview.showModal();};}
        const cap=document.createElement('figcaption');cap.textContent=`${metres>=1000?fmt(metres/1000,2)+' km':fmt(metres)+' m'} from ${scope==='area'?'click':'view centre'}${p.panorama?' · panorama':''}`;
        fig.append(image,cap);box.append(fig);
      }
    }catch(error){if(id===photoTicket)status.textContent=error.message;}
  }
  function draw(ctx,w,h,m){
    if(!panel||panel.hidden||scope!=='area'||!result)return;
    const b=result.area?.bounds||result.bounds||result.footprint?.bounds;if(!b)return;
    ctx.save();ctx.strokeStyle='#fff';ctx.lineWidth=1.4;ctx.setLineDash([5,4]);
    ctx.strokeRect(w/2+(b[0]-m.mx)*m.scale,h/2-(b[3]-m.my)*m.scale,(b[2]-b[0])*m.scale,(b[3]-b[1])*m.scale);ctx.restore();
  }
  return {attach,select,update,draw,close};
})();
