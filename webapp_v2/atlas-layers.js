/* Public measured overlays in one native LV95 map. No models or map cuts are fitted here. */
'use strict';
window.AtlasLayers = (() => {
  const SCRIPT_VERSION=new URL(document.currentScript.src).searchParams.get('v')||'';
  const BASE='/graph_pipeline/outputs_v2_vitl_sparse_atom_gram_20260925/';
  const REGION_BASE=BASE+'spatial_regions_r1024/profile_colours/';
  const EXTENT=[2483000,1072000,2834000,1300000];
  const CURRENT_BASE='/atlas/current/styled/';
  const POINT_BASE='/atlas/point_field/';
  const POINT_EXTENT=[2480000,1070000,2840000,1310000];
  const CURRENT_EXTENT=[2483500,1072000,2833500,1299000];
  const CURRENT_KINDS=['current-profile','current-regions','current-axis','current-resemblance'];
  const LEVELS={n:[30,100,300,1000,3000,10000],h:[1,2,3,5,7,10,15,20,30,50]};
  const GRID={n:[702,456,500],h:[351,228,1000]};
  const $=id=>document.getElementById(id);
  let redraw=()=>{},initialised=false,pack=null,regionCanvas=null,regionTicket=0;
  let regionKey='',requestedRegionKey='',axisImage=null,axisKey='',axisTicket=0;
  let aerial=null,aerialTimer=null,wantedAerialKey='',loadingAerialKey='';
  const currentImages={},currentKeys={},currentTickets={};
  let pointNational=null,pointWorker=null,pointCanvas=null,pointBounds=null;
  let pointWanted='',pointReady='',pointTimer=null,pointTicket=0;
  let directionWorker=null,directionTimer=null,directionTicket=0,directionWanted='';
  let directionPinned=false,directionExamples=null,directionRanking=null;
  let directionLimits=null;
  let regionScaleId='',regionOptions=null,regionCutUserSet=false,regionCutAutoScope='';
  const aerialCache=new Map(),messages={imagery:'',regions:'',axis:''};
  const enabled=kind=>!!$('layer-'+kind)?.checked;
  const dataVisible=()=>enabled('field');
  const opacity=kind=>Math.max(0,Math.min(1,Number($('opacity-'+kind)?.value??100)/100));
  function message(kind,text){messages[kind]=text;const el=$('atlas-layer-status');if(el)el.textContent=Object.entries(messages).filter(([k,v])=>v&&enabled(k)).map(([,v])=>v).join(' · ');}
  function requestDraw(){redraw();}
  function updateOverlayButton(){
    const button=$('atlas-overlay-toggle');
    if(button){
      button.textContent=enabled('current-profile')?'Hide main map':'Show main map';
      button.setAttribute('aria-pressed',String(enabled('current-profile')));
    }
    document.body.dataset.earlierFieldVisible=String(dataVisible());
    for(const layer of document.querySelectorAll('#current-map-controls [data-layer]'))layer.dataset.active=String(enabled(layer.dataset.layer));
  }
  function updateAxisMode(){
    const predicted=$('current-axis-mode')?.value==='predicted';
    for(const button of document.querySelectorAll('[data-axis-mode]'))button.setAttribute('aria-pressed',String(button.dataset.axisMode===(predicted?'predicted':'observed')));
    if($('current-axis-mode-help'))$('current-axis-mode-help').textContent=predicted
      ?'The geographic model’s predictions at photographed locations, averaged within 50 m areas. Predictions use the same complete-image reference everywhere.'
      :'Scores measured from retained exterior image parts, averaged within 50 m areas and drawn at the photographed locations.';
  }
  const SEPARATION_RADII=[1,5,20,50,100];
  let resemblanceColourDomains=null;
  function separationSettings(){return {radiusKm:SEPARATION_RADII[Number($('current-separation-radius')?.value??2)],mode:$('current-separation-mode')?.value==='uniqueness'?'uniqueness':'homogeneity'};}
  function updateResemblanceControls(){
    const s=separationSettings();
    $('current-separation-radius-value').textContent=s.radiusKm+' km';
    const range=resemblanceColourDomains?.[s.radiusKm],domain=range?(s.mode==='uniqueness'?[1-range[1],1-range[0]]:range):null;
    if($('current-separation-colour-low'))$('current-separation-colour-low').textContent=domain?domain[0].toFixed(3):'Loading';
    if($('current-separation-colour-high'))$('current-separation-colour-high').textContent=domain?domain[1].toFixed(3):'range';
    if(domain)$('current-separation-legend').setAttribute('aria-label',`Index ${domain[0].toFixed(3)} in purple, increasing through orange to ${domain[1].toFixed(3)} in pale cream; values outside use end colours.`);
    for(const button of document.querySelectorAll('[data-separation-mode]'))button.setAttribute('aria-pressed',String(button.dataset.separationMode===s.mode));
    $('current-resemblance-description').textContent=s.mode==='homogeneity'
      ?`Higher means the closest photographic look-alikes are spread across places more than ${s.radiusKm} km apart. Read match strength and support alongside the index.`
      :`Higher means the closest photographic look-alikes are concentrated within ${s.radiusKm} km of one another. It does not mean that no similar landscape exists elsewhere.`;
  }
  function showRegionOptions(options){
    regionOptions=options;regionScaleId=options.selected.id;
    const meta=options.selected,isNational=options.scope==='national',fixedDistance=meta.family==='gaussian';
    const coreWidthKm=meta.core_bounds?(meta.core_bounds[2]-meta.core_bounds[0])/1000:null;
    $('current-region-scope').textContent=`${options.name} · ${isNational?'national patterns':`${coreWidthKm} km city study area`}`;
    $('current-region-rule-control').hidden=!isNational;
    $('current-region-rule').value=fixedDistance?'gaussian':'adaptive';
    const slider=$('current-region-scale');slider.min='0';slider.max=String(options.scales.length-1);
    slider.value=String(options.scales.findIndex(s=>s.id===meta.id));slider.disabled=options.scales.length<2;
    $('current-region-scale-label').textContent=fixedDistance?'Neighbourhood scale':'Captures per estimate';
    $('current-region-scale-value').textContent=fixedDistance?`${meta.level} km`:`${meta.level} captures`;
    $('current-region-scale-help').textContent=fixedDistance
      ?'Smaller neighbourhoods retain more local differences. Larger neighbourhoods reveal broader geographic patterns. The slider steps through the completed scales.'
      :`Nearby captures are combined until there is this much evidence. Larger settings reach farther. The typical footprint is ${(meta.scale_m/1000).toLocaleString(undefined,{maximumFractionDigits:2})} km wide; it varies with coverage.`;
    $('current-cut').min=String(options.cutMin);$('current-cut').max=String(options.cutMax);$('current-cut').value=String(options.cut);
    $('current-cut-value').textContent=String(options.cut);
    $('current-region-method').textContent=`${isNational?'Colours appear at recorded photograph locations.':'City colours are locally interpolated from the saved region assignments on the '+meta.analysis_spacing_m+' m analysis lattice; only nearby supported assignments contribute. The smooth display does not refit regions or imply exact boundaries.'} The saved analysis uses all 2,112 model coordinates. ${isNational||$('current-region-national-colour').checked?'The national colour frame stays fixed across cuts and neighbourhood scales.':'A fixed contrast adjustment reveals differences within this city and stays the same across cuts and neighbourhood scales. Compare its hues within this city. Only the saved city study area is coloured; beyond it this layer is blank.'}`;
    if(options.scales.length===1)$('current-region-scale-help').textContent+=meta.local_extent_refit
      ?' This comparison keeps the same profile estimates and fits a separate hierarchy within the 5 km frame.'
      :' This is the verified setting available in this release; unavailable settings are not substituted.';
    const diagnostic=meta.diagnostics_metadata;
    const checked=meta.diagnostics_status==='independently_verified_with_qualifications'
      &&!!meta.diagnostics_verification_sha256&&Array.isArray(diagnostic?.verified_cuts);
    $('current-region-diagnostics').textContent=meta.local_extent_refit
      ?'This local regrouping passed numerical and connectivity checks. Bootstrap and source-sensitivity checks have not been performed for this comparison.'
      :checked
      ?`This setting has ${diagnostic.verified_variant_count} verified sensitivity variants at ${diagnostic.verified_cuts.length} region counts: ${diagnostic.verified_cuts.join(', ')}. ${diagnostic.verified_cuts.includes(options.cut)?`The selected ${options.cut}-region cut is included.`:`The selected ${options.cut}-region cut was not separately tested.`} These checks measure changes in membership, not physical boundary accuracy.`
      :'This region estimate passed numerical delivery checks. Bootstrap and source-sensitivity results are not yet verified for this setting in the current release.';
    $('current-region-evidence').href='/atlas/region-evidence/'+(checked?'#checks-'+meta.id.replace('/','-'):'#resolution');
  }
  function currentExtent(w,h,m){return [m.mx-w/(2*m.scale),m.my-h/(2*m.scale),m.mx+w/(2*m.scale),m.my+h/(2*m.scale)];}
  function paint(ctx,image,bbox,w,h,m,alpha,smooth){
    if(!image||!alpha)return;
    const view=currentExtent(w,h,m);
    const west=Math.max(view[0],bbox[0]),south=Math.max(view[1],bbox[1]);
    const east=Math.min(view[2],bbox[2]),north=Math.min(view[3],bbox[3]);
    if(east<=west||north<=south)return;
    const sx=(west-bbox[0])/(bbox[2]-bbox[0])*image.width;
    const sy=(bbox[3]-north)/(bbox[3]-bbox[1])*image.height;
    const sw=(east-west)/(bbox[2]-bbox[0])*image.width;
    const sh=(north-south)/(bbox[3]-bbox[1])*image.height;
    const left=w/2+(west-m.mx)*m.scale,top=h/2-(north-m.my)*m.scale;
    ctx.save();ctx.globalAlpha=alpha;ctx.imageSmoothingEnabled=smooth;
    ctx.drawImage(image,sx,sy,sw,sh,left,top,(east-west)*m.scale,(north-south)*m.scale);ctx.restore();
  }
  function queueAerial(w,h,m){
    const bbox=currentExtent(w,h,m),ratio=Math.min(window.devicePixelRatio||1,1.5);
    const width=Math.max(1,Math.min(4096,Math.round(w*ratio))),height=Math.max(1,Math.min(4096,Math.round(h*ratio)));
    const key=bbox.map(v=>v.toFixed(2)).join(',')+`/${width}/${height}`;
    if(aerialCache.has(key)){aerial=aerialCache.get(key);wantedAerialKey=key;clearTimeout(aerialTimer);message('imagery','');return;}
    if(key===wantedAerialKey)return;
    wantedAerialKey=key;clearTimeout(aerialTimer);message('imagery','Loading aerial imagery…');
    aerialTimer=setTimeout(()=>{
      if(!enabled('imagery')||key!==wantedAerialKey)return;
      loadingAerialKey=key;
      const query=new URLSearchParams({SERVICE:'WMS',VERSION:'1.3.0',REQUEST:'GetMap',LAYERS:'ch.swisstopo.swissimage',STYLES:'',CRS:'EPSG:2056',BBOX:bbox.join(','),WIDTH:String(width),HEIGHT:String(height),FORMAT:'image/png',TRANSPARENT:'TRUE',BGCOLOR:'0x000000'});
      const image=new Image();image.crossOrigin='anonymous';
      image.onload=()=>{
        const tile={image,bbox,key};aerialCache.set(key,tile);
        while(aerialCache.size>4)aerialCache.delete(aerialCache.keys().next().value);
        if(key===wantedAerialKey){aerial=tile;loadingAerialKey='';message('imagery','');requestDraw();}
      };
      image.onerror=()=>{if(key===wantedAerialKey){loadingAerialKey='';message('imagery','Aerial imagery unavailable; measured layers remain visible.');requestDraw();}};
      image.src='https://wms.geo.admin.ch/?'+query;
    },180);
  }
  function populateLevels(load=true){
    const family=$('region-family'),select=$('region-level');if(!family||!select)return;
    const f=family.value in LEVELS?family.value:'n';family.value=f;
    select.replaceChildren(...LEVELS[f].map(value=>{
      const option=document.createElement('option');option.value=String(value);option.textContent=f==='n'?`At least ${value.toLocaleString()} photographs`:`${value} km smoothing`;return option;
    }));
    select.value=f==='n'?'30':'5';
    pack=null;regionCanvas=null;regionKey='';requestedRegionKey='';++regionTicket;
    if(load&&enabled('regions'))loadRegions();requestDraw();
  }
  async function loadRegions(){
    const f=$('region-family')?.value||'n',l=Number($('region-level')?.value||(f==='n'?30:5));
    if(!(f in LEVELS)||!LEVELS[f].includes(l))return;
    const key=f+String(l).padStart(5,'0');
    if(key===regionKey&&pack){renderRegionCut();return;}
    if(key===requestedRegionKey)return;
    const ticket=++regionTicket;requestedRegionKey=key;pack=null;regionCanvas=null;regionKey='';
    message('regions','Loading saved regions…');requestDraw();
    try{
      const [binaryResponse,metaResponse]=await Promise.all([fetch(REGION_BASE+key+'.bin.gz'),fetch(REGION_BASE+key+'.json')]);
      if(!binaryResponse.ok||!metaResponse.ok)throw Error('map data unavailable');
      let buffer=await binaryResponse.arrayBuffer();
      const bytes=new Uint8Array(buffer);
      if(bytes[0]===0x1f&&bytes[1]===0x8b)buffer=await new Response(new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
      const meta=await metaResponse.json();if(ticket!==regionTicket)return;
      const count=new DataView(buffer).getUint32(0,true),[width,height,cell]=GRID[f];
      if(buffer.byteLength!==4+count*4+199*count*2||count>width*height||meta.palette?.length!==199)throw Error('invalid saved region pack');
      const cells=new Uint32Array(buffer,4,count),labels=new Uint16Array(buffer,4+count*4,199*count);
      for(const id of cells)if(id>=width*height)throw Error('invalid grid cell');
      pack={f,l,count,width,height,cell,cells,labels,palettes:meta.palette};
      regionCanvas=document.createElement('canvas');regionCanvas.width=width;regionCanvas.height=height;
      regionKey=key;requestedRegionKey='';renderRegionCut();message('regions','');
    }catch(error){if(ticket===regionTicket){requestedRegionKey='';message('regions','Regions unavailable: '+error.message);requestDraw();}}
  }
  function renderRegionCut(){
    const k=Math.max(2,Math.min(200,Math.round(Number($('region-cut')?.value||20))));
    if($('region-cut'))$('region-cut').value=String(k);
    if($('region-cut-value'))$('region-cut-value').textContent=String(k)+' regions';
    if(!pack||!regionCanvas){requestDraw();return;}
    const {count,width,height,cells,labels,palettes}=pack,row=k-2,start=row*count,rgb=palettes[row];
    const ctx=regionCanvas.getContext('2d'),image=ctx.createImageData(width,height),data=image.data;
    for(let i=0;i<count;i++){
      const id=cells[i],label=labels[start+i],x=id%width,y=height-1-Math.floor(id/width),p=4*(y*width+x),c=3*label;
      data[p]=rgb[c];data[p+1]=rgb[c+1];data[p+2]=rgb[c+2];data[p+3]=255;
    }
    ctx.putImageData(image,0,0);requestDraw();
  }
  function loadAxis(){
    const axis=Number($('axis')?.value||1);if(!(axis>=1&&axis<=32||axis===41))return;
    const key=String(axis).padStart(3,'0');
    window.dispatchEvent(new CustomEvent('axis-change',{detail:axis}));
    if(axisKey===key&&axisImage){requestDraw();return;}
    const ticket=++axisTicket;axisKey=key;axisImage=null;message('axis','Loading visual direction…');requestDraw();
    const image=new Image();image.onload=()=>{if(ticket!==axisTicket)return;axisImage=image;message('axis','');requestDraw();};
    image.onerror=()=>{if(ticket===axisTicket){message('axis','This visual direction could not load.');requestDraw();}};
    image.src='/atlas/maps/d'+key+'.webp';
  }
  function loadPointField(){
    if(pointNational)return;
    const img=new Image();
    img.onload=()=>{pointNational=img;message('current-profile','');requestDraw();};
    img.onerror=()=>message('current-profile','The photograph field could not load.');
    message('current-profile','Loading photographed locations…');
    img.src=POINT_BASE+'point_gradient_national.webp?v='+SCRIPT_VERSION;
    if(!pointWorker){
      pointWorker=new Worker('/atlas/point-field32-worker.js?v='+SCRIPT_VERSION);
      pointWorker.onmessage=event=>{
        const data=event.data;
        if(data.id!==pointTicket)return;
        if(data.error){message('current-profile','Local photograph field unavailable: '+data.error);return;}
        const canvas=document.createElement('canvas');canvas.width=data.width;canvas.height=data.height;
        canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data.pixels),data.width,data.height),0,0);
        pointCanvas=canvas;pointBounds=data.bbox;pointReady=pointWanted;
        message('current-profile','');requestDraw();
      };
      pointWorker.onerror=()=>message('current-profile','Local photograph field could not render.');
    }
  }
  function requestLocalPoints(w,h,m){
    if(!pointWorker||Math.min(w,h)*.82/m.scale>20000)return;
    const bbox=currentExtent(w,h,m);
    const key=bbox.map(x=>x.toFixed(1)).join(',')+'/'+Math.round(w)+'/'+Math.round(h);
    if(key===pointWanted||key===pointReady)return;
    pointWanted=key;clearTimeout(pointTimer);
    const ticket=++pointTicket;
    pointTimer=setTimeout(()=>{
      if(!enabled('current-profile')||key!==pointWanted)return;
      pointWorker.postMessage({id:ticket,bbox,width:w,height:h});
    },140);
  }
  function loadCurrent(kind){
    if(kind==='current-regions'||kind==='current-axis'||kind==='current-resemblance'){requestDraw();return;}
    if(kind==='current-profile'){loadPointField();return;}
  }
  function updateCurrentAxisLegend(){
    const number=Number($('current-axis')?.value||1),label=$('current-axis-range');
    if(!label)return;
    const limit=directionLimits?.[number-1];
    label.textContent=Number.isFinite(limit)?`Low −${Number(limit.toPrecision(4))} · zero · high +${Number(limit.toPrecision(4))}. The same range applies to both modes and every zoom; values beyond it are clipped.`:'Low · zero · high';
    if($('current-axis-number'))$('current-axis-number').value=String(number);
  }
  function showDirectionExamples(){
    const panel=$('current-axis-examples'),axis=Number($('current-axis')?.value||1);
    if(!panel)return;
    if(window.DirectionProfiles){window.DirectionProfiles.render(axis,panel);return;}
    panel.replaceChildren();
    const entries=directionExamples?.axes?.[String(axis)];
    if(!entries)return;
    for(let pole=0;pole<2;pole++){
      const entry=entries[pole],figure=document.createElement('figure');
      const thumb=document.createElement('div');thumb.className='thumb';
      thumb.setAttribute('role','img');
      thumb.setAttribute('aria-label',`${entry.band} score photograph for direction ${axis}`);
      const group=Math.floor((axis-1)/64),slot=((axis-1)%64)*2+pole;
      thumb.style.backgroundImage=`url(/atlas/directions/photos_${String(group).padStart(2,'0')}.webp)`;
      thumb.style.backgroundPosition=`-${slot%8*144}px -${Math.floor(slot/8)*127.5}px`;
      const caption=document.createElement('figcaption');
      caption.textContent=`${entry.band==='low'?'Low':'High'} score · photographed example ${entry.capture_id}`;
      if(axis<=128){
        const link=document.createElement('a');link.href='/atlas/directions/'+entry.image;link.target='_blank';link.rel='noopener';
        link.setAttribute('aria-label',`Open ${entry.band} score photograph for direction ${axis}`);
        link.append(thumb);figure.append(link,caption);
      }else figure.append(thumb,caption);
      panel.append(figure);
    }
  }
  function showDirectionRanking(data){
    directionRanking=data;
    const select=$('current-axis'),status=$('current-axis-ranking');if(!select||!status)return;
    if(!data.axes?.length){status.textContent=`Too few photographed areas here to compare directions; widen the view.`;return;}
    const heading=document.querySelector('label[for="current-axis"]');
    if(heading)heading.textContent=data.scope==='national'?'Leading national directions':'Leading directions in this view';
    const old=Number(select.value)||1,chosen=directionPinned?old:data.axes[0].axis;
    const options=data.axes.map((item,index)=>{
      const option=document.createElement('option');option.value=String(item.axis);
      option.textContent=`${index+1}. Direction ${item.axis} · ${(100*item.share).toFixed(1)}%`;
      return option;
    });
    if(!options.some(option=>Number(option.value)===chosen)){
      const option=document.createElement('option');option.value=String(chosen);
      option.textContent=`Direction ${chosen} · kept from your selection`;
      options.unshift(option);
    }
    select.replaceChildren(...options);select.value=String(chosen);
    const cumulative=data.axes.slice(0,8).reduce((total,item)=>total+item.share,0);
    status.textContent=`${data.scope==='national'?'Across Switzerland':'In this view'} · the leading 8 directions explain ${(100*cumulative).toFixed(1)}% of variation between photographed 500 m areas.${data.scope==='national'?' Zoom closer for a ranking within the visible area.':''}`;
    showDirectionExamples();updateCurrentAxisLegend();
    if(!directionPinned&&old!==chosen&&enabled('current-axis'))loadCurrent('current-axis');
  }
  function initDirectionRanking(){
    if(directionWorker)return;
    directionWorker=new Worker('/atlas/axis-rank-worker.js?v='+SCRIPT_VERSION);
    directionWorker.onmessage=event=>{
      const data=event.data;if(data.id!==directionTicket)return;
      if(data.error){if($('current-axis-ranking'))$('current-axis-ranking').textContent='Could not rank directions in this view: '+data.error;return;}
      showDirectionRanking(data);
    };
    directionWorker.onerror=()=>{if($('current-axis-ranking'))$('current-axis-ranking').textContent='Direction ranking unavailable.';};
    fetch('/atlas/directions/examples.json').then(response=>response.json()).then(data=>{directionExamples=data;showDirectionExamples();}).catch(()=>{});
    fetch('/atlas/current/axis_limits.json').then(response=>response.json()).then(data=>{directionLimits=data;updateCurrentAxisLegend();}).catch(()=>{});
  }
  function requestDirectionRanking(w,h,m){
    if(!directionWorker)return;
    const bbox=currentExtent(w,h,m),local=bbox[2]-bbox[0]<=35000;
    const key=local?bbox.map(value=>value.toFixed(1)).join(','):'national';
    if(key===directionWanted)return;
    directionWanted=key;clearTimeout(directionTimer);
    const id=++directionTicket;
    directionTimer=setTimeout(()=>{
      if(key!==directionWanted)return;
      directionWorker.postMessage({id,bbox});
    },220);
  }
  function init(callback){
    redraw=typeof callback==='function'?callback:()=>{};
    if(initialised)return;initialised=true;
    const saved=new URLSearchParams(location.search);
    const legacy=saved.get('layer');
    const initial=saved.has('layers')?new Set(saved.get('layers').split(',')):
      new Set(legacy==='axes'?['imagery','axis']:legacy==='regions'?['imagery','regions']:['imagery','current-profile']);
    for(const kind of ['imagery','regions','axis','field',...CURRENT_KINDS])if($('layer-'+kind))$('layer-'+kind).checked=initial.has(kind);
    if(initial.has('current-recurrence')){
      const notice=document.createElement('p');notice.id='retired-layer-notice';notice.className='fine';notice.setAttribute('role','status');notice.textContent='The layer requested by this saved link is no longer available. Choose a current map layer above.';
      $('atlas-layer-status').insertAdjacentElement('beforebegin',notice);
    }
    updateOverlayButton();
    regionScaleId=saved.get('m_region')||'';regionCutUserSet=saved.has('m_cut');
    $('current-region-national-colour').checked=saved.get('m_region_colour')==='national';
    window.RegionExplorer?.attach({redraw:requestDraw,onStatus:text=>message('current-regions',text),onOptions:showRegionOptions})
      .then(requestDraw).catch(error=>message('current-regions',error.message));
    window.AxisField?.attach({redraw:requestDraw,onStatus:text=>message('current-axis',text)});
    window.HomogeneityField?.attach({redraw:requestDraw,onStatus:text=>message('current-resemblance',text),onLegend:data=>{resemblanceColourDomains=data.colour_domains;updateResemblanceControls();}});
    window.AtlasInspector?.attach({redraw:requestDraw,layers:inspectionLayers});
    $('layer-field')?.addEventListener('input',()=>{updateOverlayButton();requestDraw();});
    $('layer-current-profile')?.addEventListener('input',updateOverlayButton);
    $('atlas-overlay-toggle')?.addEventListener('click',()=>{
      $('layer-current-profile').checked=!enabled('current-profile');
      if(enabled('current-profile'))loadCurrent('current-profile');
      updateOverlayButton();requestDraw();
    });
    if(saved.has('rf')&&saved.get('rf') in LEVELS&&$('region-family'))$('region-family').value=saved.get('rf');
    for(const [key,id] of [['oi','opacity-imagery'],['or','opacity-regions'],['oa','opacity-axis'],['of','opacity-field']]){
      if(saved.has(key)&&Number.isFinite(Number(saved.get(key)))&&$(id))$(id).value=String(Math.max(0,Math.min(100,Number(saved.get(key)))));
    }
    for(const [key,id] of [['ocp','opacity-current-profile'],['ocr','opacity-current-regions'],['oca','opacity-current-axis'],['oce','opacity-current-resemblance']]){
      if(saved.has(key)&&Number.isFinite(Number(saved.get(key)))&&$(id))$(id).value=String(Math.max(0,Math.min(100,Number(saved.get(key)))));
    }
    const requestedSeparation=saved.has('g_radius')?Number(saved.get('g_radius')):Number(saved.get('m_radius'))/1000;
    $('current-separation-radius').value=String(SEPARATION_RADII.includes(requestedSeparation)?SEPARATION_RADII.indexOf(requestedSeparation):2);
    $('current-separation-mode').value=saved.get('g_mode')==='uniqueness'?'uniqueness':'homogeneity';
    $('current-separation-radius').addEventListener('input',()=>{updateResemblanceControls();requestDraw();});
    for(const button of document.querySelectorAll('[data-separation-mode]'))button.addEventListener('click',()=>{$('current-separation-mode').value=button.dataset.separationMode;updateResemblanceControls();requestDraw();});
    updateResemblanceControls();
    for(const [key,id,allowed] of [['m_mode','current-axis-mode',['observed','predicted']]]){
      if(saved.has(key)&&allowed.includes(saved.get(key))&&$(id))$(id).value=saved.get(key);
    }
    if(saved.has('m_axis')&&Number.isInteger(Number(saved.get('m_axis')))&&Number(saved.get('m_axis'))>=1&&Number(saved.get('m_axis'))<=2112){
      const option=document.createElement('option');option.value=saved.get('m_axis');option.textContent='Direction '+saved.get('m_axis');
      $('current-axis').replaceChildren(option);directionPinned=true;
    }
    if(saved.has('m_cut')&&Number.isInteger(Number(saved.get('m_cut')))){$('current-cut').max='500';$('current-cut').value=String(Math.max(2,Math.min(500,Number(saved.get('m_cut')))));}
    updateCurrentAxisLegend();updateAxisMode();updateResemblanceControls();
    initDirectionRanking();
    if(saved.has('rc')&&Number.isFinite(Number(saved.get('rc')))&&$('region-cut'))$('region-cut').value=String(Math.max(2,Math.min(200,Math.round(Number(saved.get('rc'))))));
    const axis=$('axis');
    if(axis){
      const old=Number(saved.get('axis')||axis.value||1);axis.replaceChildren(...[...Array.from({length:32},(_,i)=>i+1),41].map(value=>{const option=document.createElement('option');option.value=String(value);option.textContent='Axis '+value;return option;}));axis.value=String(old>=1&&old<=32||old===41?old:1);axis.addEventListener('change',loadAxis);
    }
    $('region-family')?.addEventListener('change',populateLevels);
    $('region-level')?.addEventListener('change',()=>{requestedRegionKey='';loadRegions();});
    $('region-cut')?.addEventListener('input',renderRegionCut);
    for(const kind of ['imagery','regions','axis']){
      $('layer-'+kind)?.addEventListener('change',()=>{
        if(kind==='regions'&&enabled(kind))loadRegions();
        if(kind==='axis'){$('axis-interpretation').hidden=!enabled(kind);if(enabled(kind))loadAxis();}
        if(kind==='imagery'&&!enabled(kind)){clearTimeout(aerialTimer);wantedAerialKey='';}
        message(kind,messages[kind]);requestDraw();
      });
      $('opacity-'+kind)?.addEventListener('input',requestDraw);
    }
    for(const kind of CURRENT_KINDS){
      $('layer-'+kind)?.addEventListener('change',()=>{
        if(enabled(kind))loadCurrent(kind);
        updateOverlayButton();
        if(kind==='current-regions'&&!enabled(kind))window.RegionExplorer?.setEnabled(false);
        if(kind==='current-axis'&&!enabled(kind))window.AxisField?.setEnabled(false);
        if(kind==='current-resemblance'&&!enabled(kind))window.HomogeneityField?.setEnabled(false);
        message(kind,messages[kind]);requestDraw();
      });
      $('opacity-'+kind)?.addEventListener('input',requestDraw);
      if(enabled(kind))loadCurrent(kind);
    }
    for(const [id,kind] of [['current-axis','current-axis'],['current-axis-mode','current-axis']]){
      $(id)?.addEventListener('change',()=>{if(id==='current-axis'){directionPinned=true;showDirectionExamples();}if(kind==='current-axis'){updateCurrentAxisLegend();updateAxisMode();}if(enabled(kind))loadCurrent(kind);});
    }
    function openDirectionNumber(){
      const input=$('current-axis-number');if(!input.reportValidity())return;
      const number=Number(input.value);if(!Number.isInteger(number)||number<1||number>2112)return;
      const select=$('current-axis');
      if(![...select.options].some(option=>Number(option.value)===number)){
        const option=document.createElement('option');option.value=String(number);option.textContent='Direction '+number+' · your selection';select.prepend(option);
      }
      select.value=String(number);select.dispatchEvent(new Event('change'));
      requestDraw();
    }
    $('current-axis-open').addEventListener('click',openDirectionNumber);
    $('current-axis-number').addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();openDirectionNumber();}});
    $('current-region-national-colour').addEventListener('input',()=>{if(regionOptions)showRegionOptions(regionOptions);requestDraw();});
    $('current-cut').addEventListener('input',()=>{regionCutUserSet=true;$('current-cut-value').textContent=$('current-cut').value;requestDraw();});
    $('current-region-scale').addEventListener('input',()=>{regionScaleId=regionOptions?.scales[Number($('current-region-scale').value)]?.id||'';requestDraw();});
    $('current-region-rule').addEventListener('change',()=>{regionScaleId=$('current-region-rule').value==='adaptive'?'national/adaptive_00030':'national/gaussian_00001';requestDraw();});
    for(const button of document.querySelectorAll('[data-axis-mode]'))button.addEventListener('click',()=>{$('current-axis-mode').value=button.dataset.axisMode;$('current-axis-mode').dispatchEvent(new Event('change'));});
    populateLevels(false);
    const rf=$('region-family')?.value||'n',rl=Number(saved.get('rl'));
    if(saved.has('rl')&&LEVELS[rf].includes(rl)&&$('region-level')){
      $('region-level').value=String(rl);
    }
    renderRegionCut();
    if(enabled('regions'))loadRegions();
    if($('axis-interpretation'))$('axis-interpretation').hidden=!enabled('axis');
    if(enabled('axis'))loadAxis();
  }
  function draw(ctx,w,h,m){
    if(!initialised||!Number.isFinite(m.scale)||m.scale<=0)return;
    requestDirectionRanking(w,h,m);
    if(enabled('imagery')){queueAerial(w,h,m);if(aerial)paint(ctx,aerial.image,aerial.bbox,w,h,m,opacity('imagery'),true);}
    if(enabled('current-profile')){
      const local=Math.min(w,h)*.82/m.scale<=20000;
      requestLocalPoints(w,h,m);
      if(local&&pointCanvas&&pointBounds)paint(ctx,pointCanvas,pointBounds,w,h,m,opacity('current-profile'),true);
      else if(pointNational)paint(ctx,pointNational,POINT_EXTENT,w,h,m,opacity('current-profile'),true);
    }
    if(enabled('current-regions')&&window.RegionExplorer){
      const selected=window.RegionExplorer.options(currentExtent(w,h,m),m.inspectionWidthKm,regionScaleId);
      if(selected.scales.length&&!regionCutUserSet&&selected.scope!==regionCutAutoScope){
        regionCutAutoScope=selected.scope;
        $('current-cut').max=String(selected.cutMax);
        $('current-cut').value=String(selected.scope==='national'?20:500);
      }
      window.RegionExplorer.update({bbox:currentExtent(w,h,m),width:w,height:h,inspectionWidthKm:m.inspectionWidthKm,scaleId:regionScaleId,cut:Number($('current-cut').value),colourFrame:$('current-region-national-colour').checked?'national':'local',enabled:true});
      window.RegionExplorer.draw(ctx,w,h,m,opacity('current-regions'));
    }
    if(enabled('current-axis')&&window.AxisField){
      window.AxisField.update({bbox:currentExtent(w,h,m),width:w,height:h,axis:Number($('current-axis').value),mode:$('current-axis-mode').value,enabled:true});
      window.AxisField.draw(ctx,w,h,m,opacity('current-axis'));
    }
    if(enabled('current-resemblance')&&window.HomogeneityField){
      window.HomogeneityField.update({bbox:currentExtent(w,h,m),width:w,height:h,enabled:true,...separationSettings()});
      window.HomogeneityField.draw(ctx,w,h,m,opacity('current-resemblance'));
    }
    window.AtlasInspector?.update({bbox:currentExtent(w,h,m),width:w,height:h});
    for(const kind of CURRENT_KINDS)if(!['current-profile','current-regions','current-axis','current-resemblance'].includes(kind)&&enabled(kind)&&currentImages[kind])
      paint(ctx,currentImages[kind],CURRENT_EXTENT,w,h,m,opacity(kind),false);
    if(enabled('regions')&&regionCanvas)paint(ctx,regionCanvas,EXTENT,w,h,m,opacity('regions'),false);
    if(enabled('axis')&&axisImage)paint(ctx,axisImage,EXTENT,w,h,m,opacity('axis'),true);
    window.AtlasInspector?.draw(ctx,w,h,m);
  }
  function query(){
    return {layers:['imagery',...CURRENT_KINDS,'regions','axis','field'].filter(enabled).join(','),
      axis:$('axis')?.value||'1',rf:$('region-family')?.value||'n',rl:$('region-level')?.value||'30',
      rc:$('region-cut')?.value||'20',oi:$('opacity-imagery')?.value||'100',or:$('opacity-regions')?.value||'60',oa:$('opacity-axis')?.value||'60',of:$('opacity-field')?.value||'100',
      m_axis:$('current-axis')?.value||'1',m_mode:$('current-axis-mode')?.value||'observed',m_region:regionScaleId,m_region_colour:$('current-region-national-colour').checked?'national':'local',
      m_cut:$('current-cut')?.value||'20',
      ocp:$('opacity-current-profile')?.value||'60',ocr:$('opacity-current-regions')?.value||'70',
      oca:$('opacity-current-axis')?.value||'75',oce:$('opacity-current-resemblance')?.value||'80',g_radius:String(separationSettings().radiusKm),g_mode:separationSettings().mode};
  }
  function inspectionLayers(){
    const list=[];
    if(enabled('imagery'))list.push({id:'imagery',label:'Aerial imagery',params:{}});
    if(enabled('current-profile'))list.push({id:'current-profile',label:'Visual profiles',params:{}});
    if(enabled('current-regions'))list.push({id:'current-regions',label:'Geographic regions',params:{scaleId:regionScaleId,cut:Number($('current-cut').value),renderId:window.RegionExplorer?.getResult()?.id}});
    if(enabled('current-axis'))list.push({id:'current-axis',label:'Visual directions',params:{axis:Number($('current-axis').value),mode:$('current-axis-mode').value}});
    if(enabled('current-resemblance'))list.push({id:'current-resemblance',label:separationSettings().mode==='uniqueness'?'Uniqueness':'Homogeneity',params:separationSettings()});
    if(enabled('field'))list.push({id:'field',label:'Earlier adaptive field',params:{description:'Colours adapt to the comparison square using the earlier visual profiles.'}});
    if(enabled('regions'))list.push({id:'regions',label:'Earlier regions',params:{description:`${$('region-cut').value} regions; ${$('region-level').selectedOptions[0]?.textContent||''}.`}});
    if(enabled('axis'))list.push({id:'axis',label:'Earlier axis',params:{description:`Earlier direction ${$('axis').value}; its photographs and words are under the earlier-layer controls.`}});
    return list;
  }
  function inspect(request){window.AtlasInspector?.select(request);return true;}
  function resetRegionCut(){
    // Changing the map centre is a new scale choice. Do not carry a previously
    // selected national cut into a city as though it were the city default.
    regionCutUserSet=false;
    regionCutAutoScope='';
    regionScaleId='';
  }
  return {init,draw,query,dataVisible,inspect,resetRegionCut};
})();
