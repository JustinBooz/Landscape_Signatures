/* Browser adapter for completed current-model geographic region hierarchies. */
'use strict';
window.RegionExplorer=(()=>{
  const version=new URL(document.currentScript.src).searchParams.get('v')||'';
  let base='/atlas/region_explorer/',index=null,worker=null,ready=null,canvas=null;
  let callbacks={},ticket=0,timer=null,wanted='',active=true,lastOptions='';
  const pendingQueries=new Map();
  const pendingInspections=new Map();let inspectionSerial=0;
  function inspectionState(request,status,reason){return {type:'region-inspection',scope:request?.scope==='view'?'view':'area',status,supported:false,reason};}
  function cancelInspection(status='cancelled'){
    for(const item of pendingInspections.values()){clearTimeout(item.timer);item.resolve(inspectionState(item.request,status,'Region inspection '+status+'.'));}
    pendingInspections.clear();worker?.postMessage({type:'cancel-inspection'});
  }
  function status(value){callbacks.onStatus?.(value);}
  function contained(inner,outer){return inner[0]>=outer[0]&&inner[1]>=outer[1]&&inner[2]<=outer[2]&&inner[3]<=outer[3];}
  function options(bbox,inspectionWidthKm,scaleId=''){
    if(!index)return {scope:'national',name:'Switzerland',scales:[],cutMin:2,cutMax:200};
    const x=(bbox[0]+bbox[2])/2,y=(bbox[1]+bbox[3])/2;
    const explicitWidth=Number.isFinite(inspectionWidthKm)&&inspectionWidthKm>0;
    // City presets describe their inspection width, not the extra geography
    // exposed by a widescreen canvas. Each product's core width selects an
    // available fit extent; it does not assert a landscape boundary.
    const cities=index.maps.filter(m=>{
      if(m.scope==='national'||!m.core_bounds)return false;
      const core=m.core_bounds;
      return explicitWidth
        ?inspectionWidthKm<=(core[2]-core[0])/1000+1e-6&&x>=core[0]&&x<=core[2]&&y>=core[1]&&y<=core[3]
        :contained(bbox,core);
    });
    let scope='national';
    if(cities.length){
      cities.sort((a,b)=>{const aa=a.core_bounds,bb=b.core_bounds;return Math.hypot(x-(aa[0]+aa[2])/2,y-(aa[1]+aa[3])/2)-Math.hypot(x-(bb[0]+bb[2])/2,y-(bb[1]+bb[3])/2)||(aa[2]-aa[0])-(bb[2]-bb[0]);});
      scope=cities[0].scope;
    }
    const nationalFamily=scaleId.startsWith('national/adaptive_')?'adaptive':'gaussian';
    const maps=index.maps.filter(m=>m.scope===scope&&(scope!=='national'||m.family===nationalFamily)).sort((a,b)=>a.level-b.level);
    const scales=maps.map(m=>({id:m.id,label:m.scale_label,scale_m:m.scale_m,level:m.level,family:m.family}));
    return {scope,name:maps[0]?.name||'Switzerland',scales,cutMin:maps[0]?.cuts[0]||2,cutMax:maps[0]?.cuts[1]||200};
  }
  async function attach(config={}){
    callbacks=config;base=config.base||base;
    if(!index){const response=await fetch(base+'index.json?v='+version);if(!response.ok)throw Error('Saved regions unavailable');index=await response.json();}
    if(!worker){
      worker=new Worker('/atlas/region-explorer-worker.js?v='+version);
      worker.onmessage=event=>{
        const data=event.data;
        if(data.type==='inspection'){
          const item=pendingInspections.get(data.id);if(!item)return;
          pendingInspections.delete(data.id);clearTimeout(item.timer);
          item.resolve(item.renderId===ticket&&active?data.result:inspectionState(item.request,active?'stale':'disabled','The selected region layer changed.'));return;
        }
        if(data.type==='query'){pendingQueries.get(data.id)?.(data);pendingQueries.delete(data.id);return;}
        if(data.id!==ticket)return;
        if(data.error){wanted='';status('Regions could not load: '+data.error);callbacks.redraw?.();return;}
        canvas=document.createElement('canvas');canvas.width=data.width;canvas.height=data.height;
        canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data.pixels),data.width,data.height),0,0);
        ready=data;status('');callbacks.onResult?.(data);callbacks.redraw?.();
      };
    }
    return index;
  }
  function update(request){
    if(request.enabled===false){setEnabled(false);return;}
    active=true;
    if(!index||!worker)return;
    const opts=options(request.bbox,request.inspectionWidthKm,request.scaleId||'');
    if(!opts.scales.length)return;
    const preferred=opts.scales.find(s=>s.id===request.scaleId);
    const defaultScale=opts.scope==='national'
      ?opts.scales.reduce((best,s)=>Math.abs(s.scale_m-(request.scaleKm||5)*1000)<Math.abs(best.scale_m-(request.scaleKm||5)*1000)?s:best,opts.scales[0])
      :(opts.scales.find(s=>s.level===30)||opts.scales[0]);
    const scale=preferred||defaultScale;
    const meta=index.maps.find(m=>m.id===scale.id);
    const cut=Math.max(meta.cuts[0],Math.min(meta.cuts[1],Math.round(request.cut??(opts.scope==='national'?20:500))));
    const colourFrame=opts.scope==='national'||request.colourFrame==='national'?'national':'local';
    const optionsKey=opts.scope+'/'+meta.id+'/'+cut+'/'+colourFrame;
    if(optionsKey!==lastOptions){lastOptions=optionsKey;callbacks.onOptions?.({...opts,selected:meta,cut,colourFrame});}
    const key=[meta.id,cut,colourFrame,Math.round(request.width),Math.round(request.height),...request.bbox.map(n=>n.toFixed(1))].join('/');
    if(key===wanted)return;wanted=key;cancelInspection('stale');
    clearTimeout(timer);const id=++ticket;
    status('Loading geographic regions…');
    timer=setTimeout(()=>worker.postMessage({...request,id,base,meta,cut,colourFrame}),140);
  }
  function draw(ctx,w,h,map,opacity=1){
    if(!active||!ready||!canvas||opacity<=0)return;
    const b=ready.bbox,left=w/2+(b[0]-map.mx)*map.scale,top=h/2-(b[3]-map.my)*map.scale;
    ctx.save();ctx.globalAlpha=opacity;ctx.imageSmoothingEnabled=true;
    ctx.drawImage(canvas,left,top,(b[2]-b[0])*map.scale,(b[3]-b[1])*map.scale);ctx.restore();
  }
  function setEnabled(value){active=!!value;if(!active){cancelInspection('disabled');clearTimeout(timer);wanted='';++ticket;worker?.postMessage({type:'cancel',id:ticket});status('');}}
  function query(e,n){return new Promise(resolve=>{if(!worker||!ready){resolve(null);return;}const id='q'+Math.random();pendingQueries.set(id,resolve);worker.postMessage({type:'query',id,e,n});});}
  function inspect(request={}){
    cancelInspection();
    if(!active)return Promise.resolve(inspectionState(request,'disabled','The geographic-region layer is off.'));
    if(!worker||!ready||ready.id!==ticket)return Promise.resolve(inspectionState(request,'loading','The selected geographic-region map is still loading.'));
    const id='inspect-'+(++inspectionSerial),renderId=ticket;
    return new Promise(resolve=>{
      const timer=setTimeout(()=>{pendingInspections.delete(id);resolve(inspectionState(request,'error','The region inspection did not finish. Please try again.'));},30000);
      pendingInspections.set(id,{resolve,timer,request,renderId});
      worker.postMessage({...request,type:'inspect',id,renderId});
    });
  }
  return {attach,update,draw,query,inspect,cancelInspection,options,setEnabled,getIndex:()=>index,getResult:()=>ready};
})();
