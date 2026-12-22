/* Conditional geographic separation of each recorded capture. */
'use strict';
const BASE='/atlas/geographic_separation/', CHUNK=32768, active={render:null,inspect:null};
let manifest=null, overview=null;
const cache=new Map();let cacheBytes=0;
const current=job=>active[job.lane]===job&&!job.controller.signal.aborted;
function check(job){if(!current(job))throw new DOMException('Superseded request','AbortError');}
async function yieldTurn(job){await new Promise(resolve=>setTimeout(resolve,0));check(job);}
async function hash(bytes,expected,job){
  const digest=await crypto.subtle.digest('SHA-256',bytes);check(job);
  if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')!==expected)throw Error('Conditional geographic score checksum differs');
}
async function init(job){
  if(manifest)return manifest;
  const response=await fetch(BASE+'SEPARATION.json',{signal:job.controller.signal,cache:'no-store'});
  if(!response.ok)throw Error('Conditional geographic scores are not available');
  const m=await response.json();check(job);
  if(!m.complete||m.schema!=='geographic-separation-field-v1'||m.metric_id!=='swiss-conditional-geographic-separation-v1'||m.axes!==2112||m.crs!=='EPSG:2056')throw Error('Unexpected conditional geographic instrument');
  if(!Array.isArray(m.parts)||m.parts.reduce((s,p)=>s+p.points,0)!==m.captures||!(m.domain_area_km2>0))throw Error('Incomplete national capture scores');
  if(JSON.stringify(m.radii_km)!==JSON.stringify([1,5,20,50,100]))throw Error('Unexpected geographic distance curve');
  manifest=m;return m;
}
async function payload(record,job){
  const key=record.sha256,hit=cache.get(key);
  if(hit){cache.delete(key);cache.set(key,hit);return hit.values;}
  const response=await fetch(BASE+record.file+'?v='+key.slice(0,16),{signal:job.controller.signal});
  if(!response.ok)throw Error('Capture score tile unavailable');
  const compressed=await response.arrayBuffer();await hash(compressed,key,job);
  const raw=await new Response(new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();check(job);
  if(raw.byteLength!==record.raw_bytes)throw Error('Score tile length differs');
  await hash(raw,record.raw_sha256,job);
  const values={};
  for(const [name,field] of Object.entries(record.layout)){
    if(field.length!==record.points)throw Error('Score column count differs');
    const Type={'<f8':Float64Array,'<f4':Float32Array,'<u4':Uint32Array,'<i4':Int32Array}[field.dtype];
    if(!Type)throw Error('Unknown score column encoding');
    values[name]=new Type(raw,field.offset,field.length);
  }
  while(cacheBytes+raw.byteLength>96*1024*1024&&cache.size){const first=cache.keys().next().value;cacheBytes-=cache.get(first).bytes;cache.delete(first);}
  if(raw.byteLength<=96*1024*1024){cache.set(key,{values,bytes:raw.byteLength});cacheBytes+=raw.byteLength;}
  return values;
}
function setting(request){
  const radius=Number(request.radiusKm??50);if(!manifest.radii_km.includes(radius))throw Error('Unsupported geographic separation');
  const mode=request.mode??'homogeneity';if(!['homogeneity','uniqueness'].includes(mode))throw Error('Unsupported display mode');
  return {radius,mode,key:'p_gt_'+radius+'_km'};
}
function validBox(b){if(!Array.isArray(b)||b.length!==4||!b.every(Number.isFinite)||b[0]>=b[2]||b[1]>=b[3])throw Error('Invalid visible map');return b;}
const overlaps=(a,b)=>a[0]<=b[2]&&a[2]>=b[0]&&a[1]<=b[3]&&a[3]>=b[1];
const contains=(a,b)=>a[0]<=b[0]&&a[1]<=b[1]&&a[2]>b[2]&&a[3]>b[3];
function splat(field,e,n,entropy,count){
  const {bbox:b,width:w,height:h,sum,mass}=field;
  if(e<b[0]||e>=b[2]||n<b[1]||n>=b[3]||!Number.isFinite(entropy)||!(count>0))return;
  const px=(e-b[0])/(b[2]-b[0])*w-.5,py=(b[3]-n)/(b[3]-b[1])*h-.5,x=Math.floor(px),y=Math.floor(py),fx=px-x,fy=py-y;
  for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
    const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=w||yy>=h)continue;
    const weight=count*(dx?fx:1-fx)*(dy?fy:1-fy),p=yy*w+xx;
    mass[p]+=weight;sum[p]+=weight*entropy;
  }
}
async function render(request,job){
  await init(job);const chosen=setting(request),bbox=validBox(request.bbox);
  const scale=Math.min(1,2400/request.width,2400/request.height,Math.sqrt(4000000/(request.width*request.height)));
  const width=Math.max(1,Math.floor(request.width*scale)),height=Math.max(1,Math.floor(request.height*scale));
  const field={bbox,width,height,mass:new Float64Array(width*height),sum:new Float64Array(width*height)};
  const broad=Math.max(50*width/(bbox[2]-bbox[0]),50*height/(bbox[3]-bbox[1]))<1;
  const parts=broad?manifest.overview.parts:manifest.parts.filter(p=>overlaps(p.bounds,bbox));let rendered=0;
  for(let start=0;start<parts.length;start+=4){
    const batch=await Promise.all(parts.slice(start,start+4).map(p=>payload(p,job)));check(job);
    for(const a of batch)for(let j=0;j<a.e.length;j++){
      if(j&&j%CHUNK===0)await yieldTurn(job);
      if(!broad&&!a.supported[j])continue;
      const count=broad?a.count[j]:1;
      if(a.e[j]>=bbox[0]&&a.e[j]<bbox[2]&&a.n[j]>=bbox[1]&&a.n[j]<bbox[3])rendered+=count;
      splat(field,a.e[j],a.n[j],a[chosen.key][j],count);
    }
  }
  const rgba=new Uint8ClampedArray(width*height*4),stops=manifest.palette_stops_rgb;
  for(let p=0;p<field.mass.length;p++){
    if(p&&p%CHUNK===0)await yieldTurn(job);if(!(field.mass[p]>0))continue;
    const raw=field.sum[p]/field.mass[p],value=chosen.mode==='uniqueness'?1-raw:raw,position=Math.max(0,Math.min(1,value))*(stops.length-1),lo=Math.min(stops.length-2,Math.floor(position)),f=position-lo;
    for(let c=0;c<3;c++)rgba[p*4+c]=Math.round(stops[lo][c]*(1-f)+stops[lo+1][c]*f);
    rgba[p*4+3]=Math.round(255*Math.min(1,field.mass[p]*4));
  }
  check(job);postMessage({id:request.id,type:'render',bbox,width,height,pixels:rgba.buffer,metric_id:manifest.metric_id,rendered,
    radius_km:chosen.radius,mode:chosen.mode,render_method:broad?'subpixel-capture-weighted-probability-overview':'individual-capture-probability',
    meaning:'Individual separation probability is averaged only where dots share display pixels; colour uses its raw fixed 0–1 scale.'},[rgba.buffer]);
}
const measureKeys=[...[1,5,20,50,100].flatMap(r=>['p_gt_'+r+'_km','p_gt_'+r+'_km_se']),
  'mean_pair_distance_km','mean_pair_distance_se_km','pair_inside_probability','pair_inside_probability_se','probability_resolution'];
const endpointKeys=[1,5,20,50,100].map(r=>'p_gt_'+r+'_km_endpoint_unresolved');
function stats(){return {captures:0,supported:0,low_precision:0,sums:Object.fromEntries(measureKeys.map(k=>[k,0])),endpoint_counts:Object.fromEntries(endpointKeys.map(k=>[k,0])),source_counts:Array(8).fill(0),verified:0};}
function addStats(a,b){for(const k of ['captures','supported','low_precision','verified'])a[k]+=b[k]||0;for(const k of measureKeys)a.sums[k]+=b.sums?.[k]||0;for(const k of endpointKeys)a.endpoint_counts[k]+=b.endpoint_counts?.[k]||0;for(let j=0;j<8;j++)a.source_counts[j]+=b.source_counts?.[j]||0;}
async function inspect(request,job){
  await init(job);const chosen=setting(request),box=request.scope==='view'?validBox(request.bbox):[request.e-250,request.n-250,request.e+250,request.n+250];validBox(box);
  const total=stats(),parts=manifest.parts.filter(p=>overlaps(p.bounds,box));let nearest=null;
  for(let start=0;start<parts.length;start+=4){
    const batch=parts.slice(start,start+4),summarized=p=>request.scope==='view'&&contains(box,p.bounds),need=batch.filter(p=>!summarized(p));
    for(const part of batch)if(summarized(part))addStats(total,part.summary);
    const arrays=await Promise.all(need.map(p=>payload(p,job)));check(job);
    for(const a of arrays)for(let j=0;j<a.e.length;j++){
      if(j&&j%CHUNK===0)await yieldTurn(job);
      if(a.e[j]<box[0]||a.e[j]>=box[2]||a.n[j]<box[1]||a.n[j]>=box[3])continue;
      total.captures++;if(!a.supported[j])continue;total.supported++;
      total.low_precision+=a.numerical_low_precision?.[j]||0;
      for(const k of measureKeys)total.sums[k]+=a[k][j];
      for(const k of endpointKeys)total.endpoint_counts[k]+=a[k][j];
      if(a.source_code[j]>=0&&a.source_code[j]<8)total.source_counts[a.source_code[j]]++;total.verified+=a.verified_acquisition[j];
      if(request.scope!=='view'){
        const distance=Math.hypot(a.e[j]-request.e,a.n[j]-request.n);
        if(!nearest||distance<nearest.distance_m)nearest={capture_id:a.capture_id[j],e:a.e[j],n:a.n[j],distance_m:distance,
          probability:a[chosen.key][j],probability_se:a[chosen.key+'_se'][j],mean_pair_distance_km:a.mean_pair_distance_km[j],
          numerical_low_precision:!!a.numerical_low_precision?.[j],
          endpoint_unresolved:!!a[chosen.key+'_endpoint_unresolved'][j],probability_resolution:a.probability_resolution[j],
          curve:manifest.radii_km.map(r=>({radius_km:r,probability:a['p_gt_'+r+'_km'][j],se:a['p_gt_'+r+'_km_se'][j],endpoint_unresolved:!!a['p_gt_'+r+'_km_endpoint_unresolved'][j]}))};
      }
    }
  }
  const mean=k=>total.supported?total.sums[k]/total.supported:null,probability=mean(chosen.key);
  check(job);postMessage({id:request.id,type:'inspect',metric_id:manifest.metric_id,scope:request.scope,bounds:box,
    supported:total.supported>0,captures:total.captures,scored_captures:total.supported,missing_captures:total.captures-total.supported,
    low_precision_captures:total.low_precision,radius_km:chosen.radius,mode:chosen.mode,
    mean_probability:probability,mean_probability_se:mean(chosen.key+'_se'),
    endpoint_unresolved_captures:total.endpoint_counts[chosen.key+'_endpoint_unresolved'],mean_probability_resolution:mean('probability_resolution'),
    mean_pair_distance_km:mean('mean_pair_distance_km'),mean_pair_distance_se_km:mean('mean_pair_distance_se_km'),
    curve:manifest.radii_km.map(r=>({radius_km:r,probability:mean('p_gt_'+r+'_km'),se:mean('p_gt_'+r+'_km_se'),endpoint_unresolved_captures:total.endpoint_counts['p_gt_'+r+'_km_endpoint_unresolved']})),
    homogeneity:probability===null?null:100*probability,uniqueness:probability===null?null:100*(1-probability),
    source_counts:total.source_counts,
    source_names:['Google','Mapillary panoramas','Mapillary Swiss panoramas','Apple','Wikimedia Commons','Flickr','Mapillary sequences','Mapillary expansion'],
    verified_acquisition_captures:total.verified,nearest_capture:nearest,domain_area_km2:manifest.domain_area_km2,
    summary:'Equal-capture mean of individual conditional geographic-separation statistics within the selection; no combined area posterior.',
    uncertainty:'Mean individual numerical integration SE, not a confidence interval for this area or model validity.',
    provenance_url:BASE+'SEPARATION.json',reason:total.supported?null:'No finite conditional-geography separation score within this selection.'});
}
self.onmessage=event=>{
  const request=event.data||{},lane=request.type==='cancel'?(request.lane||'render'):request.type;
  if(!['render','inspect'].includes(lane))return;
  active[lane]?.controller.abort();const job={lane,controller:new AbortController()};active[lane]=job;
  if(request.type==='cancel')return;
  (lane==='render'?render(request,job):inspect(request,job)).catch(error=>{if(current(job)&&error.name!=='AbortError')postMessage({id:request.id,type:lane,error:String(error.message||error)});});
};
