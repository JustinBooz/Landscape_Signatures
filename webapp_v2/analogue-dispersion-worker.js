/* Geographic dispersion of each capture’s closest visual analogues. */
'use strict';
const BASE='/atlas/visual_analogue_dispersion/', CHUNK=32768, active={render:null,inspect:null};
let manifest=null, overview=null;
const cache=new Map();let cacheBytes=0;
const current=job=>active[job.lane]===job&&!job.controller.signal.aborted;
function check(job){if(!current(job))throw new DOMException('Superseded request','AbortError');}
async function yieldTurn(job){await new Promise(resolve=>setTimeout(resolve,0));check(job);}
async function hash(bytes,expected,job){
  const digest=await crypto.subtle.digest('SHA-256',bytes);check(job);
  if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')!==expected)throw Error('Visual analogue score checksum differs');
}
async function init(job){
  if(manifest)return manifest;
  const response=await fetch(BASE+'DISPERSION.json',{signal:job.controller.signal,cache:'no-store'});
  if(!response.ok)throw Error('Visual analogue scores are not available');
  const m=await response.json();check(job);
  if(!m.complete||m.schema!=='visual-analogue-dispersion-field-v1'||m.metric_id!=='visual-analogue-dispersion-v1'||m.axes!==2112||m.crs!=='EPSG:2056')throw Error('Unexpected visual analogue instrument');
  if(!Array.isArray(m.parts)||m.parts.reduce((s,p)=>s+p.points,0)!==m.captures)throw Error('Incomplete national capture scores');
  if(JSON.stringify(m.radii_km)!==JSON.stringify([1,5,20,50,100]))throw Error('Unexpected geographic distance curve');
  if(JSON.stringify(m.display?.colour_percentiles)!==JSON.stringify([2,98]))throw Error('National colour contrast record unavailable');
  for(const r of m.radii_km){const d=m.display.colour_domains?.[r];if(!Array.isArray(d)||d.length!==2||!d.every(Number.isFinite)||d[0]<0||d[1]>1||d[1]<d[0])throw Error('Invalid fixed national colour range');}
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
  const radius=Number(request.radiusKm??20);if(!manifest.radii_km.includes(radius))throw Error('Unsupported geographic separation');
  const mode=request.mode??'homogeneity';if(!['homogeneity','uniqueness'].includes(mode))throw Error('Unsupported display mode');
  const d=manifest.display.colour_domains[radius],domain=mode==='uniqueness'?[1-d[1],1-d[0]]:d;
  return {radius,mode,key:'dispersion_gt_'+radius+'_km',domain};
}
function validBox(b){if(!Array.isArray(b)||b.length!==4||!b.every(Number.isFinite)||b[0]>=b[2]||b[1]>=b[3])throw Error('Invalid visible map');return b;}
const overlaps=(a,b)=>a[0]<=b[2]&&a[2]>=b[0]&&a[1]<=b[3]&&a[3]>=b[1];
const contains=(a,b)=>a[0]<=b[0]&&a[1]<=b[1]&&a[2]>b[2]&&a[3]>b[3];
function splat(field,e,n,index,count,retained){
  const {bbox:b,width:w,height:h,sum,mass,supportSum}=field;
  if(e<b[0]||e>=b[2]||n<b[1]||n>=b[3]||!Number.isFinite(index)||!(count>0))return;
  const px=(e-b[0])/(b[2]-b[0])*w-.5,py=(b[3]-n)/(b[3]-b[1])*h-.5,x=Math.floor(px),y=Math.floor(py),fx=px-x,fy=py-y;
  for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
    const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=w||yy>=h)continue;
    const weight=count*(dx?fx:1-fx)*(dy?fy:1-fy),p=yy*w+xx;
    mass[p]+=weight;sum[p]+=weight*index;supportSum[p]+=weight*Math.max(0,Math.min(1,retained));
  }
}
async function render(request,job){
  await init(job);const chosen=setting(request),bbox=validBox(request.bbox);
  check(job);postMessage({id:request.id,type:'legend',colour_domains:manifest.display.colour_domains,colour_percentiles:manifest.display.colour_percentiles});
  const scale=Math.min(1,2400/request.width,2400/request.height,Math.sqrt(4000000/(request.width*request.height)));
  const width=Math.max(1,Math.floor(request.width*scale)),height=Math.max(1,Math.floor(request.height*scale));
  const field={bbox,width,height,mass:new Float64Array(width*height),sum:new Float64Array(width*height),supportSum:new Float64Array(width*height)};
  const broad=Math.max(50*width/(bbox[2]-bbox[0]),50*height/(bbox[3]-bbox[1]))<1;
  const parts=broad?manifest.overview.parts:manifest.parts.filter(p=>overlaps(p.bounds,bbox));let rendered=0;
  for(let start=0;start<parts.length;start+=4){
    const batch=await Promise.all(parts.slice(start,start+4).map(p=>payload(p,job)));check(job);
    for(const a of batch)for(let j=0;j<a.e.length;j++){
      if(j&&j%CHUNK===0)await yieldTurn(job);
      if(!broad&&!a.supported[j])continue;
      const count=broad?a.count[j]:1;
      if(a.e[j]>=bbox[0]&&a.e[j]<bbox[2]&&a.n[j]>=bbox[1]&&a.n[j]<bbox[3])rendered+=count;
      splat(field,a.e[j],a.n[j],a[chosen.key][j],count,a.support_fraction[j]);
    }
  }
  const rgba=new Uint8ClampedArray(width*height*4),stops=manifest.palette_stops_rgb;
  for(let p=0;p<field.mass.length;p++){
    if(p&&p%CHUNK===0)await yieldTurn(job);if(!(field.mass[p]>0))continue;
    const raw=field.sum[p]/field.mass[p],value=chosen.mode==='uniqueness'?1-raw:raw,position=Math.max(0,Math.min(1,chosen.domain[1]>chosen.domain[0]?(value-chosen.domain[0])/(chosen.domain[1]-chosen.domain[0]):.5))*(stops.length-1),lo=Math.min(stops.length-2,Math.floor(position)),f=position-lo;
    for(let c=0;c<3;c++)rgba[p*4+c]=Math.round(stops[lo][c]*(1-f)+stops[lo+1][c]*f);
    rgba[p*4+3]=Math.round(255*Math.min(1,field.mass[p]*4)*field.supportSum[p]/field.mass[p]);
  }
  check(job);postMessage({id:request.id,type:'render',bbox,width,height,pixels:rgba.buffer,metric_id:manifest.metric_id,rendered,
    radius_km:chosen.radius,mode:chosen.mode,render_method:broad?'subpixel-capture-weighted-index-overview':'individual-capture-analogue-dispersion',
    meaning:'Individual dispersion indices are averaged only where dots share display pixels. Hue uses a fixed national 2nd–98th percentile linear contrast stretch, preserving the raw index; opacity separately follows retained image support.'},[rgba.buffer]);
}
const measureKeys=[...[1,5,20,50,100].map(r=>'dispersion_gt_'+r+'_km'),
  'mean_pair_distance_km','match_gain','mean_match_distance','reference_support_fraction','effective_groups',
  'known_group_fraction','k_sensitivity','support_fraction','intact_fraction'];
function stats(){return {captures:0,supported:0,sums:Object.fromEntries(measureKeys.map(k=>[k,0])),source_counts:Array(8).fill(0),verified:0};}
function addStats(a,b){for(const k of ['captures','supported','verified'])a[k]+=b[k]||0;for(const k of measureKeys)a.sums[k]+=b.sums?.[k]||0;for(let j=0;j<8;j++)a.source_counts[j]+=b.source_counts?.[j]||0;}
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
      for(const k of measureKeys)total.sums[k]+=a[k][j];
      if(a.source_code[j]>=0&&a.source_code[j]<8)total.source_counts[a.source_code[j]]++;total.verified+=a.verified_acquisition[j];
      if(request.scope!=='view'){
        const distance=Math.hypot(a.e[j]-request.e,a.n[j]-request.n);
        if(!nearest||distance<nearest.distance_m)nearest={capture_id:a.capture_id[j],e:a.e[j],n:a.n[j],distance_m:distance,
          score:a[chosen.key][j],closest_id:a.closest_id[j],closest_distance:a.closest_distance[j],n_supported_views:a.n_supported_views[j],
          ...Object.fromEntries(measureKeys.map(k=>[k,a[k][j]]))};
      }
    }
  }
  const mean=k=>total.supported?total.sums[k]/total.supported:null,score=mean(chosen.key);
  check(job);postMessage({id:request.id,type:'inspect',metric_id:manifest.metric_id,scope:request.scope,bounds:box,
    supported:total.supported>0,captures:total.captures,scored_captures:total.supported,missing_captures:total.captures-total.supported,
    radius_km:chosen.radius,mode:chosen.mode,mean_index:score,
    ...Object.fromEntries(measureKeys.map(k=>['mean_'+k,mean(k)])),
    curve:manifest.radii_km.map(r=>({radius_km:r,index:mean('dispersion_gt_'+r+'_km')})),
    homogeneity:score===null?null:100*score,uniqueness:score===null?null:100*(1-score),
    source_counts:total.source_counts,
    source_names:['Google','Mapillary panoramas','Mapillary Swiss panoramas','Apple','Wikimedia Commons','Flickr','Mapillary sequences','Mapillary expansion'],
    verified_acquisition_captures:total.verified,nearest_capture:nearest,
    summary:'Equal-capture mean of individual visual-analogue dispersion indices in the selection.',
    provenance_url:BASE+'DISPERSION.json',reason:total.supported?null:'No supported analogue dispersion score within this selection.'});
}
self.onmessage=event=>{
  const request=event.data||{},lane=request.type==='cancel'?(request.lane||'render'):request.type;
  if(!['render','inspect'].includes(lane))return;
  active[lane]?.controller.abort();const job={lane,controller:new AbortController()};active[lane]=job;
  if(request.type==='cancel')return;
  (lane==='render'?render(request,job):inspect(request,job)).catch(error=>{if(current(job)&&error.name!=='AbortError')postMessage({id:request.id,type:lane,error:String(error.message||error)});});
};
