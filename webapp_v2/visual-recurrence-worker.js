/* Full-profile visual resemblance, measured at original capture locations. */
'use strict';
const BASE='/atlas/visual_recurrence/',CHUNK=32768,MODEL='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475';
const active={render:null,inspect:null},cache=new Map();let manifest=null,cacheBytes=0;
const current=job=>active[job.lane]===job&&!job.controller.signal.aborted;
function check(job){if(!current(job))throw new DOMException('Superseded request','AbortError');}
async function yieldTurn(job){await new Promise(resolve=>setTimeout(resolve,0));check(job);}
async function hash(bytes,expected,job){
  const digest=await crypto.subtle.digest('SHA-256',bytes);check(job);
  if(Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('')!==expected)throw Error('Visual recurrence checksum differs');
}
async function init(job){
  if(manifest)return manifest;
  const response=await fetch(BASE+'RECURRENCE.json',{signal:job.controller.signal,cache:'no-store'});
  if(!response.ok)throw Error('Visual recurrence scores are not available');
  const m=await response.json();check(job);
  if(!m.complete||m.schema!=='visual-tolerance-capture-field-v1'||m.metric_id!=='native-visual-tolerance-recurrence-v1'||m.model!==MODEL||m.axes!==2112||m.crs!=='EPSG:2056')throw Error('Unexpected visual recurrence instrument');
  if(!Array.isArray(m.parts)||m.parts.reduce((s,p)=>s+p.points,0)!==(m.captures??m.point_count))throw Error('Incomplete national capture scores');
  const c=m.curves;
  if(!c||!Array.isArray(c.tau_half_similarity)||!Array.isArray(c.geographic_radii_km)||!c.tau_half_similarity.length||!c.geographic_radii_km.length||!c.tau_half_similarity.every(n=>Number.isFinite(n)&&n>0)||!c.geographic_radii_km.every(n=>Number.isFinite(n)&&n>=0))throw Error('Missing visual comparison scales');
  manifest=m;return m;
}
async function payload(record,job){
  const key=record.sha256,hit=cache.get(key);
  if(hit){cache.delete(key);cache.set(key,hit);return hit.values;}
  const response=await fetch(BASE+record.file+'?v='+key.slice(0,16),{signal:job.controller.signal});
  if(!response.ok)throw Error('Visual recurrence tile unavailable');
  const compressed=await response.arrayBuffer();await hash(compressed,key,job);
  const raw=await new Response(new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();check(job);
  if(raw.byteLength!==record.raw_bytes)throw Error('Score tile length differs');
  await hash(raw,record.raw_sha256,job);
  const values={};
  for(const [name,field] of Object.entries(record.layout)){
    if(field.length!==record.points)throw Error('Score column count differs');
    const Type={'<f8':Float64Array,'<f4':Float32Array,'<u4':Uint32Array,'<i4':Int32Array,'|u1':Uint8Array,'<u1':Uint8Array,'|i1':Int8Array}[field.dtype];
    if(!Type)throw Error('Unknown score column encoding');
    if(!Number.isInteger(field.offset)||field.offset<0||field.offset+field.length*Type.BYTES_PER_ELEMENT>raw.byteLength)throw Error('Invalid score column layout');
    values[name]=new Type(raw,field.offset,field.length);
  }
  while(cacheBytes+raw.byteLength>96*1024*1024&&cache.size){const first=cache.keys().next().value;cacheBytes-=cache.get(first).bytes;cache.delete(first);}
  if(raw.byteLength<=96*1024*1024){cache.set(key,{values,bytes:raw.byteLength});cacheBytes+=raw.byteLength;}
  return values;
}
function selected(request){
  const c=manifest.curves,tau=request.tau_index??c.default_tau_index??4,radius=request.radius_index??c.default_radius_index??1;
  if(!Number.isInteger(tau)||tau<0||tau>=c.tau_half_similarity.length||!Number.isInteger(radius)||radius<0||radius>=c.geographic_radii_km.length)throw Error('Invalid visual comparison scale');
  return {tau_index:tau,radius_index:radius,tau_half_similarity:c.tau_half_similarity[tau],geographic_radius_km:c.geographic_radii_km[radius],
    affinity:'affinity_'+tau+'_'+radius,ess:'ess_'+tau+'_'+radius,se:'se_'+tau+'_'+radius,reference:'reference_count_'+radius,rms:'geographic_rms_'+tau};
}
function validBox(b){if(!Array.isArray(b)||b.length!==4||!b.every(Number.isFinite)||b[0]>=b[2]||b[1]>=b[3])throw Error('Invalid visible map');return b;}
const overlaps=(a,b)=>a[0]<=b[2]&&a[2]>=b[0]&&a[1]<=b[3]&&a[3]>=b[1];
const contains=(a,b)=>a[0]<=b[0]&&a[1]<=b[1]&&a[2]>b[2]&&a[3]>b[3];
const scoreOK=value=>Number.isFinite(value)&&value>=0&&value<=1;
function splat(field,e,n,affinity,count){
  const {bbox:b,width:w,height:h,sum,mass}=field;
  if(e<b[0]||e>=b[2]||n<b[1]||n>=b[3]||!scoreOK(affinity)||!(count>0))return;
  const px=(e-b[0])/(b[2]-b[0])*w-.5,py=(b[3]-n)/(b[3]-b[1])*h-.5,x=Math.floor(px),y=Math.floor(py),fx=px-x,fy=py-y;
  for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
    const xx=x+dx,yy=y+dy;if(xx<0||yy<0||xx>=w||yy>=h)continue;
    const weight=count*(dx?fx:1-fx)*(dy?fy:1-fy),p=yy*w+xx;
    mass[p]+=weight;sum[p]+=weight*affinity;
  }
}
async function render(request,job){
  await init(job);const bbox=validBox(request.bbox),s=selected(request);
  if(!(request.width>0)||!(request.height>0)||!Number.isFinite(request.width+request.height))throw Error('Invalid map dimensions');
  const scale=Math.min(1,2400/request.width,2400/request.height,Math.sqrt(4000000/(request.width*request.height)));
  const width=Math.max(1,Math.floor(request.width*scale)),height=Math.max(1,Math.floor(request.height*scale));
  const field={bbox,width,height,mass:new Float64Array(width*height),sum:new Float64Array(width*height)};
  // New overviews store one comparison setting per payload. The previous
  // all-settings overview remains supported without loading it in new releases.
  const overview=manifest.overview?.by_setting
    ?manifest.overview.by_setting[s.tau_index+'_'+s.radius_index]:manifest.overview;
  const broad=Array.isArray(overview?.parts)&&Math.max(50*width/(bbox[2]-bbox[0]),50*height/(bbox[3]-bbox[1]))<1;
  const parts=(broad?overview.parts:manifest.parts).filter(p=>!p.bounds||overlaps(p.bounds,bbox));let rendered=0;
  for(let start=0;start<parts.length;start+=4){
    const batch=await Promise.all(parts.slice(start,start+4).map(p=>payload(p,job)));check(job);
    for(const a of batch){
      if(!a[s.affinity]||!a.e||!a.n)throw Error('Visual comparison scores missing from tile');
      for(let j=0;j<a.e.length;j++){
        if(j&&j%CHUNK===0)await yieldTurn(job);
        if((!broad&&!a.supported[j])||!scoreOK(a[s.affinity][j]))continue;
        const count=broad?a.count[j]:1;
        if(a.e[j]>=bbox[0]&&a.e[j]<bbox[2]&&a.n[j]>=bbox[1]&&a.n[j]<bbox[3])rendered+=count;
        splat(field,a.e[j],a.n[j],a[s.affinity][j],count);
      }
    }
  }
  // One fixed 0–1 affinity scale, never a national or viewport percentile.
  const rgba=new Uint8ClampedArray(width*height*4),stops=manifest.palette_stops_rgb??[[91,74,135],[147,126,153],[196,177,172],[233,207,141],[250,210,96]];
  if(stops.length<2||!stops.every(row=>row.length===3&&row.every(Number.isFinite)))throw Error('Invalid visual recurrence palette');
  for(let p=0;p<field.mass.length;p++){
    if(p&&p%CHUNK===0)await yieldTurn(job);if(!(field.mass[p]>0))continue;
    const position=Math.max(0,Math.min(1,field.sum[p]/field.mass[p]))*(stops.length-1),lo=Math.min(stops.length-2,Math.floor(position)),f=position-lo;
    for(let c=0;c<3;c++)rgba[p*4+c]=Math.round(stops[lo][c]*(1-f)+stops[lo+1][c]*f);
    rgba[p*4+3]=Math.round(255*Math.min(1,field.mass[p]*4));
  }
  check(job);postMessage({id:request.id,type:'render',bbox,width,height,pixels:rgba.buffer,metric_id:manifest.metric_id,rendered,...s,curves:manifest.curves,
    render_method:broad?'subpixel-capture-weighted-affinity-overview':'individual-capture-affinity',
    meaning:'Mean visual resemblance to distant reference photographs. Points sharing display pixels are averaged; colours use the same raw 0–1 scale everywhere.'},[rgba.buffer]);
}
function stats(){return {captures:0,scored:0,affinity_sum:0,affinity_min:Infinity,affinity_max:-Infinity,ess_sum:0,ess_count:0,se_sum:0,se_count:0,
  reference_sum:0,reference_count:0,reference_min:Infinity,reference_max:-Infinity,rms_sum:0,rms_count:0,source_counts:Array(8).fill(0)};}
function summaryValue(summary,name,s){return summary?.[name]?.[s.tau_index]?.[s.radius_index];}
function canSummarize(summary,s){
  const n=summaryValue(summary,'score_counts',s)??summary?.supported;
  return Number.isFinite(summary?.captures)&&Number.isFinite(n)&&Number.isFinite(summaryValue(summary,'affinity_sum',s))&&
    (n===0||(Number.isFinite(summaryValue(summary,'affinity_min',s))&&Number.isFinite(summaryValue(summary,'affinity_max',s))));
}
function addSummary(total,a,s){
  const n=summaryValue(a,'score_counts',s)??a.supported;total.captures+=a.captures;total.scored+=n;
  total.affinity_sum+=summaryValue(a,'affinity_sum',s);
  if(n){total.affinity_min=Math.min(total.affinity_min,summaryValue(a,'affinity_min',s));total.affinity_max=Math.max(total.affinity_max,summaryValue(a,'affinity_max',s));}
  for(const name of ['ess','se']){const sum=summaryValue(a,name+'_sum',s);if(Number.isFinite(sum)){total[name+'_sum']+=sum;total[name+'_count']+=summaryValue(a,name+'_counts',s)??n;}}
  const rms=a.geographic_rms_sum?.[s.tau_index];if(Number.isFinite(rms)){total.rms_sum+=rms;total.rms_count+=a.geographic_rms_counts?.[s.tau_index]??n;}
  const refs=a.reference_count_sum?.[s.radius_index];if(Number.isFinite(refs)){total.reference_sum+=refs;total.reference_count+=a.reference_count_counts?.[s.radius_index]??n;}
  const low=a.reference_count_min?.[s.radius_index],high=a.reference_count_max?.[s.radius_index];
  if(Number.isFinite(low))total.reference_min=Math.min(total.reference_min,low);if(Number.isFinite(high))total.reference_max=Math.max(total.reference_max,high);
  for(let j=0;j<8;j++)total.source_counts[j]+=a.source_counts?.[j]||0;
}
async function inspect(request,job){
  await init(job);const s=selected(request),box=request.scope==='view'?validBox(request.bbox):[request.e-250,request.n-250,request.e+250,request.n+250];validBox(box);
  const total=stats(),parts=manifest.parts.filter(p=>overlaps(p.bounds,box));let nearest=null;
  for(let start=0;start<parts.length;start+=4){
    const batch=parts.slice(start,start+4),summarized=p=>request.scope==='view'&&contains(box,p.bounds)&&canSummarize(p.summary,s),need=batch.filter(p=>!summarized(p));
    for(const part of batch)if(summarized(part))addSummary(total,part.summary,s);
    const arrays=await Promise.all(need.map(p=>payload(p,job)));check(job);
    for(let partIndex=0;partIndex<arrays.length;partIndex++){
      const a=arrays[partIndex],part=need[partIndex];
      if(!a[s.affinity]||!a.e||!a.n)throw Error('Visual comparison scores missing from tile');
      for(let j=0;j<a.e.length;j++){
        if(j&&j%CHUNK===0)await yieldTurn(job);
        if(a.e[j]<box[0]||a.e[j]>=box[2]||a.n[j]<box[1]||a.n[j]>=box[3])continue;
        total.captures++;const value=a[s.affinity][j];if(!a.supported[j]||!scoreOK(value))continue;total.scored++;
        total.affinity_sum+=value;total.affinity_min=Math.min(total.affinity_min,value);total.affinity_max=Math.max(total.affinity_max,value);
        for(const name of ['ess','se']){const v=a[s[name]]?.[j];if(Number.isFinite(v)){total[name+'_sum']+=v;total[name+'_count']++;}}
        const rms=a[s.rms]?.[j];if(Number.isFinite(rms)){total.rms_sum+=rms;total.rms_count++;}
        const refs=a[s.reference]?.[j];if(Number.isFinite(refs)){total.reference_sum+=refs;total.reference_count++;total.reference_min=Math.min(total.reference_min,refs);total.reference_max=Math.max(total.reference_max,refs);}
        if(a.source_code[j]>=0&&a.source_code[j]<8)total.source_counts[a.source_code[j]]++;
        if(request.scope!=='view'){
          const distance=Math.hypot(a.e[j]-request.e,a.n[j]-request.n);
          if(!nearest||distance<nearest.distance_m)nearest={capture_id:a.capture_id[j],e:a.e[j],n:a.n[j],source_code:a.source_code[j],group_id:a.group_id?.[j]??null,
            distance_m:distance,affinity:value,ess:a[s.ess]?.[j]??null,se:a[s.se]?.[j]??null,reference_count:refs??null,geographic_rms_km:rms??null,
            tau_index:s.tau_index,radius_index:s.radius_index,part_file:part.file,row_index:j};
        }
      }
    }
  }
  const mean=total.scored?total.affinity_sum/total.scored:null,meanRms=total.rms_count?total.rms_sum/total.rms_count:null;
  check(job);postMessage({id:request.id,type:'inspect',metric_id:manifest.metric_id,scope:request.scope,bounds:box,...s,curves:manifest.curves,
    supported:total.scored>0,captures:total.captures,scored_captures:total.scored,missing_captures:total.captures-total.scored,
    mean_affinity:mean,score_min:total.scored?total.affinity_min:null,score_max:total.scored?total.affinity_max:null,
    mean_geographic_rms:meanRms,mean_geographic_rms_km:meanRms,mean_ess:total.ess_count?total.ess_sum/total.ess_count:null,
    mean_se:total.se_count?total.se_sum/total.se_count:null,mean_reference_count:total.reference_count?total.reference_sum/total.reference_count:null,
    min_reference_count:Number.isFinite(total.reference_min)?total.reference_min:null,max_reference_count:Number.isFinite(total.reference_max)?total.reference_max:null,
    source_counts:total.source_counts,source_names:['Google','Mapillary panoramas','Mapillary Swiss panoramas','Apple','Wikimedia Commons','Flickr','Mapillary sequences','Mapillary expansion'],
    nearest_capture:nearest,summary:'Equal-capture averages of the selected visual recurrence scores inside this footprint. This is a summary of individual photographs, not an area model.',
    score_meaning:'Average visual affinity to geographically distant reference captures, on the original 0–1 similarity scale. Not a percentage of identical or unique landscape.',
    provenance_url:BASE+'RECURRENCE.json',reason:total.scored?null:'No supported visual recurrence score within this footprint.'});
}
self.onmessage=event=>{
  const request=event.data||{},lane=request.type==='cancel'?(request.lane||'render'):request.type;
  if(!['render','inspect'].includes(lane))return;
  active[lane]?.controller.abort();const job={lane,controller:new AbortController()};active[lane]=job;
  if(request.type==='cancel')return;
  (lane==='render'?render(request,job):inspect(request,job)).catch(error=>{if(current(job)&&error.name!=='AbortError')postMessage({id:request.id,type:lane,error:String(error.message||error)});});
};
