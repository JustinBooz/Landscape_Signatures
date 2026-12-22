/* Present-day recurrence of capture-profile distributions in 500 m areas, shown at photo locations.
 * Native cell-index sidecars preserve capture identity. Fine drawing does not
 * refit this measure or assign an individual-photograph recurrence score.
 */
'use strict';
const BASE='/atlas/homogeneity_field/', AXIS_BASE='/atlas/axis_field/';
const CHUNK=32768, MAX_PIXELS=4_000_000, MAX_SIDE=2400;
const active={render:null,inspect:null};
let manifest=null, cells=null, metrics=null, cellLookup=null, replication=null;
let axisManifest=null, geometry=null, nativeRows=null, pointManifest=null;

class ByteLRU {
  constructor(limit){this.limit=limit;this.bytes=0;this.items=new Map();}
  get(key){const entry=this.items.get(key);if(!entry)return null;this.items.delete(key);this.items.set(key,entry);return entry.value;}
  set(key,value,bytes){
    const previous=this.items.get(key);if(previous){this.bytes-=previous.bytes;this.items.delete(key);}
    if(bytes>this.limit)return value;
    while(this.bytes+bytes>this.limit&&this.items.size){const key=this.items.keys().next().value;this.bytes-=this.items.get(key).bytes;this.items.delete(key);}
    this.items.set(key,{value,bytes});this.bytes+=bytes;return value;
  }
}
const pointCache=new ByteLRU(48*1024*1024);
function current(job){return active[job.lane]===job&&!job.controller.signal.aborted;}
function check(job){if(!current(job))throw new DOMException('Superseded homogeneity request','AbortError');}
async function yieldTurn(job){await new Promise(resolve=>setTimeout(resolve,0));check(job);}
function integer(value,name,min=0){if(!Number.isSafeInteger(value)||value<min)throw Error('Invalid '+name);return value;}
function urlFor(file,hash,base=BASE){const url=new URL(file,new URL(base,self.location.href));if(hash)url.searchParams.set('v',hash.slice(0,16));return url.href;}
async function verifyHash(buffer,expected,job){
  if(!/^[a-f0-9]{64}$/i.test(expected||''))throw Error('Missing homogeneity data checksum');
  const digest=await crypto.subtle.digest('SHA-256',buffer);check(job);
  const actual=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('');
  if(actual!==expected.toLowerCase())throw Error('Homogeneity data checksum mismatch');
}
async function fetchBytes(url,job,noStore=false){
  const response=await fetch(url,{signal:job.controller.signal,...(noStore?{cache:'no-store'}:{})});
  if(response.status!==200)throw Error('Homogeneity data unavailable ('+response.status+'): '+new URL(url).pathname);
  const bytes=await response.arrayBuffer();check(job);return bytes;
}
async function fetchJSON(file,sha,job,base=BASE){
  const raw=await fetchBytes(urlFor(file,sha,base),job,!sha);
  if(sha)await verifyHash(raw,sha,job);
  return JSON.parse(new TextDecoder().decode(raw));
}
async function fetchCompressed(record,job,base=BASE){
  integer(record.raw_bytes,'decoded payload size',1);
  const compressed=await fetchBytes(urlFor(record.file,record.sha256,base),job);
  await verifyHash(compressed,record.sha256,job);
  const bytes=new Uint8Array(compressed);
  if(bytes[0]!==31||bytes[1]!==139)throw Error('Expected a gzip homogeneity payload');
  const raw=await new Response(new Blob([compressed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();check(job);
  if(raw.byteLength!==record.raw_bytes)throw Error('Homogeneity payload size mismatch: '+record.file);
  if(record.uncompressed_sha256||record.raw_sha256)await verifyHash(raw,record.uncompressed_sha256||record.raw_sha256,job);
  return raw;
}
function validBox(bbox){
  if(!Array.isArray(bbox)||bbox.length!==4||!bbox.every(Number.isFinite)||bbox[0]>=bbox[2]||bbox[1]>=bbox[3])throw Error('Invalid homogeneity viewport');
  return bbox;
}
function renderSize(width,height){
  integer(width,'render width',1);integer(height,'render height',1);
  const scale=Math.min(1,MAX_SIDE/width,MAX_SIDE/height,Math.sqrt(MAX_PIXELS/(width*height)));
  return {width:Math.max(1,Math.floor(width*scale)),height:Math.max(1,Math.floor(height*scale)),scale};
}
function setting(request){
  const r=manifest.radii_m.indexOf(request.radius),k=manifest.neighbor_ranks.indexOf(request.rank);
  if(r<0||k<0)throw Error('This distance or match rank has not been measured');
  return r*manifest.neighbor_ranks.length+k;
}
function validateManifest(m){
  if(m.complete!==true||m.schema!=='homogeneity-field-v2'||m.metric_id!=='distribution-kernel-separated-destinations-v1')throw Error('The complete distribution-resemblance field is not available');
  if(m.axes!==2112||m.analysis_spacing_m!==500||m.crs!=='EPSG:2056')throw Error('Homogeneity data belongs to a different instrument');
  integer(m.rows,'area count',1);integer(m.captures,'capture count',1);
  if(JSON.stringify(m.radii_m)!=='[20000,50000,100000,150000]'||JSON.stringify(m.neighbor_ranks)!=='[1,5,20]')throw Error('Unexpected saved recurrence settings');
  if(!Array.isArray(m.source_codes)||m.source_codes.length!==8||m.source_codes.some((v,j)=>v.column!=='source_'+j))throw Error('Invalid source column definitions');
  if(!Array.isArray(m.palette_stops_rgb)||m.palette_stops_rgb.length<2||m.palette_stops_rgb.some(row=>!Array.isArray(row)||row.length!==3||row.some(v=>!Number.isInteger(v)||v<0||v>255)))throw Error('Invalid homogeneity colour palette');
  if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1)throw Error('Homogeneity typed arrays require a little-endian browser');
}
async function init(job){
  if(!manifest){const candidate=await fetchJSON('HOMOGENEITY_FIELD.json',null,job);validateManifest(candidate);check(job);manifest=candidate;}
  if(!cells){
    const record=manifest.cells,n=manifest.rows,expected=['e','n','captures','verified_acquisition_captures',...manifest.source_codes.map(s=>s.column)];
    if(record.dtype!=='<f4'||JSON.stringify(record.shape)!==JSON.stringify([n,12])||JSON.stringify(record.columns)!==JSON.stringify(expected)||record.raw_bytes!==n*48)throw Error('Invalid homogeneity area layout');
    const raw=await fetchCompressed(record,job),values=new Float32Array(raw),lookup=new Map();let captures=0;
    for(let row=0;row<n;row++){
      if(row&&row%CHUNK===0)await yieldTurn(job);
      const offset=row*12,e=values[offset],north=values[offset+1],count=values[offset+2],verified=values[offset+3];
      if(!Number.isFinite(e)||!Number.isFinite(north)||e%500!==250||north%500!==250||!Number.isInteger(count)||count<1||!Number.isInteger(verified)||verified<0||verified>count)throw Error('Invalid saved recurrence area');
      const key=Math.floor(e/500)*10000+Math.floor(north/500);if(lookup.has(key))throw Error('Duplicate recurrence area');lookup.set(key,row);
      let sourceTotal=0;for(let source=0;source<8;source++){const count=values[offset+4+source];if(!Number.isInteger(count)||count<0)throw Error('Invalid source count');sourceTotal+=count;}
      if(sourceTotal!==count)throw Error('Source counts disagree with area support');captures+=count;
    }
    if(captures!==manifest.captures)throw Error('Homogeneity capture total differs');
    check(job);cells=values;cellLookup=lookup;
  }
  if(!metrics){
    const record=manifest.metrics,n=manifest.rows,count=n*12,raw=await fetchCompressed(record,job),arrays={};
    const names=['distance','analogue','cross_distance','homogeneity'];
    if(record.raw_bytes!==count*16)throw Error('Invalid recurrence matrix dimensions');
    for(let j=0;j<names.length;j++){
      const name=names[j],layout=record.layout?.[name],dtype=name==='analogue'?'<u4':'<f4';
      if(layout?.offset!==j*count*4||layout.dtype!==dtype||JSON.stringify(layout.shape)!==JSON.stringify([n,4,3]))throw Error('Invalid recurrence column '+name);
      arrays[name]=name==='analogue'?new Uint32Array(raw,layout.offset,count):new Float32Array(raw,layout.offset,count);
    }
    for(let index=0;index<count;index++){
      if(index&&index%CHUNK===0)await yieldTurn(job);
      if(Number.isFinite(arrays.distance[index])&&(arrays.distance[index]<0||arrays.analogue[index]>=n||!Number.isFinite(arrays.homogeneity[index])||arrays.homogeneity[index]<0||arrays.homogeneity[index]>100))throw Error('Invalid saved recurrence measurement');
      if(!Number.isFinite(arrays.distance[index])&&Number.isFinite(arrays.homogeneity[index]))throw Error('Unsupported distance has a score');
      if(Number.isFinite(arrays.cross_distance[index])&&arrays.cross_distance[index]<0)throw Error('Invalid family comparison');
    }
    check(job);metrics=arrays;
  }
  return manifest;
}
async function initReplication(job){
  if(replication)return;
  const record=manifest.replication,raw=await fetchCompressed(record,job),out={};
  for(const [name,column] of Object.entries(record.layout)){
    if(column.dtype!=='<f4'||column.shape[0]!==manifest.rows)throw Error('Invalid replication column');
    const count=column.shape.reduce((a,b)=>a*b,1);out[name]={values:new Float32Array(raw,column.offset,count),width:count/manifest.rows};
  }
  check(job);replication=out;
}
function replicaInfo(row){
  const out={};for(const [name,col] of Object.entries(replication||{}))out[name]=col.width===1?col.values[row]:Array.from(col.values.subarray(row*col.width,(row+1)*col.width));return out;
}
async function initGeometry(job){
  if(!axisManifest){
    const binding=manifest.axis_field,a=await fetchJSON(binding.url,binding.sha256,job);
    if(a.schema!=='axis-field-50m-v1'||a.complete!==true||a.model!==manifest.model||a.captures!==manifest.captures||a.spacing_m!==50||a.crs!==manifest.crs||a.geometry.sha256!==binding.geometry_sha256||a.point_indices_source_sha256!==binding.point_indices_sha256)throw Error('Photo-location geometry is not bound to this homogeneity field');
    check(job);axisManifest=a;
  }
  if(!geometry){
    const a=axisManifest,n=a.cells,record=a.geometry,buffer=await fetchCompressed(record,job,AXIS_BASE),arrays={};
    if(record.cells!==n||record.raw_bytes!==n*16)throw Error('Invalid photo-location geometry');
    for(const [j,name] of ['cell_ids','capture_counts','mean_e','mean_n'].entries()){
      const column=record.layout[name];
      if(column?.offset!==j*n*4||column.length!==n||column.dtype!==(j<2?'<u4':'<f4'))throw Error('Invalid photo-location column');
      arrays[name]=j<2?new Uint32Array(buffer,column.offset,n):new Float32Array(buffer,column.offset,n);
    }
    await verifyHash(buffer.slice(0,n*4),a.point_indices.cell_order_sha256,job);check(job);geometry=arrays;
  }
  if(!nativeRows){
    const record=manifest.native50m_to_500m,a=axisManifest;
    if(record.dtype!=='<u4'||record.length!==a.cells||record.raw_bytes!==a.cells*4)throw Error('Invalid photo-location area mapping');
    const rows=new Uint32Array(await fetchCompressed(record,job)),counts=new Float64Array(manifest.rows);
    for(let i=0;i<rows.length;i++){
      if(i&&i%CHUNK===0)await yieldTurn(job);
      const row=rows[i],nativeKey=geometry.cell_ids[i],e=a.bounds[0]+(nativeKey%a.width)*50,n=a.bounds[1]+Math.floor(nativeKey/a.width)*50;
      if(row>=manifest.rows||cellLookup.get(Math.floor(e/500)*10000+Math.floor(n/500))!==row||!geometry.capture_counts[i]||!Number.isFinite(geometry.mean_e[i])||!Number.isFinite(geometry.mean_n[i]))throw Error('Photo-location mapping disagrees with native geometry');
      counts[row]+=geometry.capture_counts[i];
    }
    for(let row=0;row<manifest.rows;row++)if(counts[row]!==cells[row*12+2])throw Error('Photo-location mapping changes recurrence capture support');
    check(job);nativeRows=rows;
  }
}
async function initPoints(job){
  if(pointManifest)return pointManifest;
  const binding=manifest.points,a=axisManifest;
  if(binding.sha256!==a.point_indices.source_xy_receipt_sha256)throw Error('Photo coordinates and native indices have different receipts');
  const points=await fetchJSON(binding.url,binding.sha256,job);
  if(points.model!==manifest.model||points.captures!==manifest.captures||!Array.isArray(points.parts))throw Error('Photo coordinates belong to another instrument');
  const sidecars=new Map();let captures=0;
  for(const index of a.point_indices.parts){if(sidecars.has(index.source_xy_file))throw Error('Duplicate photo-index sidecar');sidecars.set(index.source_xy_file,index);}
  const parts=points.parts.map(part=>{
    const index=sidecars.get(part.file);
    if(!index||index.source_xy_sha256!==part.sha256||index.points!==part.points)throw Error('Photo coordinates do not match native capture indices');
    if(!Array.isArray(part.bounds)||part.bounds.length!==4||!part.bounds.every(Number.isFinite))throw Error('Invalid photo part extent');
    integer(part.points,'photo part count',1);captures+=part.points;return {...part,index};
  });
  if(captures!==manifest.captures||parts.length!==sidecars.size)throw Error('Native photo indices are incomplete');
  check(job);pointManifest={...points,parts};return pointManifest;
}
async function pointsForPart(part,job){
  const key=part.file+'|'+part.sha256+'|'+part.index.sha256,cached=pointCache.get(key);if(cached)return cached;
  const [xyBuffer,indexBuffer]=await Promise.all([
    fetchCompressed({file:'/atlas/region_explorer/'+part.file,sha256:part.sha256,raw_bytes:part.points*8},job),
    fetchCompressed({...part.index,file:'point_indices/'+part.index.file,raw_bytes:part.points*4},job,AXIS_BASE),
  ]);
  const xy=new Float32Array(xyBuffer),rows=new Uint32Array(indexBuffer);
  for(let j=0;j<rows.length;j++){
    if(j&&j%CHUNK===0)await yieldTurn(job);
    if(rows[j]>=axisManifest.cells||!Number.isFinite(xy[2*j])||!Number.isFinite(xy[2*j+1]))throw Error('Invalid explicit photo-to-area index');
  }
  check(job);return pointCache.set(key,{xy,rows},xyBuffer.byteLength+indexBuffer.byteLength);
}
function splat(field,e,n,value,weight){
  const {west,south,east,north,width,height,mass,sum}=field;
  if(e<west||e>=east||n<south||n>=north||!Number.isFinite(value)||!(weight>0))return false;
  const px=(e-west)/(east-west)*width-.5,py=(north-n)/(north-south)*height-.5,x=Math.floor(px),y=Math.floor(py),fx=px-x,fy=py-y;
  for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
    const col=x+dx,row=y+dy;if(col<0||row<0||col>=width||row>=height)continue;
    const weightHere=weight*(dx?fx:1-fx)*(dy?fy:1-fy),p=row*width+col;mass[p]+=weightHere;sum[p]+=weightHere*value;
  }
  return true;
}
async function colourField(field,job){
  const rgba=new Uint8ClampedArray(field.mass.length*4),stops=manifest.palette_stops_rgb;let supportedPixels=0;
  for(let p=0;p<field.mass.length;p++){
    if(p&&p%CHUNK===0)await yieldTurn(job);
    const mass=field.mass[p];if(!(mass>0))continue;
    const value=Math.max(0,Math.min(100,field.sum[p]/mass)),position=value/100*(stops.length-1),low=Math.min(stops.length-2,Math.floor(position)),fraction=position-low;
    for(let c=0;c<3;c++)rgba[p*4+c]=Math.round(stops[low][c]*(1-fraction)+stops[low+1][c]*fraction);
    rgba[p*4+3]=Math.round(255*Math.min(1,mass*4));supportedPixels++;
  }
  return {rgba,supportedPixels};
}
async function render(request,job){
  const [west,south,east,north]=validBox(request.bbox),size=renderSize(request.width,request.height);
  await init(job);const selected=setting(request);await initGeometry(job);
  const field={west,south,east,north,width:size.width,height:size.height,mass:new Float64Array(size.width*size.height),sum:new Float64Array(size.width*size.height)};
  const cellPixels=Math.max(50*size.width/(east-west),50*size.height/(north-south)),broad=cellPixels<1,seen=new Uint8Array(manifest.rows);
  let rendered=0,support=0,partsLoaded=0;
  if(broad){
    for(let i=0;i<nativeRows.length;i++){
      if(i&&i%CHUNK===0)await yieldTurn(job);
      const row=nativeRows[i],count=geometry.capture_counts[i];
      if(splat(field,geometry.mean_e[i],geometry.mean_n[i],metrics.homogeneity[row*12+selected],count)){rendered+=count;if(!seen[row]){seen[row]=1;support++;}}
    }
  }else{
    const points=await initPoints(job),parts=points.parts.filter(p=>p.bounds[0]<=east&&p.bounds[2]>=west&&p.bounds[1]<=north&&p.bounds[3]>=south);
    for(let start=0;start<parts.length;start+=4){
      const batch=await Promise.all(parts.slice(start,start+4).map(part=>pointsForPart(part,job)));check(job);partsLoaded+=batch.length;
      for(const {xy,rows} of batch)for(let j=0;j<rows.length;j++){
        if(j&&j%CHUNK===0)await yieldTurn(job);
        const row=nativeRows[rows[j]];
        if(splat(field,xy[j*2],xy[j*2+1],metrics.homogeneity[row*12+selected],1)){rendered++;if(!seen[row]){seen[row]=1;support++;}}
      }
    }
  }
  const {rgba,supportedPixels}=await colourField(field,job);check(job);
  postMessage({id:request.id,type:'render',bbox:request.bbox,width:size.width,height:size.height,pixels:rgba.buffer,
    radius:request.radius,rank:request.rank,model:manifest.model,rendered,available:rendered,support,supported_pixels:supportedPixels,coordinate_parts:partsLoaded,
    render_method:broad?'capture-weighted-native-50m-centroids':'recorded-capture-coordinates',analysis_spacing_m:500,position_group_spacing_m:50,cell_pixels:cellPixels,render_scale:size.scale,
    scalar_aggregation:'capture-weighted mean of inherited national homogeneity indices before colour interpolation',
    antialiasing:'bilinear point splat, at most four adjacent rendering pixels',
    meaning:'Every photograph location inherits its occupied 500 m area’s recurrence score; no individual-photo or 50 m recurrence is inferred.',
  },[rgba.buffer]);
}
function sourceCounts(row){return manifest.source_codes.map((source,i)=>({...source,count:cells[row*12+4+i]}));}
function areaInfo(row){
  const i=row*12,e=cells[i],n=cells[i+1];
  return {row,e,n,bounds:[e-250,n-250,e+250,n+250],captures:cells[i+2],verified_acquisition_captures:cells[i+3],source_counts:sourceCounts(row)};
}
function rangeFor(row){
  const settings=[];
  for(let r=0;r<manifest.radii_m.length;r++)for(let k=0;k<manifest.neighbor_ranks.length;k++){
    const index=row*12+r*manifest.neighbor_ranks.length+k,h=metrics.homogeneity[index];
    if(Number.isFinite(h))settings.push({radius:manifest.radii_m[r],rank:manifest.neighbor_ranks[k],homogeneity:h,uniqueness:100-h,distance:metrics.distance[index]});
  }
  return {min_homogeneity:Math.min(...settings.map(v=>v.homogeneity)),max_homogeneity:Math.max(...settings.map(v=>v.homogeneity)),settings,meaning:'Sensitivity across twelve saved comparison choices, not a confidence interval.'};
}
function quantiles(values){
  values=values.filter(Number.isFinite);if(!values.length)return {min:null,q25:null,median:null,q75:null,max:null};
  values.sort((a,b)=>a-b);
  const get=q=>{const i=(values.length-1)*q,low=Math.floor(i);return values[low]+(values[Math.ceil(i)]-values[low])*(i-low);};
  return {min:get(0),q25:get(.25),median:get(.5),q75:get(.75),max:get(1)};
}
async function inspect(request,job){
  await init(job);const selected=setting(request),base={id:request.id,type:'inspect',scope:request.scope,radius:request.radius,rank:request.rank,model:manifest.model,metric_id:manifest.metric_id,destination_separation_m:manifest.destination_separation_m,analysis_spacing_m:500,source_names:manifest.source_codes.map(source=>source.label)};
  if(request.scope==='area'){
    if(!Number.isFinite(request.e)||!Number.isFinite(request.n))throw Error('Invalid clicked location');
    const west=Math.floor(request.e/500)*500,south=Math.floor(request.n/500)*500,row=cellLookup.get(Math.floor(request.e/500)*10000+Math.floor(request.n/500));
    if(row===undefined){check(job);postMessage({...base,supported:false,no_local_support:true,e:request.e,n:request.n,bounds:[west,south,west+500,south+500]});return;}
    const index=row*12+selected,area=areaInfo(row),distance=metrics.distance[index],cross=metrics.cross_distance[index],h=metrics.homogeneity[index];
    if(!Number.isFinite(h)){postMessage({...base,supported:false,area,reason:'Not enough separated distant destinations for this setting.'});return;}
    const analog=areaInfo(metrics.analogue[index]);await initReplication(job);
    check(job);postMessage({...base,supported:true,area,distance,homogeneity:h,uniqueness:100-h,
      analogue:{...analog,separation_m:Math.hypot(analog.e-area.e,analog.n-area.n),match_rank:request.rank},
      source_sensitivity:{different_dominant_source_distance:cross,distance_difference:cross-distance,distance_ratio:distance>0?cross/distance:null,meaning:'Restricts destinations to a different dominant source family, pooling all Mapillary streams. This is sensitivity evidence, not independent provider validation.'},replication:replicaInfo(row),
      setting_range:rangeFor(row),summary:'Saved recurrence of this occupied 500 m area. All capture locations inside it inherit the same score.',
    });
  }else if(request.scope==='view'){
    const [west,south,east,north]=validBox(request.bbox),hValues=[],distances=[],crossDistances=[],totals=new Float64Array(8);let captures=0,verified=0;
    for(let row=0;row<manifest.rows;row++){
      if(row&&row%CHUNK===0)await yieldTurn(job);
      const offset=row*12,e=cells[offset],n=cells[offset+1];if(e<west||e>=east||n<south||n>=north)continue;
      if(!Number.isFinite(metrics.homogeneity[row*12+selected]))continue;
      hValues.push(metrics.homogeneity[row*12+selected]);distances.push(metrics.distance[row*12+selected]);crossDistances.push(metrics.cross_distance[row*12+selected]);captures+=cells[offset+2];verified+=cells[offset+3];
      for(let i=0;i<8;i++)totals[i]+=cells[offset+4+i];
    }
    if(!hValues.length){check(job);postMessage({...base,bbox:request.bbox,supported:false,reason:'No supported comparisons inside this view for the selected distance and destination count.',profiles:0,captures:0});return;}
    const h=quantiles(hValues),d=quantiles(distances),cross=quantiles(crossDistances);check(job);
    postMessage({...base,bbox:request.bbox,supported:true,profiles:hValues.length,captures,verified_acquisition_captures:verified,
      source_counts:manifest.source_codes.map((source,i)=>({...source,count:totals[i]})),median_homogeneity:h.median,median_uniqueness:100-h.median,median_distance:d.median,
      homogeneity_quantiles:h,distance_quantiles:d,median_different_dominant_source_distance:cross.median,
      summary:'Median of saved area scores, with equal weight per occupied area. This is not a new recurrence calculation for the combined view.',
      footprint:'Areas whose 500 m centres lie inside the visible rectangle; capture totals include all captures in those complete areas, including any beyond the viewport edge.',
    });
  }else throw Error('Unknown homogeneity inspection scope');
}
self.onmessage=event=>{
  const request=event.data||{},lane=request.type==='cancel'?(request.lane||'render'):request.type;
  if(!['render','inspect'].includes(lane))return;
  active[lane]?.controller.abort();const job={lane,controller:new AbortController()};active[lane]=job;
  if(request.type==='cancel')return;
  (lane==='render'?render(request,job):inspect(request,job)).catch(error=>{
    if(current(job)&&error.name!=='AbortError'){postMessage({id:request.id,type:lane,error:String(error.message||error)});job.controller.abort();}
  });
};
