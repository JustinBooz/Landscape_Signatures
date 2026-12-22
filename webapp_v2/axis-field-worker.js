/* Actual frozen-axis values, averaged as scalars before display colouring.
 * Capture indices are exported from original coordinate identities. Never infer
 * those indices by flooring the rounded float32 display coordinates.
 */
'use strict';
const DEFAULT_BASE='/atlas/axis_field/';
const MAX_PIXELS=4_000_000, MAX_SIDE=2400, CHUNK=32768;
let generation=0, active=null, manifest=null, geometry=null, pointManifest=null;
let inspection=null;
let dataBase=DEFAULT_BASE;

class ByteLRU {
  constructor(limit){this.limit=limit;this.bytes=0;this.items=new Map();}
  get(key){const entry=this.items.get(key);if(!entry)return null;this.items.delete(key);this.items.set(key,entry);return entry.value;}
  set(key,value,bytes){
    const previous=this.items.get(key);if(previous){this.bytes-=previous.bytes;this.items.delete(key);}
    if(bytes>this.limit)return value;
    while(this.bytes+bytes>this.limit&&this.items.size){const old=this.items.keys().next().value;this.bytes-=this.items.get(old).bytes;this.items.delete(old);}
    this.items.set(key,{value,bytes});this.bytes+=bytes;return value;
  }
}
const vectorCache=new ByteLRU(24*1024*1024);
const pointCache=new ByteLRU(48*1024*1024);
const containerCache=new ByteLRU(24*1024*1024);
const HALF=new Float32Array(65536);
for(let bits=0;bits<65536;bits++){
  const sign=bits&32768?-1:1,exponent=bits>>>10&31,mantissa=bits&1023;
  HALF[bits]=sign*(exponent===0?mantissa*2**-24:exponent===31?(mantissa?NaN:Infinity):(1024+mantissa)*2**(exponent-25));
}
// The manifest supplies the exact frozen 256-entry coolwarm byte palette.
let colourPalette=null;

function current(job){return (active===job||inspection===job)&&!job.controller.signal.aborted;}
function check(job){if(!current(job))throw new DOMException('Superseded axis request','AbortError');}
async function yieldTurn(job){await new Promise(resolve=>setTimeout(resolve,0));check(job);}
function urlFor(file,hash){
  const url=new URL(file,new URL(dataBase,self.location.href));
  if(hash)url.searchParams.set('v',hash.slice(0,16));
  return url.href;
}
function integer(value,name,min=0){if(!Number.isSafeInteger(value)||value<min)throw Error('Invalid '+name);return value;}
async function verifyHash(buffer,expected,job){
  if(!/^[a-f0-9]{64}$/i.test(expected||''))throw Error('Missing axis data checksum');
  const digest=await crypto.subtle.digest('SHA-256',buffer);check(job);
  const actual=Array.from(new Uint8Array(digest),v=>v.toString(16).padStart(2,'0')).join('');
  if(actual!==expected.toLowerCase())throw Error('Axis data checksum mismatch');
}
async function fetchJSON(url,job){
  const response=await fetch(url,{signal:job.controller.signal,cache:'no-store'});
  if(!response.ok)throw Error('Axis data index unavailable ('+response.status+')');
  const result=await response.json();check(job);return result;
}
async function inflate(buffer,expectedBytes,job){
  check(job);
  const bytes=new Uint8Array(buffer);
  if(bytes[0]!==31||bytes[1]!==139)throw Error('Expected an independent gzip frame');
  const result=await new Response(new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  check(job);
  if(result.byteLength!==expectedBytes)throw Error('Axis payload size mismatch');
  return result;
}
async function fetchCompressed(file,sha,expectedBytes,job){
  const response=await fetch(urlFor(file,sha),{signal:job.controller.signal});
  if(response.status!==200)throw Error('Axis payload unavailable ('+response.status+')');
  const bytes=await response.arrayBuffer();check(job);
  await verifyHash(bytes,sha,job);
  return inflate(bytes,expectedBytes,job);
}
async function fetchFrame(file,offset,length,totalBytes,sha,job,containerSha){
  integer(offset,'axis frame offset');integer(length,'axis frame length',1);integer(totalBytes,'axis container length',1);
  if(offset+length>totalBytes)throw Error('Axis frame exceeds its container');
  const url=urlFor(file,containerSha),key=url+'|'+totalBytes;
  const cached=containerCache.get(key);
  let frame;
  if(cached){frame=cached.slice(offset,offset+length);}
  else{
    const end=offset+length-1;
    const response=await fetch(url,{headers:{Range:`bytes=${offset}-${end}`},signal:job.controller.signal});
    if(response.status===206){
      const match=/^bytes (\d+)-(\d+)\/(\d+)$/i.exec(response.headers.get('Content-Range')||'');
      if(!match||Number(match[1])!==offset||Number(match[2])!==end||Number(match[3])!==totalBytes)
        throw Error('Server returned a different axis byte range');
      frame=await response.arrayBuffer();check(job);
      if(frame.byteLength!==length)throw Error('Truncated axis byte range');
    }else if(response.status===200){
      // A server may ignore Range. Only slice a verified-size complete container;
      // a 200 response is never mistaken for the requested gzip member itself.
      const full=await response.arrayBuffer();check(job);
      if(full.byteLength!==totalBytes)throw Error('Server ignored Range without returning the complete axis container');
      frame=full.slice(offset,offset+length);
      await verifyHash(frame,sha,job);
      containerCache.set(key,full,full.byteLength);
      return frame;
    }else throw Error('Axis byte range unavailable ('+response.status+')');
  }
  await verifyHash(frame,sha,job);return frame;
}

function renderSize(width,height){
  integer(width,'render width',1);integer(height,'render height',1);
  const scale=Math.min(1,MAX_SIDE/width,MAX_SIDE/height,Math.sqrt(MAX_PIXELS/(width*height)));
  return {width:Math.max(1,Math.floor(width*scale)),height:Math.max(1,Math.floor(height*scale)),scale};
}
function validRequest(request){
  if(!Array.isArray(request.bbox)||request.bbox.length!==4||!request.bbox.every(Number.isFinite)
     ||request.bbox[0]>=request.bbox[2]||request.bbox[1]>=request.bbox[3])throw Error('Invalid axis viewport');
  integer(request.axis,'axis number',1);
  if(!['observed','predicted'].includes(request.mode))throw Error('Unknown axis map mode');
  return renderSize(request.width,request.height);
}
function splat(field,e,n,value,weight){
  const {west,south,east,north,width,height,mass,sum}=field;
  if(e<west||e>=east||n<south||n>=north||!Number.isFinite(value)||!(weight>0))return false;
  const px=(e-west)/(east-west)*width-.5,py=(north-n)/(north-south)*height-.5;
  const x=Math.floor(px),y=Math.floor(py),fx=px-x,fy=py-y;
  // At most four rendering pixels. No geographic blur, filling or interpolation
  // into empty cells; the shared mass normalizes scalar values before colouring.
  for(let dy=0;dy<2;dy++)for(let dx=0;dx<2;dx++){
    const col=x+dx,row=y+dy;if(col<0||row<0||col>=width||row>=height)continue;
    const m=weight*(dx?fx:1-fx)*(dy?fy:1-fy),p=row*width+col;
    mass[p]+=m;sum[p]+=m*value;
  }
  return true;
}
async function colourField(field,limit,job){
  if(!(limit>0)||!Number.isFinite(limit)||colourPalette?.length!==768)throw Error('Invalid frozen axis colour scale');
  const rgba=new Uint8ClampedArray(field.mass.length*4);let supportedPixels=0;
  for(let p=0;p<field.mass.length;p++){
    if(p&&p%CHUNK===0)await yieldTurn(job);
    const mass=field.mass[p];if(!(mass>0))continue;
    const value=field.sum[p]/mass;
    const index=Math.min(255,Math.max(0,Math.floor((value/limit+1)*128))),position=p*4;
    rgba[position]=colourPalette[index*3];rgba[position+1]=colourPalette[index*3+1];rgba[position+2]=colourPalette[index*3+2];
    rgba[position+3]=Math.round(255*Math.min(1,mass*4));supportedPixels++;
  }
  return {rgba,supportedPixels};
}

function validateManifest(m){
  if(m.schema!=='axis-field-50m-v1'||m.complete!==true||m.schema_only)
    throw Error('The complete 50 m axis display has not been published yet');
  if(m.crs!=='EPSG:2056'||m.score_dtype!=='<f2'||m.axis_count!==2112||m.spacing_m!==50)
    throw Error('Axis display belongs to an unsupported instrument');
  integer(m.cells,'occupied-cell count',1);integer(m.captures,'capture count',1);
  integer(m.width,'cell-grid width',1);integer(m.height,'cell-grid height',1);
  if(!Array.isArray(m.bounds)||m.bounds.length!==4||!m.bounds.every(Number.isFinite)
     ||m.bounds[2]-m.bounds[0]!==m.width*m.spacing_m||m.bounds[3]-m.bounds[1]!==m.height*m.spacing_m)
    throw Error('Invalid axis field geography');
  if(!Array.isArray(m.limits)||m.limits.length!==m.axis_count||!m.limits.every(v=>Number.isFinite(v)&&v>0))
    throw Error('Missing fixed axis colour limits');
  if(!Array.isArray(m.palette)||m.palette.length!==256||!m.palette.every(row=>Array.isArray(row)&&row.length===3&&row.every(v=>Number.isInteger(v)&&v>=0&&v<=255)))
    throw Error('Invalid frozen coolwarm palette');
  const indices=m.point_indices;
  if(indices?.schema!=='axis-display-native-point-cell-indices-v1'||indices.complete!==true
     ||indices.model!==m.model||indices.cells!==m.cells||indices.captures!==m.captures)
    throw Error('Capture-to-cell indices do not match the axis instrument');
  const grid=indices.geometry;
  if(grid?.crs!==m.crs||grid.cell_m!==m.spacing_m||grid.width!==m.width||grid.height!==m.height
     ||JSON.stringify(grid.bounds)!==JSON.stringify(m.bounds))throw Error('Capture indices use different geography');
  const frames={};
  for(const mode of ['observed','predicted']){
    const columns=new Array(m.axis_count);
    if(!Array.isArray(m[mode]))throw Error('Missing '+mode+' axis columns');
    for(const container of m[mode]){
      integer(container.bytes,'axis container size',1);
      if(container.bytes>24*1024*1024)throw Error('Axis container exceeds the published size bound');
      if(!Array.isArray(container.frames)||container.frames.length<1||container.frames.length>8)throw Error('Invalid axis container frames');
      let nextOffset=0;
      for(const frame of container.frames){
        integer(frame.axis,'stored axis number',1);
        if(frame.axis>m.axis_count||frame.axis_zero_based!==frame.axis-1||columns[frame.axis-1])throw Error('Duplicate or invalid axis identity');
        integer(frame.bytes,'compressed axis length',1);
        if(frame.offset!==nextOffset||frame.raw_bytes!==m.cells*2||frame.valid_cells!==m.cells||frame.missing_cells!==0)
          throw Error('Invalid complete axis frame');
        nextOffset+=frame.bytes;columns[frame.axis-1]={container,frame};
      }
      if(nextOffset!==container.bytes)throw Error('Axis container size differs from its frames');
    }
    if(columns.filter(Boolean).length!==m.axis_count)throw Error('The '+mode+' axis campaign is incomplete');
    frames[mode]=columns;
  }
  return frames;
}
let frameIndex=null;
async function init(job){
  if(!manifest){
    const candidate=await fetchJSON(urlFor('AXIS_FIELD.json'),job),frames=validateManifest(candidate);
    check(job);manifest=candidate;frameIndex=frames;colourPalette=new Uint8Array(candidate.palette.flat());
  }
  if(!geometry){
    const record=manifest.geometry,n=manifest.cells;
    if(record?.cells!==n||record.raw_bytes!==16*n)throw Error('Axis geometry dimensions disagree');
    if(new Uint8Array(new Uint16Array([1]).buffer)[0]!==1)throw Error('Axis typed arrays require a little-endian browser');
    const buffer=await fetchCompressed(record.file,record.sha256,record.raw_bytes,job);
    const arrays={},names=['cell_ids','capture_counts','mean_e','mean_n'];
    for(let j=0;j<names.length;j++){
      const name=names[j],layout=record.layout[name],dtype=j<2?'<u4':'<f4';
      if(layout?.offset!==j*n*4||layout.length!==n||layout.dtype!==dtype)throw Error('Invalid axis geometry column '+name);
      arrays[name]=j<2?new Uint32Array(buffer,layout.offset,n):new Float32Array(buffer,layout.offset,n);
    }
    await verifyHash(buffer.slice(0,n*4),manifest.point_indices.cell_order_sha256,job);
    let captures=0,previous=-1;
    for(let row=0;row<n;row++){
      if(row&&row%CHUNK===0)await yieldTurn(job);
      const key=arrays.cell_ids[row],count=arrays.capture_counts[row];
      if(key<=previous||key>=manifest.width*manifest.height||!count||!Number.isFinite(arrays.mean_e[row])||!Number.isFinite(arrays.mean_n[row]))
        throw Error('Invalid occupied axis cell');
      previous=key;captures+=count;
    }
    if(captures!==manifest.captures)throw Error('Axis geometry capture counts disagree');
    check(job);geometry=arrays;
  }
  return manifest;
}
async function vector(axis,mode,job){
  if(axis>manifest.axis_count)throw Error('Axis number exceeds the released instrument');
  const key=mode+'/'+axis,cached=vectorCache.get(key);if(cached)return cached;
  const {container,frame}=frameIndex[mode][axis-1];
  const compressed=await fetchFrame(container.file,frame.offset,frame.bytes,container.bytes,frame.sha256,job,container.sha256);
  const buffer=await inflate(compressed,frame.raw_bytes,job);
  await verifyHash(buffer,frame.decoded_sha256,job);
  const result={values:new Uint16Array(buffer),frame};check(job);
  return vectorCache.set(key,result,buffer.byteLength);
}
async function initPoints(job){
  if(pointManifest)return pointManifest;
  const response=await fetch(urlFor('/atlas/region_explorer/points/POINTS.json'),{signal:job.controller.signal,cache:'no-store'});
  if(!response.ok)throw Error('Recorded capture coordinates are unavailable');
  const buffer=await response.arrayBuffer();check(job);
  await verifyHash(buffer,manifest.point_indices.source_xy_receipt_sha256,job);
  const points=JSON.parse(new TextDecoder().decode(buffer));
  if(points.model!==manifest.model||points.captures!==manifest.captures||!Array.isArray(points.parts))
    throw Error('Capture coordinate index belongs to another instrument');
  const sidecars=new Map();let captureCount=0;
  for(const part of manifest.point_indices.parts){
    if(sidecars.has(part.source_xy_file))throw Error('Duplicate capture index sidecar');
    sidecars.set(part.source_xy_file,part);
  }
  const parts=points.parts.map(part=>{
    const index=sidecars.get(part.file);
    if(!index||index.source_xy_sha256!==part.sha256||index.points!==part.points)
      throw Error('Capture coordinate/index SHA or count binding differs');
    if(!Array.isArray(part.bounds)||part.bounds.length!==4||!part.bounds.every(Number.isFinite))throw Error('Invalid capture part extent');
    integer(part.points,'capture part count',1);captureCount+=part.points;
    return {...part,index};
  });
  if(captureCount!==manifest.captures||parts.length!==sidecars.size)throw Error('Capture sidecars do not cover the published coordinates');
  check(job);pointManifest={...points,parts};return pointManifest;
}
async function pointsForPart(part,job){
  const key=part.file+'|'+part.sha256+'|'+part.index.sha256,cached=pointCache.get(key);if(cached)return cached;
  const [xyBuffer,indexBuffer]=await Promise.all([
    fetchCompressed('/atlas/region_explorer/'+part.file,part.sha256,part.points*8,job),
    fetchCompressed('point_indices/'+part.index.file,part.index.sha256,part.points*4,job),
  ]);
  await verifyHash(indexBuffer,part.index.uncompressed_sha256,job);
  const xy=new Float32Array(xyBuffer),rows=new Uint32Array(indexBuffer);
  for(let j=0;j<rows.length;j++){
    if(j&&j%CHUNK===0)await yieldTurn(job);
    if(rows[j]>=manifest.cells||!Number.isFinite(xy[2*j])||!Number.isFinite(xy[2*j+1]))throw Error('Invalid explicit capture-to-cell index');
  }
  check(job);return pointCache.set(key,{xy,rows},xyBuffer.byteLength+indexBuffer.byteLength);
}
async function render(request,job){
  const size=validRequest(request),m=await init(job);
  const {values,frame}=await vector(request.axis,request.mode,job);check(job);
  const [west,south,east,north]=request.bbox;
  const field={west,south,east,north,width:size.width,height:size.height,
    mass:new Float64Array(size.width*size.height),sum:new Float64Array(size.width*size.height)};
  const cellPixels=Math.max(m.spacing_m*size.width/(east-west),m.spacing_m*size.height/(north-south));
  const broad=cellPixels<1;
  let rendered=0,available=0,support=0,skipped=0,partsLoaded=0;
  if(broad){
    for(let row=0;row<m.cells;row++){
      if(row&&row%CHUNK===0)await yieldTurn(job);
      const e=geometry.mean_e[row],n=geometry.mean_n[row];
      if(e<west||e>=east||n<south||n>=north)continue;
      const count=geometry.capture_counts[row],value=HALF[values[row]];available+=count;
      if(!Number.isFinite(value)){skipped+=count;continue;}
      if(splat(field,e,n,value,count)){rendered+=count;support++;}
    }
  }else{
    const index=await initPoints(job);
    // Bounds are rounded display-coordinate bounds; include touching parts and
    // let individual point tests enforce the viewport's half-open extent.
    const parts=index.parts.filter(p=>p.bounds[0]<=east&&p.bounds[2]>=west&&p.bounds[1]<=north&&p.bounds[3]>=south);
    const seen=new Uint8Array(m.cells);
    for(let start=0;start<parts.length;start+=4){
      const batch=await Promise.all(parts.slice(start,start+4).map(part=>pointsForPart(part,job)));
      check(job);partsLoaded+=batch.length;
      for(const {xy,rows} of batch){
        for(let j=0;j<rows.length;j++){
          if(j&&j%CHUNK===0)await yieldTurn(job);
          const e=xy[j*2],n=xy[j*2+1];if(e<west||e>=east||n<south||n>=north)continue;
          available++;const row=rows[j],value=HALF[values[row]];
          if(!Number.isFinite(value)){skipped++;continue;}
          if(splat(field,e,n,value,1)){rendered++;if(!seen[row]){seen[row]=1;support++;}}
        }
      }
    }
  }
  const {rgba,supportedPixels}=await colourField(field,m.limits[request.axis-1],job);check(job);
  postMessage({id:request.id,bbox:request.bbox,width:size.width,height:size.height,pixels:rgba.buffer,
    axis:request.axis,mode:request.mode,limit:m.limits[request.axis-1],model:m.model,
    render_method:broad?'capture-weighted-cell-centroids':'recorded-capture-coordinates',
    rendered,available,support,supported_pixels:supportedPixels,skipped_nonfinite:skipped,coordinate_parts:partsLoaded,
    analysis_spacing_m:m.spacing_m,cell_pixels:cellPixels,render_scale:size.scale,
    scalar_aggregation:'capture-weighted mean before palette lookup',
    antialiasing:'bilinear point splat, at most four adjacent rendering pixels',
    position_assignment:'native cell-array indices verified against original capture order',
    float16_max_absolute_error:frame.float16_max_absolute_error,clipped_fraction:frame.clipped_fraction,
  },[rgba.buffer]);
}
async function inspect(request,job){
  if(!Number.isFinite(request.e)||!Number.isFinite(request.n)||!['area','view'].includes(request.scope))throw Error('Invalid direction selection');
  integer(request.axis,'axis number',1);
  if(!['observed','predicted'].includes(request.mode))throw Error('Unknown direction mode');
  const m=await init(job),{values}=await vector(request.axis,request.mode,job);
  const size=m.spacing_m,col=Math.floor((request.e-m.bounds[0])/size),row=Math.floor((request.n-m.bounds[1])/size);
  const b=request.scope==='view'?request.bbox:[m.bounds[0]+col*size,m.bounds[1]+row*size,m.bounds[0]+(col+1)*size,m.bounds[1]+(row+1)*size];
  if(!Array.isArray(b)||b.length!==4||!b.every(Number.isFinite)||b[0]>=b[2]||b[1]>=b[3])throw Error('Invalid selected extent');
  let captures=0,areas=0,sum=0,min=Infinity,max=-Infinity;
  for(let i=0;i<m.cells;i++){
    if(i&&i%CHUNK===0)await yieldTurn(job);
    const key=geometry.cell_ids[i],e=m.bounds[0]+(key%m.width+.5)*size,n=m.bounds[1]+(Math.floor(key/m.width)+.5)*size;
    if(e<b[0]||e>=b[2]||n<b[1]||n>=b[3])continue;
    const v=HALF[values[i]],count=geometry.capture_counts[i];
    if(!Number.isFinite(v))continue;
    areas++;captures+=count;sum+=v*count;min=Math.min(min,v);max=Math.max(max,v);
  }
  check(job);postMessage({type:'inspect',id:request.id,scope:request.scope,supported:areas>0,bounds:b,
    axis:request.axis,mode:request.mode,score:captures?sum/captures:null,min:areas?min:null,max:areas?max:null,
    captures,areas,analysis_spacing_m:size,model:m.model,limit:m.limits[request.axis-1]});
}
self.onmessage=event=>{
  const request=event.data||{};
  if(request.type==='inspect'||request.type==='cancel-inspection'){
    inspection?.controller.abort();inspection=null;
    if(request.type==='cancel-inspection')return;
    const job={controller:new AbortController()};inspection=job;
    inspect(request,job).catch(error=>{if(current(job)&&error.name!=='AbortError')postMessage({type:'inspect',id:request.id,error:String(error.message||error)});});return;
  }
  active?.controller.abort();
  const job={generation:++generation,controller:new AbortController()};active=job;
  if(request.type==='cancel')return;
  render(request,job).catch(error=>{
    if(current(job)&&error.name!=='AbortError'){
      postMessage({id:request.id,error:String(error.message||error)});
      job.controller.abort();
    }
  });
};
