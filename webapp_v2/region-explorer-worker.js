/* Saved region membership at actual capture positions; no region fitting. */
'use strict';
let base='/atlas/region_explorer/',pointIndex=null,latest=0,current=null,inspectionGeneration=0;
const maps=new Map(),coordinates=new Map();
async function json(url){const r=await fetch(url);if(!r.ok)throw Error('Region data unavailable');return r.json();}
async function binary(url){
  const r=await fetch(url);if(!r.ok)throw Error('Region data unavailable');
  let b=await r.arrayBuffer();const bytes=new Uint8Array(b);
  if(bytes[0]===31&&bytes[1]===139)b=await new Response(new Blob([b]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return b;
}
async function loadMap(meta){
  if(maps.has(meta.id))return maps.get(meta.id);
  const buffer=await binary(base+meta.file+'?v='+meta.sha256.slice(0,16)),header=new Uint32Array(buffer,0,4);
  if(header[0]!==0x31584552||header[1]!==meta.cells||header[2]!==meta.cuts[1]-meta.cuts[0]+1||header[3]!==meta.cuts[1])throw Error('Invalid regional hierarchy');
  const n=header[1],cuts=header[2],finestCount=header[3];let offset=16;
  const cells=new Uint32Array(buffer,offset,n);offset+=4*n;
  const finest=new Uint16Array(buffer,offset,n);offset+=2*n;
  const merges=new Uint16Array(buffer,offset,cuts*finestCount);offset+=2*cuts*finestCount;
  const rgb=new Uint8Array(buffer,offset);
  if(rgb.length!==3*((meta.cuts[1]*(meta.cuts[1]+1)-(meta.cuts[0]-1)*meta.cuts[0])/2))throw Error('Invalid regional palette');
  const lookup=new Int32Array(meta.width*meta.height).fill(-1);
  for(let j=0;j<n;j++){if(cells[j]>=lookup.length)throw Error('Invalid region location');lookup[cells[j]]=finest[j];}
  const result={meta,lookup,merges,rgb,finestCount};maps.set(meta.id,result);
  while(maps.size>6)maps.delete(maps.keys().next().value);
  return result;
}
async function pointPart(part){
  if(!coordinates.has(part.file))coordinates.set(part.file,binary(base+part.file+'?v='+part.sha256.slice(0,16)).then(buffer=>{
    if(buffer.byteLength!==part.points*8)throw Error('Invalid capture coordinates');return new Float32Array(buffer);
  }).catch(error=>{coordinates.delete(part.file);throw error;}));
  return coordinates.get(part.file);
}
async function parallel(items,fn){
  const out=new Array(items.length);let cursor=0;
  await Promise.all(Array.from({length:Math.min(items.length,8)},async()=>{while(cursor<items.length){const i=cursor++;out[i]=await fn(items[i]);}}));
  return out;
}
function cutData(pack,cut,palette=pack.rgb){
  const k=Math.max(pack.meta.cuts[0],Math.min(pack.meta.cuts[1],Math.round(cut)));
  const start=(k-pack.meta.cuts[0])*pack.finestCount;
  const rgbStart=3*((k-1)*k/2-(pack.meta.cuts[0]-1)*pack.meta.cuts[0]/2);
  return {k,merge:pack.merges.subarray(start,start+pack.finestCount),rgb:palette.subarray(rgbStart,rgbStart+3*k)};
}
function regionAt(pack,cut,e,n){
  const {meta}=pack,b=meta.bounds;
  const x=Math.floor((e-b[0])/meta.analysis_spacing_m),y=Math.floor((n-b[1])/meta.analysis_spacing_m);
  if(x<0||x>=meta.width||y<0||y>=meta.height)return -1;
  const fine=pack.lookup[y*meta.width+x];return fine<0?-1:cut.merge[fine];
}
// Ordinary indicator kriging is a display interpolation of the saved city
// assignments. It never changes the hierarchy or the exact click lookup.
const offsets=Array.from({length:9},(_,i)=>[i%3-1,Math.floor(i/3)-1]);
const krigingCache=new Map();
function krigingWeights(mask,phaseX,phaseY){
  const key=mask*256+phaseY*16+phaseX;
  if(krigingCache.has(key))return krigingCache.get(key);
  const sites=offsets.map((o,i)=>mask&(1<<i)?o:null).filter(Boolean),count=sites.length;
  if(!count)return [];
  const x=(phaseX+.5)/16-.5,y=(phaseY+.5)/16-.5,n=count+1;
  const matrix=Array.from({length:n},()=>new Float64Array(n+1));
  const covariance=(a,b)=>Math.exp(-Math.hypot(a[0]-b[0],a[1]-b[1])/1.4);
  for(let i=0;i<count;i++){
    for(let j=0;j<count;j++)matrix[i][j]=covariance(sites[i],sites[j])+(i===j?.015:0);
    matrix[i][count]=1;matrix[i][n]=covariance(sites[i],[x,y]);
  }
  for(let j=0;j<count;j++)matrix[count][j]=1;
  matrix[count][n]=1;
  for(let k=0;k<n;k++){
    let pivot=k;for(let i=k+1;i<n;i++)if(Math.abs(matrix[i][k])>Math.abs(matrix[pivot][k]))pivot=i;
    if(Math.abs(matrix[pivot][k])<1e-10)break;
    [matrix[k],matrix[pivot]]=[matrix[pivot],matrix[k]];
    const d=matrix[k][k];for(let j=k;j<=n;j++)matrix[k][j]/=d;
    for(let i=0;i<n;i++)if(i!==k){const f=matrix[i][k];for(let j=k;j<=n;j++)matrix[i][j]-=f*matrix[k][j];}
  }
  const weights=Array.from({length:count},(_,i)=>matrix[i][n]);
  if(krigingCache.size>16000)krigingCache.clear();
  krigingCache.set(key,weights);return weights;
}
function renderCity(pack,cut,bbox,width,height,id,national){
  const [west,south,east,north]=bbox,meta=pack.meta,b=meta.bounds,s=meta.analysis_spacing_m;
  const ratio=Math.min(1,2000/width,1600/height),w=Math.max(1,Math.round(width*ratio)),h=Math.max(1,Math.round(height*ratio));
  const rgba=new Uint8ClampedArray(w*h*4);let rendered=0;
  const cellLabels=new Int16Array(9),classWeights=new Float32Array(9),classLabels=new Int16Array(9);
  for(let row=0;row<h;row++){
    const n=north-(row+.5)/h*(north-south),gy=(n-b[1])/s-.5,cy=Math.round(gy),dy=gy-cy;
    if(cy<-1||cy>meta.height)continue;
    for(let col=0;col<w;col++){
      const e=west+(col+.5)/w*(east-west),gx=(e-b[0])/s-.5,cx=Math.round(gx),dx=gx-cx;
      if(cx<-1||cx>meta.width)continue;
      let mask=0,siteCount=0,closest=Infinity;
      for(let i=0;i<9;i++){
        const xx=cx+offsets[i][0],yy=cy+offsets[i][1];if(xx<0||yy<0||xx>=meta.width||yy>=meta.height)continue;
        const fine=pack.lookup[yy*meta.width+xx];if(fine<0)continue;
        mask|=1<<i;cellLabels[siteCount++]=cut.merge[fine];
        closest=Math.min(closest,Math.hypot(dx-offsets[i][0],dy-offsets[i][1]));
      }
      if(!siteCount||closest>1.25)continue;
      const px=Math.min(15,Math.max(0,Math.floor((dx+.5)*16))),py=Math.min(15,Math.max(0,Math.floor((dy+.5)*16)));
      const weights=krigingWeights(mask,px,py);let classes=0,total=0;
      for(let i=0;i<siteCount;i++){
        const weight=Math.max(0,weights[i]||0),label=cellLabels[i];if(!weight)continue;
        let j=0;while(j<classes&&classLabels[j]!==label)j++;
        if(j===classes){classLabels[classes]=label;classWeights[classes++]=0;}
        classWeights[j]+=weight;total+=weight;
      }
      if(!total)continue;
      let best=0;for(let j=1;j<classes;j++)if(classWeights[j]>classWeights[best])best=j;
      const winner=classLabels[best]*3,position=4*(row*w+col);
      // The dominant indicator preserves categorical identity; the small
      // secondary mixture softens uncertain boundaries without inventing a type.
      let rr=0,gg=0,bb=0;for(let j=0;j<classes;j++){
        const c=classLabels[j]*3,weight=classWeights[j]/total;
        rr+=cut.rgb[c]*weight;gg+=cut.rgb[c+1]*weight;bb+=cut.rgb[c+2]*weight;
      }
      rgba[position]=.82*cut.rgb[winner]+.18*rr;
      rgba[position+1]=.82*cut.rgb[winner+1]+.18*gg;
      rgba[position+2]=.82*cut.rgb[winner+2]+.18*bb;
      rgba[position+3]=Math.round(220*Math.min(1,closest<.65?1:1.25/closest));rendered++;
    }
  }
  current={id,pack,cut,colourFrame:national?'national':'local'};
  postMessage({id,bbox,width:w,height:h,pixels:rgba.buffer,rendered,available:meta.cells,cut:cut.k,mapId:meta.id,colourFrame:national?'national':'local',display:'indicator-kriging'},[rgba.buffer]);
}
function inspectionInfo(request,snapshot,status='ok'){
  const meta=snapshot?.pack.meta,cut=snapshot?.cut.k;
  const checked=meta?.diagnostics_status==='independently_verified_with_qualifications'
    &&!!meta?.diagnostics_verification_sha256&&Array.isArray(meta?.diagnostics_metadata?.verified_cuts);
  return {type:'region-inspection',scope:request.scope==='view'?'view':'area',status,supported:status==='ok',
    mapId:meta?.id||null,name:meta?.name||null,cut:cut??null,
    settings:meta?{scope:meta.scope,scaleId:meta.id,scaleLabel:meta.scale_label,family:meta.family,
      level:meta.level,regionCount:cut,analysisSpacingM:meta.analysis_spacing_m,
      minimumCaptures:meta.family==='adaptive'?meta.level:null,
      neighbourhoodKm:meta.family==='gaussian'?meta.level:null,
      typicalWidthM:meta.scale_m,colourFrame:snapshot.colourFrame}:null,
    evidenceUrl:'/atlas/region-evidence/'+(checked?'#checks-'+meta.id.replace('/','-'):'#resolution'),
    diagnostics:{available:!!checked,testedAtSelectedCut:!!checked&&meta.diagnostics_metadata.verified_cuts.includes(cut),
      verifiedCuts:checked?meta.diagnostics_metadata.verified_cuts:[],
      meaning:'Sensitivity evidence belongs to the listed saved settings and region counts; it is not physical boundary accuracy.'}};
}
async function inspect(request,generation){
  const snapshot=current;
  if(!snapshot||request.renderId!==snapshot.id||snapshot.id!==latest){
    return {...inspectionInfo(request,snapshot,'stale'),reason:'The selected region map is changing.'};
  }
  const pack=snapshot.pack,cut=snapshot.cut,meta=pack.meta;
  const inView=request.scope==='view';let bounds,region=null,footprint;
  if(inView){
    bounds=request.bbox;
    if(!Array.isArray(bounds)||bounds.length!==4||!bounds.every(Number.isFinite)||bounds[0]>=bounds[2]||bounds[1]>=bounds[3]){
      return {...inspectionInfo(request,snapshot,'unsupported'),reason:'A valid visible-map extent is required.'};
    }
    footprint={kind:'requested-view',bounds:[...bounds],coordinate_system:'EPSG:2056',
      meaning:'Capture locations strictly inside this visible-map rectangle; no nearest region is substituted.'};
  }else{
    if(!Number.isFinite(request.e)||!Number.isFinite(request.n))return {...inspectionInfo(request,snapshot,'unsupported'),reason:'A valid clicked coordinate is required.'};
    const label=regionAt(pack,cut,request.e,request.n);
    if(label<0)return {...inspectionInfo(request,snapshot,'unsupported'),region:null,
      reason:'No saved geographic-region estimate at the clicked location. No nearby region has been substituted.'};
    region=label+1;const spacing=meta.analysis_spacing_m,b=meta.bounds;
    const x=Math.floor((request.e-b[0])/spacing),y=Math.floor((request.n-b[1])/spacing);
    bounds=[b[0]+x*spacing,b[1]+y*spacing,b[0]+(x+1)*spacing,b[1]+(y+1)*spacing];
    footprint={kind:'saved-analysis-assignment',bounds,coordinate_system:'EPSG:2056',spacing_m:spacing,
      meaning:'The exact saved assignment footprint under the click. This is not the full region boundary or the larger neighbourhood used to estimate its profile.'};
  }
  const [west,south,east,north]=bounds;
  if(!pointIndex)pointIndex=await json(base+'points/POINTS.json');
  const parts=pointIndex.parts.filter(p=>p.bounds[0]<east&&p.bounds[2]>=west&&p.bounds[1]<north&&p.bounds[3]>=south);
  const arrays=await parallel(parts,pointPart);
  if(generation!==inspectionGeneration)return {...inspectionInfo(request,snapshot,'cancelled'),reason:'Inspection cancelled.'};
  if(current!==snapshot||snapshot.id!==latest)return {...inspectionInfo(request,snapshot,'stale'),reason:'The selected region map changed during inspection.'};
  const counts=new Uint32Array(cut.k);let total=0,captures=0;
  for(const xy of arrays)for(let j=0;j<xy.length;j+=2){
    const e=xy[j],n=xy[j+1];if(e<west||e>=east||n<south||n>=north)continue;
    total++;const label=regionAt(pack,cut,e,n);if(label<0)continue;
    captures++;counts[label]++;
  }
  const regions=[];for(let i=0;i<counts.length;i++)if(counts[i])regions.push({id:i+1,label:'Region '+(i+1),captures:counts[i]});
  regions.sort((a,b)=>b.captures-a.captures||a.id-b.id);
  return {...inspectionInfo(request,snapshot,inView&&captures===0?'unsupported':'ok'),
    bounds:[...bounds],footprint,region,regionLabel:region===null?null:'Region '+region,
    regions,regionCount:regions.length,
    support:{captures,captureCount:captures,totalCaptures:total,unassignedCaptures:total-captures,
      estimationCaptureCount:null,
      meaning:inView?'Actual capture positions inside this rectangle with a saved region assignment. These are not independent photographs.':
        'Actual capture positions inside the saved assignment footprint. This is not the count in the larger estimation neighbourhood.',
      estimationNote:'The per-location estimation support is not included in this web payload; the selected target is reported under settings, not as a measured count.'},
    reason:inView&&captures===0?'No capture locations with saved region assignments occur inside this visible map.':null};
}
async function render(request){
  latest=request.id;base=request.base||base;
  const {id,bbox,meta}=request;
  const pack=await loadMap(meta);
  const national=request.colourFrame==='national'||meta.scope==='national';
  let palette=pack.rgb;
  if(national&&meta.scope!=='national'){
    const file=meta.national_palette_file||meta.original_palette_file;
    const hash=meta.national_palette_sha256||meta.original_palette_sha256;
    if(!pack.national)pack.national=binary(base+file+'?v='+hash.slice(0,16)).then(buffer=>{
      if(buffer.byteLength!==pack.rgb.length)throw Error('Invalid shared national region palette');return new Uint8Array(buffer);
    });
    palette=await pack.national;
  }
  const cut=cutData(pack,request.cut,palette);
  if(meta.scope!=='national'){
    if(latest!==id)return;
    renderCity(pack,cut,bbox,request.width,request.height,id,national);return;
  }
  if(!pointIndex)pointIndex=await json(base+'points/POINTS.json');
  const [west,south,east,north]=bbox;
  const parts=pointIndex.parts.filter(p=>p.bounds[0]<east&&p.bounds[2]>west&&p.bounds[1]<north&&p.bounds[3]>south);
  const arrays=await parallel(parts,pointPart);
  if(latest!==id)return;
  const ratio=Math.min(1,2000/request.width,1600/request.height);
  const w=Math.max(1,Math.round(request.width*ratio)),h=Math.max(1,Math.round(request.height*ratio));
  const mass=new Float32Array(w*h),red=new Float32Array(w*h),green=new Float32Array(w*h),blue=new Float32Array(w*h);
  let rendered=0,available=0;
  for(const xy of arrays){
    for(let j=0;j<xy.length;j+=2){
      const e=xy[j],n=xy[j+1];if(e<west||e>=east||n<south||n>=north)continue;
      available++;const label=regionAt(pack,cut,e,n);if(label<0)continue;
      const px=(e-west)/(east-west)*w-.5,py=(north-n)/(north-south)*h-.5;
      const x=Math.floor(px),y=Math.floor(py),fx=px-x,fy=py-y,c=label*3;
      // Bilinear point splat: at most four screen pixels, never a filled map cell.
      for(let dy=0;dy<=1;dy++)for(let dx=0;dx<=1;dx++){
        const col=x+dx,row=y+dy;if(col<0||col>=w||row<0||row>=h)continue;
        const weight=(dx?fx:1-fx)*(dy?fy:1-fy),p=row*w+col;
        mass[p]+=weight;red[p]+=weight*cut.rgb[c];green[p]+=weight*cut.rgb[c+1];blue[p]+=weight*cut.rgb[c+2];
      }
      rendered++;
    }
  }
  const rgba=new Uint8ClampedArray(w*h*4);
  for(let j=0;j<mass.length;j++)if(mass[j]>0){const i=j*4,m=mass[j];rgba[i]=red[j]/m;rgba[i+1]=green[j]/m;rgba[i+2]=blue[j]/m;rgba[i+3]=255*(1-Math.exp(-m*2.5));}
  current={id,pack,cut,colourFrame:national?'national':'local'};
  postMessage({id,bbox,width:w,height:h,pixels:rgba.buffer,rendered,available,cut:cut.k,mapId:meta.id,colourFrame:national?'national':'local'},[rgba.buffer]);
}
onmessage=event=>{
  const request=event.data;
  if(request.type==='cancel-inspection'){inspectionGeneration++;return;}
  if(request.type==='inspect'){
    const generation=++inspectionGeneration;
    inspect(request,generation).then(result=>postMessage({type:'inspection',id:request.id,result}))
      .catch(error=>postMessage({type:'inspection',id:request.id,result:{...inspectionInfo(request,current,'error'),reason:String(error.message||error)}}));
    return;
  }
  if(request.type==='query'){
    const label=current?regionAt(current.pack,current.cut,request.e,request.n):-1;
    postMessage({type:'query',id:request.id,region:label<0?null:label+1,mapId:current?.pack.meta.id,cut:current?.cut.k});return;
  }
  if(request.type==='cancel'){latest=request.id;return;}
  render(request).catch(error=>postMessage({id:request.id,error:String(error.message||error)}));
};
