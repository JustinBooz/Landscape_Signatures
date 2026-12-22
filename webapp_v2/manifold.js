"use strict";
(async function () {
  const D = document, canvas = D.getElementById("field"), ctx = canvas.getContext("2d");
  const status = D.getElementById("readout"), fidelity = D.getElementById("fidelity");
  const cityBox = D.getElementById("city"), widthInput = D.getElementById("width");
  const profileBox = D.getElementById("profile"), loading = D.getElementById("loading");
  const isMap = D.body.dataset.view === "map" || /\/map(?:\.html)?\/?$/.test(location.pathname);
  let swissOutline=null;
  if(isMap)fetch('/atlas/swiss_boundary_2056.json').then(response=>{
    if(!response.ok)throw Error('Swiss map boundary unavailable');return response.json();
  }).then(feature=>{swissOutline=feature.geometry;draw();}).catch(error=>{if(loading)loading.textContent=error.message;});
  // The current 3D field has its own complete data binding. The optional earlier
  // 2D layer retains its archived generation; no old row ID enters current 3D.
  const currentGeneration = !isMap;
  const cameraWidthControl = isMap && Boolean(D.getElementById("atlas-layers"));
  let currentManifest=null,currentAreas=null,currentNativeRows=null,currentPhotos=null;
  let currentSeparation=null;
  const SEPARATION_RADII=[1,5,20,50,100];
  const WMIN = 3, WMAX = 500;
  const state = { cx: 2660000, cy: 1190000, width: 360, theta: -0.34,
    elev: 0.72, colour: "local", height: "homogeneity", localK: 3, rarityRadius: 1, rarityRank: 2,
    points: true, mapPointSize: 0.7, chosen: -1, separationRadius: 20 };
  const camera = {cx:state.cx,cy:state.cy,width:state.width/0.8};
  let n, dim, topN, east, north, size, support, scores, topIndex, topValue;
  let pointEast, pointNorth, pointCell, pointStarts;
  let fullEast, fullNorth, fullCell, fullWeight, fullStarts, fullMercEast, fullMercNorth;
  let fullMinEast, fullMaxEast, fullMinNorth, fullMaxNorth, fullLocationReceipt;
  let allPointRaster = null, allPointRasterKey = "", colourVersion = 0;
  let rasterScratch = null, rasterColourVersion = -1, rasterRed, rasterGreen, rasterBlue;
  let drawQueued = false;
  let localAdvantage, localSupport;
  let rarityDistance, rarityCross, rarityAnalogue, rarityPercentile;
  const rarityRadii=[20,50,100,150],rarityRanks=[1,5,20];
  const localKValues = [32,64,128,256,512,1024];
  let visible = [], rgb = [], labs = [], heights = [], projected = [];
  let depthOrder=null,depthOrderKey="";
  let basis = [], viewMean = null, fullDistance = [], residual = [], fitTimer = null;
  let fittedColourKey = "";
  let cityList = [];
  let mapHits = [], mercEast, mercNorth, pointMercEast, pointMercNorth, tileRedrawQueued = false;
  const R = 6378137, world = 2*Math.PI*R, tileCache = new Map();

  function byId(id) { return D.getElementById(id); }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function quantile(a, q) { const v = Array.from(a).sort((x, y) => x - y);
    return v[Math.min(v.length - 1, Math.floor(q * (v.length - 1)))]; }
  // The primary Atlas control measures the visible horizontal span. The older
  // adaptive field keeps its independently movable comparison square.
  function cameraSpanFactor() {
    const rect=canvas.getBoundingClientRect();
    return rect.width / Math.max(1,Math.min(rect.width,rect.height)) / .82;
  }
  function widthLimits() { const factor=cameraSpanFactor();
    return cameraWidthControl ? [WMIN*.4*factor,WMAX*2*factor] : [WMIN,WMAX]; }
  function sliderWidth(t) { const [lo,hi]=widthLimits();return lo*Math.pow(hi/lo,t/1000); }
  function widthSlider(w) { const [lo,hi]=widthLimits();return 1000*Math.log(w/lo)/Math.log(hi/lo); }
  function widthText() {
    const width=cameraWidthControl?camera.width*cameraSpanFactor():state.width;
    byId("widthText").textContent=width>=100?`${Math.round(width)} km`:`${width.toFixed(width<10?1:0)} km`;
    if(cameraWidthControl)widthInput.value=widthSlider(width);
  }
  function otherViewLink() {
    const link=byId("otherView");if(!link)return;
    // Preserve controls belonging to the other Atlas layers across view changes.
    const q=new URLSearchParams(location.search);
    for(const [key,value] of Object.entries({e:state.cx.toFixed(1),n:state.cy.toFixed(1),width:state.width.toFixed(2),
      colour:state.colour,points:state.points?"on":"off",height:state.height,k:localKValues[state.localK],
      rr:rarityRadii[state.rarityRadius],rk:rarityRanks[state.rarityRank]}))q.set(key,String(value));
    if(isMap&&window.AtlasLayers){for(const [k,v] of Object.entries(window.AtlasLayers.query()))q.set(k,v)}
    if(isMap){q.set("ce",camera.cx.toFixed(1));q.set("cn",camera.cy.toFixed(1));q.set("cw",camera.width.toFixed(2));}
    if(currentGeneration){
      if(!q.has('layers'))q.set('layers','imagery,current-resemblance');
      q.delete('v_tau');q.delete('v_radius');q.delete('ocrv');q.set('g_radius',state.separationRadius);q.set('g_mode',state.height==='uniqueness'?'uniqueness':'homogeneity');
      q.delete('m_radius');q.delete('m_rank');
      q.delete('rr');q.delete('rk');q.delete('k');
      q.set('ce',state.cx.toFixed(1));q.set('cn',state.cy.toFixed(1));q.set('cw',(state.width/.8).toFixed(2));
      link.href='/#/atlas?'+q;link.target='_top';return;
    }
    link.href=`${isMap?"index.html":"map.html"}?${q}`;
  }
  function markChoices(container, key, value) {
    for (const b of byId(container).querySelectorAll("button"))
      b.classList.toggle("active", b.dataset[key] === value);
  }
  function pointCap() { return state.width <= 15 ? 16 : state.width <= 50 ? 12 : state.width <= 100 ? 6 : 3; }
  function shownPointCount() {
    if (!state.points || !pointStarts) return 0;
    if (fullStarts) {
      let total = 0;
      for (const id of visible) total += fullStarts[id + 1] - fullStarts[id];
      return total;
    }
    const cap = pointCap(); let total = 0;
    for (const id of visible) total += Math.min(cap, pointStarts[id + 1] - pointStarts[id]);
    return total;
  }
  function pointReadout() {
    if(!state.points)return "";
    return `${shownPointCount().toLocaleString()} ${fullStarts?(currentGeneration?'recorded capture positions':'distinct photographed locations in these cells'):(currentGeneration?'preview locations (all captures loading)':'preview positions')}`;
  }
  function refreshPointReadout() {
    const label=byId("point-readout");
    if(label)label.textContent=state.points?' · '+pointReadout():'';
  }
  function requestDraw() {
    if(drawQueued)return;
    drawQueued=true;
    requestAnimationFrame(()=>{drawQueued=false;draw();});
  }
  function scheduleFit() {
    clearTimeout(fitTimer); loading.style.display = "block";
    loading.textContent = "Updating colours for the selected area…";
    fitTimer = setTimeout(() => requestAnimationFrame(fitView), 100);
  }
  async function checkedBytes(record){
    const response=await fetch(record.url+'?v='+record.sha256.slice(0,16));
    if(!response.ok)throw Error('Current Manifold data unavailable: '+record.url);
    const encoded=await response.arrayBuffer();
    const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',encoded)),v=>v.toString(16).padStart(2,'0')).join('');
    if(digest!==record.sha256)throw Error('Current Manifold checksum mismatch: '+record.url);
    const bytes=new Uint8Array(encoded);
    const raw=bytes[0]===31&&bytes[1]===139?await new Response(new Blob([encoded]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer():encoded;
    if(record.raw_bytes!==undefined&&raw.byteLength!==record.raw_bytes)throw Error('Current Manifold payload length mismatch');
    if(record.raw_sha256){
      const rawDigest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),v=>v.toString(16).padStart(2,'0')).join('');
      if(rawDigest!==record.raw_sha256)throw Error('Current Manifold decoded checksum mismatch');
    }
    return raw;
  }
  async function parallel(items,fn,limit=6){
    const result=new Array(items.length);let cursor=0;
    await Promise.all(Array.from({length:Math.min(limit,items.length)},async()=>{while(cursor<items.length){const i=cursor++;result[i]=await fn(items[i],i);}}));
    return result;
  }
  async function loadSeparation(m){
    const response=await fetch('/atlas/visual_analogue_dispersion/DISPERSION.json',{cache:'no-cache'});
    if(!response.ok)throw Error('The completed visual-analogue package is unavailable. No earlier score has been substituted.');
    const manifest=await response.json(),record=manifest.manifold_summary;
    if(!manifest.complete||manifest.schema!=='visual-analogue-dispersion-field-v1'||manifest.metric_id!=='visual-analogue-dispersion-v1'||manifest.model!==m.model||manifest.axes!==2112||manifest.crs!=='EPSG:2056'||manifest.captures!==m.captures||JSON.stringify(manifest.radii_km)!==JSON.stringify(SEPARATION_RADII))throw Error('Visual-analogue instrument identity differs.');
    if(!record||record.rows!==m.rows||record.cell_source_sha256!==m.metrics.cell_source_sha256||record.areas_sha256!==m.areas.sha256)throw Error('Visual-analogue display footprints differ.');
    const raw=await checkedBytes(record),layout=record.layout;
    const column=(name,dtype)=>{const q=layout[name];if(!q||q.dtype!==dtype||q.length!==m.rows||JSON.stringify(q.shape)!==JSON.stringify([m.rows]))throw Error('Invalid visual-analogue layout: '+name);return dtype==='<u4'?new Uint32Array(raw,q.offset,m.rows):new Float32Array(raw,q.offset,m.rows);};
    const count=column('scored_capture_count','<u4'),total=column('total_capture_count','<u4'),probability={};
    for(const radius of SEPARATION_RADII)probability[radius]=column('mean_dispersion_gt_'+radius+'_km','<f4');
    const diagnostics=Object.fromEntries(['mean_pair_distance_km','match_gain','mean_match_distance','reference_support_fraction','effective_groups','known_group_fraction','k_sensitivity','support_fraction','intact_fraction'].map(k=>[k,column('mean_'+k,'<f4')]));
    for(let i=0;i<m.rows;i++){
      if(total[i]!==support[i]||count[i]>total[i])throw Error('Analogue support differs from the capture population.');
      let previous=1;
      for(const radius of SEPARATION_RADII){const p=probability[radius][i];if(Boolean(count[i])!==Number.isFinite(p)||(Number.isFinite(p)&&(p<0||p>1||p>previous+1e-6)))throw Error('Invalid analogue dispersion curve.');previous=p;}
      for(const values of Object.values(diagnostics))if(Boolean(count[i])!==Number.isFinite(values[i])||(Number.isFinite(values[i])&&values[i]<0))throw Error('Invalid analogue diagnostic.');
    }
    currentSeparation={manifest,count,probability,diagnostics};
  }
  function currentHeightScore(id){const p=currentSeparation?.probability[state.separationRadius]?.[id];return Number.isFinite(p)?(state.height==='uniqueness'?1-p:p):NaN;}
  function currentHeightLabel(){return `${state.height==='uniqueness'?'uniqueness':'homogeneity'} at ${state.separationRadius} km`;}
  async function loadCurrentData(){
    const response=await fetch('/atlas/current_manifold/MANIFOLD.json',{cache:'no-cache'});
    if(!response.ok)throw Error('The current-generation 3D package is unavailable; the earlier model has not been substituted.');
    const m=await response.json();
    if(m.schema!=='current-manifold-v1'||!m.complete||m.model!=='9cccd25cb95570f75faa3edb8a9c27758342b907a4432e4f9a48af210dd1d475'||m.metric_id!=='swiss-conditional-geographic-entropy-v1'||m.rows!==112698||m.dimensions!==128||m.axes!==2112)throw Error('Current 3D instrument identity mismatch');
    // Reuse the bound colour/point geometry without loading the retired
    // geographic-predictor scores. Heights come only from direct analogues.
    const [areaRaw,topRaw,mappingRaw,geometryRaw]=await Promise.all([m.areas,m.direction_examples,m.native50m_to_500m,m.native_geometry].map(checkedBytes));
    n=m.rows;dim=m.dimensions;topN=m.direction_examples.count;currentManifest=m;
    currentAreas=new Float32Array(areaRaw);if(currentAreas.length!==n*12)throw Error('Current area geometry length mismatch');
    east=new Float32Array(n);north=new Float32Array(n);size=new Float32Array(n).fill(500);support=new Uint32Array(n);
    let captures=0;for(let i=0;i<n;i++){east[i]=currentAreas[i*12];north[i]=currentAreas[i*12+1];support[i]=currentAreas[i*12+2];captures+=support[i];}
    if(captures!==m.captures)throw Error('Current area capture support differs');
    scores=new Float32Array(n*dim);let loaded=0;
    await parallel(m.sketch,async part=>{const block=new Float32Array(await checkedBytes(part));if(block.length!==part.rows*dim||part.start<0||part.start+part.rows>n)throw Error('Invalid current display-sketch part');scores.set(block,part.start*dim);loaded+=part.rows;});
    if(loaded!==n)throw Error('Current display sketch is incomplete');
    topIndex=new Uint16Array(topRaw,m.direction_examples.index_offset,n*topN);
    topValue=new Float32Array(topRaw,m.direction_examples.value_offset,n*topN);
    await loadSeparation(m);
    currentNativeRows=new Uint32Array(mappingRaw);
    if(currentNativeRows.length!==m.native_rows)throw Error('Current capture-to-area mapping differs');
    const gl=m.native_geometry.layout,nativeCounts=new Uint32Array(geometryRaw,gl.capture_counts.offset,m.native_rows);
    const ne=new Float32Array(geometryRaw,gl.mean_e.offset,m.native_rows),nn=new Float32Array(geometryRaw,gl.mean_n.offset,m.native_rows);
    pointStarts=new Uint32Array(n+1);const conserved=new Float64Array(n);
    for(let i=0;i<m.native_rows;i++){const row=currentNativeRows[i];if(row>=n)throw Error('Invalid current capture-area row');pointStarts[row+1]++;conserved[row]+=nativeCounts[i];}
    for(let i=0;i<n;i++){if(conserved[i]!==support[i])throw Error('Current capture-to-area support mismatch');pointStarts[i+1]+=pointStarts[i];}
    pointEast=new Float32Array(m.native_rows);pointNorth=new Float32Array(m.native_rows);
    const cursor=pointStarts.slice();for(let i=0;i<m.native_rows;i++){const q=cursor[currentNativeRows[i]]++;pointEast[q]=ne[i];pointNorth[q]=nn[i];}
    return fetch('cities.json').then(r=>{if(!r.ok)throw Error('City orientation list unavailable');return r.json();});
  }
  async function loadCurrentLocations(){
    const m=currentManifest,starts=new Uint32Array(n+1);
    for(let i=0;i<n;i++)starts[i+1]=starts[i]+support[i];
    if(starts[n]!==m.captures)throw Error('Current location support mismatch');
    const ee=new Float32Array(m.captures),nn=new Float32Array(m.captures),cursor=starts.slice();
    const minE=new Float32Array(n).fill(Infinity),maxE=new Float32Array(n).fill(-Infinity),minN=new Float32Array(n).fill(Infinity),maxN=new Float32Array(n).fill(-Infinity);
    await parallel(m.points,async part=>{
      const [xyRaw,indexRaw]=await Promise.all([checkedBytes(part),checkedBytes(part.index)]);
      const xy=new Float32Array(xyRaw),indices=new Uint32Array(indexRaw);
      if(xy.length!==part.points*2||indices.length!==part.points)throw Error('Current coordinate part length differs');
      for(let i=0;i<part.points;i++){
        const native=indices[i];if(native>=currentNativeRows.length)throw Error('Current native coordinate row invalid');
        const row=currentNativeRows[native],q=cursor[row]++,e=xy[i*2],northing=xy[i*2+1];
        if(q>=starts[row+1]||!Number.isFinite(e)||!Number.isFinite(northing))throw Error('Current coordinate membership fails conservation');
        ee[q]=e;nn[q]=northing;minE[row]=Math.min(minE[row],e);maxE[row]=Math.max(maxE[row],e);minN[row]=Math.min(minN[row],northing);maxN[row]=Math.max(maxN[row],northing);
      }
    });
    for(let row=0;row<n;row++)if(cursor[row]!==starts[row+1])throw Error('Current photograph locations are incomplete');
    fullEast=ee;fullNorth=nn;fullStarts=starts;fullWeight=null;
    fullMinEast=minE;fullMaxEast=maxE;fullMinNorth=minN;fullMaxNorth=maxN;
    fullLocationReceipt={model:m.model,input_captures:m.captures,unit:'recorded captures'};
    allPointRaster=null;allPointRasterKey='';
    // Only refit colours if the more precise capture footprints change which
    // display areas intersect the comparison square.
    const before=visible;
    chooseVisible();
    if(before.length!==visible.length||visible.some((id,i)=>id!==before[i])){fittedColourKey="";scheduleFit();}
    else {refreshPointReadout();requestDraw();}
  }
  function chooseVisible() {
    visible = [];
    const half = state.width * 500;
    for (let i = 0; i < n; i++)
      if ((Math.abs(east[i] - state.cx) <= half && Math.abs(north[i] - state.cy) <= half) ||
          (fullStarts && fullMaxEast[i] >= state.cx-half && fullMinEast[i] <= state.cx+half &&
           fullMaxNorth[i] >= state.cy-half && fullMinNorth[i] <= state.cy+half))
        visible.push(i);
  }
  async function loadAllLocations() {
    if(currentGeneration)return loadCurrentLocations();
    const receipt = await fetch("viewpoints_all.json").then(r=>{if(!r.ok)throw new Error("Full location index unavailable");return r.json();});
    const buffers = await Promise.all(receipt.shards.map(name=>fetch(name).then(r=>{if(!r.ok)throw new Error(name+" unavailable");return r.arrayBuffer();})));
    const total = receipt.distinct_display_locations;
    fullEast = new Float32Array(total); fullNorth = new Float32Array(total);
    fullCell = new Uint16Array(total); fullWeight = new Uint16Array(total);
    if(isMap){fullMercEast=new Float32Array(total);fullMercNorth=new Float32Array(total);}
    fullStarts = new Uint32Array(n+1);
    fullMinEast = new Float32Array(n).fill(Infinity);fullMaxEast = new Float32Array(n).fill(-Infinity);
    fullMinNorth = new Float32Array(n).fill(Infinity);fullMaxNorth = new Float32Array(n).fill(-Infinity);
    const mask=(1n<<22n)-1n;let off=0,totalImages=0;
    for(let s=0;s<buffers.length;s++){
      const buffer=buffers[s],v=new DataView(buffer),count=v.getUint32(4,true);
      if(String.fromCharCode(...new Uint8Array(buffer,0,4))!=="VP3A"||v.getUint32(8,true)!==s||v.getUint32(12,true)!==buffers.length||buffer.byteLength!==16+count*10)
        throw new Error("Full location shard identity or length mismatch");
      const keys=new BigUint64Array(buffer,16,count),weights=new Uint16Array(buffer,16+count*8,count);
      for(let j=0;j<count;j++){
        const key=keys[j],id=Number(key>>44n),e=2450000+Number(key&mask)/10,northing=1000000+Number((key>>22n)&mask)/10;
        if(id>=n)throw new Error("Full location points outside measured profile index");
        const q=off+j;fullEast[q]=e;fullNorth[q]=northing;fullCell[q]=id;fullWeight[q]=weights[j];totalImages+=weights[j];fullStarts[id+1]++;
        fullMinEast[id]=Math.min(fullMinEast[id],e);fullMaxEast[id]=Math.max(fullMaxEast[id],e);
        fullMinNorth[id]=Math.min(fullMinNorth[id],northing);fullMaxNorth[id]=Math.max(fullMaxNorth[id],northing);
        if(isMap){const p=lv95ToMercator(e,northing);fullMercEast[q]=p[0];fullMercNorth[q]=p[1];}
      }
      off+=count;
    }
    if(off!==total||totalImages!==receipt.input_images)throw new Error("Full location count fails corpus reconciliation");
    for(let i=1;i<=n;i++)fullStarts[i]+=fullStarts[i-1];
    for(let i=0;i<total;i++)if(fullCell[i]>=n||(i&&fullCell[i]<fullCell[i-1]))throw new Error("Full locations are not ordered by place profile");
    fullCell=null;
    fullLocationReceipt=receipt;
    allPointRaster=null;allPointRasterKey="";
    scheduleFit();
  }
  function drawAllLocationRaster(w,h,m,ppkm) {
    const width=Math.max(1,Math.round(w)),height=Math.max(1,Math.round(h));
    const key=[isMap,width,height,state.cx.toFixed(1),state.cy.toFixed(1),state.width.toFixed(3),camera.cx,camera.cy,camera.width,
      state.theta.toFixed(4),state.elev.toFixed(4),colourVersion].join("/");
    if(allPointRaster&&allPointRasterKey===key){ctx.drawImage(allPointRaster,0,0,w,h);return;}
    if(!rasterScratch||rasterScratch.width!==width||rasterScratch.height!==height){
      const pixels=width*height;
      rasterScratch={width,height,rsum:new Uint32Array(pixels),gsum:new Uint32Array(pixels),bsum:new Uint32Array(pixels),weight:new Uint32Array(pixels)};
    }
    const {rsum,gsum,bsum,weight}=rasterScratch;
    rsum.fill(0);gsum.fill(0);bsum.fill(0);weight.fill(0);
    if(rasterColourVersion!==colourVersion){
      rasterRed=new Uint8Array(n);rasterGreen=new Uint8Array(n);rasterBlue=new Uint8Array(n);
      for(let i=0;i<visible.length;i++){
        const id=visible[i],parts=rgb[i].match(/\d+/g);
        rasterRed[id]=Number(parts[0]);rasterGreen[id]=Number(parts[1]);rasterBlue[id]=Number(parts[2]);
      }
      rasterColourVersion=colourVersion;
    }
    const ca=Math.cos(state.theta),sa=Math.sin(state.theta),se=Math.sin(state.elev);
    for(const id of visible){
      for(let q=fullStarts[id];q<fullStarts[id+1];q++){
        let x,y;
        if(isMap){x=w/2+(fullMercEast[q]-m.mx)*m.scale;y=h/2-(fullMercNorth[q]-m.my)*m.scale;}
        else {const dx=(fullEast[q]-state.cx)/1000,dy=(fullNorth[q]-state.cy)/1000;
          x=w/2+(ca*dx-sa*dy)*ppkm;y=h*.55-(sa*dx+ca*dy)*se*ppkm;}
        const ix=Math.floor(x),iy=Math.floor(y);
        if(ix<0||ix>=width||iy<0||iy>=height)continue;
        const p=iy*width+ix,wt=fullWeight?fullWeight[q]:1;
        rsum[p]+=rasterRed[id]*wt;gsum[p]+=rasterGreen[id]*wt;bsum[p]+=rasterBlue[id]*wt;weight[p]+=wt;
      }
    }
    const offscreen=D.createElement("canvas");offscreen.width=width;offscreen.height=height;
    const surface=offscreen.getContext("2d"),image=surface.createImageData(width,height),data=image.data;
    for(let p=0;p<weight.length;p++)if(weight[p]){
      const j=p*4;data[j]=rsum[p]/weight[p];data[j+1]=gsum[p]/weight[p];data[j+2]=bsum[p]/weight[p];
      data[j+3]=Math.min(245,92+36*Math.log2(1+weight[p]));
    }
    surface.putImageData(image,0,0);allPointRaster=offscreen;allPointRasterKey=key;
    ctx.drawImage(offscreen,0,0,w,h);
  }
  function meanOf(indices) {
    const mu = new Float64Array(dim);
    for (const id of indices) {
      const off = id * dim;
      for (let d = 0; d < dim; d++) mu[d] += scores[off + d];
    }
    for (let d = 0; d < dim; d++) mu[d] /= indices.length;
    return mu;
  }
  function normalize(v) {
    let a = 0; for (let d = 0; d < dim; d++) a += v[d] * v[d];
    a = Math.sqrt(a) || 1;
    for (let d = 0; d < dim; d++) v[d] /= a;
    return v;
  }
  function fitBasis(indices, mu) {
    // The exported scores are already in the national PCA basis. A national
    // view therefore has an exact, stable initial frame; smaller views refit.
    if (indices.length === n && state.colour === "local")
      return [0, 1, 2].map(k => { const v = new Float64Array(dim); v[k] = 1; return v; });
    const vectors = [];
    for (let k = 0; k < 3; k++) {
      let v = new Float64Array(dim);
      for (let d = 0; d < dim; d++) v[d] = (d === k ? 1 : 0) + 0.03 * Math.sin((k + 1) * (d + 7));
      normalize(v);
      for (let iteration = 0; iteration < 26; iteration++) {
        const u = new Float64Array(dim);
        for (const id of indices) {
          const off = id * dim; let dot = 0;
          for (let d = 0; d < dim; d++) dot += (scores[off + d] - mu[d]) * v[d];
          for (let d = 0; d < dim; d++) u[d] += (scores[off + d] - mu[d]) * dot;
        }
        for (const prior of vectors) {
          let dot = 0; for (let d = 0; d < dim; d++) dot += u[d] * prior[d];
          for (let d = 0; d < dim; d++) u[d] -= dot * prior[d];
        }
        v = normalize(u);
      }
      // A deterministic sign stops a local PCA axis flipping on reload.
      if (v[k] < 0) for (let d = 0; d < dim; d++) v[d] = -v[d];
      vectors.push(v);
    }
    return vectors;
  }
  function oklabToLinear(L, a, b) {
    const l = Math.pow(L + 0.3963377774 * a + 0.2158037573 * b, 3);
    const m = Math.pow(L - 0.1055613458 * a - 0.0638541728 * b, 3);
    const s = Math.pow(L - 0.0894841775 * a - 1.2914855480 * b, 3);
    return [4.0767416621*l-3.3077115913*m+0.2309699292*s,
      -1.2684380046*l+2.6097574011*m-0.3413193965*s,
      -0.0041960863*l-0.7034186147*m+1.7076147010*s];
  }
  function inGamut(c) { return c.every(x => x >= 0 && x <= 1); }
  function srgb(x) { return Math.round(255 * clamp(x <= 0.0031308 ? 12.92*x :
    1.055*Math.pow(x, 1/2.4)-0.055, 0, 1)); }
  function coloursFrom(proj) {
    // One isotropic scale in perceptual Oklab; no per-axis rank equalization.
    const q = state.colour==='national'&&currentGeneration
      ?currentManifest.national_colour_radius99||quantile(proj.map(v => Math.max(Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2]))),.99)
      :quantile(proj.map(v => Math.max(Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2]))), 0.99) || 1;
    const scale = 0.12 / q;
    rgb = new Array(proj.length); labs = new Array(proj.length);
    let clipped = 0;
    for (let i = 0; i < proj.length; i++) {
      let t = 1, lab = [0.62 + proj[i][0]*scale, proj[i][1]*scale, proj[i][2]*scale];
      let linear = oklabToLinear(...lab);
      if (!inGamut(linear)) {
        clipped++;
        let lo = 0, hi = 1;
        for (let j = 0; j < 14; j++) {
          const mid = (lo + hi) / 2;
          const trial = [0.62 + proj[i][0]*scale*mid, proj[i][1]*scale*mid, proj[i][2]*scale*mid];
          if (inGamut(oklabToLinear(...trial))) lo = mid; else hi = mid;
        }
        t = lo; lab = [0.62 + proj[i][0]*scale*t, proj[i][1]*scale*t, proj[i][2]*scale*t];
        linear = oklabToLinear(...lab);
      }
      labs[i] = lab;
      rgb[i] = `rgb(${linear.map(srgb).join(",")})`;
    }
    return clipped / proj.length;
  }
  function ranks(values) {
    const order = values.map((_, i) => i).sort((a, b) => values[a] - values[b]);
    const out = new Float64Array(values.length);
    order.forEach((id, rank) => { out[id] = rank; });
    return out;
  }
  function spearman(a, b) {
    const x = ranks(a), y = ranks(b), m = (a.length - 1) / 2;
    let xy = 0, xx = 0, yy = 0;
    for (let i = 0; i < a.length; i++) {
      const u = x[i] - m, v = y[i] - m; xy += u*v; xx += u*u; yy += v*v;
    }
    return xy / Math.sqrt(xx * yy);
  }
  function measureFidelity() {
    if(visible.length<2)return {rho:NaN,nearRatio:NaN};
    let seed = (visible.length * 2654435761 + Math.round(state.width * 100)) >>> 0;
    function random() { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5;
      return (seed >>> 0) / 4294967296; }
    const number = 5000, pd = [], cd = [];
    for (let t = 0; t < number; t++) {
      const a = Math.floor(random() * visible.length), b = Math.floor(random() * visible.length);
      if (a === b) continue;
      const ia = visible[a] * dim, ib = visible[b] * dim;
      let ds = 0, cs = 0;
      for (let k = 0; k < dim; k++) {
        const delta = scores[ia+k] - scores[ib+k]; ds += delta*delta;
      }
      for (let k = 0; k < 3; k++) {
        const delta = labs[a][k] - labs[b][k]; cs += delta*delta;
      }
      pd.push(Math.sqrt(ds)); cd.push(Math.sqrt(cs));
    }
    const cut = quantile(cd, .10), near = pd.filter((_, i) => cd[i] <= cut);
    return { rho: spearman(pd, cd), nearRatio: quantile(near, .50) / quantile(pd, .50) };
  }
  function fitView() {
    const colourKey=[state.cx,state.cy,state.width,state.colour].join('/');
    const needsColourFit=!currentGeneration||colourKey!==fittedColourKey;
    if(needsColourFit)chooseVisible();
    if (visible.length < (currentGeneration?1:8)) {
      fittedColourKey="";
      rgb = []; labs = []; heights = []; projected = [];
      fidelity.textContent = "Too few observed place profiles in this square.";
      status.innerHTML = `<b>Insufficient observed coverage</b><br>${visible.length} place cells in this ${state.width.toFixed(1)} km square. Widen or move the view.`;
      loading.style.display = "none"; draw(); return;
    }
    if(needsColourFit){
    viewMean = meanOf(visible);
    basis = state.colour === "national" ? [0,1,2].map(k => {
      const v = new Float64Array(dim); v[k] = 1; return v;
    }) : fitBasis(visible, viewMean);
    const projectedProfiles = [], fullSq = [], resSq = [];
    let variance = 0, shown = 0;
    for (const id of visible) {
      const off = id * dim, p = [0, 0, 0]; let total = 0;
      for (let d = 0; d < dim; d++) {
        const delta = scores[off + d] - viewMean[d]; total += delta*delta;
        for (let k = 0; k < 3; k++) p[k] += delta*basis[k][d];
      }
      if (state.colour === "national") for (let k=0;k<3;k++) p[k] += viewMean[k];
      const axisEnergy = p.reduce((s, v, k) => s + Math.pow(v - (state.colour === "national" ? viewMean[k] : 0), 2), 0);
      projectedProfiles.push(p); fullSq.push(total); resSq.push(Math.max(0, total-axisEnergy));
      variance += total; shown += axisEnergy;
    }
    fullDistance = fullSq.map(Math.sqrt); residual = resSq.map(Math.sqrt);
    const gamut = coloursFrom(projectedProfiles);
    colourVersion++;
    const quality = measureFidelity();
    const r = Number.isFinite(quality.rho) ? quality.rho.toFixed(2) : "unavailable";
    fidelity.innerHTML = `<strong>${visible.length.toLocaleString()} measured places</strong><br>`+
      (variance>0?`Colours summarize ${(100*shown/variance).toFixed(0)}% of the displayed profile variation.`:'No between-area profile variation is available in this view.')+
      `<details class="field-details"><summary>How faithfully do the colours compare places?</summary>`+
      `<p>Colour distance and visual-profile distance have a rank correlation of ${r} (1 is perfect). ${Number.isFinite(quality.nearRatio)?`The closest-colour tenth has ${Math.round(100*quality.nearRatio)}% of the usual profile distance.`:'There are too few varying profile comparisons for the colour-distance ratio.'}</p>`+
      `<p>${currentGeneration?`Colours use the existing ${dim}-coordinate display sketch (${(100*currentManifest.display_fidelity.variance_fraction).toFixed(1)}% of national area-profile variation). Height measures the geographic dispersion of the closest photographic look-alikes. Homogeneity shows the weighted pair share beyond the selected distance; uniqueness shows its complement.`:`The browser uses ${dim} profile coordinates for interactive colour fitting; homogeneity uses all 1,024 stored directions.`} These colour checks describe sampled pairs in this view, not a guarantee about an individual pair. ${(100*gamut).toFixed(1)}% of colours needed adjustment to fit the screen colour range.</p></details>`;
    fittedColourKey=colourKey;
    }
    const rarityOffset = id => id*rarityRadii.length*rarityRanks.length+state.rarityRadius*rarityRanks.length+state.rarityRank;
    const scalar = state.height === "distinct" ? fullDistance : state.height === "residual" ? residual :
      state.height === "local" ? visible.map(id => localAdvantage[id*localKValues.length+state.localK]) :
      visible.map(id => currentGeneration ? currentHeightScore(id) :
        state.height === "homogeneity" ? 1-rarityPercentile[rarityOffset(id)] : rarityPercentile[rarityOffset(id)]);
    if (state.height === "local") {
      // Fixed physical score scale across all views. A is bounded by [-0.5, 0.5].
      heights = scalar.map(v => state.width * (0.006 + 0.094 * clamp(v + 0.5, 0, 1)));
    } else if(state.height === "rarity" || state.height === "homogeneity" || state.height === "localizability" || state.height === "uniqueness") {
      // Current resemblance uses raw 0–1 affinity; localizability retains its own fixed rank. Legacy scores stay separate.
      heights=scalar.map(v=>currentGeneration&&!Number.isFinite(v)?NaN:state.width*(0.006+0.094*(Number.isFinite(v)?clamp(v,0,1):0)));
    } else {
      const bottom = quantile(scalar, .02), top = quantile(scalar, .98);
      heights = scalar.map(v => state.width * (0.006 + 0.094 * clamp((v-bottom)/(top-bottom || 1),0,1)));
    }
    status.innerHTML = `<b>${state.width >= 100 ? "Swiss" : "Local"} visual ${isMap?"map":"field"}</b><br>`+
      `${visible.length.toLocaleString()} ${currentGeneration?'occupied 500 m areas':'measured places'}<span id="point-readout">${state.points?' · '+pointReadout():''}</span> · ${state.width.toFixed(state.width < 10 ? 1 : 0)} km square<br>`+
      `${state.colour === "local" ? "Colours fitted to the comparison square" : "National colours held fixed"}`+
      (isMap?"":currentGeneration?` · height = ${currentHeightLabel()}`:` · ${state.height === "distinct" ? "height = local distinctiveness" : state.height === "residual" ? "height = variation absent from colour" : state.height === "local" ? `height = geographic predictability pilot (${localKValues[state.localK]} analogues)` : `height = ${state.height === "homogeneity" ? "visual homogeneity" : "visual uniqueness"}${currentGeneration?'':` (≥${rarityRadii[state.rarityRadius]} km)`}`}`)+
      (currentGeneration?` · ${scalar.filter(Number.isFinite).length.toLocaleString()} supported heights`:'');
    loading.style.display = "none";
    widthText();otherViewLink();draw();
    if(currentGeneration&&state.chosen>=0&&profileBox.style.display!=='none')inspectCurrent(state.chosen);
  }
  function geometry() {
    const rect = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    const width=Math.round(rect.width*dpr),height=Math.round(rect.height*dpr);
    if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
    ctx.setTransform(dpr,0,0,dpr,0,0);
    return { w: rect.width, h: rect.height };
  }
  function projection(x, y, z, w, h, ppkm) {
    const dx = (x-state.cx)/1000, dy=(y-state.cy)/1000;
    const ca=Math.cos(state.theta),sa=Math.sin(state.theta);
    const u=ca*dx-sa*dy, v=sa*dx+ca*dy;
    return [w/2+u*ppkm,h*.55-(v*Math.sin(state.elev)+z*Math.cos(state.elev))*ppkm,v];
  }
  function lv95ToMercator(e,n) {
    // Native LV95 display: analytical square and data positions share one metre grid.
    return [e,n,0];
  }
  function mapPixels(w,h) {
    return {mx:camera.cx,my:camera.cy,scale:Math.min(w,h)*.82/(camera.width*1000)};
  }
  function mapScreen(mx,my,w,h,m) {return [w/2+(mx-m.mx)*m.scale,h/2-(my-m.my)*m.scale];}
  function drawMapTiles(w,h,m) {
    ctx.fillStyle="#000";ctx.fillRect(0,0,w,h);
    // Quiet geographic context uses measured locations only, with no inferred fill.
    if(window.AtlasLayers&&!window.AtlasLayers.dataVisible())return;
    ctx.fillStyle="#373737";
    for(let i=0;(!byId("layer-field")||byId("layer-field").checked)&&i<n;i++){
      const [x,y]=mapScreen(east[i],north[i],w,h,m);
      if(x>=0&&y>=0&&x<w&&y<h)ctx.fillRect(x-.45,y-.45,.9,.9);
    }
  }
  function cropBounds(w,h,m) {
    const half=state.width*500;
    const [left,top]=mapScreen(state.cx-half,state.cy+half,w,h,m);
    const side=state.width*1000*m.scale;
    return {left,top,side,right:left+side,bottom:top+side};
  }
  function drawCrop(w,h,m) {
    const c=cropBounds(w,h,m);
    ctx.save();ctx.strokeStyle="#fff";ctx.lineWidth=1;ctx.setLineDash([5,4]);ctx.strokeRect(c.left,c.top,c.side,c.side);ctx.setLineDash([]);
    for(const [x,y] of [[c.left,c.top],[c.right,c.top],[c.right,c.bottom],[c.left,c.bottom]]){
      ctx.fillStyle="#000";ctx.fillRect(x-5,y-5,10,10);ctx.strokeRect(x-5,y-5,10,10);
    }
    ctx.fillStyle="#fff";ctx.font="12px Areal, Arial";
    ctx.fillText(`${state.width.toFixed(state.width<10?1:0)} km · colour comparison area`,c.left+9,c.top-10);
    ctx.restore();
  }
  function cropHit(x,y,w,h,m) {
    const c=cropBounds(w,h,m),corners=[[c.left,c.top,-1,1],[c.right,c.top,1,1],[c.right,c.bottom,1,-1],[c.left,c.bottom,-1,-1]];
    for(const [px,py,sx,sy] of corners)if(Math.hypot(x-px,y-py)<13)return {type:"resize",sx,sy};
    if(x>=c.left&&x<=c.right&&y>=c.top&&y<=c.bottom)return {type:"crop"};
    return {type:"pan"};
  }
  function frameCrop(){camera.cx=state.cx;camera.cy=state.cy;camera.width=state.width/0.8;allPointRasterKey="";}
  function drawMap(w,h) {
    if(!swissOutline)return;
    const m=mapPixels(w,h),outline=new Path2D();
    const polygons=swissOutline.type==='Polygon'?[swissOutline.coordinates]:swissOutline.coordinates;
    for(const polygon of polygons)for(const ring of polygon){
      ring.forEach(([e,n],i)=>{
        const x=w/2+(e-m.mx)*m.scale,y=h/2-(n-m.my)*m.scale;
        if(i)outline.lineTo(x,y);else outline.moveTo(x,y);
      });outline.closePath();
    }
    ctx.save();ctx.clip(outline,'evenodd');drawMapTiles(w,h,m);
    if(window.AtlasLayers)window.AtlasLayers.draw(ctx,w,h,{...m,inspectionWidthKm:camera.width*.8});
    if(window.AtlasLayers&&!window.AtlasLayers.dataVisible()){
      mapHits=[];projected=[];ctx.restore();return;
    }
    if(!visible.length||!rgb.length){ctx.restore();drawCrop(w,h,m);return;}
    mapHits=[];
    if(state.points && fullStarts && !drag)drawAllLocationRaster(w,h,m,0);
    else if(state.points && pointStarts) {
      ctx.globalAlpha=.65;
      const cap=pointCap();
      for(let i=0;i<visible.length;i++){
        const id=visible[i],lo=pointStarts[id],total=pointStarts[id+1]-lo,count=Math.min(cap,total);
        ctx.fillStyle=rgb[i];
        for(let k=0;k<count;k++){
          const q=lo+Math.floor((k+.5)*total/count);
          const [x,y]=mapScreen(pointMercEast[q],pointMercNorth[q],w,h,m);
          if(x < -3||x > w+3||y < -3||y > h+3)continue;
          ctx.fillRect(x-.7,y-.7,1.4,1.4);
          mapHits.push([x,y,i]);
        }
      }
      ctx.globalAlpha=1;
    }
    projected=new Array(visible.length);
    for(let i=0;i<visible.length;i++){
      const id=visible[i], [x,y]=mapScreen(mercEast[id],mercNorth[id],w,h,m);
      projected[i]={base:[x,y,0],top:[x,y,0],i};
      if(x < -6||x > w+6||y < -6||y > h+6)continue;
      const radius=state.mapPointSize;
      if(!byId("layer-field")||byId("layer-field").checked){ctx.globalAlpha=byId("opacity-field")?Number(byId("opacity-field").value)/100:1;ctx.fillStyle=rgb[i];ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fill();ctx.globalAlpha=1;}
    }
    ctx.restore();
    if(isMap)drawCrop(w,h,m);
    if(state.chosen>=0){
      const p=projected.find(q=>visible[q.i]===state.chosen);
      if(p){ctx.beginPath();ctx.arc(p.top[0],p.top[1],8,0,Math.PI*2);
        ctx.strokeStyle="#fff";ctx.lineWidth=1.6;ctx.stroke();}
    }
  }
  function draw() {
    if (!n) return;
    const {w,h}=geometry();
    ctx.fillStyle="#000";ctx.fillRect(0,0,w,h);
    if(isMap){if(cameraWidthControl)widthText();drawMap(w,h);return;}
    if (!visible.length || !heights.length) return;
    const ppkm = Math.min(w,h)*.82/state.width;
    const ca=Math.cos(state.theta),sa=Math.sin(state.theta);
    const se=Math.sin(state.elev),ce=Math.cos(state.elev);
    const project=(e,n,z)=>{
      const dx=(e-state.cx)/1000,dy=(n-state.cy)/1000;
      const u=ca*dx-sa*dy,v=sa*dx+ca*dy;
      return [w/2+u*ppkm,h*.55-(v*se+z*ce)*ppkm,v];
    };
    const half=state.width*500, corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([a,b]) =>
      project(state.cx+a*half,state.cy+b*half,0));
    ctx.beginPath();corners.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
    ctx.strokeStyle="rgba(172,195,222,.20)";ctx.lineWidth=1;ctx.stroke();
    if (state.points && fullStarts && !drag)drawAllLocationRaster(w,h,null,ppkm);
    else if (state.points && pointStarts) {
      ctx.globalAlpha = .68;
      for (let i=0; i<visible.length; i++) {
        const id=visible[i], lo=pointStarts[id], count=Math.min(pointCap(),pointStarts[id+1]-lo);
        ctx.fillStyle=rgb[i];
        for (let k=0; k<count; k++) {
          const q=lo+Math.floor((k+.5)*(pointStarts[id+1]-lo)/count);
          const [x,y]=project(pointEast[q],pointNorth[q],0);
          if(x>=-2 && x<=w+2 && y>=-2 && y<=h+2) ctx.fillRect(x-.65,y-.65,1.3,1.3);
        }
      }
      ctx.globalAlpha=1;
    }
    projected = new Array(visible.length);
    for(let i=0;i<visible.length;i++) {
      const id=visible[i];projected[i]={base:project(east[id],north[id],0),
        top:project(east[id],north[id],heights[i]), i};
    }
    const orderKey=colourVersion+'/'+state.theta;
    if(!depthOrder||depthOrderKey!==orderKey||depthOrder.length!==projected.length){
      depthOrder=Uint32Array.from(projected,(_,i)=>i);
      depthOrder.sort((a,b)=>projected[b].base[2]-projected[a].base[2]);
      depthOrderKey=orderKey;
    }
    for(const index of depthOrder) {
      const p=projected[index];
      const id=visible[p.i], [x,y]=p.base, [tx,ty]=p.top;
      if(!Number.isFinite(ty))continue;
      if(x < -5 || x > w+5 || ty < -5 || y > h+5)continue;
      const retained=currentGeneration?Math.max(0,Math.min(1,currentSeparation.diagnostics.support_fraction[id])):1;
      ctx.strokeStyle=rgb[p.i];ctx.globalAlpha=.63*retained;
      ctx.lineWidth=.7;
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(tx,ty);ctx.stroke();
      ctx.globalAlpha=retained;ctx.fillStyle=rgb[p.i];ctx.beginPath();
      ctx.arc(tx,ty,1.05,0,Math.PI*2);ctx.fill();
    }
    ctx.globalAlpha=1;
    if(state.chosen>=0){
      const p=projected.find(q=>visible[q.i]===state.chosen);
      if(p){ctx.beginPath();ctx.arc(p.top[0],p.top[1],7,0,Math.PI*2);
        ctx.strokeStyle="#fff";ctx.lineWidth=1.5;ctx.stroke();}
    }
    ctx.fillStyle="#9eb4c9";ctx.font="12px Areal, Arial";
    ctx.fillText("Easting →",w-105,h-18);
    ctx.fillText("North ↑",15,22);
  }
  function inspect(x,y) {
    if(isMap&&window.AtlasLayers?.inspect){
      const r=canvas.getBoundingClientRect(),m=mapPixels(r.width,r.height);
      if(window.AtlasLayers.inspect({e:m.mx+(x-r.width/2)/m.scale,n:m.my-(y-r.height/2)/m.scale,
        bbox:[m.mx-r.width/(2*m.scale),m.my-r.height/(2*m.scale),m.mx+r.width/(2*m.scale),m.my+r.height/(2*m.scale)],width:r.width,height:r.height}))return;
    }
    let best=-1, dist=isMap?144:90;
    for(const p of projected){
      const d=(p.top[0]-x)**2+(p.top[1]-y)**2;
      if(d<dist){dist=d;best=p.i;}
    }
    if(isMap&&best<0)for(const p of mapHits){
      const d=(p[0]-x)**2+(p[1]-y)**2;
      if(d<dist){dist=d;best=p[2];}
    }
    if(best<0){profileBox.style.display="none";return;}
    const id=visible[best], off=id*topN;state.chosen=id;draw();
    if(currentGeneration){inspectCurrent(id);return;}
    const items=[];
    for(let k=0;k<topN;k++) {
      const axis=topIndex[off+k]+1,value=topValue[off+k];
      const href=axis<=32||axis===41?`../../axis_overlay_v1style_20260928/?axis=${axis}`:`../../direction_atlas_r1024/maps/d${String(axis).padStart(3,"0")}.png`;
      items.push(`<a href="${href}">Direction ${axis}</a><span>${value>=0?"+":""}${value.toFixed(3)}</span>`);
    }
    profileBox.innerHTML=`<button id="closeProfile" style="float:right">×</button>`+
      `<h2>This photographed place</h2><details><summary>Measurement details</summary><p>Mean photograph location: LV95 E ${east[id].toFixed(0)}, N ${north[id].toFixed(0)}<br>`+
      `${size[id].toFixed(0)} m cell · ${support[id].toLocaleString()} eligible photographs</p>`+
      `<p>Distance from this view's mean: <b>${fullDistance[best].toFixed(3)}</b><br>`+
      `Profile variation outside the three colour coordinates: <b>${residual[best].toFixed(3)}</b><br>`+
      `</details><p class="fine">Strongest measured directions relative to the national profile mean; signs follow the direction atlas.</p>`+
      `<div class="directions">${items.join("")}</div>`;
    byId("closeProfile").onclick=()=>{profileBox.style.display="none";state.chosen=-1;draw();};
    profileBox.style.display="block";
  }
  function inspectCurrent(id){
    const p=currentSeparation.probability[state.separationRadius][id],count=currentSeparation.count[id],valid=Number.isFinite(p)&&count>0,unique=state.height==='uniqueness';
    const areaURL='/#/atlas?'+new URLSearchParams({e:east[id].toFixed(1),n:north[id].toFixed(1),width:5,ce:east[id].toFixed(1),cn:north[id].toFixed(1),cw:6.25,layers:'imagery,current-resemblance',g_radius:state.separationRadius,g_mode:unique?'uniqueness':'homogeneity'});
    const items=[];for(let k=0;k<topN;k++){const axis=topIndex[id*topN+k]+1,value=topValue[id*topN+k];items.push(`<a href="/atlas/direction-profiles/?axis=${axis}" target="_blank" rel="noopener">Direction ${axis} · words and photographs ↗</a><span>${value>=0?'+':''}${value.toFixed(3)}</span>`);}
    const score=unique?1-p:p,d=currentSeparation.diagnostics,value=k=>d[k][id],number=(k,n=2)=>value(k).toFixed(n);
    profileBox.innerHTML=`<button id="closeProfile" style="float:right">×</button><h2>This photographed area</h2>`+
      (valid?`<h3>${unique?'Uniqueness':'Homogeneity'} · ${state.separationRadius} km</h3><p><b>${score.toFixed(3)} / 1</b>. Weighted share of closest photographic analogue pairs ${unique?'within':'beyond'} ${state.separationRadius} km. This is an index, not a probability of visual equivalence.</p><p>Mean analogue separation: <b>${number('mean_pair_distance_km',1)} km</b>.<br>Squared-distance match gain: <b>${(100*value('match_gain')).toFixed(1)}%</b>.<br>Acquisition groups / unresolved captures: <b>${number('effective_groups',1)}</b>.<br>Retained image support: <b>${(100*value('support_fraction')).toFixed(1)}%</b>.<br>Analogue retained support: <b>${(100*value('reference_support_fraction')).toFixed(1)}%</b>.</p><h3>Dispersion across distances</h3><p>${SEPARATION_RADII.map(r=>`${unique?'Within':'Beyond'} ${r} km: <b>${(unique?1-currentSeparation.probability[r][id]:currentSeparation.probability[r][id]).toFixed(3)}</b>`).join('<br>')}</p>`:'<p>No supported analogue-dispersion score is available here. No other height has been substituted.</p>')+
      `<p><a href="${areaURL}" target="_top">Inspect this area and its photographs in the Atlas ↗</a></p><details><summary>Calculation and support</summary><p>${count.toLocaleString()} individually scored captures are averaged within this existing 500 × 500 m display footprint, centred at LV95 E ${east[id].toFixed(0)}, N ${north[id].toFixed(0)}. Scores are measured per capture, not fitted to these display cells.</p>`+
      (valid?`<p>Mean change at 20 km when using 16 or 64 rather than 32 analogues: ${number('k_sensitivity',3)} index units. This is a sensitivity diagnostic, not a confidence interval. Known-group share: ${(100*value('known_group_fraction')).toFixed(1)}%.</p>`:'')+
      `<p>The existing full visual representation identifies the closest same-view-format reference photographs. Acquisition groups receive balanced influence; no extra geographic model is trained. Matching format does not remove all capture, mask, season or coverage effects. Dispersion does not establish human-perceived sameness or change through time.</p><p><a href="/atlas/visual_analogue_dispersion/DISPERSION.json" target="_blank">Calculation record</a> · <a href="/atlas/visual_analogue_dispersion/evidence/" target="_blank">How it is calculated</a> · <a href="/atlas/visual_analogue_dispersion/examples/" target="_blank">Inspect photographed examples</a></p></details><p class="fine">${topN} illustrative directions with the largest absolute deviations from the national mean; this card length does not define the number of scientific axes.</p><div class="directions">${items.join('')}</div>`;
    byId('closeProfile').onclick=()=>{profileBox.style.display='none';state.chosen=-1;draw();};profileBox.style.display='block';
  }

  let cities;
  if(currentGeneration){cities=await loadCurrentData();}
  else {
  const [bin,legacyCities,vbin,lbin,rbin] = await Promise.all([
    fetch("places.bin").then(r=>{if(!r.ok)throw new Error("places.bin unavailable");return r.arrayBuffer();}),
    fetch("cities.json").then(r=>r.json()),
    fetch("viewpoints.bin").then(r=>{if(!r.ok)throw new Error("viewpoints.bin unavailable");return r.arrayBuffer();}),
    fetch("localizability.bin").then(r=>{if(!r.ok)throw new Error("localizability.bin unavailable");return r.arrayBuffer();}),
    fetch("visual_recurrence.bin").then(r=>{if(!r.ok)throw new Error("visual_recurrence.bin unavailable");return r.arrayBuffer();})
  ]);
  cities=legacyCities;
  const dv=new DataView(bin);
  if(String.fromCharCode(...new Uint8Array(bin,0,4))!=="MV2B")throw new Error("Profile payload version mismatch");
  n=dv.getUint32(4,true);dim=dv.getUint32(8,true);topN=dv.getUint32(12,true);
  let off=16;
  east=new Float32Array(bin,off,n);off+=n*4;
  north=new Float32Array(bin,off,n);off+=n*4;
  size=new Float32Array(bin,off,n);off+=n*4;
  support=new Uint32Array(bin,off,n);off+=n*4;
  scores=new Float32Array(bin,off,n*dim);off+=n*dim*4;
  topIndex=new Uint16Array(bin,off,n*topN);off+=n*topN*2;
  topValue=new Float32Array(bin,off,n*topN);
  const ldv = new DataView(lbin);
  if(String.fromCharCode(...new Uint8Array(lbin,0,4))!=="LV2A" || ldv.getUint32(4,true)!==n || ldv.getUint32(8,true)!==localKValues.length || lbin.byteLength!==12+2*n*localKValues.length*4)
    throw new Error("Geographic-predictability payload does not match the measured place cells");
  localAdvantage = new Float32Array(lbin,12,n*localKValues.length);
  localSupport = new Float32Array(lbin,12+n*localKValues.length*4,n*localKValues.length);
  const rdv=new DataView(rbin),items=n*rarityRadii.length*rarityRanks.length;
  if(String.fromCharCode(...new Uint8Array(rbin,0,4))!=="VR2A"||rdv.getUint32(4,true)!==n||rdv.getUint32(8,true)!==rarityRadii.length||rdv.getUint32(12,true)!==rarityRanks.length||rbin.byteLength!==16+items*4*4)
    throw new Error("Visual recurrence payload does not match the measured place cells");
  rarityDistance=new Float32Array(rbin,16,items);
  rarityCross=new Float32Array(rbin,16+items*4,items);
  rarityAnalogue=new Int32Array(rbin,16+items*8,items);
  rarityPercentile=new Float32Array(rbin,16+items*12,items);
  const pv=new DataView(vbin);
  if(String.fromCharCode(...new Uint8Array(vbin,0,4))!=="VP2B")throw new Error("Photograph position payload mismatch");
  const pn=pv.getUint32(4,true);
  let poff=12;
  pointEast=new Float32Array(vbin,poff,pn);poff+=pn*4;
  pointNorth=new Float32Array(vbin,poff,pn);poff+=pn*4;
  pointCell=new Uint32Array(vbin,poff,pn);
  pointStarts=new Uint32Array(n+1);
  for (let i=0;i<pn;i++) {
    if(pointCell[i]>=n || (i && pointCell[i]<pointCell[i-1]))throw new Error("Photograph positions are not ordered by place cell");
    pointStarts[pointCell[i]+1]++;
  }
  for(let i=1;i<=n;i++)pointStarts[i]+=pointStarts[i-1];
  if(isMap){
    mercEast=new Float32Array(n);mercNorth=new Float32Array(n);
    for(let i=0;i<n;i++)[mercEast[i],mercNorth[i]]=lv95ToMercator(east[i],north[i]);
    pointMercEast=new Float32Array(pn);pointMercNorth=new Float32Array(pn);
    for(let i=0;i<pn;i++)[pointMercEast[i],pointMercNorth[i]]=lv95ToMercator(pointEast[i],pointNorth[i]);
  }
  }
  cityList=cities;
  for(let i=0;i<cities.length;i++){
    const option=D.createElement("option");option.value=String(i);option.textContent=cities[i].name;cityBox.append(option);
  }
  const saved=new URLSearchParams(location.search);
  if(currentGeneration){
    const height=saved.get('height');state.height=(saved.get('g_mode')==='uniqueness'||height==='uniqueness'||height==='rarity')?'uniqueness':'homogeneity';
    const radius=saved.has('g_radius')?Number(saved.get('g_radius')):Number(saved.get('m_radius'))/1000;state.separationRadius=SEPARATION_RADII.includes(radius)?radius:20;
    if(height&&!['homogeneity','uniqueness','rarity'].includes(height)){const notice=D.createElement('p');notice.id='height-migration-notice';notice.className='fine';notice.textContent='This saved view uses visual-analogue dispersion for height. The selected distance and index are shown below.';byId('heightExplain').insertAdjacentElement('afterend',notice);}
  }
  // Atlas aliases use metres and take precedence over retained legacy 3D keys.
  // Read these independently of camera coordinates so metric-only links work.
  const requestedRadius=currentGeneration&&rarityRadii.includes(Number(saved.get('m_radius'))/1000)
    ?Number(saved.get('m_radius'))/1000:Number(saved.get('rr'));
  const requestedRank=currentGeneration&&rarityRanks.includes(Number(saved.get('m_rank')))
    ?Number(saved.get('m_rank')):Number(saved.get('rk'));
  if(rarityRadii.includes(requestedRadius))state.rarityRadius=rarityRadii.indexOf(requestedRadius);
  if(rarityRanks.includes(requestedRank))state.rarityRank=rarityRanks.indexOf(requestedRank);
  if(byId('rarityRadius'))byId('rarityRadius').value=String(state.rarityRadius);
  if(byId('rarityRank'))byId('rarityRank').value=String(state.rarityRank);
  const ee=Number(saved.get("e")), nn=Number(saved.get("n")), ww=Number(saved.get("width"));
  if(saved.has("e")&&saved.has("n")&&saved.has("width")&&
     Number.isFinite(ee)&&Number.isFinite(nn)&&Number.isFinite(ww)&&
     ee>2400000&&ee<2900000&&nn>1000000&&nn<1400000){
    state.cx=ee;state.cy=nn;state.width=clamp(ww,WMIN,WMAX);
    if(saved.get("colour")==="national")state.colour="national";
    if(saved.get("points")==="off")state.points=false;
    if(!currentGeneration&&["homogeneity","residual","local","rarity"].includes(saved.get("height")))state.height=saved.get("height");
    if(localKValues.includes(Number(saved.get("k"))))state.localK=localKValues.indexOf(Number(saved.get("k")));
    byId("localK")?.setAttribute("value",String(state.localK));
    if(byId("localK"))byId("localK").value=String(state.localK);
    if(byId("localControl"))byId("localControl").style.display=state.height==="local"?"block":"none";
    if(byId("rarityControl"))byId("rarityControl").style.display=!currentGeneration&&["rarity","homogeneity"].includes(state.height)?"block":"none";
    if(byId("rarityRadius"))byId("rarityRadius").value=String(state.rarityRadius);
    if(byId("rarityRank"))byId("rarityRank").value=String(state.rarityRank);
    const match=cities.findIndex(c=>Math.hypot(c.e-ee,c.n-nn)<2);
    if(match>=0)cityBox.value=String(match);
    markChoices("colourChoices","colour",state.colour);
    markChoices("pointChoices","points",state.points?"on":"off");
    markChoices("heightChoices","height",state.height);
  }
  cityBox.onchange=()=>{
    if(cityBox.value==='selected-place')return;
    if(isMap)window.AtlasLayers?.resetRegionCut?.();
    if(cityBox.value==="national") {state.cx=2660000;state.cy=1190000;state.width=360;}
    else {const c=cities[Number(cityBox.value)];state.cx=c.e;state.cy=c.n;state.width=15;}
    widthInput.value=widthSlider(state.width);state.chosen=-1;if(isMap)frameCrop();scheduleFit();
  };
  widthInput.oninput=()=>{
    const width=sliderWidth(Number(widthInput.value));
    if(cameraWidthControl){camera.width=width/cameraSpanFactor();allPointRasterKey="";widthText();otherViewLink();draw();}
    else {state.width=width;widthText();scheduleFit();}
  };
  byId("presets").onclick=e=>{
    const b=e.target.closest("button[data-width]");if(!b)return;
    state.width=Number(b.dataset.width);
    if(state.width>=360){state.cx=2660000;state.cy=1190000;cityBox.value="national";}
    widthInput.value=widthSlider(state.width);if(isMap)frameCrop();scheduleFit();
  };
  byId("colourChoices").onclick=e=>{
    const b=e.target.closest("button[data-colour]");if(!b)return;
    state.colour=b.dataset.colour;markChoices("colourChoices","colour",state.colour);scheduleFit();
  };
  function updateHeightCopy(){
    if(currentGeneration){
      byId('heightExplain').textContent=state.height==='uniqueness'?`Taller means the closest photographic look-alikes are concentrated within ${state.separationRadius} km of one another. Height is a fixed 0–1 index.`:`Taller means the closest photographic look-alikes are spread across places more than ${state.separationRadius} km apart. Height is a fixed 0–1 index.`;
      byId('separation-radius-value').textContent=state.separationRadius+' km';
      return;
    }
    byId("heightExplain").textContent="Earlier colour field. Current visual-analogue statistics are available in the Atlas.";
  }
  byId("heightChoices").onclick=e=>{
    const b=e.target.closest("button[data-height]");if(!b)return;
    if(currentGeneration&&!["homogeneity","uniqueness"].includes(b.dataset.height))return;
    state.height=b.dataset.height;markChoices("heightChoices","height",state.height);
    updateHeightCopy();
    if(byId("localControl"))byId("localControl").style.display=state.height==="local"?"block":"none";
    if(byId("rarityControl"))byId("rarityControl").style.display=!currentGeneration&&["rarity","homogeneity"].includes(state.height)?"block":"none";
    scheduleFit();
  };
  if(currentGeneration){
    for(const button of byId('heightChoices').querySelectorAll('[data-height]'))if(!['homogeneity','uniqueness'].includes(button.dataset.height))button.remove();
    if(byId('localControl'))byId('localControl').style.display='none';
    if(byId('rarityControl'))byId('rarityControl').style.display='none';
  }
  if(currentGeneration){
    byId('separation-radius').value=String(SEPARATION_RADII.indexOf(state.separationRadius));
    byId('separation-radius').oninput=event=>{state.separationRadius=SEPARATION_RADII[Number(event.target.value)];updateHeightCopy();scheduleFit();};
    updateHeightCopy();markChoices('heightChoices','height',state.height);
  }
  if(byId("localK"))byId("localK").onchange=e=>{state.localK=Number(e.target.value);scheduleFit();};
  if(byId("rarityRadius"))byId("rarityRadius").onchange=e=>{state.rarityRadius=Number(e.target.value);scheduleFit();};
  if(byId("rarityRank"))byId("rarityRank").onchange=e=>{state.rarityRank=Number(e.target.value);scheduleFit();};
  byId("pointChoices").onclick=e=>{
    const b=e.target.closest("button[data-points]");if(!b)return;
    state.points=b.dataset.points==="on";markChoices("pointChoices","points",b.dataset.points);
    refreshPointReadout();requestDraw();
  };
  if(isMap&&byId("pointSize"))byId("pointSize").oninput=e=>{
    state.mapPointSize=Number(e.target.value)/100;
    byId("pointSizeText").textContent=state.mapPointSize.toFixed(1)+" px";
    draw();
  };
  window.addEventListener('atlas-inspect-location',event=>{
    if(!isMap||!Number.isFinite(event.detail?.e)||!Number.isFinite(event.detail?.n))return;
    camera.cx=event.detail.e;camera.cy=event.detail.n;state.width=event.detail.width||5;camera.width=state.width/.8;
    state.cx=camera.cx;state.cy=camera.cy;
    if(!cityBox.querySelector('option[value="selected-place"]')){const o=D.createElement('option');o.value='selected-place';o.textContent='Selected place';cityBox.append(o);}
    cityBox.value='selected-place';widthInput.value=widthSlider(state.width);widthText();
    allPointRasterKey='';otherViewLink();draw();const r=canvas.getBoundingClientRect();inspect(r.width/2,r.height/2);
  });
  if(isMap){canvas.tabIndex=0;canvas.addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();const r=canvas.getBoundingClientRect();inspect(r.width/2,r.height/2);}});}
  let drag=null;
  canvas.onpointerdown=e=>{
    if(e.button!==0&&e.button!==2)return;
    canvas.setPointerCapture(e.pointerId);
    const rect=canvas.getBoundingClientRect(),m=mapPixels(rect.width,rect.height);
    const hit=isMap&&!e.shiftKey&&e.button!==2&&(!window.AtlasLayers||window.AtlasLayers.dataVisible())?cropHit(e.clientX-rect.left,e.clientY-rect.top,rect.width,rect.height,m):{type:"pan"};
    drag={x:e.clientX,y:e.clientY,startX:e.clientX,startY:e.clientY,shift:e.shiftKey||e.button===2,moved:false,...hit,
      cropX:state.cx,cropY:state.cy,cropWidth:state.width};
    if(hit.type==="resize"){drag.anchorX=state.cx-hit.sx*state.width*500;drag.anchorY=state.cy-hit.sy*state.width*500;}
  };
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointermove=e=>{
    const rect=canvas.getBoundingClientRect(),m=mapPixels(rect.width,rect.height);
    if(!drag){if(isMap){const hit=(!window.AtlasLayers||window.AtlasLayers.dataVisible())?cropHit(e.clientX-rect.left,e.clientY-rect.top,rect.width,rect.height,m):{type:"pan"};canvas.style.cursor=hit.type==="resize"?(hit.sx===hit.sy?"nesw-resize":"nwse-resize"):hit.type==="crop"?"move":"grab";}return;}
    const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(Math.hypot(e.clientX-drag.startX,e.clientY-drag.startY)>3)drag.moved=true;
    if(isMap){
      if(drag.type==="resize"){
        const ex=m.mx+(e.clientX-rect.left-rect.width/2)/m.scale;
        const ny=m.my-(e.clientY-rect.top-rect.height/2)/m.scale;
        const side=clamp(Math.max(drag.sx*(ex-drag.anchorX),drag.sy*(ny-drag.anchorY))/1000,WMIN,WMAX);
        state.width=side;state.cx=drag.anchorX+drag.sx*side*500;state.cy=drag.anchorY+drag.sy*side*500;
      }else if(drag.type==="crop"){state.cx+=dx/m.scale;state.cy-=dy/m.scale;}
      else {camera.cx-=dx/m.scale;camera.cy+=dy/m.scale;}
      widthInput.value=widthSlider(state.width);widthText();allPointRasterKey="";
    }else if(drag.shift){
      const ppkm=Math.min(rect.width,rect.height)*.82/state.width;
      const du=dx/ppkm,dv=-dy/(ppkm*Math.sin(state.elev)),ca=Math.cos(state.theta),sa=Math.sin(state.theta);
      state.cx-=1000*(ca*du+sa*dv);state.cy-=1000*(-sa*du+ca*dv);
    }else{state.theta+=dx*.005;state.elev=clamp(state.elev+dy*.004,.25,1.3);}
    drag.x=e.clientX;drag.y=e.clientY;requestDraw();
  };
  canvas.onpointerup=e=>{
    if(!drag)return;const old=drag;drag=null;
    if(!old.moved){const r=canvas.getBoundingClientRect();inspect(e.clientX-r.left,e.clientY-r.top);}
    else if(isMap&&old.type!=="pan"||!isMap&&old.shift)scheduleFit();
    else {otherViewLink();draw();}
  };
  canvas.onpointercancel=()=>{if(!drag)return;const old=drag;drag=null;if(isMap&&old.type!=="pan")scheduleFit();else draw();};
  canvas.onwheel=e=>{
    e.preventDefault();
    if(isMap){camera.width=clamp(camera.width*Math.exp(e.deltaY*.001),WMIN*.4,WMAX*2);allPointRasterKey="";otherViewLink();draw();}
    else {state.width=clamp(state.width*Math.exp(e.deltaY*.001),WMIN,WMAX);widthInput.value=widthSlider(state.width);scheduleFit();}
  };
  if(byId("frameCrop"))byId("frameCrop").onclick=()=>{frameCrop();otherViewLink();draw();};
  if(byId("cropToView"))byId("cropToView").onclick=()=>{state.cx=camera.cx;state.cy=camera.cy;state.width=clamp(camera.width*.8,WMIN,WMAX);widthInput.value=widthSlider(state.width);scheduleFit();};
  if(isMap){
    frameCrop();
    const ce=Number(saved.get("ce")),cn=Number(saved.get("cn")),cw=Number(saved.get("cw"));
    if(saved.has("ce")&&saved.has("cn")&&saved.has("cw")&&Number.isFinite(ce)&&Number.isFinite(cn)&&Number.isFinite(cw)&&cw>0){camera.cx=ce;camera.cy=cn;camera.width=clamp(cw,WMIN*.4,WMAX*2);}
  }
  if(isMap&&window.AtlasLayers){window.AtlasLayers.init(()=>{otherViewLink();draw();});for(const id of ["layer-field","opacity-field"]){if(byId(id))byId(id).addEventListener("input",()=>{otherViewLink();draw();});}}
  updateHeightCopy();
  window.addEventListener("resize",draw);
  widthInput.value=widthSlider(state.width);widthText();scheduleFit();
  // Let the first interactive field paint before starting the much larger
  // full-capture location download. The preview points remain visible meanwhile.
  setTimeout(()=>loadAllLocations().catch(error=>{console.error("All-location display unavailable",error);}),800);
})().catch(error=>{
  document.getElementById("loading").textContent="Cannot load the measured place profiles: "+error.message;
  console.error(error);
});
