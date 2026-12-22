"use strict";
(async function () {
  const D = document, canvas = D.getElementById("field"), ctx = canvas.getContext("2d");
  const status = D.getElementById("readout"), fidelity = D.getElementById("fidelity");
  const cityBox = D.getElementById("city"), widthInput = D.getElementById("width");
  const profileBox = D.getElementById("profile"), loading = D.getElementById("loading");
  const isMap = /\/map(?:\.html)?\/?$/.test(location.pathname);
  const WMIN = 3, WMAX = 500;
  const state = { cx: 2660000, cy: 1190000, width: 360, theta: -0.34,
    elev: 0.72, colour: "local", height: "distinct", localK: 3, rarityRadius: 1, rarityRank: 2,
    points: true, mapPointSize: 1.55, chosen: -1 };
  const endpoint = "../../direction_atlas_r1024/photos/pages/";
  let n, dim, topN, east, north, size, support, scores, topIndex, topValue;
  let pointEast, pointNorth, pointCell, pointStarts;
  let fullEast, fullNorth, fullCell, fullWeight, fullStarts, fullMercEast, fullMercNorth;
  let fullMinEast, fullMaxEast, fullMinNorth, fullMaxNorth, fullLocationReceipt;
  let allPointRaster = null, allPointRasterKey = "", colourVersion = 0;
  let localAdvantage, localSupport;
  let rarityDistance, rarityCross, rarityAnalogue, rarityPercentile;
  const rarityRadii=[20,50,100,150],rarityRanks=[1,5,20];
  const localKValues = [32,64,128,256,512,1024];
  let visible = [], rgb = [], labs = [], heights = [], projected = [], drawn = [];
  let basis = [], viewMean = null, fullDistance = [], residual = [], fitTimer = null;
  let cityList = [];
  let mapHits = [], mercEast, mercNorth, pointMercEast, pointMercNorth, tileRedrawQueued = false;
  const R = 6378137, world = 2*Math.PI*R, tileCache = new Map();

  function byId(id) { return D.getElementById(id); }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function quantile(a, q) { const v = Array.from(a).sort((x, y) => x - y);
    return v[Math.min(v.length - 1, Math.floor(q * (v.length - 1)))]; }
  function sliderWidth(t) { return WMIN * Math.pow(WMAX / WMIN, t / 1000); }
  function widthSlider(w) { return 1000 * Math.log(w / WMIN) / Math.log(WMAX / WMIN); }
  function widthText() { byId("widthText").textContent = state.width >= 100 ?
    `${Math.round(state.width)} km` : `${state.width.toFixed(state.width < 10 ? 1 : 0)} km`; }
  function otherViewLink() {
    const link=byId("otherView");if(!link)return;
    const q=new URLSearchParams({e:state.cx.toFixed(1),n:state.cy.toFixed(1),width:state.width.toFixed(2),
      colour:state.colour,points:state.points?"on":"off",height:state.height,k:localKValues[state.localK],
      rr:rarityRadii[state.rarityRadius],rk:rarityRanks[state.rarityRank]});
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
  function scheduleFit() {
    clearTimeout(fitTimer); loading.style.display = "block";
    loading.textContent = "Fitting colours to the visible place profiles…";
    fitTimer = setTimeout(() => requestAnimationFrame(fitView), 100);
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
    const key=[isMap,width,height,state.cx.toFixed(1),state.cy.toFixed(1),state.width.toFixed(3),
      state.theta.toFixed(4),state.elev.toFixed(4),colourVersion].join("/");
    if(allPointRaster&&allPointRasterKey===key){ctx.drawImage(allPointRaster,0,0,w,h);return;}
    const rsum=new Uint32Array(width*height),gsum=new Uint32Array(width*height),bsum=new Uint32Array(width*height),weight=new Uint32Array(width*height);
    const cr=new Uint8Array(n),cg=new Uint8Array(n),cb=new Uint8Array(n);
    for(let i=0;i<visible.length;i++){
      const id=visible[i],parts=rgb[i].match(/\d+/g);
      cr[id]=Number(parts[0]);cg[id]=Number(parts[1]);cb[id]=Number(parts[2]);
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
        const p=iy*width+ix,wt=fullWeight[q];
        rsum[p]+=cr[id]*wt;gsum[p]+=cg[id]*wt;bsum[p]+=cb[id]*wt;weight[p]+=wt;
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
    const q = quantile(proj.map(v => Math.max(Math.abs(v[0]), Math.abs(v[1]), Math.abs(v[2]))), 0.99) || 1;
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
    chooseVisible();
    if (visible.length < 8) {
      rgb = []; labs = []; heights = []; projected = []; drawn = [];
      fidelity.textContent = "Too few observed place profiles in this square.";
      status.innerHTML = `<b>Insufficient observed coverage</b><br>${visible.length} place cells in this ${state.width.toFixed(1)} km square. Widen or move the view.`;
      loading.style.display = "none"; draw(); return;
    }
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
    const rarityOffset = id => id*rarityRadii.length*rarityRanks.length+state.rarityRadius*rarityRanks.length+state.rarityRank;
    const scalar = state.height === "distinct" ? fullDistance : state.height === "residual" ? residual :
      state.height === "local" ? visible.map(id => localAdvantage[id*localKValues.length+state.localK]) :
      visible.map(id => rarityPercentile[rarityOffset(id)]);
    if (state.height === "local") {
      // Fixed physical score scale across all views. A is bounded by [-0.5, 0.5].
      heights = scalar.map(v => state.width * (0.006 + 0.094 * clamp(v + 0.5, 0, 1)));
    } else if(state.height === "rarity") {
      // Corpus-relative rank of an actual 1,024-dimensional visual distance.
      heights=scalar.map(v=>state.width*(0.006+0.094*(Number.isFinite(v)?clamp(v,0,1):0)));
    } else {
      const bottom = quantile(scalar, .02), top = quantile(scalar, .98);
      heights = scalar.map(v => state.width * (0.006 + 0.094 * clamp((v-bottom)/(top-bottom || 1),0,1)));
    }
    const quality = measureFidelity();
    const r = Number.isFinite(quality.rho) ? quality.rho.toFixed(2) : "unavailable";
    fidelity.innerHTML = `<strong>${visible.length.toLocaleString()} observed place cells</strong><br>`+
      `Colour similarity vs delivered profile similarity: <strong>ρ ${r}</strong> across sampled pairs in this view.<br>`+
      `The closest-colour tenth has ${Math.round(100*quality.nearRatio)}% of the usual profile distance.<br>`+
      `Three colour coordinates show ${(100*shown/variance).toFixed(1)}% of the visible profile variation.<br>`+
      `<span class="fine">${(100*gamut).toFixed(1)}% of colours needed gamut adjustment. `+
      `Pairwise colour fidelity is descriptive; click to inspect individual places.</span>`;
    status.innerHTML = `<b>${state.width >= 100 ? "Swiss" : "Local"} visual ${isMap?"map":"field"}</b><br>`+
      `${visible.length.toLocaleString()} observed place cells${state.points ? ` · ${shownPointCount().toLocaleString()} ${fullStarts?"distinct photographed locations in these cells":"preview positions"}` : ""} · ${state.width.toFixed(state.width < 10 ? 1 : 0)} km square<br>`+
      `${state.colour === "local" ? "Colours refitted to this view" : "National colours held fixed"}`+
      (isMap?"":` · ${state.height === "distinct" ? "height = local distinctiveness" : state.height === "residual" ? "height = variation absent from colour" : state.height === "local" ? `height = geographic predictability pilot (${localKValues[state.localK]} analogues)` : `height = distant visual rarity pilot (≥${rarityRadii[state.rarityRadius]} km, ${rarityRanks[state.rarityRank]}th analogue)`}`);
    loading.style.display = "none";
    widthText();otherViewLink();draw();
  }
  function geometry() {
    const rect = canvas.getBoundingClientRect(), dpr = Math.min(devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width*dpr); canvas.height = Math.round(rect.height*dpr);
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
    // Swisstopo's approximate LV95 -> WGS84 formula is metre-accurate here;
    // the research scores and cell selection stay in EPSG:2056.
    const y=(e-2600000)/1e6, x=(n-1200000)/1e6;
    const lat=(16.9023892+3.238272*x-0.270978*y*y-0.002528*x*x-
      0.0447*y*y*x-0.0140*x*x*x)*100/36;
    const lon=(2.6779094+4.728982*y+0.791484*y*x+0.1306*y*x*x-
      0.0436*y*y*y)*100/36;
    const latRad=lat*Math.PI/180;
    return [R*lon*Math.PI/180,R*Math.log(Math.tan(Math.PI/4+latRad/2)),latRad];
  }
  function mapPixels(w,h) {
    const [mx,my,lat]=lv95ToMercator(state.cx,state.cy);
    const scale=Math.min(w,h)*.82*Math.cos(lat)/(state.width*1000);
    return {mx,my,scale};
  }
  function mapScreen(mx,my,w,h,m) {return [w/2+(mx-m.mx)*m.scale,h/2-(my-m.my)*m.scale];}
  function queueTileDraw() {
    if(tileRedrawQueued)return;
    tileRedrawQueued=true;requestAnimationFrame(()=>{tileRedrawQueued=false;draw();});
  }
  function drawMapTiles(w,h,m) {
    ctx.fillStyle="#101720";ctx.fillRect(0,0,w,h);
    const z=clamp(Math.round(Math.log2(world*m.scale/256)),0,18);
    const side=world/Math.pow(2,z), count=Math.pow(2,z);
    const left=m.mx-w/(2*m.scale), right=m.mx+w/(2*m.scale);
    const top=m.my+h/(2*m.scale), bottom=m.my-h/(2*m.scale);
    const xa=Math.max(0,Math.floor((left+world/2)/side));
    const xb=Math.min(count-1,Math.floor((right+world/2)/side));
    const ya=Math.max(0,Math.floor((world/2-top)/side));
    const yb=Math.min(count-1,Math.floor((world/2-bottom)/side));
    for(let x=xa;x<=xb;x++)for(let y=ya;y<=yb;y++) {
      const key=`${z}/${x}/${y}`;let tile=tileCache.get(key);
      if(!tile){tile=new Image();tile.crossOrigin="anonymous";tile.onload=queueTileDraw;
        tileCache.set(key,tile);
        tile.src=`https://basemaps.cartocdn.com/dark_nolabels/${key}.png?key=cb1_3oke_1_c75a074257d351051c0064e2`;
      }
      if(tile.complete&&tile.naturalWidth){
        const sx=w/2+(-world/2+x*side-m.mx)*m.scale;
        const sy=h/2-(world/2-y*side-m.my)*m.scale;
        const px=side*m.scale;
        ctx.drawImage(tile,sx,sy,px+.5,px+.5);
      }
    }
  }
  function drawMap(w,h) {
    const m=mapPixels(w,h);drawMapTiles(w,h,m);
    if(!visible.length||!rgb.length)return;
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
          ctx.fillRect(x-1.5,y-1.5,3,3);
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
      const radius=clamp(state.mapPointSize+size[id]*m.scale*.2,.9,5.5);
      ctx.fillStyle=rgb[i];ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);ctx.fill();
    }
    if(state.chosen>=0){
      const p=projected.find(q=>visible[q.i]===state.chosen);
      if(p){ctx.beginPath();ctx.arc(p.top[0],p.top[1],8,0,Math.PI*2);
        ctx.strokeStyle="#fff";ctx.lineWidth=1.6;ctx.stroke();}
    }
  }
  function draw() {
    if (!n) return;
    const {w,h}=geometry();
    ctx.clearRect(0,0,w,h);
    if(isMap){drawMap(w,h);return;}
    if (!visible.length || !heights.length) return;
    const ppkm = Math.min(w,h)*.82/state.width;
    const half=state.width*500, corners=[[-1,-1],[1,-1],[1,1],[-1,1]].map(([a,b]) =>
      projection(state.cx+a*half,state.cy+b*half,0,w,h,ppkm));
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
          const [x,y]=projection(pointEast[q],pointNorth[q],0,w,h,ppkm);
          if(x>=-2 && x<=w+2 && y>=-2 && y<=h+2) ctx.fillRect(x-1.25,y-1.25,2.5,2.5);
        }
      }
      ctx.globalAlpha=1;
    }
    projected = new Array(visible.length);
    for(let i=0;i<visible.length;i++) {
      const id=visible[i];projected[i]={base:projection(east[id],north[id],0,w,h,ppkm),
        top:projection(east[id],north[id],heights[i],w,h,ppkm), i};
    }
    drawn=projected.slice().sort((a,b)=>b.base[2]-a.base[2]);
    for(const p of drawn) {
      const id=visible[p.i], [x,y]=p.base, [tx,ty]=p.top;
      if(x < -5 || x > w+5 || ty < -5 || y > h+5)continue;
      ctx.strokeStyle=rgb[p.i];ctx.globalAlpha=.63;
      ctx.lineWidth=clamp(size[id]/1000*ppkm*.32,.8,3);
      ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(tx,ty);ctx.stroke();
      ctx.globalAlpha=1;ctx.fillStyle=rgb[p.i];ctx.beginPath();
      ctx.arc(tx,ty,clamp(1.05+size[id]/1000*ppkm*.12,1.05,3.2),0,Math.PI*2);ctx.fill();
    }
    ctx.globalAlpha=1;
    if(state.chosen>=0){
      const p=projected.find(q=>visible[q.i]===state.chosen);
      if(p){ctx.beginPath();ctx.arc(p.top[0],p.top[1],7,0,Math.PI*2);
        ctx.strokeStyle="#fff";ctx.lineWidth=1.5;ctx.stroke();}
    }
    ctx.fillStyle="#9eb4c9";ctx.font="12px Arial";
    ctx.fillText("Easting →",w-105,h-18);
    ctx.fillText("North ↑",15,22);
  }
  function inspect(x,y) {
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
    const ro=id*rarityRadii.length*rarityRanks.length+state.rarityRadius*rarityRanks.length+state.rarityRank;
    const analog=rarityAnalogue[id*rarityRadii.length*rarityRanks.length+state.rarityRadius*rarityRanks.length],analogText=analog>=0?
      `Closest distant visual analogue: LV95 E ${east[analog].toFixed(0)}, N ${north[analog].toFixed(0)}. <a href="map.html?e=${east[analog].toFixed(0)}&n=${north[analog].toFixed(0)}&width=15&points=on">View that place on the 2D map</a>.`:
      "No analogue was retrieved at this setting.";
    const items=[];
    for(let k=0;k<topN;k++) {
      const axis=topIndex[off+k]+1,value=topValue[off+k];
      items.push(`<a href="${endpoint}d${String(axis).padStart(3,"0")}.html" target="_blank">Direction ${axis}</a><span>${value>=0?"+":""}${value.toFixed(3)}</span>`);
    }
    profileBox.innerHTML=`<button id="closeProfile" style="float:right">×</button>`+
      `<h2>Measured place profile</h2><p>Mean photograph location: LV95 E ${east[id].toFixed(0)}, N ${north[id].toFixed(0)}<br>`+
      `${size[id].toFixed(0)} m cell · ${support[id].toLocaleString()} eligible photographs</p>`+
      `<p>Distance from this view's mean: <b>${fullDistance[best].toFixed(3)}</b><br>`+
      `Profile variation outside the three colour coordinates: <b>${residual[best].toFixed(3)}</b><br>`+
      `Geographic predictability pilot (${localKValues[state.localK]} analogues): <b>${localAdvantage[id*localKValues.length+state.localK].toFixed(3)}</b>, effective support ${localSupport[id*localKValues.length+state.localK].toFixed(0)}<br>`+
      `Distant visual rarity (≥${rarityRadii[state.rarityRadius]} km, rank ${rarityRanks[state.rarityRank]}): <b>${Number.isFinite(rarityPercentile[ro])?(100*rarityPercentile[ro]).toFixed(1)+"th percentile":"unsupported"}</b>, raw visual distance ${Number.isFinite(rarityDistance[ro])?rarityDistance[ro].toFixed(3):"unavailable"}, different-source distance ${Number.isFinite(rarityCross[ro])?rarityCross[ro].toFixed(3):"unsupported"}</p>`+
      `<p class="fine">${analogText} Percentiles rank measured place cells and do not set a semantic-match threshold.</p>`+
      `<p class="fine">Strongest measured directions relative to the national profile mean; signs follow the direction atlas.</p>`+
      `<div class="directions">${items.join("")}</div>`;
    byId("closeProfile").onclick=()=>{profileBox.style.display="none";state.chosen=-1;draw();};
    profileBox.style.display="block";
  }

  const [bin,cities,vbin,lbin,rbin] = await Promise.all([
    fetch("places.bin").then(r=>{if(!r.ok)throw new Error("places.bin unavailable");return r.arrayBuffer();}),
    fetch("cities.json").then(r=>r.json()),
    fetch("viewpoints.bin").then(r=>{if(!r.ok)throw new Error("viewpoints.bin unavailable");return r.arrayBuffer();}),
    fetch("localizability.bin").then(r=>{if(!r.ok)throw new Error("localizability.bin unavailable");return r.arrayBuffer();}),
    fetch("visual_recurrence.bin").then(r=>{if(!r.ok)throw new Error("visual_recurrence.bin unavailable");return r.arrayBuffer();})
  ]);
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
  cityList=cities;
  for(let i=0;i<cities.length;i++){
    const option=D.createElement("option");option.value=String(i);option.textContent=cities[i].name;cityBox.append(option);
  }
  const saved=new URLSearchParams(location.search);
  const ee=Number(saved.get("e")), nn=Number(saved.get("n")), ww=Number(saved.get("width"));
  if(saved.has("e")&&saved.has("n")&&saved.has("width")&&
     Number.isFinite(ee)&&Number.isFinite(nn)&&Number.isFinite(ww)&&
     ee>2400000&&ee<2900000&&nn>1000000&&nn<1400000){
    state.cx=ee;state.cy=nn;state.width=clamp(ww,WMIN,WMAX);
    if(saved.get("colour")==="national")state.colour="national";
    if(saved.get("points")==="off")state.points=false;
    if(["residual","local","rarity"].includes(saved.get("height")))state.height=saved.get("height");
    if(localKValues.includes(Number(saved.get("k"))))state.localK=localKValues.indexOf(Number(saved.get("k")));
    if(rarityRadii.includes(Number(saved.get("rr"))))state.rarityRadius=rarityRadii.indexOf(Number(saved.get("rr")));
    if(rarityRanks.includes(Number(saved.get("rk"))))state.rarityRank=rarityRanks.indexOf(Number(saved.get("rk")));
    byId("localK")?.setAttribute("value",String(state.localK));
    if(byId("localK"))byId("localK").value=String(state.localK);
    if(byId("localControl"))byId("localControl").style.display=state.height==="local"?"block":"none";
    if(byId("rarityControl"))byId("rarityControl").style.display=state.height==="rarity"?"block":"none";
    if(byId("rarityRadius"))byId("rarityRadius").value=String(state.rarityRadius);
    if(byId("rarityRank"))byId("rarityRank").value=String(state.rarityRank);
    const match=cities.findIndex(c=>Math.hypot(c.e-ee,c.n-nn)<2);
    if(match>=0)cityBox.value=String(match);
    markChoices("colourChoices","colour",state.colour);
    markChoices("pointChoices","points",state.points?"on":"off");
    markChoices("heightChoices","height",state.height);
  }
  cityBox.onchange=()=>{
    if(cityBox.value==="national") {state.cx=2660000;state.cy=1190000;state.width=360;}
    else {const c=cities[Number(cityBox.value)];state.cx=c.e;state.cy=c.n;state.width=15;}
    widthInput.value=widthSlider(state.width);state.chosen=-1;scheduleFit();
  };
  widthInput.oninput=()=>{state.width=sliderWidth(Number(widthInput.value));widthText();scheduleFit();};
  byId("presets").onclick=e=>{
    const b=e.target.closest("button[data-width]");if(!b)return;
    state.width=Number(b.dataset.width);widthInput.value=widthSlider(state.width);scheduleFit();
  };
  byId("colourChoices").onclick=e=>{
    const b=e.target.closest("button[data-colour]");if(!b)return;
    state.colour=b.dataset.colour;markChoices("colourChoices","colour",state.colour);scheduleFit();
  };
  byId("heightChoices").onclick=e=>{
    const b=e.target.closest("button[data-height]");if(!b)return;
    state.height=b.dataset.height;markChoices("heightChoices","height",state.height);
    byId("heightExplain").textContent=state.height==="distinct"?
      "Distance of the place's full measured profile from the mean profile of the displayed view. Taller means less typical here, not more complex terrain.":
      state.height==="residual" ? "Profile variation not shown by the three colour coordinates. Taller warns that the colour loses more of this place's measured information." :
      state.height==="local" ? "Geographic predictability: whether visual analogues are closer to the photographed place than a balanced geographic baseline." :
      "Distant visual rarity: how unlike the closest measured places beyond the selected geographic separation this place is. Taller means rarer; low means recurring.";
    if(byId("localControl"))byId("localControl").style.display=state.height==="local"?"block":"none";
    if(byId("rarityControl"))byId("rarityControl").style.display=state.height==="rarity"?"block":"none";
    scheduleFit();
  };
  if(byId("localK"))byId("localK").onchange=e=>{state.localK=Number(e.target.value);scheduleFit();};
  if(byId("rarityRadius"))byId("rarityRadius").onchange=e=>{state.rarityRadius=Number(e.target.value);scheduleFit();};
  if(byId("rarityRank"))byId("rarityRank").onchange=e=>{state.rarityRank=Number(e.target.value);scheduleFit();};
  byId("pointChoices").onclick=e=>{
    const b=e.target.closest("button[data-points]");if(!b)return;
    state.points=b.dataset.points==="on";markChoices("pointChoices","points",b.dataset.points);
    scheduleFit();
  };
  if(isMap&&byId("pointSize"))byId("pointSize").oninput=e=>{
    state.mapPointSize=Number(e.target.value)/100;
    byId("pointSizeText").textContent=state.mapPointSize.toFixed(1)+" px";
    draw();
  };
  let drag=null;
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag={x:e.clientX,y:e.clientY,shift:e.shiftKey||e.button===2,moved:false};};
  canvas.oncontextmenu=e=>e.preventDefault();
  canvas.onpointermove=e=>{
    if(!drag)return;const dx=e.clientX-drag.x,dy=e.clientY-drag.y;
    if(Math.abs(dx)+Math.abs(dy)>2)drag.moved=true;
    if(isMap){
      const rect=canvas.getBoundingClientRect(),m=mapPixels(rect.width,rect.height);
      const targetX=m.mx-dx/m.scale,targetY=m.my+dy/m.scale;
      // Invert the local map projection by two Newton steps; this keeps the
      // pan aligned to the basemap without making the web map an analysis unit.
      for(let j=0;j<2;j++){
        const [px,py]=lv95ToMercator(state.cx,state.cy);
        const [ex,ey]=lv95ToMercator(state.cx+100,state.cy);
        const [nx,ny]=lv95ToMercator(state.cx,state.cy+100);
        const a=(ex-px)/100,b=(nx-px)/100,c=(ey-py)/100,d=(ny-py)/100;
        const det=a*d-b*c;
        state.cx+=((targetX-px)*d-(targetY-py)*b)/det;
        state.cy+=((targetY-py)*a-(targetX-px)*c)/det;
      }
    }else if(drag.shift){
      const rect=canvas.getBoundingClientRect(),ppkm=Math.min(rect.width,rect.height)*.82/state.width;
      const du=dx/ppkm,dv=-dy/(ppkm*Math.sin(state.elev));
      const ca=Math.cos(state.theta),sa=Math.sin(state.theta);
      state.cx-=1000*(ca*du+sa*dv);state.cy-=1000*(-sa*du+ca*dv);
    }else{state.theta+=dx*.005;state.elev=clamp(state.elev+dy*.004,.25,1.3);}
    drag.x=e.clientX;drag.y=e.clientY;draw();
  };
  canvas.onpointerup=e=>{
    if(!drag)return;const moved=drag.moved,wasPan=drag.shift;drag=null;
    if(!moved){const r=canvas.getBoundingClientRect();inspect(e.clientX-r.left,e.clientY-r.top);}
    else if(wasPan||isMap)scheduleFit();
    else draw();
  };
  canvas.onwheel=e=>{e.preventDefault();state.width=clamp(state.width*Math.exp(e.deltaY*.001),WMIN,WMAX);
    widthInput.value=widthSlider(state.width);scheduleFit();};
  window.addEventListener("resize",draw);
  widthInput.value=widthSlider(state.width);widthText();scheduleFit();
  loadAllLocations().catch(error=>{console.error("All-location display unavailable",error);});
})().catch(error=>{
  document.getElementById("loading").textContent="Cannot load the measured place profiles: "+error.message;
  console.error(error);
});
