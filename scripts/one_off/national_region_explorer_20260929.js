/* Exact EPSG:2056 image-space overlay on swisstopo's EPSG:2056 WMS. */
'use strict';
const E0=2483000,N0=1072000,E1=2834000,N1=1300000;
const levels={n:[30,100,300,1000,3000,10000],h:[1,2,3,5,7,10,15,20,30,50]};
const grid={n:[702,456,500],h:[351,228,1000]};
const el=id=>document.getElementById(id);
const map=el('map'),canvas=el('regions'),ctx=canvas.getContext('2d',{alpha:true});
const aerial=el('aerial'),family=el('family'),level=el('level'),cut=el('cut'),opacity=el('opacity');
let view={e:(E0+E1)/2,n:(N0+N1)/2,w:370000},pack=null,offscreen=null,request=0,drag=null;

function setMessage(s){el('loading').textContent=s;}
function currentExtent(){const h=view.w*canvas.height/canvas.width;return [view.e-view.w/2,view.n-h/2,view.e+view.w/2,view.n+h/2];}
function wmsUrl(){const b=currentExtent();const q=new URLSearchParams({SERVICE:'WMS',VERSION:'1.3.0',REQUEST:'GetMap',LAYERS:'ch.swisstopo.swissimage',STYLES:'',CRS:'EPSG:2056',BBOX:b.join(','),WIDTH:String(canvas.width),HEIGHT:String(canvas.height),FORMAT:'image/jpeg'});return 'https://wms.geo.admin.ch/?'+q;}
function resize(){const r=map.getBoundingClientRect();canvas.width=Math.max(1,Math.round(r.width));canvas.height=Math.max(1,Math.round(r.height));refreshBase();renderOverlay();}
function refreshBase(){const src=wmsUrl();aerial.src=src;setMessage(pack?'SWISSIMAGE · drag to pan, wheel to zoom':'Loading saved cuts…');}
function chooseLevel(){const opts=levels[family.value];level.innerHTML=opts.map(v=>`<option value="${v}">${family.value==='n'?`${v} images`:`${v} km`}</option>`).join('');level.value=family.value==='n'?'30':'5';el('level-label').firstChild.textContent=family.value==='n'?'Minimum images per local estimate ':'Gaussian smoothing width ';el('explanation').textContent=family.value==='n'?'The grid is fixed at 500 m. Increasing minimum image count widens the averaging footprint where needed; it does not enlarge grid cells. Low-support locations remain transparent.':'This is the original 1 km grid fitted in 1,024 directions. Colours use the shared first-256-direction frame; the control changes Gaussian smoothing width in kilometres, not image count.';loadLevel();}

async function loadLevel(){const ticket=++request, f=family.value,l=+level.value,key=f+l.toString().padStart(5,'0');pack=null;offscreen=null;ctx.clearRect(0,0,canvas.width,canvas.height);setMessage('Loading '+key+' saved cuts…');try{
 const [binary,meta]=await Promise.all([fetch(key+'.bin.gz'),fetch(key+'.json')]);
 if(!binary.ok||!meta.ok)throw Error('map data unavailable');
 const stream=binary.body.pipeThrough(new DecompressionStream('gzip'));
 const [buffer,palettes]=await Promise.all([new Response(stream).arrayBuffer(),meta.json()]);
 if(ticket!==request)return;
 const count=new DataView(buffer).getUint32(0,true),[w,h,cell]=grid[f];
 const cells=new Uint32Array(buffer,4,count),labels=new Uint16Array(buffer,4+count*4,199*count);
 if(labels.length!==199*count||!palettes.palette||palettes.palette.length!==199)throw Error('invalid saved-cut pack');
 pack={f,l,w,h,cell,count,cells,labels,palettes:palettes.palette};
 offscreen=document.createElement('canvas');offscreen.width=w;offscreen.height=h;
 renderCut();setMessage(`${cell} m cells · ${count.toLocaleString()} supported · drag to pan, wheel to zoom`);
 }catch(err){if(ticket===request)setMessage('Could not load map: '+err.message);}}

function renderCut(){if(!pack)return;const {w,h,count,cells,labels,palettes}=pack,k=+cut.value,row=k-2;
 const rgb=palettes[row],start=row*count;const oc=offscreen.getContext('2d');const image=oc.createImageData(w,h);const out=image.data;
 for(let i=0;i<count;i++){const cell=cells[i],label=labels[start+i],x=cell%w,y=h-1-Math.floor(cell/w),p=4*(y*w+x),c=3*label;out[p]=rgb[c];out[p+1]=rgb[c+1];out[p+2]=rgb[c+2];out[p+3]=255;}
 oc.putImageData(image,0,0);el('cut-value').textContent='K '+k;renderOverlay();}
function renderOverlay(){ctx.clearRect(0,0,canvas.width,canvas.height);if(!offscreen||!pack)return;const b=currentExtent(),unit=pack.cell;
 const sx=(b[0]-E0)/unit,sy=(N1-b[3])/unit,sw=(b[2]-b[0])/unit,sh=(b[3]-b[1])/unit;
 const ax=Math.max(0,sx),ay=Math.max(0,sy),bx=Math.min(pack.w,sx+sw),by=Math.min(pack.h,sy+sh);
 if(bx<=ax||by<=ay)return;
 const dx=(ax-sx)/sw*canvas.width,dy=(ay-sy)/sh*canvas.height,dw=(bx-ax)/sw*canvas.width,dh=(by-ay)/sh*canvas.height;
 ctx.imageSmoothingEnabled=false;ctx.drawImage(offscreen,ax,ay,bx-ax,by-ay,dx,dy,dw,dh);}
function pointWorld(x,y){const b=currentExtent();return [b[0]+x/canvas.width*(b[2]-b[0]),b[3]-y/canvas.height*(b[3]-b[1])];}
function zoom(x,y,factor){const [e,n]=pointWorld(x,y);view.w=Math.max(4000,Math.min(600000,view.w*factor));const [e2,n2]=pointWorld(x,y);view.e+=e-e2;view.n+=n-n2;refreshBase();renderOverlay();}

family.onchange=chooseLevel;level.onchange=loadLevel;cut.oninput=renderCut;
opacity.oninput=()=>{canvas.style.opacity=(+opacity.value/100).toString();el('opacity-value').textContent=opacity.value+'%';};opacity.oninput();
el('reset').onclick=()=>{view={e:(E0+E1)/2,n:(N0+N1)/2,w:370000};refreshBase();renderOverlay();};
map.addEventListener('wheel',ev=>{ev.preventDefault();const r=map.getBoundingClientRect();zoom(ev.clientX-r.left,ev.clientY-r.top,ev.deltaY<0?.76:1.32);},{passive:false});
map.addEventListener('pointerdown',ev=>{drag={x:ev.clientX,y:ev.clientY,e:view.e,n:view.n};map.setPointerCapture(ev.pointerId);map.classList.add('dragging');});
map.addEventListener('pointermove',ev=>{if(!drag)return;view.e=drag.e-(ev.clientX-drag.x)*view.w/canvas.width;view.n=drag.n+(ev.clientY-drag.y)*view.w/canvas.width;renderOverlay();});
map.addEventListener('pointerup',ev=>{if(!drag)return;drag=null;map.classList.remove('dragging');refreshBase();});
map.addEventListener('pointercancel',()=>{drag=null;map.classList.remove('dragging');});
new ResizeObserver(resize).observe(map);chooseLevel();
