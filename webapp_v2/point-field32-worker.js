/* Adaptive point colours: local PCA over spatially balanced photographed views. */
'use strict';
const BASE='/atlas/point_field32/';
let receipt=null;
const cache=new Map();
const half=new Float32Array(65536);
for(let bits=0;bits<65536;bits++){
  const sign=bits&32768?-1:1,exponent=bits>>>10&31,mantissa=bits&1023;
  half[bits]=sign*(exponent===0?mantissa*2**-24:exponent===31?(mantissa?NaN:Infinity):(1024+mantissa)*2**(exponent-25));
}
async function init(){if(!receipt){const result=await fetch(BASE+'POINT_FIELD32.json');if(!result.ok)throw Error('photograph field index unavailable');receipt=await result.json();}return receipt;}
async function strip(j){
  if(cache.has(j))return cache.get(j);
  const item=receipt.strips[j];
  const views=await Promise.all(item.parts.map(async part=>{
    const response=await fetch(BASE+part.file);
    if(!response.ok)throw Error('photograph field unavailable');
    const buffer=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    if(buffer.byteLength!==part.points*receipt.record_bytes)throw Error('invalid photograph field payload');
    return new DataView(buffer);
  }));
  cache.set(j,views);
  while(cache.size>8)cache.delete(cache.keys().next().value);
  return views;
}
function eigenvectors(cov){
  const result=[];let matrix=cov.slice();
  for(let component=0;component<3;component++){
    let vector=new Float64Array(32);vector[component]=1;
    for(let iter=0;iter<60;iter++){
      const next=new Float64Array(32);
      for(let a=0;a<32;a++)for(let b=0;b<32;b++)next[a]+=matrix[a*32+b]*vector[b];
      const length=Math.hypot(...next);if(length<1e-12)break;
      for(let a=0;a<32;a++)next[a]/=length;
      vector=next;
    }
    let eigenvalue=0;for(let a=0;a<32;a++)for(let b=0;b<32;b++)eigenvalue+=vector[a]*matrix[a*32+b]*vector[b];
    let anchor=0;for(let a=1;a<32;a++)if(Math.abs(vector[a])>Math.abs(vector[anchor]))anchor=a;
    if(vector[anchor]<0)for(let a=0;a<32;a++)vector[a]*=-1;
    result.push(vector);
    for(let a=0;a<32;a++)for(let b=0;b<32;b++)matrix[a*32+b]-=eigenvalue*vector[a]*vector[b];
  }
  return result;
}
function color(p,scale){
  // Isotropic local coordinates in Oklab: nearby projected profiles have nearby colours.
  const L=.68+p[2]*scale,a=p[0]*scale,b=p[1]*scale;
  const l=(L+.3963377774*a+.2158037573*b)**3;
  const m=(L-.1055613458*a-.0638541728*b)**3;
  const s=(L-.0894841775*a-1.2914855480*b)**3;
  const enc=v=>Math.max(0,Math.min(255,Math.round(255*(v<=.0031308?12.92*v:1.055*Math.max(0,v)**(1/2.4)-.055))));
  return [enc(4.0767416621*l-3.3077115913*m+.2309699292*s),enc(-1.2684380046*l+2.6097574011*m-.3413193965*s),enc(-.0041960863*l-.7034186147*m+1.7076147010*s)];
}
async function render(request){
  const receipt=await init(),{id,bbox,width,height}=request;
  const [west,south,east,north]=bbox;
  // Preserve the viewport aspect ratio so a rendering pixel has the same
  // geographic footprint in both directions.
  const renderScale=Math.min(1,1800/width,1500/height);
  const w=Math.max(1,Math.round(width*renderScale)),h=Math.max(1,Math.round(height*renderScale));
  const first=Math.max(0,Math.floor((west-receipt.strip_west)/receipt.strip_width_m));
  const last=Math.min(receipt.strips.length-1,Math.floor((east-receipt.strip_west)/receipt.strip_width_m));
  const arrays=(await Promise.all(Array.from({length:Math.max(0,last-first+1)},(_,i)=>strip(first+i)))).flat();
  // Each occupied 100 m display neighbourhood contributes one local fitting
  // observation, preventing a dense capture sequence from setting the palette.
  const fitting=new Map();let points=0;
  for(const view of arrays){
    for(let offset=0;offset<view.byteLength;offset+=receipt.record_bytes){
      const e=view.getFloat32(offset,true),n=view.getFloat32(offset+4,true);
      if(e<west||e>=east||n<south||n>=north)continue;
      const key=Math.floor(e/100)*100000+Math.floor(n/100);
      let row=fitting.get(key);if(!row){row=new Float64Array(33);fitting.set(key,row);}
      row[32]++;for(let a=0;a<32;a++)row[a]+=half[view.getUint16(offset+8+a*2,true)];
      points++;
    }
  }
  if(points<12||fitting.size<4){postMessage({id,bbox,width:w,height:h,pixels:new Uint8ClampedArray(w*h*4).buffer,points,support:fitting.size});return;}
  const mean=new Float64Array(32),cov=new Float64Array(1024),count=fitting.size;
  for(const row of fitting.values())for(let a=0;a<32;a++)mean[a]+=row[a]/row[32]/count;
  const sample=[];
  for(const row of fitting.values()){
    const centered=new Float64Array(32);for(let a=0;a<32;a++)centered[a]=row[a]/row[32]-mean[a];
    sample.push(centered);
    for(let a=0;a<32;a++)for(let b=0;b<32;b++)cov[a*32+b]+=centered[a]*centered[b]/count;
  }
  const basis=eigenvectors(cov);
  const scales=[];for(const row of sample){const projected=basis.map(vector=>vector.reduce((sum,value,a)=>sum+value*row[a],0));scales.push(Math.max(...projected.map(Math.abs)));}
  scales.sort((a,b)=>a-b);const q=scales[Math.floor(.98*(scales.length-1))]||1;
  const scale=Math.min(2,.16/q);
  const size=w*h,mass=new Float32Array(size),sum=basis.map(()=>new Float32Array(size));
  for(const view of arrays){
    for(let offset=0;offset<view.byteLength;offset+=receipt.record_bytes){
      const e=view.getFloat32(offset,true),n=view.getFloat32(offset+4,true);
      if(e<west||e>=east||n<south||n>=north)continue;
      const x=Math.floor((e-west)/(east-west)*w),y=Math.floor((north-n)/(north-south)*h);
      if(x<0||x>=w||y<0||y>=h)continue;
      const pixel=y*w+x;mass[pixel]++;
      for(let a=0;a<32;a++){
        const value=half[view.getUint16(offset+8+a*2,true)]-mean[a];
        for(let k=0;k<3;k++)sum[k][pixel]+=value*basis[k][a];
      }
    }
  }
  // Keep each capture in its own screen pixel. Multiple captures in that
  // pixel still share a measured colour; no screen-space blur is applied.
  const m=mass,fields=sum;
  const pixels=new Uint8ClampedArray(size*4);
  for(let pixel=0;pixel<size;pixel++){
    if(m[pixel]===0)continue;
    const projected=fields.map(values=>values[pixel]/m[pixel]);
    const rgb=color(projected,scale),position=4*pixel;
    pixels[position]=rgb[0];pixels[position+1]=rgb[1];pixels[position+2]=rgb[2];
    pixels[position+3]=Math.round(255*(1-Math.exp(-1.4*m[pixel])));
  }
  postMessage({id,bbox,width:w,height:h,pixels:pixels.buffer,points,support:fitting.size},[pixels.buffer]);
}
onmessage=event=>render(event.data).catch(error=>postMessage({id:event.data.id,error:String(error)}));
