/* RETIRED 2026-10-09: historical prototype, excluded from the public build.
   Its fixed blue colour offset was rejected. The active city renderer is
   ../point-field32-worker.js; the national renderer is ../build_point_gradient.py.
   Preserve this file only as the record of the withdrawn display. */
'use strict';
const BASE='/atlas/point_field/';
const cache=new Map();
let receipt=null;
async function strip(j){
  if(cache.has(j))return cache.get(j);
  const item=receipt.strips[j],response=await fetch(BASE+item.file);
  if(!response.ok)throw Error('photograph strip unavailable');
  const raw=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  if(raw.byteLength!==item.points*20)throw Error('photograph strip has the wrong length');
  const data=new Float32Array(raw);
  cache.set(j,data);
  while(cache.size>5)cache.delete(cache.keys().next().value);
  return data;
}
function box(source,w,h,r,horizontal){
  const out=new Float32Array(source.length);
  const normalization=1/(2*r+1);
  if(horizontal){
    for(let y=0;y<h;y++){
      const row=y*w;let sum=0;
      for(let x=0;x<=r&&x<w;x++)sum+=source[row+x];
      for(let x=0;x<w;x++){
        out[row+x]=sum*normalization;
        if(x-r>=0)sum-=source[row+x-r];
        if(x+r+1<w)sum+=source[row+x+r+1];
      }
    }
  }else{
    for(let x=0;x<w;x++){
      let sum=0;
      for(let y=0;y<=r&&y<h;y++)sum+=source[y*w+x];
      for(let y=0;y<h;y++){
        out[y*w+x]=sum*normalization;
        if(y-r>=0)sum-=source[(y-r)*w+x];
        if(y+r+1<h)sum+=source[(y+r+1)*w+x];
      }
    }
  }
  return out;
}
function smooth(source,w,h,r){
  for(let pass=0;pass<3;pass++)source=box(box(source,w,h,r,true),w,h,r,false);
  return source;
}
function colour(p0,p1,p2,mean,scale){
  const L=.60+(p2-mean[2])*scale,a=(p0-mean[0])*scale,b=-.120+(p1-mean[1])*scale;
  const l=(L+.3963377774*a+.2158037573*b)**3;
  const m=(L-.1055613458*a-.0638541728*b)**3;
  const s=(L-.0894841775*a-1.2914855480*b)**3;
  const enc=v=>Math.max(0,Math.min(255,Math.round(255*(v<=.0031308?12.92*v:1.055*Math.max(0,v)**(1/2.4)-.055))));
  return [enc(4.0767416621*l-3.3077115913*m+.2309699292*s),
          enc(-1.2684380046*l+2.6097574011*m-.3413193965*s),
          enc(-.0041960863*l-.7034186147*m+1.7076147010*s)];
}
async function render(request){
  const {id,bbox,width,height}=request;
  if(!receipt){
    const response=await fetch(BASE+'POINT_GRADIENT.json');
    if(!response.ok)throw Error('point-field receipt unavailable');
    receipt=await response.json();
  }
  const [west,south,east,north]=bbox;
  const w=Math.min(1800,Math.max(1,Math.round(width)));
  const h=Math.min(1500,Math.max(1,Math.round(height)));
  const first=Math.max(0,Math.floor((west-receipt.strip_west)/receipt.strip_width_m));
  const last=Math.min(receipt.strips.length-1,Math.floor((east-receipt.strip_west)/receipt.strip_width_m));
  const arrays=await Promise.all(Array.from({length:Math.max(0,last-first+1)},(_,i)=>strip(first+i)));
  const n=w*h,mass=new Float32Array(n),p0=new Float32Array(n),p1=new Float32Array(n),p2=new Float32Array(n);
  const values=[];let observed=0;const totals=[0,0,0];
  for(const arr of arrays){
    for(let i=0;i<arr.length;i+=5){
      const e=arr[i],northing=arr[i+1];
      if(e<west||e>=east||northing<south||northing>=north)continue;
      const x=Math.floor((e-west)/(east-west)*w),y=Math.floor((north-northing)/(north-south)*h);
      if(x<0||x>=w||y<0||y>=h)continue;
      const pos=y*w+x;mass[pos]++;p0[pos]+=arr[i+2];p1[pos]+=arr[i+3];p2[pos]+=arr[i+4];
      observed++;
      totals[0]+=arr[i+2];totals[1]+=arr[i+3];totals[2]+=arr[i+4];
      if(observed%97===0&&values.length<30000)values.push([arr[i+2],arr[i+3],arr[i+4]]);
    }
  }
  // The display kernel follows a small real-world neighbourhood. It blends
  // nearby photographs while leaving unsupported areas transparent.
  const radius=Math.min(18,Math.max(4,Math.round(75/((east-west)/w))));
  const alphaScale=.008*(4/radius)**2;
  const m=smooth(mass,w,h,radius),a=smooth(p0,w,h,radius),b=smooth(p1,w,h,radius),c=smooth(p2,w,h,radius);
  const global=receipt.colour.mean_projection;
  let mean=global,scale=receipt.colour.scale;
  if(values.length>30){
    const local=totals.map(v=>v/observed);
    mean=local.map((v,j)=>.5*v+.5*global[j]);
    const deviations=values.map(row=>Math.max(...row.map((v,j)=>Math.abs(v-mean[j]))));
    deviations.sort((x,y)=>x-y);
    const q=deviations[Math.floor(.98*(deviations.length-1))];
    scale=Math.min(receipt.colour.scale*1.3,Math.max(receipt.colour.scale,.135/Math.max(q,.000001)));
  }
  const pixels=new Uint8ClampedArray(n*4);
  for(let i=0;i<n;i++){
    if(m[i]<.0001)continue;
    const rgb=colour(a[i]/m[i],b[i]/m[i],c[i]/m[i],mean,scale),at=4*i;
    pixels[at]=rgb[0];pixels[at+1]=rgb[1];pixels[at+2]=rgb[2];
    pixels[at+3]=Math.min(255,Math.round(255*(1-Math.exp(-m[i]/alphaScale))));
  }
  postMessage({id,bbox,width:w,height:h,pixels:pixels.buffer,points:observed},[pixels.buffer]);
}
onmessage=event=>render(event.data).catch(error=>postMessage({id:event.data.id,error:String(error)}));
