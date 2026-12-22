/* Rank frozen directions by exact observed 500 m cell variation in the view. */
'use strict';
const BASE='/atlas/directions/';
let meta=null;
const cache=new Map();
const half=new Float32Array(65536);
for(let bits=0;bits<65536;bits++){
  const sign=(bits&32768)?-1:1,exponent=(bits>>>10)&31,mantissa=bits&1023;
  half[bits]=sign*(exponent===0?mantissa*2**-24:exponent===31?(mantissa?NaN:Infinity):(1024+mantissa)*2**(exponent-25));
}
async function init(){if(!meta){const response=await fetch(BASE+'DIRECTIONS.json');if(!response.ok)throw Error('direction index unavailable');meta=await response.json();}return meta;}
async function strip(j){
  if(cache.has(j))return cache.get(j);
  const item=meta.strips[j],response=await fetch(BASE+item.file);
  if(!response.ok)throw Error('direction cells unavailable');
  const data=await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const view=new DataView(data),count=view.getUint32(0,true);
  if(count!==item.cells||data.byteLength!==4+count*meta.record_bytes)throw Error('invalid direction cells');
  cache.set(j,view);while(cache.size>6)cache.delete(cache.keys().next().value);
  return view;
}
function rank(variance,cells){
  const total=variance.reduce((a,b)=>a+b,0);
  const indices=Array.from({length:variance.length},(_,i)=>i);
  indices.sort((a,b)=>variance[b]-variance[a]||a-b);
  return {cells,total,axes:indices.slice(0,24).map(i=>({axis:i+1,share:total>0?variance[i]/total:0}))};
}
async function run(request){
  const m=await init();const [west,south,east,north]=request.bbox;
  if(east-west>35000){const national=m.national;postMessage({id:request.id,scope:'national',...rank(national.variance,national.cells)});return;}
  const first=Math.max(0,Math.floor((west-m.strip_west)/m.strip_width_m));
  const last=Math.min(m.strips.length-1,Math.floor((east-m.strip_west)/m.strip_width_m));
  const sum=new Float64Array(m.axis_count),square=new Float64Array(m.axis_count);
  let count=0;
  for(let j=first;j<=last;j++){
    const view=await strip(j),rows=view.getUint32(0,true);
    for(let row=0;row<rows;row++){
      const start=4+row*m.record_bytes,e=view.getFloat32(start,true),n=view.getFloat32(start+4,true);
      if(e<west||e>=east||n<south||n>=north)continue;
      for(let axis=0;axis<m.axis_count;axis++){
        const value=half[view.getUint16(start+8+axis*2,true)];
        sum[axis]+=value;square[axis]+=value*value;
      }
      count++;
    }
  }
  if(count<4){postMessage({id:request.id,scope:'local',cells:count,total:0,axes:[]});return;}
  const variance=new Float64Array(m.axis_count);
  for(let i=0;i<variance.length;i++)variance[i]=Math.max(0,square[i]/count-(sum[i]/count)**2);
  postMessage({id:request.id,scope:'local',...rank(variance,count)});
}
onmessage=event=>run(event.data).catch(error=>postMessage({id:event.data.id,error:String(error)}));
