/* Exact stored city Ward cuts; diagnostic sprites remain at their saved cuts. */
(async function(){
 'use strict';
 const listing=await (await fetch('cuts/cuts.json')).json();
 const cuts=listing.K,slider=document.getElementById('k-slider'),display=document.getElementById('k-display');
 const published=[5,10,20,50,100,200,500],cache=new Map();let sequence=0;
 const originalDraw=draw;
 async function getPack(n){
  if(cache.has(n))return cache.get(n);
  const task=(async()=>{const root='cuts/n'+String(n).padStart(5,'0');
   const [binary,meta]=await Promise.all([fetch(root+'.bin.gz'),fetch(root+'.json')]);
   if(!binary.ok||!meta.ok)throw Error('city cut data missing');
   const [buffer,description]=await Promise.all([new Response(binary.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer(),meta.json()]);
   const count=new DataView(buffer).getUint32(0,true);
   return {count,cells:new Uint32Array(buffer,4,count),labels:new Uint16Array(buffer,4+count*4,description.K.length*count),palette:description.palette,K:description.K};
  })();cache.set(n,task);return task;
 }
 async function exact(ticket,k,n,width,near){try{
  const pack=await getPack(n);if(ticket!==sequence)return;
  const row=pack.K.indexOf(k);if(row<0)throw Error('cut not saved');
  const source=document.createElement('canvas');source.width=580;source.height=580;
  const sc=source.getContext('2d');const im=sc.createImageData(580,580),out=im.data;
  const rgb=pack.palette[row],start=row*pack.count;
  for(let i=0;i<pack.count;i++){
   const cell=pack.cells[i],lab=pack.labels[start+i],p=4*((579-Math.floor(cell/580))*580+cell%580),c=3*lab;
   out[p]=rgb[c];out[p+1]=rgb[c+1];out[p+2]=rgb[c+2];out[p+3]=255;
  }
  sc.putImageData(im,0,0);
  const crop=data[n+'_'+near+'_'+width].crop;
  for(const id of ['c0','overlay-regions']){
   const target=document.getElementById(id);target.width=crop[2];target.height=crop[3];
   const tc=target.getContext('2d');tc.imageSmoothingEnabled=false;
   if(id==='c0'){tc.fillStyle='#2e3438';tc.fillRect(0,0,target.width,target.height);}
   tc.drawImage(source,crop[0],crop[1],crop[2],crop[3],0,0,target.width,target.height);
  }
  updateOverlay();
  document.getElementById('range0').textContent='Exact saved hierarchy cut K '+k+' · measured profile colours · 50 m grid.';
  const s=data[n+'_'+near+'_'+width].stats,present=new Set();
  for(let i=0;i<pack.count;i++){
   const cell=pack.cells[i],x=cell%580,y=579-Math.floor(cell/580);
   if(x>=crop[0]&&x<crop[0]+crop[2]&&y>=crop[1]&&y<crop[1]+crop[3])present.add(pack.labels[start+i]);
  }
  document.getElementById('stats').textContent=(s.lattice_cells < (width*1000/50)**2?'PARTIAL FIELD COVERAGE. ':'')+
    s.images.toLocaleString()+' photographs · '+s.supported_cells.toLocaleString()+'/'+s.lattice_cells.toLocaleString()+
    ' supported cells · '+present.size+' labels present at exact K '+k+' · median estimate side '+s.median_estimate_side_m+' m'+
    (k!==near?' · other diagnostic panels use nearest published K '+near+'.':'');
 }catch(err){if(ticket===sequence)document.getElementById('range0').textContent='Exact cut unavailable: '+err.message;}}
 draw=function(){
  const k=cuts[+slider.value],n=+document.getElementById('support').value,width=document.getElementById('width').value;
  const near=published.reduce((best,v)=>Math.abs(Math.log(v/k))<Math.abs(Math.log(best/k))?v:best,published[0]);
  window.exactCityK=k;display.textContent='K '+k;
  document.getElementById('k').value=String(near);
  originalDraw();exact(++sequence,k,n,width,near);
 };
 document.querySelectorAll('#width,#support').forEach(e=>e.onchange=draw);
 slider.oninput=draw;
 draw();
})().catch(err=>{const node=document.getElementById('k-display');if(node)node.textContent='Cut data unavailable: '+err.message;});
