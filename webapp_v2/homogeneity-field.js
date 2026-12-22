/* Per-capture visual analogue dispersion in the existing landscape model. */
'use strict';
window.HomogeneityField=(()=>{
  const version=new URL(document.currentScript.src).searchParams.get('v')||'';
  let worker=null,callbacks={},renderId=0,inspectId=0,timer=null,wanted='',active=false;
  let ready=null,canvas=null,selection='',pending=null;
  function attach(config={}){callbacks=config;}
  function ensureWorker(){
    if(worker)return;
    worker=new Worker('/atlas/analogue-dispersion-worker.js?v='+version);
    worker.onmessage=({data})=>{
      if(data.type==='inspect'){
        if(data.id!==inspectId||!pending)return;
        const promise=pending;pending=null;
        data.error?promise.reject(Error(data.error)):promise.resolve(data);return;
      }
      if(data.id!==renderId||!active)return;
      if(data.error){canvas=null;ready=null;callbacks.onStatus?.('Resemblance map unavailable: '+data.error);callbacks.redraw?.();return;}
      if(data.type==='legend'){callbacks.onLegend?.(data);return;}
      if(data.type==='status'){callbacks.onStatus?.(data.message);return;}
      if(!data.pixels)return;
      canvas=document.createElement('canvas');canvas.width=data.width;canvas.height=data.height;
      canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data.pixels),data.width,data.height),0,0);
      ready=data;callbacks.onStatus?.('');callbacks.redraw?.();
    };
    worker.onerror=()=>{
      worker.terminate();worker=null;canvas=null;ready=null;++renderId;
      pending?.reject(Error('Area information could not load. Click the map to retry.'));pending=null;
      callbacks.onStatus?.('Resemblance map could not render. Switch the layer off and on to retry.');callbacks.redraw?.();
    };
  }
  function update(request){
    if(request.enabled===false){setEnabled(false);return;}active=true;
    const selected='visual-analogue-dispersion/'+(request.radiusKm??20)+'/'+(request.mode??'homogeneity');
    if(selected!==selection){selection=selected;canvas=null;ready=null;}
    const width=Math.max(1,Math.round(request.width)),height=Math.max(1,Math.round(request.height));
    const key=[selected,width,height,...request.bbox.map(n=>n.toFixed(2))].join('/');
    if(key===wanted)return;
    ensureWorker();wanted=key;clearTimeout(timer);const id=++renderId;
    worker.postMessage({type:'cancel',lane:'render'});
    callbacks.onStatus?.('Loading visual-analogue dispersion at photographed locations…');
    timer=setTimeout(()=>{if(active&&id===renderId)worker.postMessage({...request,type:'render',id,width,height});},140);
  }
  function draw(ctx,w,h,map,opacity=1){
    if(!active||!canvas||!ready||opacity<=0)return;
    const b=ready.bbox;ctx.save();ctx.globalAlpha=opacity;ctx.imageSmoothingEnabled=true;
    ctx.drawImage(canvas,w/2+(b[0]-map.mx)*map.scale,h/2-(b[3]-map.my)*map.scale,(b[2]-b[0])*map.scale,(b[3]-b[1])*map.scale);ctx.restore();
  }
  function setEnabled(value){active=!!value;if(!active){clearTimeout(timer);wanted='';++renderId;worker?.postMessage({type:'cancel',lane:'render'});callbacks.onStatus?.('');}}
  function inspect(request){
    ensureWorker();pending?.reject(Object.assign(Error('Selection changed'),{cancelled:true}));
    const id=++inspectId;return new Promise((resolve,reject)=>{pending={resolve,reject};worker.postMessage({...request,type:'inspect',id});});
  }
  function cancelInspection(){++inspectId;worker?.postMessage({type:'cancel',lane:'inspect'});pending?.reject(Object.assign(Error('Selection closed'),{cancelled:true}));pending=null;}
  return {attach,update,draw,setEnabled,inspect,cancelInspection};
})();
