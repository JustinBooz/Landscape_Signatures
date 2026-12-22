/* Viewport adapter for released axis scores at photographed locations. */
'use strict';
window.AxisField=(()=>{
  const version=new URL(document.currentScript.src).searchParams.get('v')||'';
  let worker=null,callbacks={},ticket=0,timer=null,wanted='',active=false;
  let ready=null,canvas=null,selection='';
  let inspectId=0,pending=null;
  const status=text=>callbacks.onStatus?.(text);
  function attach(config={}){callbacks=config;}
  function ensureWorker(){
    if(worker)return;
    worker=new Worker('/atlas/axis-field-worker.js?v='+version);
    worker.onmessage=event=>{
      const data=event.data;
      if(data.type==='inspect'){
        if(data.id!==inspectId||!pending)return;
        const p=pending;pending=null;data.error?p.reject(Error(data.error)):p.resolve(data);return;
      }
      if(!active||data.id!==ticket)return;
      if(data.error){ready=null;canvas=null;status('Direction map unavailable: '+data.error);callbacks.redraw?.();return;}
      if(data.type==='status'){status(data.message);return;}
      if(!data.pixels)return;
      canvas=document.createElement('canvas');canvas.width=data.width;canvas.height=data.height;
      canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(data.pixels),data.width,data.height),0,0);
      ready=data;status(data.available===0?'No photographed locations in this view.':'');callbacks.onResult?.(data);callbacks.redraw?.();
    };
    worker.onerror=()=>{worker.terminate();worker=null;ready=null;canvas=null;++ticket;pending?.reject(Error('Direction information unavailable'));pending=null;status('Direction map could not render. Switch the layer off and on to retry.');callbacks.redraw?.();};
  }
  function update(request){
    if(request.enabled===false){setEnabled(false);return;}
    active=true;
    const selected=request.axis+'/'+request.mode;
    // Never leave a previous direction or evidence mode painted under new labels.
    if(selection!==selected){selection=selected;canvas=null;ready=null;}
    const width=Math.max(1,Math.round(request.width)),height=Math.max(1,Math.round(request.height));
    const key=[selected,width,height,...request.bbox.map(n=>n.toFixed(2))].join('/');
    if(key===wanted)return;
    ensureWorker();
    wanted=key;clearTimeout(timer);const id=++ticket;
    worker.postMessage({type:'cancel',id});
    status('Loading direction '+request.axis+' at photographed locations…');
    timer=setTimeout(()=>{
      if(active&&id===ticket)worker.postMessage({...request,id,width,height});
    },140);
  }
  function draw(ctx,w,h,map,opacity=1){
    if(!active||!ready||!canvas||opacity<=0)return;
    const b=ready.bbox;
    ctx.save();ctx.globalAlpha=opacity;ctx.imageSmoothingEnabled=true;
    ctx.drawImage(canvas,w/2+(b[0]-map.mx)*map.scale,h/2-(b[3]-map.my)*map.scale,
      (b[2]-b[0])*map.scale,(b[3]-b[1])*map.scale);ctx.restore();
  }
  function setEnabled(value){
    active=!!value;
    if(!active){clearTimeout(timer);wanted='';++ticket;worker?.postMessage({type:'cancel',id:ticket});status('');}
  }
  function cancelInspection(){++inspectId;worker?.postMessage({type:'cancel-inspection'});pending?.reject(Object.assign(Error('Selection changed'),{cancelled:true}));pending=null;}
  function inspect(request){ensureWorker();cancelInspection();const id=++inspectId;return new Promise((resolve,reject)=>{pending={resolve,reject};worker.postMessage({...request,type:'inspect',id});});}
  return {attach,update,draw,setEnabled,inspect,cancelInspection,getResult:()=>ready};
})();
