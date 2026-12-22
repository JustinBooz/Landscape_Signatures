'use strict';
const $=s=>document.querySelector(s);
let run=null,result=null,source=0,target=0,cell=null,view='matches',timer=null,version=0;
const imageCache=new Map();
function text(sel,value){$(sel).textContent=value??'';}
function error(message){text('#error',message);$('#error').hidden=!message;}
async function api(url,options){const r=await fetch(url,options);const data=await r.json();if(!r.ok)throw Error(typeof data.detail==='string'?data.detail:'Request failed');return data;}
function photoURL(i,original=false){return `/api/runs/${run}/image/${i}${original?'?original=true':''}`;}
function loadPhoto(i){const url=photoURL(i);if(!imageCache.has(url))imageCache.set(url,new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(Error('Could not load photograph'));im.src=url;}));return imageCache.get(url);}
function names(){return result?.images||[];}
function chosen(){return names().find(x=>x.id===source);}
function col(t){t=Math.max(0,Math.min(1,t));const stops=[[48,67,91],[57,127,120],[228,231,141]];let a=t<.5?stops[0]:stops[1],b=t<.5?stops[1]:stops[2],f=t<.5?t*2:(t-.5)*2;return a.map((v,i)=>Math.round(v+(b[i]-v)*f));}
function paint(canvas,image,values=null,range=[-1,1],support=null,cross=null){const ctx=canvas.getContext('2d');ctx.clearRect(0,0,518,518);ctx.drawImage(image,0,0,518,518);const alpha=Number($('#opacity').value);
 for(let i=0;i<1089;i++){const x=(i%33)*518/33,y=Math.floor(i/33)*518/33,w=518/33+.5;
  if(support&&!support[i]){ctx.fillStyle='rgba(242,242,237,.75)';ctx.fillRect(x,y,w,w);continue;}
  if(values&&values[i]!==null&&Number.isFinite(values[i])){const [r,g,b]=col((values[i]-range[0])/(range[1]-range[0]||1));ctx.fillStyle=`rgba(${r},${g},${b},${alpha})`;ctx.fillRect(x,y,w,w);}
 }
 if(cross!==null){const x=(cross%33)*518/33,y=Math.floor(cross/33)*518/33;ctx.lineWidth=3;ctx.strokeStyle='#fff';ctx.strokeRect(x-1,y-1,518/33+2,518/33+2);ctx.lineWidth=1;ctx.strokeStyle='#203827';ctx.strokeRect(x-3,y-3,518/33+6,518/33+6);}
}
function limits(values,cos=false){if(cos)return[-1,1];const a=values.filter(x=>x!==null&&Number.isFinite(x));return a.length?[Math.min(...a),Math.max(...a)]:[0,1];}
function scale(r,label){text('#scale-low',r[0].toFixed(2));text('#scale-high',r[1].toFixed(2));text('#right-meta',label);}
function score(x){return Number.isFinite(x)?x.toFixed(3):'—';}
async function render(){if(!result)return;const ticket=++version;const item=chosen(),model=$('#model').value,rec=item.models?.[model];
 $('#space-control').hidden=view!=='matches';$('#target-control').hidden=view!=='matches';$('#layer-control').hidden=view!=='reconstruction';$('#slot-control').hidden=view!=='slots';
 document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b.dataset.view===view));
 document.querySelectorAll('.thumb').forEach(b=>b.classList.toggle('active',Number(b.dataset.id)===source));
 $('#original').href=photoURL(source,true);text('#left-caption',`${item.name} · model centre crop`);text('#patch-label',cell===null||view!=='matches'?'':`Patch ${Math.floor(cell/33)+1}, ${cell%33+1}`);
 text('#content-score',score(rec?.metrics.content_cosine));text('#scene-score',score(rec?.metrics.scene_cosine));text('#hidden-score',score(rec?.metrics.masked_scene_cosine));text('#support-score',item.support?`${(100*item.support.filter(Boolean).length/1089).toFixed(1)}%`:'Excluded');
 text('#identity',`${item.geometry}. Model: ${result.model.name}, selected epoch ${result.model.best_epoch}. SHA256 ${result.model.sha256.slice(0,16)}…`);
 const left=await loadPhoto(source);if(ticket!==version)return;paint($('#left'),left,null,[-1,1],item.support,view==='matches'?cell:null);
 $('#empty-result').hidden=!!rec;
 if(!rec){paint($('#right'),left);text('#empty-result',item.reason||'This crop was not admitted by the exterior mask.');text('#view-help','Excluded crops remain visible; no model output is invented.');text('#left-title','Original crop');text('#right-title','No admitted representation');text('#right-caption',`Exterior cells: ${item.exterior_cells8}/64 · uncertain: ${item.uncertain_cells8}/64`);scale([0,1],'');return;}
 if(view==='matches'){
  text('#left-title','Click a retained patch');text('#right-title','Where does it match?');const space=$('#space').value;
  const help={content:'Content compares the visual identity of patches. Select a patch on the left to inspect its matches on the right.',arrangement:'Arrangement compares contextual cell codes, including surrounding content, position and estimated geometry.',input:'Original aligned visual features are the input reference. These matches are identical for the trained and untrained model.'};text('#view-help',help[space]);
  const other=names().find(x=>x.id===target);const im=await loadPhoto(target);if(ticket!==version)return;
  if(other.status!=='measured'){$('#empty-result').hidden=false;text('#empty-result','This comparison image has no admitted representation.');paint($('#right'),im);text('#right-caption',other.reason);return;}
  if(cell===null||!item.support[cell])cell=item.support.findIndex(Boolean);
  const data=await api(`/api/runs/${run}/similarity?source=${source}&target=${target}&cell=${cell}&space=${space}&model=${model}`);if(ticket!==version)return;
  paint($('#left'),left,null,[-1,1],item.support,cell);paint($('#right'),im,data.values,[-1,1],other.support,data.top[0]?.cell);scale([-1,1],'Cosine');
  const best=data.top[0];text('#right-caption',`${other.name} · strongest match ${score(best?.cosine)}${source===target?' · includes the selected patch itself':''}. Pale cells are excluded.`);text('#patch-label',`Patch ${Math.floor(cell/33)+1}, ${cell%33+1}`);
 }else{
  let key,caption,leftMap=null;
  if(view==='reconstruction'){key=$('#layer').value;const hints={scene_cosine:'The scene code is decoded back into visual features at each requested position. Higher cosine means closer to the original input.',content_cosine:'The protected content code is decoded back into the original visual features for each patch.',depth_log:'Input-estimated depth on the left; scene-decoded depth on the right. Both use the same log-depth colour scale.',depth_error:'Absolute log-depth error between scene-decoded depth and the input estimate. Lower is closer to the input.'};text('#view-help',hints[key]);text('#right-title',key==='depth_log'?'Scene-decoded depth':key==='depth_error'?'Depth reconstruction error':'Feature retention');text('#left-title',key==='depth_log'?'Input-estimated depth':'Original model crop');if(key==='depth_log')leftMap=item.teacher_depth_log;
   caption=key.startsWith('depth')?`${item.geometry}. Comparison is to a model-generated depth estimate, not surveyed ground truth.`:'Higher cosine means better retention of the original features. This does not measure human interpretation.';
  }else if(view==='masked'){key='masked_cosine';text('#view-help','30% of retained content inputs are hidden. Position and estimated geometry remain available. Only the hidden cells are coloured.');text('#left-title','Original crop · hidden cells outlined');text('#right-title','Reconstruction of hidden content');caption=`Same cells, observed: ${score(rec.metrics.observed_same_hidden_cells)} · content hidden: ${score(rec.metrics.masked_scene_cosine)}. Fixed masking shared by both models.`;
  }else{key=$('#slot').value;text('#view-help','Pooling weights show how this scene channel combines patch representations. These are not object labels or causal importance.');text('#left-title','Original model crop');text('#right-title',`Scene pooling · ${$('#slot option:checked').textContent}`);caption='Weights sum to one over retained patches for this channel. The colour scale is specific to this map.';}
  const values=rec.maps[key];let range=limits(values,key.includes('cosine'));if(leftMap)range=limits([...leftMap,...values]);
  paint($('#left'),left,leftMap,range,item.support);paint($('#right'),left,values,range,item.support);scale(range,key.includes('cosine')?'Cosine':key.startsWith('slot')?'Weight':'Log depth');text('#right-caption',caption);
  if(view==='masked'){const ctx=$('#left').getContext('2d');ctx.strokeStyle='rgba(255,236,144,.9)';ctx.lineWidth=1;rec.hidden_cells.forEach((h,i)=>{if(h)ctx.strokeRect(i%33*518/33,Math.floor(i/33)*518/33,518/33,518/33);});}
 }
}
function redraw(){render().catch(e=>error(e.message));}
function present(data){result=data;source=result.images[0].id;target=result.images.find(x=>x.id!==source&&x.status==='measured')?.id??source;cell=null;$('#workspace').hidden=false;$('#download').href=`/api/runs/${run}/report`;$('#filmstrip').replaceChildren();$('#target').replaceChildren();
 for(const item of names()){const b=document.createElement('button');b.className='thumb';b.dataset.id=item.id;b.title=item.name;const im=document.createElement('img');im.src=photoURL(item.id);im.alt=item.name;const s=document.createElement('span');s.textContent=item.name;const status=document.createElement('small');status.textContent=item.status==='measured'?'Ready':'Mask excluded';if(item.status!=='measured')status.className='excluded';b.append(im,s,status);b.onclick=()=>{source=item.id;cell=null;redraw();};$('#filmstrip').append(b);const o=document.createElement('option');o.value=item.id;o.textContent=item.name;$('#target').append(o);}
 $('#target').value=target;redraw();}
async function poll(){if(!run)return;const current=run;try{const data=await api(`/api/runs/${current}`);if(current!==run)return;const st=data.status;$('#progress').hidden=['complete','failed'].includes(st.stage);text('#progress-title',st.message);text('#progress-detail',st.stage==='queued'?'Requests wait for the shared memory gate and an available GPU.':`${st.completed??0} / ${st.total??data.request.images.length} images · the first batch also loads the frozen models`);
 if(st.stage==='complete'){if(!result||result.id!==current)present(data.result);$('#analyze').disabled=false;history();}else if(st.stage==='failed'){error(st.message);$('#analyze').disabled=false;history();}else timer=setTimeout(poll,2500);
 }catch(e){error(e.message);$('#analyze').disabled=false;}}
async function openRun(id){clearTimeout(timer);run=id;result=null;$('#workspace').hidden=true;error('');localStorage.setItem('biel-last-run',id);await poll();}
async function history(){const rows=await api('/api/runs');$('#history').replaceChildren();if(!rows.length){const p=document.createElement('p');p.className='note';p.textContent='Your local inspections will appear here.';$('#history').append(p);}
 for(const r of rows){const b=document.createElement('button');b.className='history-item';const s=document.createElement('span');s.textContent=r.names.join(' · ');const d=document.createElement('small');d.textContent=`${new Date(r.created*1000).toLocaleString()} · ${r.stage}`;b.append(s,d);b.onclick=()=>openRun(r.id);$('#history').append(b);}}
function filesLabel(){const f=$('#files').files;text('#file-label',f.length?`${f.length} photograph${f.length===1?'':'s'} selected`:'Drop photographs here, or choose files');}
$('#files').addEventListener('change',filesLabel);for(const e of ['dragover','dragenter'])$('#drop').addEventListener(e,()=>$('#drop').classList.add('drag'));for(const e of ['dragleave','drop'])$('#drop').addEventListener(e,()=>$('#drop').classList.remove('drag'));
$('#upload').addEventListener('submit',async e=>{e.preventDefault();error('');const files=$('#files').files;if(!files.length)return error('Choose at least one photograph.');if(files.length>12)return error('Choose up to 12 photographs per batch.');const form=new FormData();for(const f of files)form.append('files',f);form.append('fov',$('#fov').value);$('#analyze').disabled=true;try{const data=await api('/api/runs',{method:'POST',body:form});await openRun(data.id);history();}catch(e){error(e.message);$('#analyze').disabled=false;}});
for(const id of ['model','space','layer','slot','opacity'])$('#'+id).addEventListener('input',redraw);
$('#target').addEventListener('change',()=>{target=Number($('#target').value);redraw();});document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>{view=b.dataset.view;redraw();});
$('#left').addEventListener('click',e=>{if(view!=='matches'||!result)return;const r=e.currentTarget.getBoundingClientRect();const x=Math.min(32,Math.floor(33*(e.clientX-r.left)/r.width)),y=Math.min(32,Math.floor(33*(e.clientY-r.top)/r.height));if(!chosen().support?.[y*33+x])return error('That patch is outside the retained exterior mask. Choose a visible retained patch.');error('');cell=y*33+x;redraw();});
$('#left').addEventListener('keydown',e=>{const d={ArrowLeft:-1,ArrowRight:1,ArrowUp:-33,ArrowDown:33}[e.key];if(!d||!result||view!=='matches')return;e.preventDefault();let c=(cell??0)+d;while(c>=0&&c<1089&&!chosen().support?.[c])c+=d;if(c>=0&&c<1089){cell=c;error('');redraw();}});
(async()=>{await history();const h=await api('/api/health');if(!h.ready)error('Local model assets are not ready.');const last=localStorage.getItem('biel-last-run');if(last)await openRun(last);})().catch(e=>error(e.message));
