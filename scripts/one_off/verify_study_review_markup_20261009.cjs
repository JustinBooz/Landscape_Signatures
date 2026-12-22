// Static, DOM-free checks of the actual data and generated markup. No browser rendering.
const fs=require('fs'),path=require('path'),vm=require('vm'),assert=require('assert');
const root='/media/jubooz/EXTERNAL_3/human_study_options_20261009/review';
const data=JSON.parse(fs.readFileSync(path.join(root,'data.json'),'utf8'));
const fields=['kind','group','reason','radius','search','selectedOnly','scope','cards','count','allocation','feedback','export','clear','closeZoom','zoom','zoom img'];
const el=Object.fromEntries(fields.map(x=>['#'+x,{value:'',checked:false,textContent:'',innerHTML:'',showModal(){},close(){}}]));
el['#kind'].value='single';el['#group'].value='all';el['#reason'].value='all';el['#radius'].value='1024';
const listeners={};const ctx={window:{STUDY_OPTIONS:data},document:{querySelector:s=>el[s],querySelectorAll:()=>[],addEventListener:(n,f)=>listeners[n]=f,createElement:()=>({click(){}})},localStorage:{getItem(){},setItem(){}},URL:{createObjectURL(){return 'blob:test'},revokeObjectURL(){}},Blob,console};
vm.runInNewContext(fs.readFileSync(path.join(root,'app.js'),'utf8'),ctx);
const cards=()=>[...el['#cards'].innerHTML.matchAll(/<article class="card"/g)].length;
assert.strictEqual(cards(),252);
for(const r of ['512','1024','2048']){el['#radius'].value=r;el['#radius'].onchange();assert.strictEqual(cards(),252);}
for(const reason of new Set(data.single.flatMap(r=>r.reasons))){el['#reason'].value=reason;el['#reason'].onchange();assert.strictEqual(cards(),data.single.filter(r=>r.reasons.includes(reason)).length);}
el['#kind'].value='temporal';el['#kind'].onchange();el['#group'].value='all';el['#group'].onchange();assert.strictEqual(cards(),84);
assert.strictEqual([...el['#cards'].innerHTML.matchAll(/data-panorama=/g)].length,168);
assert(el['#cards'].innerHTML.includes('Visible noise in the original 2021 camera source'));
for(const row of data.temporal){for(const ep of [row.before,...row.pairs.map(p=>p.after)])assert(fs.existsSync(path.join(root,ep.panorama.image)));}
const html=fs.readFileSync(path.join(root,'index.html'),'utf8');for(const m of html.matchAll(/(?:href|src)="([^"]+)"/g)){const u=m[1];if(!u.startsWith('http')&&!u.startsWith('#'))assert(fs.existsSync(path.resolve(root,u)),u);}
console.log('PASS: actual 252/84-location data generates complete markup; all radii, all nomination filters, 168 visible panorama slots, source-quality note and local links verified without a browser');
