// DOM-free behavior checks; does not navigate to or render a local page.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('study_sites/model_options_20261009/index.html','utf8');
for(const id of ['kind','eligibility','coverageOnly','radius','search','selectedOnly','scope','cards','count','allocation','feedback','export','clear'])assert(html.includes(`id="${id}"`));
const el={};for(const id of ['kind','eligibility','coverageOnly','radius','search','selectedOnly','scope','cards','count','allocation','feedback','export','clear','closeZoom','zoom','zoom img'])el['#'+id]={value:'',checked:false,textContent:'',innerHTML:'',showModal(){},close(){}};
el['#kind'].value='single';el['#eligibility'].value='exterior';el['#radius'].value='1024';
const listeners={},store={};let exported;
const single=Array.from({length:13},(_,i)=>({id:String(i),group:1,rank:i+1,reasons:[],municipality:'A<&',canton:'ZH',e:2600000+i*2000,n:1200000,distance:.2,views:[{id:String(100+i),image:'i.png',source:'apple',date:'2021',view:'0',fov:64,retained:64,scored:true,tar_status:'identical'}],metadata:{1024:{}}}));
for(const r of single)r.panorama={image:'scene.jpg',source:'apple',date:'2021'};
const temporal=Array.from({length:4},(_,i)=>({id:'p'+i,group:1,rank:i+1,municipality:'Test',canton:'ZH',e:2700000+i*2000,n:1200000,distance:.1,reasons:[],area_percentile:.9,before:{id:'before'+i,date:'2021-01-01',views:[0,1,2,3].map(face=>({face,image:'x.jpg',fov:64}))},pairs:[{id:'pair'+i,after:{id:'after'+i,date:'2026-01-01',views:[0,1,2,3].map(face=>({face,image:'y.jpg',fov:64}))},separation:2,same_camera:true,month_offset:0,building_count:1,building_area:30,buildings:[]}]}));
for(const r of temporal){r.before.panorama={image:'before.jpg',coverage:1};for(const p of r.pairs)p.after.panorama={image:'after.jpg',coverage:1};}
const context={window:{studyExteriorStatus:()=> 'exterior',studyTemporalExteriorStatus:()=>true,studyPanelConnect:()=>{},studyPanelExport:()=>({}),STUDY_OPTIONS:{single,temporal,budget:{single:12,pairs:3,images:18,locations:15},model:'test',single_complete:true,temporal_complete:true}},document:{querySelector:s=>el[s],querySelectorAll:()=>[],addEventListener:(name,fn)=>listeners[name]=fn,createElement:()=>({click(){}})},localStorage:{getItem:k=>store[k],setItem:(k,v)=>store[k]=v},URL:{createObjectURL:b=>{exported=b;return 'blob:test'},revokeObjectURL(){}},Blob,console};
vm.runInNewContext(fs.readFileSync('study_sites/model_options_20261009/app.js','utf8'),context);
function click(dataset){listeners.click({target:{closest:()=>({dataset}),matches:()=>false}})}
assert(el['#cards'].innerHTML.includes('A&lt;&amp;'));
assert(el['#cards'].innerHTML.includes('Interactive candidate panorama'));
assert(el['#cards'].innerHTML.includes('Original camera crops and crop-level model evidence'));
const panes=[{clientWidth:1000,clientHeight:300,style:{}},{clientWidth:1000,clientHeight:300,style:{}}],label={};const card={querySelectorAll:()=>panes,querySelector:()=>label};
listeners.input({target:{dataset:{bearing:'p0'},value:'90',closest:()=>card}});assert.strictEqual(panes[0].style.backgroundPosition,'-1000px -350px');assert.deepStrictEqual(panes[0].style,panes[1].style);assert.strictEqual(label.textContent,'90°');
listeners.change({target:{dataset:{panozoom:'p0'},value:'4',closest:()=>card}});assert.strictEqual(panes[0].style.backgroundPosition,'-2500px -850px');assert.deepStrictEqual(panes[0].style,panes[1].style);
listeners.input({target:{dataset:{pitch:'p0'},value:'18',closest:()=>card}});assert.strictEqual(panes[0].style.backgroundPosition,'-2500px -650px');assert.deepStrictEqual(panes[0].style,panes[1].style);
el['#kind'].value='temporal';el['#kind'].onchange();assert(el['#cards'].innerHTML.includes('Shared compass bearing'));assert(el['#cards'].innerHTML.includes('before.jpg'));el['#kind'].value='single';el['#kind'].onchange();
for(let i=0;i<13;i++)click({single:String(i),view:String(100+i)});
assert(el['#count'].textContent==='12 / 18 images');
for(let i=0;i<4;i++)click({temporal:'p'+i});
assert(el['#count'].textContent==='18 / 18 images');assert(el['#allocation'].textContent.includes('15 locations'));
for(let i=0;i<4;i++)click({shortlist:'p'+i});assert(el['#count'].textContent==='18 / 18 images');el['#export'].onclick();exported.text().then(text=>{const p=JSON.parse(text);assert(p.budget_complete);assert(p.distinct_location_check.passed);assert(p.additional_pairs_for_review.length===4);assert(p.choices.length===15);assert(p.selected_counts.images===18);click({single:'0',view:'100'});assert(el['#count'].textContent==='17 / 18 images');el['#clear'].onclick();assert(el['#count'].textContent==='0 / 18 images');click({temporal:'p0'});temporal[1].pairs[0].after.id='after0';click({temporal:'p1'});assert(el['#count'].textContent==='2 / 18 images');assert(el['#feedback'].textContent.includes('shares an image'));el['#clear'].onclick();temporal[0].e=single[0].e;click({single:'0',view:'100'});click({temporal:'p0'});assert(el['#feedback'].textContent.includes('location overlap'));console.log('PASS: synchronized compass/zoom/elevation, stitched panorama markup, 12 singles + 3 pairs, over-budget prevention, export, removal, clear and text escaping');});
