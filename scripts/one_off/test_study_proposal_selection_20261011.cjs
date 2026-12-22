#!/usr/bin/env node
'use strict';
// Execute the actual page script with a minimal DOM; no browser/GPU/network.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const script=fs.readFileSync(path.resolve(__dirname,'../../study_sites/model_options_20261009/proposal.js'),'utf8');
const slots=Array.from({length:15},(_,i)=>({label:i<12?`S${i+1}`:`P${i-11}`,kind:i<12?'single':'temporal',options:[0,1].map(j=>({id:`${i}:${j}`,municipality:'Example',canton:'XX',e:2600000,n:1200000,source:'fixture',date:'2021-07-01',delta:-j,metadata:[1],image:'scene.jpg',panorama:true,place_id:`place:${i}:${j}`,separation:2,before:{id:`before:${i}:${j}`,date:'2021-07-01',image:'before.jpg'},after:{id:`after:${i}:${j}`,date:'2026-07-01',image:'after.jpg'}}))}));
const data={slots,proposal_sha256:'test',fields:['Measured field'],audits:{},proposal:{log_det_exact:1,eligible_singles:10},diagnostics:{proposal_percentile:{coverage:.5,info_environment:0}}};
function page(raw){
 const elements=Object.fromEntries(['slots','state','diagnostics','audit-summary','reset','export'].map(id=>[id,{innerHTML:'',textContent:'',listeners:{},addEventListener(type,fn){this.listeners[type]=fn}}]));
 let saved=raw,packet;
 const context={window:{STUDY_PROPOSAL:data},document:{querySelector:s=>elements[s.slice(1)],querySelectorAll:()=>[],createElement:()=>({click(){}})},localStorage:{getItem:()=>saved,setItem:(_,value)=>saved=value},Blob:class{constructor(parts){this.content=parts.join('')}},URL:{createObjectURL:blob=>{packet=JSON.parse(blob.content);return'blob:test'},revokeObjectURL(){}}};
 vm.runInNewContext(script,context,{filename:'proposal.js'});
 return {elements,get saved(){return JSON.parse(saved)},export(){elements.export.onclick();return packet},change(i,value){elements.slots.listeners.change({target:{dataset:{slot:String(i)},value:String(value)}})}};
}
function assertBudget(packet){
 assert.equal(packet.choices.length,15);
 const images=packet.choices.flatMap(c=>c.kind==='temporal'?[c.before.id,c.after.id]:[c.id]);
 assert.equal(images.length,18);assert(images.every(id=>typeof id==='string'&&id.length));
}
for(const raw of ['null','[]','"text"','42','true','{bad json']){
 const p=page(raw),packet=p.export();assertBudget(packet);
 assert(packet.choices.every((c,i)=>c.id===`${i}:0`));
 assert(Object.values(p.saved).every(v=>v===0));
}
const p=page(JSON.stringify({0:999,1:1.2,2:-1,3:'1',4:null,5:{},6:true,7:1,12:1,999:1}));
let packet=p.export();assertBudget(packet);
assert.equal(packet.choices[7].id,'7:1');assert.equal(packet.choices[12].id,'12:1');
assert(packet.choices.every((c,i)=>c.id===`${i}:${[7,12].includes(i)?1:0}`));
assert(!Object.hasOwn(p.saved,'999'));assert.match(p.elements.state.textContent,/2 substitutions/);
p.change(0,1);assert.equal(p.export().choices[0].id,'0:1');
p.change(0,999);assert.equal(p.export().choices[0].id,'0:0');assert.equal(p.saved[0],0);
p.elements.reset.onclick();packet=p.export();assertBudget(packet);assert(packet.choices.every((c,i)=>c.id===`${i}:0`));
console.log('PASS: malformed storage, null/non-object state, invalid indices, valid choices, shared render/export fallback, 18-image export, reset.');
