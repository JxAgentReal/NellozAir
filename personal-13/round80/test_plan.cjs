// Controlled UI regression using DOM stand-ins, no live capture and no real writes.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const studio=process.argv[2];
let t=0;
class E {
 constructor(tag){this.tag=tag;this.children=[];this.dataset={};this.classList={add(){},toggle(){}};this.elements=[];}
 replaceChildren(...kids){this.children=kids}
 append(...kids){this.children.push(...kids)}
 querySelectorAll(s){return this.children.flatMap(e=>e.children||[]).filter(v=>v.tag==='input'&&(s==='input'||v.checked))}
 querySelector(s){return this.querySelectorAll(s)[0]}
 setAttribute(){} addEventListener(){} scrollIntoView(){}
}
const els=new Map(),el=k=>{if(!els.has(k))els.set(k,new E(k));return els.get(k)};
const info={gestures:['grip','point','wiggle'].map(id=>({id,title:id,fingers:'1111'})),goals:{},counts:{grip:0,point:0,wiggle:0},completed:0,left:[],goal:0,action_ms:1800,pause:1100};
let run;const cues=[];
const context={el,document:{createElement:t=>new E(t),createElementNS:(ns,t)=>new E(t),createTextNode:()=>'',querySelectorAll:()=>[],addEventListener(){}},
  URLSearchParams,AbortSignal,location:{search:''},performance:{now:()=>t},Date:{now:()=>t},setInterval(){},setTimeout(fn,ms){t+=ms;fn()},window:{},console,
  fetch:async(url,opt)=>{
   const data=opt.body?JSON.parse(opt.body):{};
   let body=info;
   if(url.includes('configure'))Object.assign(info,data,{goal:3,left:['grip','point']});
   if(url.endsWith('semg-status'))body={live:true};
   if(url.endsWith('begin'))body=run={plan:info.left,saved:[],rejected:{},run:'test'};
   if(url.endsWith('record')){cues.push([data.id,data.cue_ms]);run.saved.push(data.id);body=run;}
   if(url.endsWith('finish')){
     for(const id of data.accept){info.counts[id]++;info.completed++}
     info.left=info.left.filter(k=>info.counts[k]<info.goals[k])
   }
   return {ok:true,json:async()=>structuredClone(body)};
  }};
vm.runInNewContext(fs.readFileSync(studio+'/studio_web/gestures.js','utf8'),context);
(async()=>{
 await el('g-custom').onclick();assert.equal(el('g-config').open,true);
 const fields=el('g-choices').querySelectorAll('input');
 fields[0].value=2;fields[1].value=1;el('g-gap').value=1.4;
 await el('g-plan').onsubmit({preventDefault(){}});
 assert.equal(info.pause,1400);assert.equal(el('g-start').disabled,false);
 await el('g-start').onclick();
 await new Promise(resolve=>setImmediate(resolve));
 assert.deepEqual(cues,[['grip',1400],['point',4920],['grip',8440]]);
 assert.equal(info.completed,3);assert.equal(el('g-start').hidden,true);
 console.log('OK custom plan, cue timings, automatic continuation and stop');
})().catch(err=>{console.error(err,el('g-note').textContent);process.exitCode=1});
