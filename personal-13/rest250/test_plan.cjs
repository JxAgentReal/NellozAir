// Local application contract check. No real capture, no live studio mutations.
const vm=require("node:vm"),fs=require("node:fs"),assert=require("node:assert/strict");
const html=fs.readFileSync("studio_web/index.html","utf8");
class Elem {
  constructor(){this.children=[];this.elements=[];this.dataset={};this.classList={toggle(){},add(){}};this.events={};}
  click(){return this.events.click?.()||this.onclick?.();}
  addEventListener(k,f){this.events[k]=f}
  reportValidity(){return true}
  setAttribute(){}
  scrollIntoView(){}
  replaceChildren(...c){this.children=c}
  append(...c){this.children.push(...c)}
  querySelectorAll(){return this.children.flatMap(e=>e.children.filter(c=>c.type==="number"))}
}
const ids=Object.fromEntries(Array.from(html.matchAll(/\sid="([^"]+)"/g),m=>[m[1],new Elem()]));
const el=id=>{assert.ok(ids[id],id);return ids[id]};
const events=[];
async function run(){
 const state=await (await fetch("http://127.0.0.1:54000/api/gestures/status?role=custom")).json();
 const plan=JSON.parse(fs.readFileSync(__dirname+"/plan.json","utf8").replace(/^\uFEFF/,""));
 let now=0,task=null,breaks={};
 Object.assign(state,plan,{completed:0,goal:108,draft:null,daily_running:false,daily_remaining:0});
 state.counts=Object.fromEntries(Object.keys(plan.goals).map(id=>[id,0]));
 const update=()=>state.left=Object.keys(plan.goals).filter(id=>plan.goals[id]>state.counts[id]);
 update();
 const ctx={el,document:{getElementById:el,createElement:()=>new Elem(),createElementNS:()=>new Elem(),addEventListener(){}},
  window:{addEventListener(){}},location:{search:"?modus=gesten&bereich=custom"},setInterval(){},setTimeout(fn,ms){if(ms===200)breaks[state.completed]=(breaks[state.completed]||0)+ms;now+=ms;queueMicrotask(fn)},URLSearchParams,AbortSignal,performance:{now:()=>now},Date:{now:()=>now},console,
  async fetch(url,opts){
    const body=opts.body?JSON.parse(opts.body):null;
    events.push({url,body});
    if(url.endsWith("/begin")) task={run:"r"+state.completed,plan:state.left.slice(),saved:[],feedback:{},rejected:{}};
    if(url.endsWith("/record")) task.saved.push(body.id);
    if(url.endsWith("/finish")){for(const id of body.accept){state.counts[id]++;state.completed++;}update();return {ok:true,json:async()=>state};}
    const result=(url.endsWith("/begin")||url.endsWith("/record"))?task:url==="/api/semg-status"?{live:true,bluez:true}:url.includes("/gestures/status")?state:
     url.endsWith("/custom-daily-start")?{running:true,total_ms:480000,ms:60000}:url.endsWith("/daily-status")?{running:false,saved:32}:{};
    return {ok:true,json:async()=>result};
  }};
 vm.runInNewContext(fs.readFileSync("studio_web/gestures.js","utf8"),ctx);
 await new Promise(resolve=>setTimeout(resolve,25));
 assert.ok(el("g-signal").textContent.startsWith("Live-EMG"));
 assert.equal(el("g-choices").children.length,13);
 console.log(el("g-start").textContent,el("g-config").open);
 el("g-config").open=false;
 await el("g-start").click();
 console.log(state.completed,now,breaks,el("g-note").textContent);
 assert.deepEqual(state.counts,plan.goals);
 assert.deepEqual(breaks,{"36":90000,"72":90000});
 assert.equal(now,874440);
 fs.writeFileSync(__dirname+"/plan-verified.json",JSON.stringify({mock:true,counts:state.counts,breaks,ms:now}));
}
run().catch(e=>{console.error(e);process.exitCode=1;});
