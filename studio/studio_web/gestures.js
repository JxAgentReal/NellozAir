"use strict";
(() => {
  const $ = id => document.getElementById("g-"+id);
  const roles = ["train","custom","band","scroll","shortcuts","check","blind67"];
  const query = new URLSearchParams(location.search);
  let role = roles.includes(query.get("bereich")) ? query.get("bereich") : "train";
  let fast = query.get("tempo") !== "normal", state, task, busy=false, audio, review, pollBusy=false;
  const wait = ms => new Promise(resolve=>setTimeout(resolve,ms));
  const custom = () => role==="custom";
  const automatic = () => custom() || (role==="train" && fast) || ["band","scroll","shortcuts"].includes(role);
  const visible = () => !el("gestures").hidden && !document.hidden;
  const clock = ms => {const s=Math.ceil(ms/1000);return Math.floor(s/60)+":"+String(s%60).padStart(2,"0")};
  const item = id => state.gestures.find(g=>g.id===id);
  const note = (text,error=false) => { $("note").textContent=text; $("note").classList.toggle("error",error); };
  async function api(path, body) {
    const res = await fetch("/api/"+path,{cache:"no-store",signal:AbortSignal.timeout(role==="blind67" ? 100000:12000),
      ...(body?{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)}:{})});
    const result=await res.json();
    if(!res.ok)throw Error(result.error||"Studio nicht erreichbar.");
    return result;
  }
  async function signal(){
    try {
      const s=await api("semg-status");
      $("signal").dataset.state=s.live?"live":"wait";
      $("signal").textContent=s.live?"Live-EMG · 8 Kanäle · 2.048 Hz":s.bluez?bluezStatusText(s.recorder_stage):"Warte auf das Band.";
      return s;
    } catch {
      $("signal").dataset.state="wait";
      $("signal").textContent="Studio nicht erreichbar. Verbindung wird erneut geprüft.";
      return {};
    }
  }
  async function poll(){
    if(pollBusy || !visible())return;
    pollBusy=true;
    try{await signal();}finally{pollBusy=false;}
  }
  setInterval(poll,1300);
  function stage(phase,caption,title,hint,foot,g){
    $("stage").dataset.phase=phase;
    $("stage").dataset.band=String(["band","scroll","shortcuts"].includes(role));
    $("phase").textContent=caption;$("title").textContent=title;$("hint").textContent=hint;
    $("next").textContent=foot;$("time").textContent="";$("timer").value=0;
    const tap={"middle-snap":1,"ring-tap":2,"little-tap":3}[g?.id];
    $("digits").replaceChildren(...Array.from({length:4},(_,i)=>{
      const p=document.createElementNS("http://www.w3.org/2000/svg","path");
      const x=61+i*32, tip=[[43,39],[g?.id==="peace"?104:87,16],[132,27],[177,57]][i];
      if(tap===i){p.setAttribute("d","M"+x+" 98 Q"+(x-8)+" 66 66 86");p.classList.add("tap");}
      else if((g?.fingers||"1111")[i]==="1")p.setAttribute("d","M"+x+" 102 L"+tip.join(" "));
      else{p.setAttribute("d","M"+x+" 91 L"+x+" 113");p.classList.add("folded");}
      return p;
    }));
    $("thumb").classList.toggle("tap",tap!==undefined);
    $("thumb").setAttribute("d",tap!==undefined?"M70 162 Q22 118 58 93":g?.fingers==="0000"?"M69 152 Q84 127 119 130":"M74 164 Q51 144 25 110");
    for(const b of $("list").children)b.setAttribute("aria-current",String(b.dataset.id===g?.id));
  }
  function controls(){
    const locked=!!task||busy;
    for(const r of roles){$(r).disabled=locked;$(r).setAttribute("aria-pressed",String(role===r));}
    $("config").hidden=!custom()||!!review||!!task;
    for(const i of $("plan").elements)i.disabled=locked;
    $("start").hidden=!!task||!!review||!state?.left.length;
    $("start").disabled=locked||!state?.left.length||custom()&&$("config").open;
    $("windows").disabled=locked;
    $("speed").hidden=!!review||!!task||!["train","custom"].includes(role);
    $("speed").disabled=locked;
    $("speed").textContent=custom()?"Plan und Tempo":fast?"Tempo · Schnell":"Tempo · Normal";
    $("stop").hidden=!task;$("stop").disabled=!!task?.stop;
    $("stop").textContent=task?.daily?"Alltag anhalten":"Runde anhalten";
    $("sound").hidden=!!task||!!review;
    $("miss").hidden=!task||task.daily||!automatic();
    $("miss").disabled=!task?.id||task?.missed.has(task.id);
    $("review").hidden=!review||!!task;
    $("discard").disabled=$("save").disabled=locked;
    $("save").hidden=!review?.saved.length;
    $("discard").textContent=review?.saved.length?"Runde verwerfen":"Leere Runde schließen";
    for(const b of $("list").children)b.disabled=locked||!!review;
  }
  const focusGoals={"wiggle":20,"curl-flow":20,"two":18,"three":18,"ring-tap":16,"extend-flow":16};
  const focusPlan=()=>custom() && state?.goal===108 && state.pause===4300 &&
    Object.entries(focusGoals).every(([key,n])=>state.goals[key]===n);
  const postures=["Sitzen · Unterarm bequem ablegen","Sitzen · Arm frei halten und leicht drehen","Stehen oder aufrecht sitzen · Handhaltung natürlich wechseln"];
  const planInfo="15 Minuten · 3 × 36 Gesten mit zwei Pausen von 90 Sekunden";
  async function restAfterRound(t){
    if(!t.focus || t.stop || !state.left.length || t.n<t.nextBreak || t.nextBreak>=108)return;
    const block=t.nextBreak/36;
    t.nextBreak+=36;
    $("round").textContent="Pause nach Block "+block+" von 3";
    $("index").textContent="90 Sekunden";
    stage("idle","Erholen","Hand lockern","Lege den Arm bequem ab. Danach geht es automatisch weiter.","Danach · "+postures[block]);
    note("Bei Beschwerden mit Esc beenden. Deine bisherigen Gesten sind gespeichert.");
    const until=performance.now()+90000;
    while(performance.now()<until){
      check(t);
      const ms=until-performance.now();
      $("time").textContent=clock(ms);$("timer").value=1000*(1-ms/90000);
      await wait(200);
    }
    await connect(t);
  }
  function preview(){
    const n=[...$("choices").querySelectorAll("input")].reduce((s,i)=>s+Number(i.value),0);
    $("preview").textContent=n+" Gesten · mindestens "+clock(n*(1000*Number($("gap").value)+2120))+" min";
  }
  function setup(){
    $("choices").replaceChildren(...state.gestures.map(g=>{
      const l=document.createElement("label"),i=document.createElement("input");
      Object.assign(i,{type:"number",min:"0",max:"200",required:true,name:g.id,value:state.goals[g.id]||0});
      l.append(g.title,i);return l;
    }));
    $("gap").value=state.pause/1000;$("config").open=!state.left.length&&!state.draft;preview();
  }
  $("config").ontoggle=controls;$("plan").oninput=preview;
  for(const [id,n] of [["none",0],["five",5]])$(id).onclick=()=>{
    for(const i of $("choices").querySelectorAll("input"))i.value=n;
    preview();
  };
  $("plan").onsubmit=async e=>{
    e.preventDefault();
    if(task||review||busy)return;
    const goals=Object.fromEntries([...$("choices").querySelectorAll("input")].map(i=>[i.name,Number(i.value)]));
    if(!Object.values(goals).some(Boolean)){$("preview").textContent="Wähle mindestens eine Geste oder starte direkt die Alltagsaufnahme.";return;}
    if(state.left.length && state.completed && !confirm("Neuen Plan beginnen? Deine bisherigen Aufnahmen bleiben gespeichert."))return;
    busy=true;controls();
    try{
      state=await api("gestures/configure",{role,goals,pause:Math.round(Number($("gap").value)*1000)});
      setup();paint();$("stage").scrollIntoView({block:"nearest"});
    }catch(e){$("preview").textContent=e.message;}finally{busy=false;controls();}
  };
  function paint(message="",error=false){
    review=state.draft;
    const left=state.left.length, daily=!!state.daily_remaining;
    const total=state.gestures.reduce((n,g)=>n+state.counts[g.id],0);
    $("total").textContent=total+" / "+(custom()?state.goal:state.goal*state.gestures.length);
    $("daily").textContent=custom()?"Alltag · "+clock((state.daily_segments||0)*15000)+" min gespeichert":role==="blind67"?"65 Versuche zur Auswertung":daily?"Alltag · noch "+clock(state.daily_remaining*15000):"Nach je 20 Runden · 5 Minuten Alltag";
    $("list").replaceChildren(...state.gestures.map(g=>{
      const b=document.createElement("button"),n=document.createElement("span");
      b.type="button";b.dataset.id=g.id;n.className="g-qty";
      n.textContent=state.counts[g.id]+" / "+(custom()?state.goals[g.id]||0:state.goal);
      b.append(g.title,n);b.onclick=()=>stage("idle","Vorschau",g.title,g.instruction,"Erst beim hohen Ton beginnen",g);return b;
    }));
    $("round").textContent=$(role).textContent+" · "+(custom()?state.completed:"Runde "+Math.min(state.goal,state.completed+(daily?0:1)))+" von "+state.goal;
    $("index").textContent="Rechte Hand";
    $("start").textContent=daily?"Alltagsaufnahme starten":custom()?"Training starten":left===state.gestures.length?"Runde starten":"Runde fortsetzen";
    if(review){
      $("confirm").replaceChildren(...review.saved.map(id=>{
        const l=document.createElement("label"),i=document.createElement("input");
        i.type="checkbox";i.checked=!task?.missed.has(id);i.value=id;
        l.append(i,item(id)?.title||id);
        if(review.feedback[id])l.append(" · "+review.feedback[id]);return l;
      }));
      stage("idle","Aufnahme prüfen",review.saved.length?"Auswahl bestätigen":"Keine Aufnahme",
        review.saved.length?"Entferne den Haken bei verpassten Gesten.":"Schließe diesen Versuch und starte erneut.",
        review.saved.length+" von "+review.plan.length+" Abschnitten erfasst");
      message=[message,...Object.entries(review.rejected).map(([k,v])=>item(k).title+" · "+v)].filter(Boolean).join(" ");
    }else if(daily){
      stage("idle","Alltagsaufnahme","Frei bewegen","Mach normale Dinge ohne absichtliche Befehle.","Alle 15 Sekunden gesichert");
      $("time").textContent=clock(state.daily_remaining*15000);
    }else{
      if(custom()&&!left)$("config").open=true;
      stage("idle",left?"Vorbereitung":(custom()?"Trainingsplan":"Abgeschlossen"),
        left?"Bereit":state.goal?"Geschafft":"Gesten wählen",left?"Beim hohen Ton beginnen, beim tiefen Ton lockern.":custom()?"Bearbeite den Plan oder nimm Alltag auf.":"Alle Gesten sind gespeichert.",
        automatic()?"X überspringt · Esc stoppt":"Esc stoppt die Runde");
    }
    if(focusPlan() && !review && left){
      stage("idle","Fokus · 15 Minuten",state.completed?"Fortsetzen":"Bereit",planInfo,postures[Math.min(2,Math.floor(state.completed/36))]);
      $("start").textContent=state.completed?"Fokus fortsetzen":"Fokus starten";
      if(!message)message="Bewege die Finger locker. Bei Zwei reicht es, den Ringfinger bequem anzuheben. X überspringt, Esc stoppt.";
    }
    note(message||(state.score?"Auswertung · "+JSON.stringify(state.score):custom()?"Die Alltagsaufnahme kannst du unabhängig von deinem Gestenplan starten.":"Nur bestätigte Gesten zählen."),error);
    controls();
  }
  const refresh=()=>api("gestures/status?role="+role);
  async function load(next){
    if(task||busy)return;
    busy=true;controls();$("refresh").hidden=true;
    try{
      const data=await api("gestures/status?role="+next);
      role=next;state=data;
      if(custom())setup();
      $("feedback").hidden=true;paint();
      if(state.daily_running){
        busy=false;await start(null,true);
      }
    }catch(e){note(e.message,true);$("refresh").hidden=false;}
    finally{busy=false;controls();}
  }
  async function sound(){
    try{audio??=new AudioContext();await audio.resume();}
    catch{note("Kein Ton verfügbar. Achte auf die Anzeige.",true);}
  }
  function tone(hz){
    if(audio?.state!=="running")return;
    const o=audio.createOscillator(),gain=audio.createGain(),t=audio.currentTime;
    o.frequency.value=hz;gain.gain.setValueAtTime(.12,t);gain.gain.exponentialRampToValueAtTime(.001,t+.15);
    o.connect(gain).connect(audio.destination);o.start();o.stop(t+.16);
  }
  const stopped=Symbol("stopped");
  function check(t){if(t.stop||(!t.daily&&!visible()))throw stopped;}
  async function timer(t,ms){
    const from=performance.now();
    for(;;){
      check(t);
      const left=Math.max(0,ms-performance.now()+from);
      $("timer").value=1000*(1-left/ms);$("time").textContent=(left/1000).toFixed(1).replace(".",",")+" s";
      if(!left)return;
      await wait(Math.min(32,left));
    }
  }
  async function connect(t){
    await api("studio-capture-start",{claim:true});
    const until=performance.now()+90000;
    while(performance.now()<until){
      check(t);
      const s=await signal();
      if(s.live)return;
      stage("idle","Verbindung","Band anlegen",bluezStatusText(s.recorder_stage),"Start bei Live-EMG");
      await wait(600);
    }
    throw Error("Kein Live-EMG. Bitte drücke die Bandtaste kurz und starte erneut.");
  }
  async function daily(t,minutes,resume){
    t.daily=true;controls();
    let info=resume?await api("gestures/daily-status",{role}):await api("gestures/"+(custom()?"custom-daily-start":"daily-start"),{role,minutes});
    if(!resume)tone(880);
    stage("go","Alltagsaufnahme","Frei bewegen","Mach normale Dinge ohne absichtliche Gesten.","Esc stoppt · alle 15 Sekunden gesichert");
    $("stage").scrollIntoView({block:"nearest"});
    note("Bleib in Bluetooth-Reichweite. Du kannst den Tab im Hintergrund lassen.");
    const hints=["Tippe oder benutze das Touchpad.","Greife nach einer Tasse und stelle sie ab.","Benutze dein Handy.","Geh ein paar Schritte in Bluetooth-Reichweite.","Wechsle zwischen Maus, Tastatur und entspanntem Sitzen."];
    while(info.running){
      const total=info.total_ms||300000,minute=Math.min(Math.ceil(total/60000)-1,Math.floor(Math.max(0,total-info.ms)/60000));
      $("phase").textContent="Alltag · Minute "+(minute+1)+" von "+Math.ceil(total/60000);
      $("hint").textContent=hints[minute%hints.length]+" Keine absichtlichen Befehle.";
      $("timer").value=1000*(1-info.ms/total);$("time").textContent=clock(info.ms);
      await wait(500);
      info=await api("gestures/"+(t.stop?"daily-stop":"daily-status"),{role});
    }
    if(!t.stop)tone(390);
    state=await refresh();
    paint((info.error?info.error+" ":t.stop?"Angehalten. ":"Alltag abgeschlossen. ")+clock(info.saved*15000)+" min gespeichert.",!!info.error);
  }
  async function capture(t,path,body){
    for(let i=0;;i++){
      try{return await api("gestures/"+path,body);}
      catch(e){if(i>=6||!e.message.startsWith("Das Signal fehlt."))throw e;await wait(40+i*10);check(t);}
    }
  }
  async function finish(run,accept,auto){
    state=await api("gestures/finish",{role,run:run.run,accept,automatic:auto});
  }
  async function round(t){
    t.missed.clear();
    let run=await capture(t,"begin",{role});
    check(t);
    const guides=["Sitzen · Unterarm abstützen, Band frei lassen","Sitzen · Arm frei wie am Laptop","Stehen · Arm bequem vor dem Körper","Handstellung variieren"];
    const guide=t.focus?postures[Math.min(2,Math.floor(t.n/36))]:custom()?"Freies Training":guides[Math.floor(state.completed%20/5)];
    note(guide+" · Esc zum Anhalten");
    for(let i=0;i<run.plan.length;i++){
      check(t);
      if(t.focus && t.n>=108){
        state=await refresh();paint("108 Versuche erreicht. Die bisherigen Gesten kannst du jetzt speichern.");return false;
      }
      const id=run.plan[i],g={...item(id)},next=item(run.plan[i+1]);
      if(t.focus){
        $("round").textContent="Block "+(1+Math.floor(t.n/36))+" von 3 · "+guide;
        if(id==="two")g.instruction="Kleinen Finger und Ringfinger gemeinsam anheben. Nur so weit, wie es locker geht.";
        if(id==="wiggle")g.instruction="Mit den Fingern locker nacheinander trommeln, ohne den Daumen zu berühren.";
      }
      $("index").textContent=(i+1)+" / "+run.plan.length;
      if(t.focus)$("index").textContent=(t.n+1)+" / 108";
      stage("ready","Gleich",g.title,g.instruction,"Erst beim hohen Ton beginnen",g);
      await timer(t,custom()?state.pause:automatic()?(i?1000+Math.random()*200:1450):2450+Math.random()*800);
      check(t);
      t.id=id;t.marks=[];if(t.focus)t.n++;controls();
      stage("go",g.hold?"Jetzt · kurz halten":"Jetzt · einmal ausführen",g.title,g.instruction,next?"Danach · "+next.title:"Beim tiefen Ton lockern",g);
      const cue_ms=Date.now();
      tone(880);await timer(t,state.action_ms);tone(390);
      $("stage").dataset.phase="ready";$("phase").textContent="Jetzt lockern";
      await wait(330);
      run=await capture(t,"record",{role,run:run.run,id,cue_ms,marks:t.marks.filter(x=>x>=cue_ms&&x<=cue_ms+state.action_ms)});
      t.id=null;controls();
      const msg=run.rejected[id]||run.feedback[id];
      if(msg){$("feedback").hidden=false;$("feedback").textContent=g.title+" · "+msg;}
    }
    check(t);
    const accept=run.saved.filter(k=>!t.missed.has(k));
    if(!automatic()||!accept.length){
      state=await refresh();paint("Prüfe die erfassten Gesten.");return false;
    }
    await finish(run,accept,true);
    paint("Gespeichert · "+accept.length+" Gesten");
    if(t.focus && t.n>=108){
      if(state.left.length)note("108 Versuche erreicht. Die gespeicherten Gesten bleiben erhalten. Fehlende Gesten kannst du später nachholen.");
      return false;
    }
    await restAfterRound(t);
    return state.left.length>0;
  }
  async function start(minutes=null,resume=false){
    if(task||review||busy||!state)return;
    if(!resume&&minutes===null&&(!state.left.length||custom()&&$("config").open))return;
    const t=task={stop:false,daily:resume||minutes!==null||!!state.daily_remaining,missed:new Set()};
    t.focus=focusPlan()&&!t.daily;
    t.n=state.completed;t.nextBreak=36*(Math.floor(t.n/36)+1);
    controls();$("feedback").hidden=true;
    try{
      if(!resume){await sound();await connect(t);}
      check(t);
      $("stage").scrollIntoView({block:"nearest"});
      while(!t.stop){
        if(t.daily||state.daily_remaining){await daily(t,minutes,resume);break;}
        if(!await round(t))break;
      }
    }catch(e){
      try{state=await refresh();paint(e===stopped?"Angehalten.":e.message,e!==stopped);}
      catch{note("Verbindung zum Studio verloren. Lade den Stand erneut.",true);$("refresh").hidden=false;}
    }finally{task=null;controls();}
  }
  async function saveReview(discard){
    if(task||busy||!review)return;
    busy=true;controls();
    try{
      const accept=discard?[]:[...$("confirm").querySelectorAll("input:checked")].map(i=>i.value);
      await finish(review,accept,false);paint(accept.length?"Auswahl gespeichert.":"Versuch verworfen.");
    }catch(e){note(e.message,true);$("refresh").hidden=false;}
    finally{busy=false;controls();}
  }
  $("save").onclick=()=>saveReview(false);$("discard").onclick=()=>saveReview(true);
  $("start").onclick=()=>start();
  $("daily-start").onclick=()=>{
    if(!$("daily-minutes").reportValidity())return;
    const n=Number($("daily-minutes").value);
    if(!Number.isInteger(n)||n<1||n>120){note("Wähle 1 bis 120 Minuten.",true);return;}
    start(n);
  };
  $("speed").onclick=()=>{if(custom()){$("config").open=true;$("config").scrollIntoView({block:"nearest"});}else{fast=!fast;paint();}};
  $("sound").onclick=async()=>{await sound();tone(880);setTimeout(()=>tone(390),500);};
  $("miss").onclick=()=>{if(task?.id){task.missed.add(task.id);note("Übersprungen · "+item(task.id).title);controls();}};
  $("stop").onclick=()=>{if(task){task.stop=true;controls();}};
  $("refresh").onclick=()=>load(role);
  $("windows").onclick=async()=>{
    try{await api("studio-release",{});await signal();note("Band für Windows freigegeben. Bei pausierter Steuerung setzt Alt+S fort.");}
    catch(e){note(e.message,true);}
  };
  for(const key of roles)$(key).onclick=()=>load(key);
  window.addEventListener("keydown",e=>{
    if(!task||e.repeat)return;
    if(e.key==="Escape")$("stop").click();
    if(e.code==="KeyX")$("miss").click();
    if(e.code==="Space"){e.preventDefault();if(task.id&&!task.marks.length)task.marks.push(Date.now());}
  });
  window.addEventListener("keyup",e=>{if(task?.id&&e.code==="Space"&&task.marks.length===1)task.marks.push(Date.now());});
  document.addEventListener("visibilitychange",()=>{if(!visible()&&task&&!task.daily)task.stop=true;else poll();});
  el("gestures-tab").addEventListener("click",()=>{
    if(task)return;
    poll();
    api("studio-capture-start",{claim:true}).then(poll).catch(()=>note("Bandstatus derzeit nicht verfügbar.",true));
    load(role);
  });
  if(query.get("modus")==="gesten")el("gestures-tab").click();
})();
