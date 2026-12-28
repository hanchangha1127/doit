"use strict";
const $ = id=>document.getElementById(id);
let last, running=false, configuring=false, pendingImage="", turns=[], toastTimer, tracking={ppChart:[],chart:[],gpuChart:[]};
let model=null, modelRequest=null, menuKey="", pollId=0, polling=false;
const labels={thinking:"Thinking",idle:"Ready",loading:"Loading",warming:"Preloading",configuring:"Applying settings",encoding:"Encoding",prefill:"Processing prompt",vision:"Encoding image",decode:"Generating",unloaded:"Unloaded",unloading:"Unloading",error:"Error"};
const keys=["mtp","mtp_depth","vision","temperature","context","thinking","min_p","top_p","kv_bits","mtp_kv_bits","flash_attention"];
const gb=n=>((n||0)/2**30).toFixed(1);
function toast(s){
  $("toast").textContent=s;$("toast").hidden=false;clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$("toast").hidden=true,4800);
}
function icon(id){return '<svg><use href="#'+id+'"/></svg>'}
function copy(s){navigator.clipboard.writeText(s).then(()=>toast("Copied to clipboard")).catch(()=>toast(s))}
$("apiText").textContent=location.host+"/v1";
$("api").onclick=()=>copy(location.origin+"/v1");
const shortName=m=>m.id==="doit-flash"?"Flash":/^doit-nano-q[123]$/.test(m.id)?"Nano "+m.id.slice(-2).toUpperCase():"Nano";
const changing=d=>["loading","warming","unloading","configuring"].includes(d?.phase);
function locked(){return !last||!!modelRequest||running||configuring||last.busy||changing(last)}
function title(){
 const page=location.pathname==="/monitor"?"Monitor":"Chat";
 document.title="doit · "+page+(model?" · "+model.label:"");
}
function route(){
 const monitor=location.pathname==="/monitor";
 $("monitorPage").hidden=!monitor;$("chatPage").hidden=monitor;
 $("fresh").hidden=monitor;
 $("monitorLink").classList.toggle("active",monitor);$("chatLink").classList.toggle("active",!monitor);
 title();
 if(monitor)charts();
}
for(const link of document.querySelectorAll("nav a"))link.onclick=e=>{
 if(e.ctrlKey||e.metaKey)return;
 e.preventDefault();window.history.pushState({},"",link.href);route();
};
window.onpopstate=route;
$("settings").onclick=()=>$("config").showModal();
$("closePanel").onclick=()=>$("config").close();
$("config").onclick=e=>{if(e.target===$("config")&&e.offsetX<0)$("config").close()};
function setTheme(light){
 document.documentElement.dataset.theme=light?"light":"dark";
 $("theme").innerHTML=icon(light?"moon":"sun");
 $("theme").title=light?"Switch to Dark":"Switch to Light";
 $("theme").setAttribute("aria-label",$("theme").title);
 localStorage.setItem("doit.theme",light?"light":"dark");
 charts();
}
$("theme").onclick=()=>setTheme(document.documentElement.dataset.theme!=="light");
function canvas(name){
 const c=$(name),w=c.clientWidth,h=c.clientHeight;
 if(!w||!h)return [];
 const ratio=window.devicePixelRatio||1;
 c.width=w*ratio;c.height=h*ratio;
 const ctx=c.getContext("2d");ctx.scale(ratio,ratio);return [ctx,w,h];
}
function charts(){for(const [id,series] of Object.entries(tracking))chart(id,series)}
function chart(id,history){
 const [ctx,w,h]=canvas(id);if(!ctx)return;
 const light=document.documentElement.dataset.theme==="light";
 const high=id==="gpuChart"?100:Math.max(3,...history)*1.15;
 ctx.strokeStyle=light?"#00000012":"#ffffff0f";
 for(let j=0;j<3;j++){ctx.beginPath();ctx.moveTo(0,j*h/3+2);ctx.lineTo(w,j*h/3+2);ctx.stroke()}
 let data=Array(60-history.length).fill(0).concat(history);
 const points=data.map((n,i)=>[i*w/59,h-2-n/high*(h-4)]);
 const gradient=ctx.createLinearGradient(0,0,0,h);
 gradient.addColorStop(0,"#9affc955");gradient.addColorStop(1,"#9affc900");
 ctx.strokeStyle=light?"#08734f":"#99eec5";ctx.lineWidth=1.65;ctx.beginPath();points.forEach(p=>ctx.lineTo(...p));ctx.stroke();
 ctx.lineTo(w,h);ctx.lineTo(0,h);ctx.closePath();ctx.fillStyle=gradient;ctx.fill();
}
window.onresize=charts;setTheme(localStorage.getItem("doit.theme")==="light");route();
function syncModel(d){
 const fallback={id:d.model,label:shortName({id:d.model})};
 if(!d.models?.length)d.models=[fallback];
 const installed=d.models;

 const changed=model&&model.id!==d.model;
 model=fallback;
 if(changed){
  clearChat();
  for(const series of Object.values(tracking))series.length=0;
 }
 const name=shortName(model);
 const unloaded=!d.ready&&!d.busy&&!changing(d);
 const key=JSON.stringify([model,installed,unloaded]);
 if(key===menuKey)return;
 menuKey=key;
 title();
 $("monitorModel").textContent=name;
 $("prompt").placeholder="Message "+name+"…";
 $("prompt").setAttribute("aria-label","Message "+model.label);
 $("messages").setAttribute("aria-label","Conversation with "+model.label);
 $("chatPage").setAttribute("aria-label",model.label+" chat");
 $("monitorPage").setAttribute("aria-label",model.label+" monitor");
 $("chatLink").setAttribute("aria-label","Chat · "+model.label);
 $("monitorLink").setAttribute("aria-label","Monitor · "+model.label);
 $("settings").setAttribute("aria-label",model.label+" inference settings");
 $("fresh").setAttribute("aria-label","New chat with "+model.label);
 const select=$("chatModel");
 select.hidden=installed.length===1&&!unloaded;
 select.replaceChildren();
 $("modelLoads").replaceChildren();
 if(unloaded)select.append(new Option("Load model…",""));
 for(const m of installed){
  const label=shortName(m);
  select.append(new Option(label,m.id));
  if(m.id===model.id)continue;
  const button=document.createElement("button");
  button.textContent="Load "+label;
  button.title="Load "+shortName(m)+" and start a new chat";
  button.onclick=()=>requestModel(m.id);
  $("modelLoads").append(button);
 }
 select.value=unloaded?"":model.id;
 select.setAttribute("aria-label","Chat model · "+model.label);
}
function update(){
 const blocked=locked(), name=model?shortName(model):"model";
 const ready=last?.ready===true;
 $("submit").innerHTML=icon(running?"stop":"send");
 $("submit").setAttribute("aria-label",running?"Stop generation":"Send message to "+name);
 $("submit").disabled=!running&&(blocked||!ready||!$("prompt").value.trim());
 $("prompt").disabled=blocked||!ready;
 $("fresh").disabled=$("settings").disabled=$("remove").disabled=blocked;
 $("attach").disabled=$("file").disabled=blocked||!ready||!last?.settings?.vision;
 $("chatModel").disabled=blocked||!last?.models?.some(m=>!ready||m.id!==model.id);
 $("power").disabled=blocked||(!ready&&!last?.models?.some(m=>m.id===model.id));
 for(const button of $("modelLoads").children)button.disabled=blocked;
 keys.forEach(k=>$(k).disabled=blocked);
 $("mtp_kv_bits").disabled=blocked||!$("mtp").checked;
 $("mtp_depth").disabled=blocked||!$("mtp").checked||!last?.settings?.mtp_depth;
}
function showState(state,info,ready){
 $("status").textContent=state+(ready?" · HIP · "+(model?.id.includes("-q")?"MXFP4 MTP":"Native MXFP4"):"");
 $("statusDot").className=ready?"ok":"";
 $("badge").classList.toggle("ready",ready);
 $("badge").textContent=state;
 $("progress").textContent=info;
}
function modelState(d){
 const name=shortName(model), loading=["loading","warming"].includes(d.phase);
 const ready=d.ready===true&&!changing(d);
 let state=labels[d.phase]||d.phase||"Waiting";
 if(d.phase==="idle"&&(!ready||d.busy))state=d.busy?"Busy":"Waiting";
 const pct=loading&&Number.isFinite(d.load_pct)?" · "+Math.round(d.load_pct)+"%":"";
 let info="";
 if(loading||d.phase==="unloading")info=state+" "+name+pct;
 else if(d.busy||changing(d)){
  info=name+" · "+state;
  if(d.phase==="prefill")info+=" · "+d.prefilled+" / "+d.prompt_tokens+" tok"+(d.block?" · Block "+d.block+"/"+d.blocks:"");
  if(["decode","thinking"].includes(d.phase))info+=" · "+d.generated+" tok";
 }else if(!ready)info=d.error||"Load "+name+" to start chatting.";
 showState(state+pct,info,ready);
 $("power").textContent=loading||d.phase==="unloading"?state+" "+name+"…":(ready?"Unload ":"Load ")+name;
}
function meter(key,v,max){
 $(key).textContent=gb(v)+" / "+gb(max)+" GiB";
 $(key+"Bar").style.width=Math.min(100,100*v/max||0)+"%";
}
async function poll(){
 const id=++pollId;polling=true;
 try{
  const r=await fetch("/api/status",{cache:"no-store"}); if(!r.ok)throw Error();
  const d=await r.json();
  if(id!==pollId)return;
  if(!d.model)throw Error("Waiting for model status");
  if(modelRequest&&(d.model!==modelRequest.id||d.ready))return;
  last=d;syncModel(d);modelState(d);
  if(!configuring&&d.settings)keys.forEach(k=>{
   const input=$(k);if(input===document.activeElement&&input.value!=="")return;
   const value=k==="mtp_depth"?(d.settings[k]??1):d.settings[k];
   if(input.type==="checkbox")input.checked=value;
   else if(value!==undefined&&input.value!==String(value))input.value=String(value);
  });
  $("gpuName").textContent=d.gpu||"—";
  meter("gpu",d.gpu_allocated||0,d.gpu_total);
  const showShared=d.shared_used!=null&&d.shared_total>0;
  $("sharedMeter").hidden=$("sharedRow").hidden=!showShared;
  if(showShared)meter("shared",d.shared_used,d.shared_total);
  $("dedicatedRow").hidden=d.dedicated_used==null||!d.dedicated_total;
  $("dedicated").textContent=gb(d.dedicated_used)+" / "+gb(d.dedicated_total)+" GiB";
  meter("ram",d.ram_total-d.ram_available,d.ram_total);
  $("cpu").textContent=d.cpu==null?"—":d.cpu.toFixed(0)+"%";
  $("tps").textContent=d.tps?d.tps.toFixed(2):"—";
  $("ttft").textContent=d.ttft?d.ttft.toFixed(2)+" s":"—";
  $("hit").textContent=d.routes?(100*d.cache_hits/d.routes).toFixed(1)+"%":"—";
  $("hitBar").style.width=(d.routes?100*d.cache_hits/d.routes:0)+"%";
  const slots=d.ram_slots||0;
  const host=d.ram_bytes??(d.expert_stride?slots*d.expert_stride:null);
  $("cache").textContent=gb(d.cached_bytes)+" GiB / "+(host==null?slots.toLocaleString()+" slots":gb(host)+" GiB");
  $("ramHits").textContent=(d.ram_hits||0).toLocaleString();
  $("readLabel").textContent="Expert reads"+(d.expert_drive?" · "+d.expert_drive:"");
  $("read").textContent=d.read_bytes>=1073741824?gb(d.read_bytes)+" GiB":((d.read_bytes||0)/1048576).toFixed(1)+" MiB";
  $("prefix").textContent=(d.prefix_tokens||0)+" tok";
  if($("ppReadsRow") && $("ppWaitRow")){
    const flash=d.model==="doit-flash" && d.ready && d.prefill_records!=null;
    $("ppReadsRow").hidden=$("ppWaitRow").hidden=!flash;
    if(flash){
      const prefill=d.phase==="prefill";
      const bytes=prefill?d.read_bytes:d.prefill_bytes;
      const wait=prefill?d.host_wait_s:d.prefill_wait_s;
      $("ppReads").textContent=d.prompt_tokens?gb(bytes)+" GiB":"—";
      $("ppWait").textContent=d.prompt_tokens?(wait||0).toFixed(2)+" s":"—";
    }
  }
  const depth=d.busy?(d.mtp_active_depth??d.mtp_depth):d.mtp_depth;
  $("mtpResident").textContent=d.ready?(d.mtp_resident||0)+" / 512"+(d.mtp_pinned?" · Pinned":""):"—";
  $("mtpHits").textContent=d.mtp_routes?(100*d.mtp_hits/d.mtp_routes).toFixed(1)+"%":"—";
  $("mtpReads").textContent=d.mtp_routes?String(d.mtp_reads):"—";
  $("attnName").textContent=d.ready?d.attention_backend||"—":"—";
  $("kvName").textContent=d.ready?d.kv_format||"—":"—";
  $("mtpKvName").textContent=d.ready?d.mtp_kv_format||"—":"—";
  $("mtpLabel").textContent=(depth?"MTP"+depth:"MTP")+" accepted";
  $("mtpCount").textContent=depth?d.accepted+" / "+d.drafted:"Off";
  $("perCheck").textContent=d.verify_passes?(d.target_tokens/d.verify_passes).toFixed(2):"—";
  const cw=!d.context?"":d.context===1048576?"1M":(d.context/1024)+"K";
  $("tokens").textContent=d.ready?((turns.length||running)?((d.prompt_tokens||0)+(d.generated||0)).toLocaleString()+" / ":"")+cw:"";
  const cached=d.prompt_tokens>0&&d.prefix_tokens===d.prompt_tokens;
  const pp=cached?"Cached":d.prefill_tps?d.prefill_tps.toFixed(2):"—";
  $("ppTg").textContent=d.ready?"PP "+pp+"   ·   TG "+$("tps").textContent+" tok/s":"";
  $("pp").textContent=pp;$("ppUnit").hidden=cached;
  $("prefilled").textContent=d.prompt_tokens?d.prefilled+" / "+d.prompt_tokens+" tok":"—";
  $("windowSize").textContent=cw;
  $("busy").textContent=d.gpu_busy==null?"—":d.gpu_busy.toFixed(1);
  const avg=k=>d[k+"_gpu_samples"]?d[k+"_gpu_average"].toFixed(1)+"%":"—";
  $("phaseAvgs").textContent=avg("prefill")+" / "+avg("decode");
  $("thought").textContent=(d.thinking_tokens||0).toLocaleString();
  $("generated").textContent=(d.generated||0).toLocaleString();
  $("saved").textContent=(d.group_savings||0).toLocaleString();
  $("monitorFoot").textContent="Last 60 seconds"+(d.gpu_scope?" · "+d.gpu_scope:"");
  $("configInfo").textContent=configuring?"Applying settings…":"Changes apply to local requests.";
  $("attach").title=d.settings?.vision?"Attach image":"Enable vision in settings to attach an image";
  const series={ppChart:d.phase==="prefill"?d.prefill_tps:0,chart:["decode","thinking"].includes(d.phase)?d.tps:0,gpuChart:d.gpu_busy||0};
  for(const key in series){tracking[key].push(series[key]);if(tracking[key].length>60)tracking[key].shift()}
  charts();
 }catch{
  if(id!==pollId)return;
  last=null;showState("Offline","Connecting to server…",false);
  $("ppTg").textContent="";
 }finally{
  if(id===pollId){polling=false;update()}
 }
}
async function post(path,body={}){
 const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 if(!r.ok){let err=await r.json().catch(()=>({}));throw Error(err.error?.message||"HTTP "+r.status)}
 return r;
}
for(const key of keys)$(key).onchange=async()=>{
 if(locked())return;
 const e=$(key);configuring=true;update();
 try{
  const value=e.type==="checkbox"?e.checked:key==="thinking"?e.value:Number(e.value);
  if(!e.checkValidity()||e.value==="")throw Error("Check the allowed value range.");
  if(key==="vision"&&!value&&turns.some(t=>Array.isArray(t.content)))throw Error("Start a new chat to turn off vision after sending an image.");
  await post("/api/settings",{[key]:value});
  if(key==="vision"&&!value)removeImage();
 }catch(e){toast(e.message)}
 finally{configuring=false;e.blur();await poll()}
};
async function requestModel(id){
 if(locked())return;
 const unload=id===null;
 const target=unload?model:last.models.find(m=>m.id===id);
 if(!target||(!unload&&id===model.id&&last.ready))return;
 const body=unload||id===model.id?{}:{model:id};
 // Invalidate status reads started before this explicit user action.
 ++pollId;polling=false;modelRequest=target;menuKey="";
 const state=unload?"Unloading":"Loading";
 showState(state,state+" "+shortName(target)+"…",false);
 $("power").textContent=state+" "+shortName(target)+"…";
 $("ppTg").textContent="";
 update();
 try{await post(unload?"/api/unload":"/api/load",body)}
 catch(e){toast(e.message)}
 finally{
  modelRequest=null;last=null;
  await poll();
 }
}
$("chatModel").onchange=e=>{if(e.target.value)requestModel(e.target.value)};
$("power").onclick=()=>requestModel(last?.ready?null:model?.id);
function scrollBottom(){const s=$("scroll");s.scrollTop=s.scrollHeight}
function addRow(role,text,image,author){
 $("welcome").hidden=true;$("chatPage").classList.remove("empty");
 const row=document.createElement("div");row.className="row "+role;
 if(role==="assistant"){
  const by=document.createElement("div"),mark=document.createElement("span");
  by.className="by";mark.className="mark";
  by.append(mark,document.createTextNode(author));row.append(by);
 }
 if(image){let pic=new Image();pic.className="sent";pic.alt="Attached image";pic.src=image;row.append(pic)}
 let target=document.createElement("div");target.className="text";target.textContent=text;row.append(target);
 $("messages").append(row);scrollBottom();return target;
}
function inlineText(el,s){
 const parts=s.split(/(\x60[^\x60\n]+\x60|\*\*[^*\n]+\*\*)/g);
 for(const part of parts){
  if(!part)continue;
  const monospace=part.startsWith("\x60")&&part.endsWith("\x60")&&part.length>2;
  const bold=part.startsWith("**")&&part.endsWith("**")&&part.length>4;
  if(monospace||bold){
   const node=document.createElement(monospace?"code":"strong");
   node.textContent=monospace?part.slice(1,-1):part.slice(2,-2);
   el.append(node);
  }else el.append(document.createTextNode(part));
 }
}
function showText(el,text){
 const fragment=document.createDocumentFragment();
 const chunks=text.split(/(?:\x60\x60\x60|~~~)/g);
 chunks.forEach((s,i)=>{
  if(i%2===0){inlineText(fragment,s);return}
  const box=document.createElement("section");box.className="codebox";
  const header=document.createElement("div");header.className="between";
  const match=s.match(/^([a-zA-Z0-9_+.#-]{0,32})[ \t]*\r?\n/);
  const lang=document.createElement("span");lang.textContent=match?.[1]||"Code";
  const raw=(match?s.slice(match[0].length):s).replace(/\r?\n$/,"");
  const btn=document.createElement("button");btn.innerHTML=icon("copy")+"Copy code";
  btn.onclick=()=>copy(raw);
  const pre=document.createElement("pre"),code=document.createElement("code");
  code.textContent=raw;pre.append(code);header.append(lang,btn);
  box.append(header,pre);fragment.append(box);
 });
 el.replaceChildren(fragment);
}
function thoughtPanel(target){
 const details=document.createElement("details"),label=document.createElement("summary"),body=document.createElement("div");
 details.className="reason";details.open=true;label.textContent="Thinking…";
 body.className="trace";details.append(label,body);target.before(details);
 let text="",manual=false;
 label.addEventListener("click",()=>{manual=true});
 return {
  append(piece){
   text+=piece;
   const follow=body.scrollHeight-body.clientHeight-body.scrollTop<45;
   body.append(document.createTextNode(piece));
   if(follow)body.scrollTop=body.scrollHeight;
  },
  finish(){
   label.textContent="Thinking";showText(body,text);
   if(!manual)details.open=false;
  }
 };
}
function removeImage(){pendingImage="";$("file").value="";$("attachment").hidden=true;$("thumbnail").removeAttribute("src")}
$("remove").onclick=removeImage;
$("attach").onclick=()=>$("file").click();
$("file").onchange=()=>{
 const file=$("file").files[0]; if(!file)return;
 if(file.size>8*1024**2){toast("Select an image up to 8 MiB.");return}
 const reader=new FileReader();
 reader.onload=()=>{if($("file").files[0]!==file)return;pendingImage=reader.result;$("thumbnail").src=pendingImage;$("attachment").hidden=false};
 reader.readAsDataURL(file);
};
function clearChat(){
 turns=[];$("messages").replaceChildren();$("welcome").hidden=false;
 removeImage();$("prompt").value="";$("prompt").style.height="auto";
 $("chatPage").classList.add("empty");$("tokens").textContent="";
}
$("fresh").onclick=()=>{if(locked())return;clearChat();update();$("prompt").focus()};
$("prompt").oninput=()=>{const p=$("prompt");p.style.height="auto";p.style.height=p.scrollHeight+"px";update()};
$("prompt").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!running&&!$("submit").disabled)submit()}};
async function submit(){
 if(running){await post("/api/cancel").catch(e=>toast(e.message));return}
 const input=$("prompt"),q=input.value.trim();if(!q||locked()||last.ready!==true)return;
 const modelId=last.model, author=shortName(model), conversation=turns;
 if(pendingImage&&turns.some(t=>Array.isArray(t.content))){toast("Start a new chat to attach another image.");return}
 const content=pendingImage?[{type:"image_url",image_url:{url:pendingImage}},{type:"text",text:q}]:q;
 const user={role:"user",content};running=true;addRow("user",q,pendingImage);
 removeImage();input.value="";input.oninput();update();
 const target=addRow("assistant","Processing your message…",null,author);
 let result="",usage=null,reason="",thought=null;
 try{
  const r=await post("/v1/chat/completions",{model:modelId,messages:[...conversation,user],stream:true,include_reasoning:true,stream_options:{include_usage:true}});
  const reader=r.body.getReader(),decoder=new TextDecoder();let tail="";
  for(;;){
    let {value,done}=await reader.read();if(done)break;
    let lines=(tail+decoder.decode(value,{stream:true})).split("\n");tail=lines.pop();
    for(let line of lines){
      if(!line.startsWith("data: ")||line==="data: [DONE]")continue;
      const item=JSON.parse(line.slice(6));if(item.error)throw Error(item.error.message);
      if(item.usage)usage=item.usage;
      const choice=item.choices?.[0];if(choice?.finish_reason)reason=choice.finish_reason;
      const part=choice?.delta||{};
      if(part.reasoning_content){
        if(!thought){target.textContent="";thought=thoughtPanel(target);scrollBottom()}
        thought.append(part.reasoning_content);
      }
      if(!part.content)continue;
      if(!result&&thought)thought.finish();
      const s=$("scroll"),follow=s.scrollHeight-s.clientHeight-s.scrollTop<110;
      result+=part.content;showText(target,result);if(follow)scrollBottom();
    }
  }
  if(result){conversation.push(user,{role:"assistant",content:result});showText(target,result)}
  else {if(thought)thought.finish();target.textContent="Generation ended."}
  await poll();
  let info=document.createElement("div");info.className="meta";
  let btn=document.createElement("button");btn.innerHTML=icon("copy");btn.title="Copy";btn.onclick=()=>copy(result);
  info.append(btn,document.createTextNode((usage?usage.completion_tokens+" tok":"")+(last?.tps?" · "+last.tps.toFixed(2)+" tok/s":"")+(reason==="length"?" · Token limit":"")));
  target.after(info);
 }catch(e){target.textContent="Request failed · "+e.message;if(conversation===turns&&!input.value)input.value=q}
 finally{running=false;input.oninput();scrollBottom();await poll()}
}
$("submit").onclick=submit;
update();poll();setInterval(()=>{if(!polling)poll()},1000);
