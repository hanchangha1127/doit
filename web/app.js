"use strict";
const $ = id=>document.getElementById(id);
let last, running=false, configuring=false, pendingImage="", turns=[], toastTimer, tracking={ppChart:[],chart:[],gpuChart:[]};
const labels={thinking:"Thinking",idle:"Ready",loading:"Loading",warming:"Preloading",configuring:"Applying settings",encoding:"Encoding",prefill:"Processing prompt",vision:"Encoding image",decode:"Generating",unloaded:"Unloaded",unloading:"Unloading",error:"Error"};
const keys=["mtp","mtp_depth","vision","temperature","context","thinking","min_p","top_p","kv_bits","flash_attention"];
const gb=n=>((n||0)/2**30).toFixed(1);
function toast(s){
  $("toast").textContent=s;$("toast").hidden=false;clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>$("toast").hidden=true,4800);
}
function icon(id){return '<svg><use href="#'+id+'"/></svg>'}
function copy(s){navigator.clipboard.writeText(s).then(()=>toast("Copied to clipboard")).catch(()=>toast(s))}
$("apiText").textContent=location.host+"/v1";
$("api").onclick=()=>copy(location.origin+"/v1");
function route(){
 const monitor=location.pathname==="/monitor";
 $("monitorPage").hidden=!monitor;$("chatPage").hidden=monitor;
 $("fresh").hidden=monitor;
 $("monitorLink").classList.toggle("active",monitor);$("chatLink").classList.toggle("active",!monitor);
 document.title="doit · "+(monitor?"Monitor":"Chat");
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
function update(){
 $("submit").innerHTML=icon(running?"stop":"send");
 $("submit").setAttribute("aria-label",running?"Stop generation":"Send message");
 $("submit").disabled=!running&&(!last?.ready||last.busy||configuring||!$("prompt").value.trim());
 $("fresh").disabled=running||configuring;
 $("attach").disabled=running||!last?.settings.vision||configuring;
 $("power").disabled=running||last?.busy||configuring;
 keys.forEach(k=>$(k).disabled=running||last?.busy||configuring);
 $("mtp_depth").disabled=$("mtp_depth").disabled||!$("mtp").checked||!last?.settings?.mtp_depth;
}
function meter(key,v,max){
 $(key).textContent=gb(v)+" / "+gb(max)+" GiB";
 $(key+"Bar").style.width=Math.min(100,100*v/max||0)+"%";
}
async function poll(){
 try{
  const r=await fetch("/api/status",{cache:"no-store"}); if(!r.ok)throw Error();
  const d=await r.json();last=d;
  if(!configuring)keys.forEach(k=>{
   const input=$(k);if(input===document.activeElement&&input.value!=="")return;
   const value=k==="mtp_depth"?(d.settings[k]??1):d.settings[k];
   if(input.type==="checkbox")input.checked=value;
   else if(value!==undefined&&input.value!==String(value))input.value=String(value);
  });
  const state=labels[d.phase]||d.phase;
  $("status").textContent=state+" · "+(d.ready?"HIP · Native MXFP4":"doit");
  $("statusDot").className=d.ready?"ok":"";
  $("badge").textContent=state;
  $("gpuName").textContent=d.gpu||"—";
  meter("gpu",d.gpu_allocated||0,d.gpu_total);
  const showShared=d.shared_used!=null&&d.shared_total>0;
  $("sharedMeter").hidden=$("sharedRow").hidden=!showShared;
  if(showShared)meter("shared",d.shared_used,d.shared_total);
  $("dedicatedRow").hidden=d.dedicated_used==null||!d.dedicated_total;
  $("dedicated").textContent=gb(d.dedicated_used)+" / "+gb(d.dedicated_total)+" GiB";
  meter("ram",d.ram_total-d.ram_available,d.ram_total);
  $("cpu").textContent=d.cpu.toFixed(0)+"%";
  $("tps").textContent=d.tps?d.tps.toFixed(2):"—";
  $("ttft").textContent=d.ttft?d.ttft.toFixed(2)+" s":"—";
  $("hit").textContent=d.routes?(100*d.cache_hits/d.routes).toFixed(1)+"%":"—";
  $("hitBar").style.width=(d.routes?100*d.cache_hits/d.routes:0)+"%";
  $("cache").textContent=gb(d.cached_bytes)+" / "+gb((d.ram_slots||0)*3342336)+" GiB";
  $("ramHits").textContent=(d.ram_hits||0).toLocaleString();
  $("readLabel").textContent="Expert reads"+(d.expert_drive?" · "+d.expert_drive:"");
  $("read").textContent=d.read_bytes>=1073741824?gb(d.read_bytes)+" GiB":(d.read_bytes/1048576).toFixed(1)+" MiB";
  $("prefix").textContent=(d.prefix_tokens||0)+" tok";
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
  const cw=d.context===1048576?"1M":(d.context/1024)+"K";
  $("tokens").textContent=(turns.length||running?(d.prompt_tokens+d.generated).toLocaleString()+" / ":"")+cw;
  const cached=d.prompt_tokens>0&&d.prefix_tokens===d.prompt_tokens;
  const pp=cached?"Cached":d.prefill_tps?d.prefill_tps.toFixed(2):"—";
  $("ppTg").textContent="PP "+pp+"   ·   TG "+$("tps").textContent+" tok/s";
  $("pp").textContent=pp;$("ppUnit").hidden=cached;
  $("prefilled").textContent=d.prefilled+" / "+d.prompt_tokens+" tok";
  $("windowSize").textContent=cw;
  $("busy").textContent=d.gpu_busy==null?"—":d.gpu_busy.toFixed(1);
  const avg=k=>d[k+"_gpu_samples"]?d[k+"_gpu_average"].toFixed(1)+"%":"—";
  $("phaseAvgs").textContent=avg("prefill")+" / "+avg("decode");
  $("thought").textContent=d.thinking_tokens.toLocaleString();
  $("generated").textContent=d.generated.toLocaleString();
  $("saved").textContent=d.group_savings.toLocaleString();
  $("monitorFoot").textContent="Last 60 seconds · "+d.gpu_scope;
  $("configInfo").textContent=configuring?"Applying settings…":"Changes apply to local requests.";
  $("attach").title=d.settings.vision?"Attach image":"Enable vision in settings to attach an image";
  $("power").textContent=d.phase==="unloading"?"Unloading…":d.ready?"Unload model":"Load model";
  let info = "";
  if(d.busy)info=state+(d.phase==="prefill"?" · "+d.prefilled+" / "+d.prompt_tokens+" tok"+(d.block?" · Block "+d.block+"/"+d.blocks:""):
    d.phase==="loading"||d.phase==="warming"?" · "+d.load_pct+"%":["decode","thinking"].includes(d.phase)?" · "+d.generated+" tok":"");
  else if(!d.ready)info=d.error||"Load the model to start chatting.";
  $("progress").textContent=info;
  const series={ppChart:d.phase==="prefill"?d.prefill_tps:0,chart:["decode","thinking"].includes(d.phase)?d.tps:0,gpuChart:d.gpu_busy||0};
  for(const key in series){tracking[key].push(series[key]);if(tracking[key].length>60)tracking[key].shift()}
  charts();
 }catch{
  last=null;$("status").textContent="Connecting to server";$("badge").textContent="Offline";$("statusDot").className="";
 }finally{update()}
}
async function post(path,body={}){
 const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
 if(!r.ok){let err=await r.json().catch(()=>({}));throw Error(err.error?.message||"HTTP "+r.status)}
 return r;
}
for(const key of keys)$(key).onchange=async()=>{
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
$("power").onclick=async()=>{
 try{await post(last?.ready?"/api/unload":"/api/load");await poll()}catch(e){toast(e.message)}
};
function scrollBottom(){const s=$("scroll");s.scrollTop=s.scrollHeight}
function addRow(role,text,image){
 $("welcome").hidden=true;$("chatPage").classList.remove("empty");
 const row=document.createElement("div");row.className="row "+role;
 if(role==="assistant")row.innerHTML='<div class="by"><span class="mark"></span>Nano</div>';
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
 reader.onload=()=>{pendingImage=reader.result;$("thumbnail").src=pendingImage;$("attachment").hidden=false};
 reader.readAsDataURL(file);
};
$("fresh").onclick=()=>{turns=[];$("messages").replaceChildren();$("welcome").hidden=false;
 removeImage();$("prompt").value="";$("prompt").oninput();$("chatPage").classList.add("empty");$("prompt").focus()};
$("prompt").oninput=()=>{const p=$("prompt");p.style.height="auto";p.style.height=p.scrollHeight+"px";update()};
$("prompt").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!running&&!$("submit").disabled)submit()}};
async function submit(){
 if(running){await post("/api/cancel").catch(e=>toast(e.message));return}
 const input=$("prompt"),q=input.value.trim();if(!q||!last?.ready||last.busy)return;
 if(pendingImage&&turns.some(t=>Array.isArray(t.content))){toast("Start a new chat to attach another image.");return}
 const content=pendingImage?[{type:"image_url",image_url:{url:pendingImage}},{type:"text",text:q}]:q;
 const user={role:"user",content};running=true;addRow("user",q,pendingImage);
 removeImage();input.value="";input.oninput();update();
 const target=addRow("assistant","Processing your message…");
 let result="",usage=null,reason="",thought=null;
 try{
  const r=await post("/v1/chat/completions",{model:"doit-nano",messages:[...turns,user],stream:true,include_reasoning:true,stream_options:{include_usage:true}});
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
  if(result){turns.push(user,{role:"assistant",content:result});showText(target,result)}
  else {if(thought)thought.finish();target.textContent="Generation ended."}
  await poll();
  let info=document.createElement("div");info.className="meta";
  let btn=document.createElement("button");btn.innerHTML=icon("copy");btn.title="Copy";btn.onclick=()=>copy(result);
  info.append(btn,document.createTextNode((usage?usage.completion_tokens+" tok":"")+(last?.tps?" · "+last.tps.toFixed(2)+" tok/s":"")+(reason==="length"?" · Token limit":"")));
  target.after(info);
 }catch(e){target.textContent="Request failed · "+e.message;if(!input.value)input.value=q}
 finally{running=false;input.oninput();scrollBottom();await poll()}
}
$("submit").onclick=submit;
poll();setInterval(poll,1000);
