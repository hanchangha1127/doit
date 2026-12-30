"use strict";
const $ = id => document.getElementById(id);
const labels = {
  thinking: "Thinking", idle: "Ready", loading: "Loading", warming: "Preloading",
  configuring: "Applying settings", encoding: "Encoding", prefill: "Processing prompt",
  vision: "Encoding image", decode: "Generating", unloaded: "Unloaded",
  unloading: "Unloading", error: "Error"
};
const keys = ["mtp", "mtp_depth", "vision", "temperature", "context", "thinking",
  "min_p", "top_p", "kv_bits", "mtp_kv_bits", "flash_attention"];
const tracking = {ppChart: [], chart: [], gpuChart: []};
const gb = n => ((n || 0) / 2**30).toFixed(1);
const changing = d => ["loading", "warming", "unloading", "configuring"].includes(d?.phase);
const monitor = () => location.pathname === "/monitor";
let last, running = false, configuring = false, pendingImage = "", turns = [], toastTimer;
let model = null, modelRequest = false, pollId = 0, polling = false;
function locked() {
  return !last || modelRequest || running || configuring || last.busy || changing(last);
}
function icon(id) {return '<svg aria-hidden="true"><use href="#' + id + '"/></svg>'}
function toast(message) {
  // A native modal sits above the rest of the page, including fixed elements.
  const el = $("toast");
  (document.querySelector("dialog[open]") || document.body).append(el);
  el.textContent = message;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.hidden = true, 3600);
}
async function copy(s) {
  try {
    await navigator.clipboard.writeText(s);
    toast("Copied to clipboard");
  } catch {
    toast("Clipboard unavailable. Select and copy the text manually.");
  }
}
$("api").title = "Copy " + location.origin + "/v1";
$("api").onclick = () => copy(location.origin + "/v1");

// One shared model control. Reading the catalog or changing a field never starts a worker.
function profile(item) {
  const match = /^doit-(nano|flash)(?:-q([123]))?$/.exec(item.id);
  if (!match) return {id: item.id, family: item.label || item.id, weights: "Native", label: item.label || item.id};
  const family = match[1] === "nano" ? "Nano" : "Flash";
  const weights = match[2] ? "Q" + match[2] : "Native";
  return {id: item.id, family, weights, label: family + " " + weights};
}
function syncModel(d) {
  d.models = (d.models || []).map(profile);
  const selected = d.models.find(entry => entry.id === d.model) || d.models[0] || null;
  const changed = model && model.id !== selected?.id;
  if (changed) clearChat();
  if (changed || !d.ready) {
    for (const series of Object.values(tracking)) series.length = 0;
  }
  if (changed || changing(d) || (last && last.ready !== d.ready) || !selected) $("modelDialog").close();
  model = selected;
  last = d;
  title();
  const label = d.ready && model ? "Message " + model.label : "Message";
  $("prompt").setAttribute("aria-label", label);
  $("messages").setAttribute("aria-label", d.ready && model ? "Conversation with " + model.label : "Conversation");
}
function setWeights(preferred) {
  if (!last) return;
  const choices = last.models.filter(entry => entry.family === $("family").value);
  if (!choices.length) return;
  $("weights").replaceChildren(...choices.map(entry => new Option(entry.weights, entry.id)));
  $("weights").value = (choices.find(entry => entry.weights === preferred) || choices[0]).id;
  update();
}
function chooseModel() {
  if (locked() || !model) return;
  const families = [...new Set(last.models.map(entry => entry.family))];
  $("family").replaceChildren(...families.map(name => new Option(name, name)));
  $("family").value = model.family;
  $("modelTitle").textContent = last.ready ? "Manage model" : "Load model";
  $("load").textContent = last.ready ? "Switch model" : "Load model";
  $("unload").hidden = !last.ready;
  setWeights(model.weights);
  $("modelDialog").showModal();
}
$("family").onchange = () => setWeights($("weights").selectedOptions[0]?.textContent);
$("weights").onchange = update;
$("modelButton").onclick = $("choose").onclick = chooseModel;
$("modelForm").onsubmit = event => {
  event.preventDefault();
  if (!$("load").disabled) requestModel($("weights").value);
};
$("unload").onclick = () => requestModel(null);
$("power").onclick = () => last?.ready ? requestModel(null) : chooseModel();

function title() {
  document.title = "doit · " + (monitor() ? "Monitor" : "Chat") + (last?.ready && model ? " · " + model.label : "");
}
function route() {
  $("monitorPage").hidden = !monitor();
  $("chatPage").hidden = monitor();
  for (const link of document.querySelectorAll("nav a")) {
    const active = (link.id === "monitorLink") === monitor();
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  title();
  update();
  if (monitor()) charts();
}
for (const link of document.querySelectorAll("nav a")) link.onclick = event => {
  if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  if (link.pathname !== location.pathname) history.pushState({}, "", link.href);
  route();
};
window.onpopstate = route;
function toggleTools(show) {
  $("moreTools").setAttribute("aria-expanded", String(show));
}
$("moreTools").onclick = () => toggleTools($("moreTools").getAttribute("aria-expanded") !== "true");
document.addEventListener("click", event => {
  if (!event.target.closest("#moreTools")) toggleTools(false);
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && $("moreTools").getAttribute("aria-expanded") === "true") {
    toggleTools(false);
    $("moreTools").focus();
  }
});
$("settings").onclick = () => $("config").showModal();
$("contextButton").onclick = () => {
  $("config").showModal();
  $("context").focus();
};
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.querySelector("[data-close]").onclick = () => dialog.close();
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
}
function setTheme(light) {
  const theme = light ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  $("theme").innerHTML = icon(light ? "moon" : "sun") + "<span>" + (light ? "Dark mode" : "Light mode") + "</span>";
  $("theme").title = light ? "Switch to dark mode" : "Switch to light mode";
  $("theme").setAttribute("aria-label", $("theme").title);
  try { localStorage.setItem("doit.theme", theme) } catch {}
  charts();
}
$("theme").onclick = () => setTheme(document.documentElement.dataset.theme !== "light");

// Static linework keeps the idle page free of animation and GPU activity.
function drawWaves() {
  const waves = $("waves");
  for (let i = 0; i < 26; i++) {
    const f = i / 25;
    const path = document.createElementNS(waves.namespaceURI, "path");
    path.setAttribute("d", [
      "M-10 " + (116 + f * 92),
      "C175 " + (318 - f * 156) + " 290 " + (14 + f * 244) + " 470 " + (116 + f * 65),
      "S699 " + (239 - f * 182) + " 858 " + (171 - f * 42),
      "S1110 " + (282 - f * 318) + " 1240 " + (168 - f * 55),
      "S1410 " + (88 + f * 220) + " 1450 " + (110 + f * 85)
    ].join(" "));
    waves.append(path);
  }
}
function charts() {
  if (!monitor() || !last?.ready) return;
  for (const [id, series] of Object.entries(tracking)) {
    const canvas = $(id), w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) continue;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = w * ratio;
    canvas.height = h * ratio;
    const ctx = canvas.getContext("2d");
    const style = getComputedStyle(canvas);
    ctx.scale(ratio, ratio);
    const high = id === "gpuChart" ? 100 : Math.max(1, ...series) * 1.12;
    ctx.strokeStyle = style.getPropertyValue("--line");
    ctx.setLineDash([3,4]);
    for (let j = 0; j <= 3; j++) {
      const y = j * (h - 8) / 3 + 4;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    if (!series.length) continue;
    const gradient = ctx.createLinearGradient(0, 0, 0, h);
    gradient.addColorStop(0, style.color);
    gradient.addColorStop(1, "transparent");
    const x = i => 3 + (i + 60 - series.length) * (w - 6) / 59;
    const y = n => h - 4 - n / high * (h - 8);
    ctx.setLineDash([]);
    ctx.lineJoin = "round";
    ctx.strokeStyle = style.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    series.forEach((n, i) => ctx.lineTo(x(i), y(n)));
    ctx.stroke();
    const right = x(series.length - 1);
    ctx.lineTo(right, h);
    ctx.lineTo(x(0), h);
    ctx.closePath();
    ctx.fillStyle = gradient;
    ctx.globalAlpha = 0.24;
    ctx.fill();
    ctx.beginPath();
    ctx.globalAlpha = 1;
    ctx.arc(right, y(series.at(-1)), 2.6, 0, Math.PI*2);
    ctx.fillStyle = style.color;
    ctx.fill();
  }
}
window.onresize = charts;

function update() {
  const blocked = locked(), ready = last?.ready === true;
  const name = model?.label || "model";
  $("submit").innerHTML = icon(running ? "stop" : "send");
  $("submit").setAttribute("aria-label", running ? "Stop generation" : "Send message to " + name);
  $("submit").disabled = !running && (blocked || !ready || !$("prompt").value.trim());
  $("prompt").disabled = blocked || !ready;
  $("fresh").hidden = monitor() || !$("welcome").hidden;
  $("fresh").disabled = $("settings").disabled = $("remove").disabled = $("contextButton").disabled = blocked;
  $("attach").disabled = $("file").disabled = blocked || !ready || !last?.settings?.vision;
  $("modelButton").disabled = $("power").disabled = $("choose").disabled = blocked || !model;
  $("unload").disabled = blocked || !ready;
  const same = ready && $("weights").value === model?.id;
  $("load").disabled = blocked || same || !last?.models.some(m => m.id === $("weights").value);
  $("modelHint").hidden = !turns.length || $("weights").value === model?.id;

  for (const key of keys) $(key).disabled = blocked;
  $("mtp_kv_bits").disabled = $("mtp_depth").disabled = blocked || !$("mtp").checked;
}
function showState(d, target = model) {
  const ready = !!d?.ready;
  const loading = ["loading","warming"].includes(d?.phase);
  const pending = loading || d?.phase === "unloading";
  const pct = loading && Number.isFinite(d?.load_pct) ? Math.round(d.load_pct) : null;
  const suffix = pct == null ? "" : " · " + pct + "%";
  let state = d ? labels[d.phase] || d.phase || "Waiting" : "Offline";
  if (d?.phase === "idle" && (!ready || d.busy)) state = d.busy ? "Busy" : "Waiting";
  const name = (ready || loading) && target ? target.label : pending || !d ? state : "No model loaded";
  $("modelButton").dataset.state = ready ? "ready" : pending ? "pending" : "idle";
  $("modelName").textContent = name;
  $("modelButton").title = ready ? "Manage model" : "Choose model";
  $("launch").hidden = ready;
  $("write").hidden = !ready;
  $("choose").hidden = !target || pending || !d;
  let message = "";
  if (!d) message = "Connecting to the local server…";
  else if (!target) message = "No models found. Install a complete .dt set and restart doit.";
  else if (pending) message = state + (pct === null ? "…" : suffix);
  else if (!ready && d.error) message = d.error;
  $("launchText").textContent = message;
  $("launchText").hidden = !message;
  $("loadProgress").hidden = !loading;
  if (pct > 0) $("loadProgress").value = pct;
  else $("loadProgress").removeAttribute("value");
  $("power").classList.toggle("primary", !ready && !pending);
  $("power").querySelector("span").textContent = pending ? state + "…" : ready ? "Unload" : "Load model";
  $("powerSymbol").setAttribute("href", ready || d?.phase === "unloading" ? "#powerIcon" : "#layers");
  $("power").hidden = !target || !d;
  $("badge").textContent = message || (ready ? state : "Load a model to see inference metrics.");
  $("monitorFoot").hidden = !ready;
  $("metrics").classList.toggle("standby", !ready);
  renderRates(d);
  $("details").hidden = !d;
  $("expertPanel").hidden = $("generationDetails").hidden = !ready;
  $("device").hidden = $("gpuName").hidden = !ready || !d.gpu_total;
  $("status").textContent = state;
  $("status").hidden = !ready;
  let progress = "";
  if (d?.phase === "prefill") {
    progress = d.prefilled + " / " + d.prompt_tokens + " tokens" + (d.block ? " · Block " + d.block + "/" + d.blocks : "");
  }
  if (["decode", "thinking"].includes(d?.phase)) progress = d.generated + " tokens";
  $("progress").hidden = !progress;
  $("progress").textContent = progress;
}

function generationRate(d) {
  if (!d) return null;
  if ("tg_avg" in d) return Number.isFinite(d.tg_avg) ? d.tg_avg : null;
  // Older servers expose the request clocks but no per-response rate.
  const seconds = d.elapsed - d.ttft;
  return d.generated > 1 && seconds > 0 ? (d.generated - 1) / seconds : null;
}

function renderRates(d) {
  const ready = d?.ready && d.phase !== "encoding";
  const cached = ready && d.prompt_tokens > 0 && d.prefix_tokens === d.prompt_tokens;
  const pp = cached ? "Cached" : ready && d.prefill_tps > 0 ? d.prefill_tps.toFixed(2) : "—";
  const tg = ready ? generationRate(d) : null;
  const gpu = d?.ready && Number.isFinite(d.gpu_busy) ? d.gpu_busy.toFixed(1) : "—";
  $("chatPP").textContent = $("pp").textContent = pp;
  $("chatPPUnit").hidden = $("ppUnit").hidden = cached;
  $("chatTG").textContent = $("tps").textContent = tg == null ? "—" : tg.toFixed(2);
  $("chatGPU").textContent = $("busy").textContent = gpu;
}

function meter(key, v, max) {
  $(key).textContent = max ? gb(v) + " / " + gb(max) + " GiB" : "—";
  $(key + "Bar").style.width = Math.min(100, 100 * v / max || 0) + "%";
}
function renderStatus(d) {
  syncModel(d);
  showState(d);
  if (!configuring && d.settings) for (const key of keys) {
    const input = $(key);
    if (input === document.activeElement) continue;
    const value = d.settings[key];
    if (input.type === "checkbox") input.checked = value;
    else if (value !== undefined && input.value !== String(value)) input.value = String(value);
  }
  const kv = bits => ({16: "BF16", 8: "FP8", 4: "FP4"})[bits] || "—";
  const cfg = d.settings || {};
  $("attnName").textContent = d.attention_backend || (cfg.flash_attention ? "HIP FlashAttention" : "PyTorch reference");
  $("kvName").textContent = d.kv_format || kv(cfg.kv_bits);
  $("mtpKvName").textContent = cfg.mtp ? d.mtp_kv_format || kv(cfg.mtp_kv_bits) : "Off";
  const cw = !d.context ? "" : d.context === 1048576 ? "1M" : (d.context / 1024) + "K";
  $("windowSize").textContent = cw;
  meter("ram", d.ram_total - d.ram_available, d.ram_total);
  $("cpu").textContent = d.cpu == null ? "—" : d.cpu.toFixed(0) + "%";
  $("cpuBar").style.width = (d.cpu || 0) + "%";
  $("configInfo").textContent = configuring ? "Applying settings…" : "Changes apply to local requests.";
  $("attach").title = cfg.vision ? "Attach image" : "Enable vision in settings to attach an image";
  if (!d.ready) return;
  const used = (turns.length || running) ? (d.prompt_tokens || 0) + (d.generated || 0) : 0;
  $("tokens").textContent = (used ? used.toLocaleString() + " / " : "") + cw;
  $("contextButton").style.setProperty("--usage", Math.min(100, 100 * used / d.context || 0) + "%");
  $("gpuName").textContent=d.gpu||"—";
  meter("gpu",d.gpu_allocated||0,d.gpu_total);
  const showShared=d.shared_used!=null&&d.shared_total>0;
  $("sharedMeter").hidden=$("sharedRow").hidden=!showShared;
  if(showShared)meter("shared",d.shared_used,d.shared_total);
  $("dedicatedRow").hidden=d.dedicated_used==null||!d.dedicated_total;
  $("dedicated").textContent=gb(d.dedicated_used)+" / "+gb(d.dedicated_total)+" GiB";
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
  const showReads = d.prefill_records != null && d.prompt_tokens > 0;
  $("ppReadsRow").hidden = $("ppWaitRow").hidden = !showReads;
  if (showReads) {
    const prefill = d.phase === "prefill";
    const bytes = prefill ? d.read_bytes : d.prefill_bytes;
    const wait = prefill ? d.host_wait_s : d.prefill_wait_s;
    $("ppReads").textContent = gb(bytes) + " GiB";
    $("ppWait").textContent = (wait || 0).toFixed(2) + " s";
  }
  const depth=d.busy?(d.mtp_active_depth??d.mtp_depth):d.mtp_depth;
  $("mtpResident").textContent=d.ready?(d.mtp_resident||0)+" / 512"+(d.mtp_pinned?" · Pinned":""):"—";
  $("mtpHits").textContent=d.mtp_routes?(100*d.mtp_hits/d.mtp_routes).toFixed(1)+"%":"—";
  $("mtpReads").textContent=d.mtp_routes?String(d.mtp_reads):"—";
  $("mtpLabel").textContent=(depth?"MTP"+depth:"MTP")+" accepted";
  $("mtpCount").textContent=depth?d.accepted+" / "+d.drafted:"Off";
  $("perCheck").textContent=d.verify_passes?(d.target_tokens/d.verify_passes).toFixed(2):"—";
  $("prefilled").textContent=d.prompt_tokens?d.prefilled+" / "+d.prompt_tokens+" tok":"—";
  const avg=k=>d[k+"_gpu_samples"]?d[k+"_gpu_average"].toFixed(1)+"%":"—";
  $("phaseAvgs").textContent=avg("prefill")+" / "+avg("decode");
  $("thought").textContent=(d.thinking_tokens||0).toLocaleString();
  $("generated").textContent=(d.generated||0).toLocaleString();
  $("saved").textContent=(d.group_savings||0).toLocaleString();
  $("monitorFoot").textContent="Last 60 seconds"+(d.gpu_scope?" · "+d.gpu_scope:"");
  const series = {
    ppChart: d.phase === "prefill" ? d.prefill_tps : 0,
    chart: ["decode", "thinking"].includes(d.phase) ? generationRate(d) || 0 : 0,
    gpuChart: d.gpu_busy || 0,
  };
  for(const key in series){tracking[key].push(series[key]);if(tracking[key].length>60)tracking[key].shift()}
  charts();
}

async function poll() {
  if (modelRequest) return;
  const id = ++pollId;
  polling = true;
  try {
    const response = await fetch("/api/status", {cache: "no-store"});
    if (!response.ok) throw Error("Status unavailable");
    const d = await response.json();
    if (id !== pollId) return;
    renderStatus(d);
  } catch {
    if (id !== pollId) return;
    last = null;
    $("modelDialog").close();
    showState(null);
    title();
  } finally {
    if (id === pollId) {
      polling = false;
      update();
    }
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
async function requestModel(id) {
  if (locked()) return;
  const unload = id === null;
  const target = unload ? model : last.models.find(m => m.id === id);
  if (!target || (unload ? !last.ready : (last.ready && id === model.id))) return;
  $("modelDialog").close();
  // Discard old status responses until this explicit request has reached the service.
  ++pollId;
  polling = false;
  modelRequest = true;
  showState({ready: false, phase: unload ? "unloading" : "loading"}, target);
  update();
  try {
    if (unload) await post("/api/unload");
    else await post("/api/load", {model: id});
  } catch (e) {
    toast(e.message);
  } finally {
    modelRequest = false;
    await poll();
  }
}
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
 $("chatPage").classList.add("empty");$("tokens").textContent=$("windowSize").textContent;$("contextButton").style.removeProperty("--usage");
}
$("fresh").onclick=()=>{if(locked())return;clearChat();update();$("prompt").focus()};
$("prompt").oninput=()=>{const p=$("prompt");p.style.height="auto";p.style.height=p.scrollHeight+"px";update()};
$("prompt").onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey&&!e.isComposing){e.preventDefault();if(!running&&!$("submit").disabled)submit()}};
async function submit(){
 if(running){await post("/api/cancel").catch(e=>toast(e.message));return}
 const input=$("prompt"),q=input.value.trim();if(!q||locked()||last.ready!==true)return;
 const modelId=last.model, author=model.label, conversation=turns;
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
  let btn=document.createElement("button");btn.innerHTML=icon("copy");btn.title="Copy response";btn.setAttribute("aria-label",btn.title);btn.onclick=()=>copy(result);
  const tg = usage && "tg_avg" in usage ? usage.tg_avg :
    (last?.model === modelId && usage?.completion_tokens === last.generated ? generationRate(last) : null);
  const average = tg == null ? "" : " · TG avg " + tg.toFixed(2) + " tok/s";
  info.append(btn,document.createTextNode((usage?usage.completion_tokens+" tok":"")+average+(reason==="length"?" · Token limit":"")));
  target.after(info);
 }catch(e){target.textContent="Request failed · "+e.message;if(conversation===turns&&!input.value)input.value=q}
 finally{running=false;input.oninput();scrollBottom();await poll()}
}
$("submit").onclick=submit;

drawWaves();
let light = false;
try { light = localStorage.getItem("doit.theme") === "light" } catch {}
setTheme(light);
route();
poll();
setInterval(() => { if (!polling) poll() }, 1000);
