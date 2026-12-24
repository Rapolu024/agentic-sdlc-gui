"use strict";
const $ = id => document.getElementById(id);
const label = value => String(value || "—").replaceAll("_", " ").replace(/\b\w/g,c=>c.toUpperCase());
const stageNames = {requirements:"Requirements", specification:"Specification", context:"Context engineering", development:"Development", testing:"Testing", security:"Safety & security"};
const roleNames = {independent_checklist:"Independent checklist", creator:"Creator agent", reviewer:"Reviewer agent", advance:"Advance stage", test_execution:"Sandbox test execution"};
const runSelect = $("run-select"); let selectedRun = "", selectedStage = null, current = null, lastFingerprint = "", fetching = false, activeStarted = null;
function el(tag,text,cls){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;if(cls)e.className=cls;return e;}
function set(id,text){$(id).textContent=text;}
function badge(id,status,text){const e=$(id);e.className="badge "+status;e.textContent=text||label(status);}
function duration(s){if(!Number.isFinite(s)||s<0)return "—";const n=Math.floor(s);return Math.floor(n/60)+":"+String(n%60).padStart(2,"0");}
function count(n){return Number(n).toLocaleString();}
function showNotice(msg){$("notice").hidden=!msg;set("notice",msg||"");}
async function get(url){const response=await fetch(url,{cache:"no-store"});if(!response.ok)throw Error("Unable to read local workflow data");return response.json();}
const csrf=document.querySelector('meta[name="csrf-token"]').content;
function showError(msg){const b=$("error-banner");b.hidden=!msg;b.textContent=msg||"";}
async function post(url,body){const response=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json","X-CSRF-Token":csrf},body:JSON.stringify(body||{})});
  const data=await response.json().catch(()=>({}));if(!response.ok)throw Error(data.error||("Request failed ("+response.status+")"));return data;}
async function act(fn){showError("");try{await fn();lastFingerprint="";await poll();}catch(e){showError(e.message);}}
function renderControls(d){
  const running=!!d.operation?.running;
  const gate=["awaiting_approval","needs_human"].includes(d.status)&&!running;
  const note=$("decision-note").value.trim();
  for(const id of ["decide-approve","decide-revise","decide-reject","decide-restart"])$(id).disabled=!gate||!note;
  $("accept-untested-row").hidden=!(d.phase===4&&!d.test_result);
  $("run-test").disabled=!(d.phase===4&&d.status==="awaiting_approval"&&!running);
  $("resume-run").disabled=running||["complete","rejected"].includes(d.status);
  $("export-run").disabled=d.status!=="complete"||running||!$("export-path").value.trim();
  $("download-report").disabled=false;
  badge("decision-state",running?"running":d.status,running?"Operation running":label(d.status));
  if(d.operation?.error)showError(d.operation.error.error_type+": "+d.operation.error.error);
}
function setOptions(runs){const signature=runs.map(r=>r.id+":"+r.status).join("|");if(runSelect.dataset.signature===signature)return;runSelect.dataset.signature=signature;runSelect.replaceChildren();
  if(!runs.length){runSelect.append(el("option","No runs found"));runSelect.value="";return;}
  runs.forEach(r=>{const o=el("option",r.project+" · "+r.id.slice(0,8)+" · "+label(r.status));o.value=r.id;runSelect.append(o);});
  if(!runs.some(r=>r.id===selectedRun)){selectedRun=runs[0].id;selectedStage=null;}runSelect.value=selectedRun;
}
function render(d){
  current=d;set("project",d.project);set("run-meta","Run "+d.id+" · "+label(d.mode)+" · checkpoint "+d.version);
  const active=d.activities.find(a=>a.status==="running");
  const latest=d.activities[0];const failed=latest&&["failed","interrupted"].includes(latest.status)&&d.status==="running"&&!active;
  const status=active?"running":failed?latest.status:d.status;
  badge("status",status);set("revision",String(d.attempt+1));activeStarted=active?.started??null;
  if(active){set("active-role",roleNames[active.role||active.operation]||label(active.operation));set("active-detail",(stageNames[active.phase]||label(active.phase))+" · call in progress");set("active-model",active.model||"—");showNotice("");}
  else if(failed){set("active-role","Workflow paused");set("active-detail",label(latest.operation)+" · "+(latest.error_type||label(latest.status)));set("active-model",latest.model||"—");showNotice("Resolve the error, then click Resume.");}
  else {set("active-role",d.status==="complete"?"All stages approved":d.status==="awaiting_approval"?"Waiting for your approval":d.status==="needs_human"?"Human decision required":d.status==="rejected"?"Workflow rejected":label(d.next));
    set("active-detail",d.stage?stageNames[d.stage]:"Workflow finished");set("active-model",d.next==="create"?d.creator_model||"—":d.reviewer_model||"—");
    let note="";if(d.status==="awaiting_approval")note="Review the output below, add a decision note, then Approve, Revise or Reject.";
    if(d.status==="needs_human")note="Review the findings, add a decision note, then Revise or Reject this stage.";
    if(d.status==="running"&&!d.operation?.running)note="No operation is running in this GUI. Click Resume to continue from the checkpoint.";
    showNotice(note);
  }
  if(!activeStarted)set("elapsed","—");updateClock();
  set("approved",String(d.approved.length)+" / 6");$("progress").value=d.approved.length;set("calls",count(d.call_count));
  const measured=d.calls.filter(c=>Number.isFinite(c.eval_count));set("tokens",measured.length?count(measured.reduce((a,c)=>a+c.eval_count,0)):"—");
  const rate=[...measured].reverse().find(c=>c.eval_duration>0);set("speed",rate?(rate.eval_count*1e9/rate.eval_duration).toFixed(1)+" t/s":"—");
  renderLive(active);renderStages();renderStage();renderTimeline();renderFindings();renderControls(d);
}
function renderLive(active){
  const metrics=active?.metrics||{};const step=metrics.step;
  const messages={checking_model:"Checking the installed local model",waiting_for_model:"Request sent. Waiting for the first response chunk (loading or processing the prompt).",generating:"Receiving model response as it is generated",validating:"Response received. Validating its structured output."};
  badge("live-status",active?"running":"pending",active?(step?label(step):"Running"):"Idle");
  set("live-message",active?(messages[step]||"Operation in progress. No streaming response yet."):"No agent is currently generating. Check the stage or approval status above.");
  set("live-chars",Number.isFinite(metrics.characters)?count(metrics.characters):"—");
  set("live-chunks",Number.isFinite(metrics.chunks)?count(metrics.chunks):"—");
  set("live-context",Number.isFinite(metrics.context_size)?count(metrics.context_size):"—");
  const preview=active&&typeof metrics.preview==="string"&&metrics.preview.length>0;
  $("live-preview-box").hidden=!preview;
  set("live-preview",preview?metrics.preview:"");
  if(preview)$("live-preview").scrollTop=$("live-preview").scrollHeight;
  $("live-hint").hidden=!!preview;
}
function renderStages(){if(!current)return;let target=$("stages");target.replaceChildren();const d=current;d.stages.forEach((s,i)=>{
    let done=d.approved.includes(s.key),active=d.stage===s.key;const b=el("button",undefined,"stage"+(done?" done":"")+(active?" active":"")+(s.key===(selectedStage||d.stage||d.stages.at(-1).key)?" selected":""));
    b.type="button";const top=el("div",undefined,"stage-top");top.append(el("span",String(i+1).padStart(2,"0")),el("span",done?"✓":active?"●":"○","indicator"));b.append(top,el("h4",stageNames[s.key]),el("p",done?"Approved":active?label(d.status):"Pending"));b.addEventListener("click",()=>{selectedStage=s.key;renderStages();renderStage();});target.append(b);
  });
}
function addItems(container,title,items){if(!items?.length)return;container.append(el("h4",title));for(const i of items){const box=el("div",undefined,"item");box.append(el("span",i.id,"item-id"),el("p",i.detail),el("p","Acceptance: "+i.acceptance,"criterion"),el("p","Evidence: "+(i.evidence||[]).join(", "),"criterion"));container.append(box);}}
function renderStage(){const d=current;if(!d)return;const stage=selectedStage||d.stage||d.stages.at(-1).key;const info=d.stages.find(x=>x.key===stage);set("detail-title",stageNames[stage]);const pending=d.stage===stage;badge("detail-badge",d.approved.includes(stage)?"complete":pending?d.status:"pending",d.approved.includes(stage)?"Approved":pending?label(d.status):"Pending");
  const c=$("stage-content");let openPaths=[...c.querySelectorAll("details[open]")].map(x=>x.dataset.path);c.replaceChildren();c.append(el("p",info.creator+" · "+info.reviewer,"criterion"));
  if(pending)addItems(c,"Independent checklist",d.checklist?.checks);
  const artifact=d.artifacts[stage]||(pending?d.draft:null);
  if(artifact){c.append(el("h4","Artifact summary"),el("p",artifact.summary));addItems(c,"Deliverables",artifact.items);if(artifact.questions?.length){c.append(el("h4","Open questions"));artifact.questions.forEach(q=>c.append(el("p",q)));}
    if(artifact.files?.length){c.append(el("h4","Proposed files"));artifact.files.forEach(f=>{const details=el("details");details.dataset.path=f.path;details.open=openPaths.includes(f.path);details.append(el("summary",f.path),el("pre",f.content));c.append(details);});}
  }else c.append(el("p","No artifact has been saved for this stage yet.","empty"));
  if(pending&&d.review){c.append(el("h4","Independent review · "+label(d.review.verdict)),el("p",d.review.explanation));}
  if(stage==="testing"&&d.test_result){c.append(el("h4","Test execution · exit "+d.test_result.exit_code),el("pre",d.test_result.output||""));}
  const decisions=d.decisions.filter(x=>x.stage===stage);if(decisions.length){c.append(el("h4","Decisions"));decisions.forEach(x=>c.append(el("p",label(x.decision)+" — "+x.note)));}
}
function renderTimeline(){if(!current)return;const c=$("timeline");const filter=$("event-filter").value;c.replaceChildren();
  const add=(status,title,description)=>{const event=el("div",undefined,"event "+status);let content=el("div");content.append(el("strong",title),el("p",description));event.append(el("div",undefined,"dot"),content);c.append(event);};
  if(filter!=="checkpoint")current.activities.filter(a=>filter!=="failure"||["failed","interrupted"].includes(a.status)).forEach(a=>{
    if(filter==="agent"&&!a.role)return;const seconds=a.finished?duration(a.finished-a.started):a.status==="running"?"In progress":"Interrupted";let extra=a.metrics?.eval_count!==undefined?" · "+count(a.metrics.eval_count)+" tokens":"";if(a.error_type)extra+=" · "+a.error_type;
    add(a.status,(stageNames[a.phase]||a.phase)+" · "+(roleNames[a.role||a.operation]||label(a.operation)),new Date(a.started*1000).toLocaleTimeString()+" · "+label(a.status)+" · "+seconds+extra);
  });
  if(filter==="all"||filter==="checkpoint")current.events.forEach(event=>add("checkpoint","Checkpoint "+event.version+" · "+label(event.event),"Saved to local SQLite"));
  if(!c.children.length)c.append(el("p","No matching activity.","empty"));
}
function renderFindings(){const c=$("findings");c.replaceChildren();set("finding-count",current.findings.length+" findings");if(!current.findings.length){c.append(el("p","No recorded reviewer findings.","empty"));return;}[...current.findings].reverse().forEach(f=>{const box=el("div",undefined,"finding");box.append(el("h4",stageNames[f.stage]+" · "+label(f.severity)+" · "+f.check_id),el("p",f.explanation),el("p","Correction: "+f.correction,"muted"),el("p","Study: "+f.learning_topic,"muted"));c.append(box);});}
function updateClock(){if(activeStarted!==null)set("elapsed",duration(Date.now()/1000-activeStarted));}
async function poll(){if(fetching)return;fetching=true;try{const listing=await get("/api/runs");setOptions(listing.runs);if(selectedRun&&listing.runs.length){const requested=selectedRun;const detail=await get("/api/runs/"+encodeURIComponent(requested));if(requested===selectedRun){const fingerprint=JSON.stringify(detail);if(fingerprint!==lastFingerprint){lastFingerprint=fingerprint;render(detail);}}}else{showNotice("No runs yet. Enter a project folder above and click Start workflow.");}set("connection","Live · refreshed "+new Date().toLocaleTimeString());$("connection-dot").className="connected";}catch(e){set("connection","Connection unavailable");$("connection-dot").className="";showNotice("Cannot read current workflow data. Retrying automatically.");}finally{fetching=false;}}
runSelect.addEventListener("change",()=>{selectedRun=runSelect.value;selectedStage=null;lastFingerprint="";poll();});
$("preset-mada").addEventListener("click",()=>{$("project-path").value="projects/mada";$("config-path").value="";});
$("preset-template").addEventListener("click",()=>{$("project-path").value="projects/template";$("config-path").value="";});
$("start-run").addEventListener("click",()=>act(async()=>{
  const data=await post("/api/runs",{project_path:$("project-path").value.trim(),config_path:$("config-path").value.trim()||null});
  selectedRun=data.run_id;selectedStage=null;runSelect.dataset.signature="";
}));
for(const [id,decision] of [["decide-approve","approve"],["decide-revise","revise"],["decide-reject","reject"],["decide-restart","restart-development"]])
  $(id).addEventListener("click",()=>act(async()=>{
    await post("/api/runs/"+selectedRun+"/decide",{decision,note:$("decision-note").value.trim(),accept_untested:$("accept-untested").checked});
    $("decision-note").value="";$("accept-untested").checked=false;
  }));
$("run-test").addEventListener("click",()=>act(()=>post("/api/runs/"+selectedRun+"/test")));
$("resume-run").addEventListener("click",()=>act(()=>post("/api/runs/"+selectedRun+"/resume")));
$("export-run").addEventListener("click",()=>act(async()=>{
  const data=await post("/api/runs/"+selectedRun+"/export",{destination:$("export-path").value.trim()});
  showNotice("Exported approved files to "+data.exported);
}));
$("download-report").addEventListener("click",()=>{if(selectedRun)window.location="/api/runs/"+selectedRun+"/report";});
for(const id of ["decision-note","export-path"])$(id).addEventListener("input",()=>{if(current)renderControls(current);});
$("refresh").addEventListener("click",poll);$("event-filter").addEventListener("change",renderTimeline);
poll();setInterval(poll,2000);setInterval(updateClock,1000);
