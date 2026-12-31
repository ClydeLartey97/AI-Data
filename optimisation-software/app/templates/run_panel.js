/* Training a job on this computer. A separate program does the work, so closing this page does not stop it. */
var RUNNING=["starting","waiting","running","paused"],lastRun=null,runTimer=null;
function clock(seconds){return new Intl.DateTimeFormat("en-GB",{weekday:"short",hour:"2-digit",minute:"2-digit"}).format(new Date(seconds*1000))}
function runTime(seconds){return seconds==null?"–":length(seconds/3600)}
/* "43 to 56 min", or "50 min to 1.2 h" when the units differ. */
function timeRange(low,high){var from=length(low),to=length(high),unit=/^([\d.,]+)( \S+)$/,a=unit.exec(from),b=unit.exec(to);if(a&&b&&a[2]===b[2]&&a[2]===" min"&&low*60>=10){from=String(Math.floor(low*60));to=Math.ceil(high*60)+" min"}else if(a&&b&&a[2]===b[2])from=a[1];return from===to?to:from+" to "+to}
function guessed(run,seconds){return run.seconds_range?timeRange(run.seconds_range[0]/3600,run.seconds_range[1]/3600):runTime(seconds)}
function watthours(joules){return joules==null?"–":short(joules/3600)+" Wh"}
function smallMoney(value,currency){return Math.abs(value)>=.1?money(value,currency):new Intl.NumberFormat("en-GB",{style:"currency",currency:currency,maximumSignificantDigits:2,minimumSignificantDigits:2}).format(value)}
/* A job trains a model, runs one over some data, or tests one on it. */
function runKind(run){return run.method==="inference"?"run":run.method==="evaluation"?"test":"train"}
function counted(n,one){return Math.round(n).toLocaleString("en-GB")+" "+one+(Math.round(n)===1?"":"s")}
function runResults(run){var r=run.results;if(!r||!r.examples)return"";
  return r.written==null?(r.error==null?"":" Its error on this data was "+r.error.toFixed(2)+". Lower is better, and it can be compared between models that split text into the same tokens."):
    " It wrote "+counted(r.examples,"answer")+", "+counted(r.written/r.examples,"token")+" long on average"+(run.kept?", and kept "+run.kept.toLocaleString("en-GB")+" from before it stopped":"")+"."+(r.cut?" "+counted(r.cut,"answer")+" reached the longest allowed and "+(r.cut===1?"was":"were")+" cut short.":"")}
/* A job that was carried on starts with the part that was done before. */
function runShare(run){return run.before+(1-run.before)*run.progress}
function runStatus(run){
  if(run.status==="starting")return"Starting";
  if(run.status==="waiting")return"Waiting until "+clock(run.next_start)+", the time the plan picked. Keep this Mac plugged in with its lid open.";
  if(run.status==="paused")return"Paused until "+clock(run.next_start)+", when power is cheaper";
  if(run.stage==="sample")return run.samples&&run.samples.before?"Writing a sample to finish":"Writing a sample before it learns";
  if(run.stage==="restarting")return"Loading the model again";
  if((run.stage==="answering"||run.stage==="scoring")&&run.results)return(run.kept+run.results.examples).toLocaleString("en-GB")+" of "+run.examples.toLocaleString("en-GB")+" examples "+(run.stage==="answering"?"answered":"read");
  var part=/^(training|testing), pass (\d+)$/.exec(run.stage||"");
  return part?(part[1]==="training"?"Pass "+part[2]+" of "+run.passes+" through the data":"Testing after pass "+part[2]+" of "+run.passes):"Loading the model"}
function runEnd(run){if(run.status!=="finished")return(run.message||"It did not finish").replace(/\.?$/,".")+" It got to "+Math.floor(runShare(run)*100)+"%."+runResults(run);
  var t=runTotals(run),m=run.money;return"It took "+runTime(t[1])+" against an estimated "+guessed(run,t[0])+(t[3]==null?"":", and used "+watthours(t[3])+" of electricity"+(m&&m.cost!=null?", which cost "+runCost(m.cost,m.currency):""))+"."+(runKind(run)==="train"&&run.before?" It carried on from "+Math.floor(run.before*100)+"% of the way, so that is for the rest.":"")+runResults(run)+(m?" "+runSaving(m,true):"")}
function runCost(value,currency){return Math.abs(value)<1e-9?"nothing":Math.abs(value)<.0001?(value<0?"minus ":"")+"under "+new Intl.NumberFormat("en-GB",{style:"currency",currency:currency,maximumSignificantDigits:1}).format(.0001):smallMoney(value,currency)}
/* The real cost next to running straight away. The second figure is worked out, because it did not happen. */
function runSaving(m,done){
  if(m.cost==null)return"There is no price for some of the hours it ran, so the cost is not known.";
  if(!m.waited)return"It ran straight away at full power, so its timing saved nothing."+runPrices(m);
  if(m.cost_now==null)return"There is no price for some of the hours it would have used straight away, so the saving is not known.";
  var gain=m.saved;return"Running it straight away at full power would have cost "+runCost(m.cost_now,m.currency)+(done?"":" for the work so far")+", so waiting "+(Math.abs(gain)<1e-9?"made no difference":(gain>0?"saved ":"cost an extra ")+runCost(Math.abs(gain),m.currency)+(m.cost_now>0?" ("+(Math.abs(gain)/m.cost_now*100).toFixed(1)+"%)":""))+"."+runPrices(m)}
function runPrices(m){return m.estimated?" This is an estimate, because some of those prices are forecasts.":m.stored?" Some of those hours use the stored market price, because no day-ahead price was known when it started.":""}
function runPasses(run){var total=run.stages.reduce(function(sum,s){return sum+s.estimated_seconds},0),found=[],at=0;
  run.stages.forEach(function(s){at+=s.estimated_seconds/total;var name=/pass (\d+)$/.exec(s.label);if(!name)return;var last=found[found.length-1];
    if(!last||last.name!==name[1])found.push(last={name:name[1]});last.end=at});if(found.length)found[found.length-1].end=1;return found}
function drawRun(run){var passes=runPasses(run),track=document.getElementById("runTrack"),marks=document.getElementById("runMarks"),key=run.id;
  if(track.dataset.run!==key){track.dataset.run=key;track.querySelectorAll("i").forEach(function(i){i.remove()});marks.replaceChildren();var from=0;
    if(run.before){var kept=document.createElement("span");kept.style.width=run.before*100+"%";kept.textContent="Before it stopped";marks.appendChild(kept);from=run.before}
    passes.forEach(function(p,n){var end=run.before+(1-run.before)*p.end;if(n||run.before){var tick=document.createElement("i");tick.style.left=from*100+"%";track.appendChild(tick)}
      var mark=document.createElement("span");mark.style.width=(end-from)*100+"%";mark.textContent=passes.length>8?p.name:"Pass "+p.name;marks.appendChild(mark);from=end})}
  var share=Math.min(100,runShare(run)*100);document.getElementById("runFill").style.width=share+"%";track.setAttribute("aria-valuenow",Math.floor(share));
  [].slice.call(marks.children,run.before?1:0).forEach(function(mark,n){mark.classList.toggle("on",run.progress<passes[n].end&&(!n||run.progress>=passes[n-1].end))});
  var points=run.losses||[],tests=run.test_losses.map(function(loss,n){n-=run.tests_before;return passes[n]?[passes[n].end,loss]:null}).filter(Boolean);document.getElementById("runChart").hidden=points.length<3;if(points.length<3)return;
  var values=points.concat(tests).map(function(p){return p[1]}),high=Math.max.apply(null,values),low=Math.min.apply(null,values),room=(high-low)||1,y=function(v){return 4+92*(high-v)/room};
  document.getElementById("runHigh").textContent=high.toFixed(2);document.getElementById("runLow").textContent=low.toFixed(2);
  document.getElementById("runCurve").setAttribute("d",points.map(function(p,n){return(n?"L":"M")+(p[0]*100).toFixed(2)+" "+y(p[1]).toFixed(2)}).join(""));
  document.getElementById("runDots").replaceChildren.apply(document.getElementById("runDots"),tests.map(function(p,n){var dot=document.createElement("i");dot.style.left=p[0]*100+"%";dot.style.top=y(p[1])+"%";dot.title="Test after pass "+(run.tests_before+n+1)+": "+p[1].toFixed(2);return dot}))}
function runTotals(run){return["estimated_seconds","seconds","estimated_joules","joules"].map(function(key){var seen=run.stages.filter(function(s){return s[key]!=null});return seen.length?seen.reduce(function(sum,s){return sum+s[key]},0):null})}
/* A live run is on Overview. Once it ends it is on History. */
var liveHere=false;
function showRun(run,method){lastRun=run;var active=!!run&&RUNNING.indexOf(run.status)>=0;liveHere=liveHere||active;
  document.getElementById("runSection").hidden=!run||(ON_OVERVIEW?!liveHere:active);window.dispatchEvent(new CustomEvent("training-run",{detail:run}));if(!run)return;var set=function(id,text){document.getElementById(id).textContent=text};
  var sumsOf=runTotals(run),section=document.getElementById("runSection"),schedule=document.getElementById("scheduleSection"),moving=run.status==="running"||run.status==="starting",hide=function(id,yes){document.getElementById(id).hidden=yes};
  /* What is happening now goes first. */
  if(schedule&&active&&section.nextElementSibling!==schedule){schedule.parentNode.insertBefore(section,schedule);section.style.margin="0 0 16px"}
  section.classList.toggle("is-live",active);section.classList.toggle("is-moving",moving);
  var kind=runKind(run),doing={train:"Training",run:"Running",test:"Testing"}[kind],said={train:[" is learning from "," will learn from "," learned from "," was learning from "],run:[" is answering "," will answer "," answered "," was answering "],test:[" is being tested on "," will be tested on "," was tested on "," was being tested on "]}[kind];
  set("runHeading",moving?doing+" now":active?doing+", "+run.status:run.status==="finished"?{train:"Last training run",run:"Last run",test:"Last test"}[kind]:doing+" stopped");
  set("runTitle",active?run.job_id+", started "+clock(run.created):run.job_id+(run.finished?" finished "+clock(run.finished):" did not finish")+(sumsOf[1]==null?"":". "+runTime(sumsOf[1])+(sumsOf[3]==null?"":", "+watthours(sumsOf[3]))+"."));
  set("runWhat",run.model_name+said[moving||run.status==="paused"?0:active?1:run.status==="finished"?2:3]+run.data_name);
  set("runSub",[run.examples.toLocaleString("en-GB")+" examples"+(kind==="train"?", "+run.passes+(run.passes===1?" pass":" passes"):""),kind==="train"?run.method==="lora"?"LoRA fine-tuning":"full fine-tuning":kind==="run"&&run.goal?"Asked: "+run.goal.replace(/[.\s]+$/,""):"",run.uses?"the model you trained before it":"",run.device].filter(Boolean).join(". ")+".");
  hide("runLive",!active);hide("runDone",active);set("runDone",active?"":runEnd(run));if(!active&&ON_OVERVIEW){var more=document.createElement("a");more.href="/decisions#runHistory";more.textContent="Compare it with other runs";document.getElementById("runDone").append(" ",more)}if(!active&&kind==="run"&&run.results&&run.results.examples){var file=document.createElement("a");file.href="/api/v1/runs/"+encodeURIComponent(run.id)+"/answers";file.download="";file.textContent="Download the answers";var data=document.createElement("a");data.href="/components?answers="+encodeURIComponent(run.id);data.textContent="Use them as data";document.getElementById("runDone").append(" ",file);if(run.status==="finished")document.getElementById("runDone").append(" ",data)}
  document.getElementById("carryOn").hidden=active||!run.can_carry_on;
  document.querySelector("#runReading summary").textContent=kind==="run"?"The last answer it wrote":"What it is learning from now";document.getElementById("stopRun").textContent=kind==="train"?"Stop training":"Stop";document.getElementById("runTrack").setAttribute("aria-label","How much of the job is done");set("runState",runStatus(run));set("runPercent",Math.floor(runShare(run)*100)+"%");
  var sums=runTotals(run),left=run.finishes?Math.max(0,run.finishes-Date.now()/1000):null;
  set("runLeft",left==null?"–":left<60?"Under 1 min":left<5400?Math.round(left/60)+" min":(left/3600).toFixed(1)+" h");set("runEnds",run.finishes?"Ends about "+clock(run.finishes):"");
  set("runTaken",runTime(sums[1]));set("runTakenSub",guessed(run,sums[0])+" estimated in all");set("runWatts",run.watts?run.watts.toFixed(1)+" W":"–");
  set("runEnergy",watthours(sums[3]));set("runCost",run.money&&run.money.cost!=null?"Costs "+runCost(run.money.cost,run.money.currency):"");
  hide("runReading",!(moving&&run.reading));set("runText",run.reading||"");document.getElementById("stopRun").hidden=!active;drawRun(run);if(ON_OVERVIEW)markJobs();
  if(!active&&!document.getElementById("runSection").hidden){try{localStorage.setItem("optimisation-seen-run",run.id)}catch(error){}}
  var body=document.getElementById("runRows"),rows=run.stages.map(function(s){return[s.label.charAt(0).toUpperCase()+s.label.slice(1),s.estimated_seconds,s.seconds,s.estimated_joules,s.joules]}),t=runTotals(run);rows.push(["Total",t[0],t[1],t[2],t[3]]);
  body.replaceChildren.apply(body,rows.map(function(r){var row=document.createElement("tr"),name=document.createElement("th");name.scope="row";name.textContent=r[0];row.appendChild(name);addCells(row,[runTime(r[1]),runTime(r[2]),watthours(r[3]),watthours(r[4])]);return row}));
  var notes=[],m=run.money;if(m&&active)notes.push(runSaving(m));
  if(run.learned_runs)notes.push("The estimate was corrected by "+run.learned_runs+" earlier runs of this model on this device.");
  if(run.test_losses.length)notes.push("Error on the held-back examples after each pass: "+run.test_losses.map(function(x){return x.toFixed(2)}).join(", ")+". Lower is better.");
  if(run.tokens&&kind==="train")notes.push("The data came to "+Math.round(run.tokens).toLocaleString("en-GB")+" tokens, against an estimated "+Math.round(run.estimated_tokens).toLocaleString("en-GB")+".");
  if(run.memory_gb)notes.push("It used up to "+run.memory_gb.toFixed(1)+" GB of memory, against an estimated "+Number(run.estimated_memory_gb).toFixed(1)+" GB.");
  if(run.data_seconds>5)notes.push("It stood still for "+runTime(run.data_seconds)+" in all, waiting for data from Hugging Face.");
  if(run.restart_seconds)notes.push("Loading the model again after pauses took "+runTime(run.restart_seconds)+".");
  if(method)showRun.method=method;if(showRun.method)notes.push("Energy covers the "+showRun.method+". Memory, storage and the power supply are left out.");
  set("runNote",notes.join(" "));var s=run.samples||{};document.getElementById("runSample").hidden=!s.before;if(s.before){set("runPrompt",s.before.prompt);set("runBefore",s.before.text);set("runAfter",s.after?s.after.text:"Written when the training is finished.")}}
document.getElementById("stopRun").addEventListener("click",async function(){if(!lastRun||!confirm(runKind(lastRun)==="run"?"Stop this run? The answers it has written are kept, and you can carry it on until another job is started.":runKind(lastRun)==="test"?"Stop this test? It cannot be carried on.":"Stop this training run? What it has learned so far is kept, and you can carry it on until another job is started."))return;this.disabled=true;
  try{await fetch("/api/v1/runs/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:lastRun.id})})}catch(error){}this.disabled=false;setTimeout(watchRun,1200)});
document.getElementById("carryOn").addEventListener("click",async function(){if(!lastRun)return;var button=this,say=document.getElementById("carryNote");button.disabled=true;say.textContent="Starting…";
  try{var reply=await fetch("/api/v1/runs",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({carry_on:lastRun.id})}),data=await reply.json();if(!reply.ok)throw new Error(data.error);say.textContent="";
    if(ON_OVERVIEW)showRun(data.run);else location.href="/"}catch(error){say.textContent=error.message}button.disabled=false});
