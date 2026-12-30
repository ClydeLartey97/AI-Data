/* Training a job on this computer. A separate program does the work, so closing this page does not stop it. */
var RUNNING=["starting","waiting","running","paused"],lastRun=null,runTimer=null;
function clock(seconds){return new Intl.DateTimeFormat("en-GB",{weekday:"short",hour:"2-digit",minute:"2-digit"}).format(new Date(seconds*1000))}
function runTime(seconds){return seconds==null?"–":length(seconds/3600)}
function watthours(joules){return joules==null?"–":short(joules/3600)+" Wh"}
function smallMoney(value,currency){return Math.abs(value)>=.1?money(value,currency):new Intl.NumberFormat("en-GB",{style:"currency",currency:currency,maximumSignificantDigits:2,minimumSignificantDigits:2}).format(value)}
function runStatus(run){
  if(run.status==="starting")return"Starting";
  if(run.status==="waiting")return"Waiting until "+clock(run.next_start)+", the time the plan picked. Keep this Mac plugged in with its lid open.";
  if(run.status==="paused")return"Paused until "+clock(run.next_start)+", when power is cheaper";
  if(run.stage==="sample")return run.samples&&run.samples.before?"Writing a sample to finish":"Writing a sample before it learns";
  if(run.stage==="restarting")return"Loading the model again";
  var part=/^(training|testing), pass (\d+)$/.exec(run.stage||"");
  return part?(part[1]==="training"?"Pass "+part[2]+" of "+run.passes+" through the data":"Testing after pass "+part[2]+" of "+run.passes):"Loading the model"}
function runEnd(run){if(run.status!=="finished")return(run.message||"It did not finish.")+" It got to "+Math.floor(run.progress*100)+"%.";
  var t=runTotals(run),m=run.money;return"It took "+runTime(t[1])+" against an estimated "+runTime(t[0])+(t[3]==null?"":", and used "+watthours(t[3])+" of electricity"+(m?", which cost "+runCost(m):""))+"."}
function runCost(m){return m.cost<.0001?"under "+smallMoney(.0001,m.currency):smallMoney(m.cost,m.currency)}
function runPasses(run){var total=run.stages.reduce(function(sum,s){return sum+s.estimated_seconds},0),found=[],at=0;
  run.stages.forEach(function(s){at+=s.estimated_seconds/total;var name=/pass (\d+)$/.exec(s.label);if(!name)return;var last=found[found.length-1];
    if(!last||last.name!==name[1])found.push(last={name:name[1]});last.end=at});if(found.length)found[found.length-1].end=1;return found}
function drawRun(run){var passes=runPasses(run),track=document.getElementById("runTrack"),marks=document.getElementById("runMarks"),key=run.id;
  if(track.dataset.run!==key){track.dataset.run=key;track.querySelectorAll("i").forEach(function(i){i.remove()});marks.replaceChildren();var from=0;
    passes.forEach(function(p,n){if(n){var tick=document.createElement("i");tick.style.left=from*100+"%";track.appendChild(tick)}
      var mark=document.createElement("span");mark.style.width=(p.end-from)*100+"%";mark.textContent=passes.length>8?p.name:"Pass "+p.name;marks.appendChild(mark);from=p.end})}
  var share=Math.min(100,run.progress*100);document.getElementById("runFill").style.width=share+"%";track.setAttribute("aria-valuenow",Math.floor(share));
  [].forEach.call(marks.children,function(mark,n){mark.classList.toggle("on",run.progress<passes[n].end&&(!n||run.progress>=passes[n-1].end))});
  var points=run.losses||[],tests=run.test_losses.map(function(loss,n){return passes[n]?[passes[n].end,loss]:null}).filter(Boolean);document.getElementById("runChart").hidden=points.length<3;if(points.length<3)return;
  var values=points.concat(tests).map(function(p){return p[1]}),high=Math.max.apply(null,values),low=Math.min.apply(null,values),room=(high-low)||1,y=function(v){return 4+92*(high-v)/room};
  document.getElementById("runHigh").textContent=high.toFixed(2);document.getElementById("runLow").textContent=low.toFixed(2);
  document.getElementById("runCurve").setAttribute("d",points.map(function(p,n){return(n?"L":"M")+(p[0]*100).toFixed(2)+" "+y(p[1]).toFixed(2)}).join(""));
  document.getElementById("runDots").replaceChildren.apply(document.getElementById("runDots"),tests.map(function(p,n){var dot=document.createElement("i");dot.style.left=p[0]*100+"%";dot.style.top=y(p[1])+"%";dot.title="Test after pass "+(n+1)+": "+p[1].toFixed(2);return dot}))}
function runTotals(run){return["estimated_seconds","seconds","estimated_joules","joules"].map(function(key){var seen=run.stages.filter(function(s){return s[key]!=null});return seen.length?seen.reduce(function(sum,s){return sum+s[key]},0):null})}
/* A live run is on Overview. Once it ends it is on History. */
var liveHere=false;
function showRun(run,method){lastRun=run;var active=!!run&&RUNNING.indexOf(run.status)>=0;liveHere=liveHere||active;
  document.getElementById("runSection").hidden=!run||(ON_OVERVIEW?!liveHere:active);window.dispatchEvent(new CustomEvent("training-run",{detail:run}));if(!run)return;var set=function(id,text){document.getElementById(id).textContent=text};
  var sumsOf=runTotals(run),section=document.getElementById("runSection"),schedule=document.getElementById("scheduleSection"),moving=run.status==="running"||run.status==="starting",hide=function(id,yes){document.getElementById(id).hidden=yes};
  /* What is happening now goes first. */
  if(schedule&&active&&section.nextElementSibling!==schedule){schedule.parentNode.insertBefore(section,schedule);section.style.margin="0 0 16px"}
  section.classList.toggle("is-live",active);section.classList.toggle("is-moving",moving);
  set("runHeading",moving?"Training now":active?"Training, "+run.status:run.status==="finished"?"Last training run":"Training stopped");
  set("runTitle",active?run.job_id+", started "+clock(run.created):run.job_id+(run.finished?" finished "+clock(run.finished):" did not finish")+(sumsOf[1]==null?"":". "+runTime(sumsOf[1])+(sumsOf[3]==null?"":", "+watthours(sumsOf[3]))+"."));
  set("runWhat",run.model_name+(moving||run.status==="paused"?" is learning from ":active?" will learn from ":run.status==="finished"?" learned from ":" was learning from ")+run.data_name);
  set("runSub",[run.goal,run.examples.toLocaleString("en-GB")+" examples, "+run.passes+(run.passes===1?" pass":" passes"),run.method==="lora"?"LoRA fine-tuning":"full fine-tuning",run.device].filter(Boolean).join(". ")+".");
  hide("runLive",!active);hide("runDone",active);set("runDone",active?"":runEnd(run));if(!active&&ON_OVERVIEW){var more=document.createElement("a");more.href="/decisions#runHistory";more.textContent="Compare it with other runs";document.getElementById("runDone").append(" ",more)}set("runState",runStatus(run));set("runPercent",Math.floor(run.progress*100)+"%");
  var sums=runTotals(run),left=run.finishes?Math.max(0,run.finishes-Date.now()/1000):null;
  set("runLeft",left==null?"–":left<60?"Under 1 min":left<5400?Math.round(left/60)+" min":(left/3600).toFixed(1)+" h");set("runEnds",run.finishes?"Ends about "+clock(run.finishes):"");
  set("runTaken",runTime(sums[1]));set("runTakenSub",runTime(sums[0])+" estimated in all");set("runWatts",run.watts?run.watts.toFixed(1)+" W":"–");
  set("runEnergy",watthours(sums[3]));set("runCost",run.money?"Costs "+runCost(run.money):"");
  hide("runReading",!(moving&&run.reading));set("runText",run.reading||"");document.getElementById("stopRun").hidden=!active;drawRun(run);if(ON_OVERVIEW)markJobs();
  if(!active&&!document.getElementById("runSection").hidden){try{localStorage.setItem("optimisation-seen-run",run.id)}catch(error){}}
  var body=document.getElementById("runRows"),rows=run.stages.map(function(s){return[s.label.charAt(0).toUpperCase()+s.label.slice(1),s.estimated_seconds,s.seconds,s.estimated_joules,s.joules]}),t=runTotals(run);rows.push(["Total",t[0],t[1],t[2],t[3]]);
  body.replaceChildren.apply(body,rows.map(function(r){var row=document.createElement("tr"),name=document.createElement("th");name.scope="row";name.textContent=r[0];row.appendChild(name);addCells(row,[runTime(r[1]),runTime(r[2]),watthours(r[3]),watthours(r[4])]);return row}));
  var notes=[],m=run.money;if(m){var gain=m.cost_at_start_price-m.cost;notes.push("The electricity so far costs "+smallMoney(m.cost,m.currency)+". At the price when you pressed Start it would be "+smallMoney(m.cost_at_start_price,m.currency)+(m.cost_at_start_price>0&&Math.abs(gain/m.cost_at_start_price)>=.005?", so the timing "+(gain>0?"saved ":"cost an extra ")+percent(Math.abs(gain)/m.cost_at_start_price*100):"")+".")}
  if(run.test_losses.length)notes.push("Error on the held-back examples after each pass: "+run.test_losses.map(function(x){return x.toFixed(2)}).join(", ")+". Lower is better.");
  if(run.tokens)notes.push("The data came to "+Math.round(run.tokens).toLocaleString("en-GB")+" tokens, against an estimated "+Math.round(run.estimated_tokens).toLocaleString("en-GB")+".");
  if(run.memory_gb)notes.push("It used up to "+run.memory_gb.toFixed(1)+" GB of memory, against an estimated "+Number(run.estimated_memory_gb).toFixed(1)+" GB.");
  if(run.restart_seconds)notes.push("Loading the model again after pauses took "+runTime(run.restart_seconds)+".");
  if(method)showRun.method=method;if(showRun.method)notes.push("Energy covers the "+showRun.method+". Memory, storage and the power supply are left out.");
  set("runNote",notes.join(" "));var s=run.samples||{};document.getElementById("runSample").hidden=!s.before;if(s.before){set("runPrompt",s.before.prompt);set("runBefore",s.before.text);set("runAfter",s.after?s.after.text:"Written when the training is finished.")}}
document.getElementById("stopRun").addEventListener("click",async function(){if(!lastRun||!confirm("Stop this training run? What it has learned so far is kept, but it cannot be carried on."))return;this.disabled=true;
  try{await fetch("/api/v1/runs/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({id:lastRun.id})})}catch(error){}this.disabled=false;setTimeout(watchRun,1200)});
