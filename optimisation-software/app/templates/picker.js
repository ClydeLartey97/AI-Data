/* One list for every select in the app. Long lists can be searched, and a
   select with data-typed="count" or "time" takes any amount typed into it. The
   select itself keeps the value and sends the change event, so the pages read
   it as they would any other. */
(function(){"use strict";
/* reading */
var UNITS={count:{thousand:1e3,million:1e6,billion:1e9,trillion:1e12},time:{minutes:1/60,hours:1,days:24,weeks:168}},
  SHORT={count:{k:"thousand",th:"thousand",thou:"thousand",m:"million",mn:"million",mil:"million",b:"billion",bn:"billion",bil:"billion",g:"billion",t:"trillion",tn:"trillion",tr:"trillion",tril:"trillion"},
    time:{m:"minutes",min:"minutes",mins:"minutes",minute:"minutes",h:"hours",hr:"hours",hrs:"hours",hour:"hours",d:"days",day:"days",w:"weeks",wk:"weeks",week:"weeks"}},
  WORDS={a:1,an:1,one:1,two:2,three:3,four:4,five:5,six:6,seven:7,eight:8,nine:9,ten:10,twelve:12,fifteen:15,twenty:20,thirty:30,fifty:50,hundred:100};
/* How many letters differ, with two swapped letters counted once. */
function apart(a,b){var rows=[[]],i,j;for(j=0;j<=b.length;j++)rows[0][j]=j;for(i=1;i<=a.length;i++){rows[i]=[i];for(j=1;j<=b.length;j++){rows[i][j]=Math.min(rows[i-1][j]+1,rows[i][j-1]+1,rows[i-1][j-1]+(a[i-1]===b[j-1]?0:1));
  if(i>1&&j>1&&a[i-1]===b[j-2]&&a[i-2]===b[j-1])rows[i][j]=Math.min(rows[i][j],rows[i-2][j-2]+1)}}return rows[a.length][b.length]}
/* The units a word could mean: exact, then short forms, then the nearest spelling. */
function unitsFor(kind,word){var units=UNITS[kind];if(units[word])return[word];if(SHORT[kind][word])return[SHORT[kind][word]];
  var near=Object.keys(units).map(function(name){return[apart(word,name),name]}).sort(function(a,b){return a[0]-b[0]});
  return word.length<3||near[0][0]>Math.max(1,Math.floor(word.length/2))?[]:near.filter(function(row){return row[0]===near[0][0]}).map(function(row){return row[1]})}
function figure(text){text=text.replace(/\s/g,"");if(/^\d{1,3}(,\d{3})+(\.\d+)?$/.test(text))text=text.replace(/,/g,"");else if(/^\d{1,3}(\.\d{3}){2,}$/.test(text))text=text.replace(/\./g,"");else text=text.replace(",",".");var n=Number(text);return text&&Number.isFinite(n)?n:NaN}
/* "1h40", "100 mins", "1.5b" or "2 billoin" as the amounts it could mean, likeliest first. */
function amounts(kind,text){text=" "+text.toLowerCase().trim().replace(/[×~]/g,"").replace(/\btok\w*$/,"").trim();
  var clock=kind==="time"&&/^\s*(\d{1,3}):([0-5]\d)$/.exec(text);if(clock)return[Number(clock[1])+Number(clock[2])/60];
  text=text.replace(/\b(\w+) and a half\b/g,function(all,n){n=WORDS[n]||Number(n);return n?String(n+.5):all}).replace(/\bhalf(?: an?\b)?/g," 0.5 ").replace(/\band\b/g," ")
    .replace(/[a-z]+/g,function(word){return WORDS[word]&&!SHORT[kind][word]?" "+WORDS[word]+" ":word});
  if(kind==="count"&&/^\s*\d+(\.\d+)?e\d+\s*$/.test(text))return[Number(text)];
  var part=/(\d[\d.,]*(?:\s\d{3}(?!\d))*)\s*([a-z]*)/g,found,parts=[],rest=text.replace(part,"").trim();
  part.lastIndex=0;while((found=part.exec(text)))parts.push([figure(found[1]),found[2]]);
  if(!parts.length||rest.replace(/[.,]/g,"")||parts.some(function(p){return Number.isNaN(p[0])}))return[];
  var first=parts[0],units=first[1]?unitsFor(kind,first[1]):null;
  if(kind==="count"){if(parts.length>1||units&&!units.length)return[];
    return units?units.map(function(u){return first[0]*UNITS.count[u]}):first[0]>=1000?[first[0]]:[1e6,1e9,1e12,1e3].map(function(m){return first[0]*m})}
  if(units&&!units.length)return[];if(!units)return parts.length>1?[]:[1/60,1,24].map(function(m){return first[0]*m});
  if(parts.length===1)return units.map(function(u){return first[0]*UNITS.time[u]});
  var total=0,last="";for(var i=0;i<parts.length;i++){var unit=parts[i][1]?unitsFor(kind,parts[i][1])[0]:last==="hours"?"minutes":last==="days"?"hours":"";if(!unit)return[];total+=parts[i][0]*UNITS.time[unit];last=unit}return[total]}
function plain(n){return Number(n).toLocaleString("en-GB",{maximumFractionDigits:2})}
/* An amount in words, and the same amount in full. */
function inWords(kind,value){value=Number(value);
  if(kind==="time"){var minutes=Math.round(value*60),h=Math.floor(minutes/60),m=minutes%60;if(!m)return h+(h===1?" hour":" hours");return minutes<180?minutes+(minutes===1?" minute":" minutes"):h+" h "+m+" min"}
  var name=value>=1e12?"trillion":value>=1e9?"billion":value>=1e6?"million":"",size=name?value/UNITS.count[name]:value;
  return name&&Math.abs(size*1000-Math.round(size*1000))<1e-6?size.toLocaleString("en-GB",{maximumFractionDigits:3})+" "+name:value.toLocaleString("en-GB")}
function inFull(kind,value){if(kind==="count")return Number(value)>=1e6?Number(value).toLocaleString("en-GB")+" tokens":"";
  var minutes=Math.round(value*60),h=Math.floor(minutes/60),m=minutes%60;return m&&h&&minutes<180?h+" h "+m+" min":!m&&h>=24&&h%24===0?plain(h/24)+(h===24?" day":" days"):""}
function tidy(kind,value){return kind==="count"?Math.round(value):Number((Math.round(value*60)/60).toFixed(6))}
/* Whether a choice matches what was typed: 2 exactly, 1 allowing for a slip, 0 not at all. */
function matches(text,typed){var clean=function(x){return x.toLowerCase().replace(/[^a-z0-9.]+/g," ").trim()},hay=clean(text),words=clean(typed).split(" ").filter(Boolean),tight=hay.replace(/[ .]/g,"");
  if(words.every(function(w){return hay.indexOf(w)>=0})||tight.indexOf(words.join("").replace(/\./g,""))>=0)return 2;
  var known=hay.split(" ");return words.every(function(w){if(hay.indexOf(w)>=0)return true;var slips=/\d/.test(w)||w.length<4?0:w.length<7?1:2;
    return slips>0&&known.some(function(k){return Math.min(apart(w,k),apart(w,k.slice(0,w.length)),apart(w,k.slice(0,w.length+1)))<=slips})})?1:0}
/* the list */
var SEARCH_FROM=9,open=null,count=0;
function kindOf(select){return select.dataset.typed||""}
function limits(select){return[Number(select.dataset.least||0),Number(select.dataset.most||Infinity)]}
/* Give a select a value that may not be one of its choices. */
function setValue(select,value){value=String(value);select.value=value;if(select.value!==value||select.selectedIndex<0){select.querySelectorAll("option[data-own]").forEach(function(o){o.remove()});
  var own=new Option(kindOf(select)?inWords(kindOf(select),value):value,value);own.dataset.own="";select.add(own);select.value=value}}
function node(tag,name,text){var n=document.createElement(tag);if(name)n.className=name;if(text!==undefined)n.textContent=text;return n}
function nameOf(select){var label=select.getAttribute("aria-label")||(select.labels&&select.labels[0]&&(select.labels[0].firstChild.textContent||"").trim());return label||"Choices"}
function shut(back){if(!open)return;var was=open;open=null;was.box.remove();was.select.classList.remove("open");document.removeEventListener("pointerdown",outside,true);window.removeEventListener("resize",place);if(back)was.select.focus()}
function outside(event){if(open&&!open.box.contains(event.target)&&event.target!==open.select)shut(false)}
function place(){if(!open)return;var at=open.select.getBoundingClientRect(),box=open.box,wide=document.documentElement.clientWidth,below=innerHeight-at.bottom-18,above=at.top-18,up=below<260&&above>below;
  box.style.minWidth=Math.min(Math.max(at.width,open.typed||open.text?270:190),wide-32)+"px";open.list.style.maxHeight=Math.max(150,Math.min(380,(up?above:below)-(open.text?56:0)))+"px";
  box.style.left=Math.max(16,Math.min(at.left,wide-box.offsetWidth-16))+scrollX+"px";box.style.top=(up?at.top-box.offsetHeight-6:at.bottom+6)+scrollY+"px"}
function mark(row,scroll){if(!open)return;if(open.at)open.at.classList.remove("at");open.at=row||null;var holder=open.text||open.list;if(!row){holder.removeAttribute("aria-activedescendant");return}row.classList.add("at");holder.setAttribute("aria-activedescendant",row.id);if(scroll)row.scrollIntoView({block:"nearest"})}
function rows(){return open?Array.from(open.list.querySelectorAll('[role=option]:not([aria-disabled="true"])')):[]}
function choose(row){if(!open||!row)return;var select=open.select,was=select.value,value=row.dataset.value;shut(true);if(row.dataset.amount!==undefined)setValue(select,value);else select.value=value;
  if(select.value!==was){select.dispatchEvent(new Event("input",{bubbles:true}));select.dispatchEvent(new Event("change",{bubbles:true}))}}
function line(value,text,on,off){var row=node("div","pick-row"),cut=text.indexOf(": "),name=node("span","pick-name",cut>0?text.slice(0,cut):text);row.id="pick-"+(++count);row.setAttribute("role","option");row.setAttribute("aria-selected",String(!!on));row.dataset.value=value;
  if(off)row.setAttribute("aria-disabled","true");row.appendChild(name);if(cut>0)row.appendChild(node("span","pick-more",text.slice(cut+2)));return row}
function fill(){var select=open.select,kind=open.typed,typed=open.text?open.text.value.trim():"",list=open.list,first=null,seen={},range=limits(select),over=false;list.replaceChildren();
  if(kind&&typed){var found=amounts(kind,typed).map(function(v){return tidy(kind,v)}),fit=found.filter(function(v){return v>0&&v>=range[0]-1e-9&&v<=range[1]+1e-9});over=found.length>0&&!fit.length&&found.every(function(v){return v>range[1]});
    fit.forEach(function(v){if(seen[v])return;seen[v]=true;var full=inFull(kind,v),row=line(v,inWords(kind,v)+(full?": "+full:""),String(v)===select.value);row.dataset.amount="";list.appendChild(row);first=first||row})}
  var groups=[],best=0;Array.from(select.options).forEach(function(option){if(option.hidden)return;var group=option.parentNode.tagName==="OPTGROUP"?option.parentNode.label:"",score=typed?matches(group+" "+option.text,typed):2;if(kind&&typed&&(score<2||seen[option.value]))return;if(!score)return;
    best=Math.max(best,score);var last=groups[groups.length-1];if(!last||last.name!==group){last={name:group,items:[]};groups.push(last)}last.items.push([option,score])});
  groups.forEach(function(group){var items=group.items.filter(function(item){return item[1]===best});if(!items.length)return;var box=node("div","pick-group"),title;box.setAttribute("role","group");
    if(group.name){title=node("div","pick-title",group.name);title.id="pick-"+(++count);box.setAttribute("aria-labelledby",title.id);box.appendChild(title)}
    items.forEach(function(item){var o=item[0],row=line(o.value,o.dataset.full||o.text,o.selected,o.disabled);if(!first&&!o.disabled)first=row;box.appendChild(row)});list.appendChild(box)});
  open.note.textContent=first?(typed&&best===1&&!kind?"Nearest matches":""):over?(select.dataset.over||"That is more than the most allowed."):kind?"Try "+(kind==="time"?"100 minutes, 1h40 or 2 days.":"1.5b, 500 million or 2,000,000."):"Nothing matches.";
  mark(typed?first:list.querySelector("[aria-selected=true]")||first);place();if(open&&open.at&&!typed)open.at.scrollIntoView({block:"nearest"})}
function show(select,typed){shut(false);var kind=kindOf(select),long=select.options.length>=SEARCH_FROM,box=node("div","pick"),list=node("div","pick-list"),note=node("p","pick-note"),text=null;
  list.setAttribute("role","listbox");list.id="pick-"+(++count);list.tabIndex=-1;list.setAttribute("aria-label",nameOf(select));note.setAttribute("role","status");
  if(kind||long){text=node("input","pick-text");text.type="text";text.autocomplete="off";text.spellcheck=false;text.setAttribute("role","combobox");text.setAttribute("aria-expanded","true");text.setAttribute("aria-controls",list.id);text.setAttribute("aria-autocomplete","list");
    text.setAttribute("aria-label",(kind?"Type ":"Search ")+nameOf(select).toLowerCase());text.placeholder=kind==="time"?"Type a time, such as 100 min":kind?"Type a number, such as 1.5b":"Search";text.value=typed||"";box.appendChild(text)}
  box.append(list,note);document.body.appendChild(box);select.classList.add("open");open={select:select,box:box,list:list,text:text,note:note,at:null,typed:kind};
  if(text)text.addEventListener("input",fill);
  box.addEventListener("click",function(event){event.stopPropagation();var row=event.target.closest("[role=option]");if(row&&row.getAttribute("aria-disabled")!=="true")choose(row)});
  box.addEventListener("pointermove",function(event){var row=event.target.closest("[role=option]");if(row&&open&&row!==open.at&&row.getAttribute("aria-disabled")!=="true")mark(row)});
  box.addEventListener("mousedown",function(event){if(event.target!==text)event.preventDefault()});box.addEventListener("keydown",keys);
  document.addEventListener("pointerdown",outside,true);window.addEventListener("resize",place);fill();
  (text&&(kind||typed||!matchMedia("(pointer:coarse)").matches)?text:list).focus({preventScroll:true})}
function keys(event){if(!open||event.isComposing)return;var all=rows(),at=all.indexOf(open.at),to=-1;
  if(event.key==="ArrowDown")to=Math.min(all.length-1,at+1);else if(event.key==="ArrowUp")to=Math.max(0,at-1);else if(event.key==="PageDown")to=Math.min(all.length-1,at+8);else if(event.key==="PageUp")to=Math.max(0,at-8);
  else if(!open.text&&event.key==="Home")to=0;else if(!open.text&&event.key==="End")to=all.length-1;
  else if(event.key==="Enter"||(!open.text&&event.key===" ")){event.preventDefault();event.stopPropagation();choose(open.at);return}
  else if(event.key==="Escape"){event.preventDefault();event.stopPropagation();shut(true);return}
  else if(event.key==="Tab"){shut(true);return}
  else if(!open.text&&event.key.length===1&&!event.metaKey&&!event.ctrlKey){var key=event.key.toLowerCase(),next=all.slice(at+1).concat(all).filter(function(row){return row.textContent.trim().toLowerCase().charAt(0)===key})[0];if(next){event.preventDefault();mark(next,true)}return}
  if(to>=0&&all.length){event.preventDefault();mark(all[to],true)}}
/* A phone keeps its own list, unless this one can be typed into or searched. */
function ours(select){return select.tagName==="SELECT"&&!select.disabled&&!select.multiple&&(kindOf(select)||select.options.length>=SEARCH_FROM||!matchMedia("(pointer:coarse)").matches)}
document.addEventListener("mousedown",function(event){var select=event.target.closest&&event.target.closest("select");if(!select||event.button||!ours(select))return;event.preventDefault();if(open&&open.select===select)shut(true);else{select.focus({preventScroll:true});show(select)}},true);
document.addEventListener("keydown",function(event){var select=event.target;if(!select||select.tagName!=="SELECT"||event.metaKey||event.ctrlKey||!ours(select))return;
  var letter=event.key.length===1&&event.key!==" "&&!event.altKey;if([" ","Enter","ArrowDown","ArrowUp"].indexOf(event.key)<0&&!(letter&&(kindOf(select)||select.options.length>=SEARCH_FROM)))return;event.preventDefault();show(select,letter?event.key:"")},true);
window.Picker={set:setValue,words:inWords,amounts:amounts,matches:matches}})();
