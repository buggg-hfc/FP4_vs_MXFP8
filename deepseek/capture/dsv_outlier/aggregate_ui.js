/* Offline controls for selecting tensor records and pooling their finite values. */
const fieldSpec=[
  ["role","角色","roles"],["step","Step","steps"],["rank","Rank","ranks"],
  ["layer","层","layers"],["key","张量键","keys"],["unit","张量成员",null]
];
const unitIds=new WeakMap(records.map((r,i)=>[r,String(r.meta.id??("tensor-"+(i+1)))]));
const unitNames=new Map(records.map(r=>[unitIds.get(r),[r.meta.role,"Step "+r.meta.step,"Rank "+r.meta.rank,"层 "+r.meta.layer,r.meta.key].filter(x=>x!==null&&x!==undefined&&x!=="").join(" · ")]));
const choiceValue=(r,field)=>field==="unit"?unitIds.get(r):r.meta[field]==null?"":String(r.meta[field]);
const choiceLabel=(v,field)=>field==="unit"?(unitNames.get(v)||v):v===""?(field==="key"?"根张量":"未记录"):v;
const filterBank=new Map();
let activeView="pool",latestGroup=null,searchTimer=null;
function buildFilters(){
  const host=byId("filters");
  for(const [field,title] of fieldSpec){
    const vals=[...new Set(records.map(r=>choiceValue(r,field)))].sort((a,b)=>a.localeCompare(b,"en",{numeric:true}));
    const item=node("details",null,"fmenu"),summary=node("summary"),caption=node("span",title),selectedText=node("strong");
    item.dataset.field=field;summary.append(caption,selectedText);item.append(summary);
    const panel=node("div",null,"fpanel"),actions=node("div",null,"factions"),options=node("div",null,"foptions");
    const f={field,title,vals,selected:new Set(vals),selectedText,inputs:[]};filterBank.set(field,f);
    for(const [label,all] of [["全选",true],["清空",false]]){
      const b=node("button",label);b.type="button";b.addEventListener("click",()=>{f.selected=new Set(all?vals:[]);syncMenus();refresh();});actions.append(b);
    }
    if(vals.length>12){
      const search=node("input");search.type="search";search.placeholder="查找选项";search.className="menuquery";search.setAttribute("aria-label","查找"+title);
      search.addEventListener("input",()=>{const q=search.value.trim().toLowerCase();for(const lab of options.children)lab.hidden=!lab.textContent.toLowerCase().includes(q);});panel.append(search);
    }
    for(const v of vals){
      const lab=node("label"),c=node("input");c.type="checkbox";c.value=v;c.checked=true;
      c.addEventListener("change",()=>{if(c.checked)f.selected.add(v);else f.selected.delete(v);syncMenus();refresh();});
      lab.append(c,node("span",choiceLabel(v,field)));options.append(lab);f.inputs.push(c);
    }
    panel.append(actions,options);item.append(panel);host.append(item);
    item.addEventListener("toggle",()=>{if(item.open)for(const other of host.querySelectorAll("details[open]"))if(other!==item)other.open=false;});
    item.addEventListener("keydown",e=>{if(e.key==="Escape"){item.open=false;summary.focus();}});
  }
  document.addEventListener("click",ev=>{for(const open of host.querySelectorAll("details[open]"))if(!open.contains(ev.target))open.open=false;});
  syncMenus();
}
function syncMenus(){
  for(const f of filterBank.values()){
    const n=f.selected.size,all=n===f.vals.length;
    let label=!n?"无":all?"全部":n===1?choiceLabel([...f.selected][0],f.field):n+" 项";
    f.selectedText.textContent=label;
    f.selectedText.title=f.vals.filter(v=>f.selected.has(v)).map(v=>choiceLabel(v,f.field)).join(", ");
    for(const input of f.inputs)input.checked=f.selected.has(input.value);
  }
}
function passesFilters(r){
  for(const [field,f] of filterBank)if(!f.selected.has(choiceValue(r,field)))return false;
  return true;
}
function selectionInfo(rows){
  const sel={query:byId("query").value.trim(),tensor_count:rows.length,tensor_ids:rows.map(r=>unitIds.get(r))};
  for(const [field,,out] of fieldSpec){
    if(!out)continue;
    const f=filterBank.get(field);
    const present=new Set(rows.map(r=>choiceValue(r,field)));
    sel[out]=f.vals.filter(v=>present.has(v)).map(v=>["step","rank","layer"].includes(field)&&/^-?\d+$/.test(v)?Number(v):v);
  }
  return sel;
}
function contextInfo(sel){
  const part=(name,vals,fallback)=>{
    const label=vals.map(v=>v===""?"根张量":v);
    return (!vals.length?"":label.length<4?name+" "+label.join(", "):label.length+" "+fallback).trim();
  };
  const roles=sel.roles.join(" + ")||"未选择",steps=part("Step",sel.steps,"个 step"),ranks=part("Rank",sel.ranks,"个 rank"),layers=part("层",sel.layers,"层");
  const shortName=roles+" · "+sel.tensor_count+" 个张量";
  const subtitle=[steps,ranks,layers].filter(Boolean).join(" · ");
  const describe=["角色 "+roles,"Step "+sel.steps.join(", "),"Rank "+sel.ranks.join(", "),"层 "+sel.layers.join(", "),"键 "+sel.keys.map(v=>v||"根张量").join(", "),sel.query?"检索 "+sel.query:""].filter(Boolean).join(" · ");
  return {shortName,subtitle,describe};
}
function choosePreset(which){
  for(const f of filterBank.values())f.selected=new Set(f.vals);
  byId("query").value="";
  if(which!=="all"){
    const role=which==="a"?"A":"dA";filterBank.get("role").selected=new Set([role]);
    if(which==="da-first"){
      const candidates=records.filter(r=>r.meta.role==="dA"&&r.meta.step!=null).map(r=>r.meta.step);
      const first=candidates.sort((a,b)=>String(a).localeCompare(String(b),"en",{numeric:true}))[0];
      filterBank.get("step").selected=new Set(first===undefined?[]:[String(first)]);
    }
  }
  syncMenus();changeView("pool",false);refresh();
}
function changeView(which,refreshView=true){
  activeView=which;byId("pool-pane").hidden=which!=="pool";byId("tensor-pane").hidden=which!=="tensors";
  for(const k of ["pool","tensors"])byId("tab-"+k).setAttribute("aria-pressed",String(k===which));
  if(refreshView){if(which==="pool")drawGroup();else{drawRoleSummary();drawTable();drawDetail();}}
}
function setupGroupUI(){
  buildFilters();buildComparisons();
  for(const key of ["all","a","da","da-first"])byId("preset-"+key).addEventListener("click",()=>choosePreset(key));
  byId("preset-a").disabled=!records.some(r=>r.meta.role==="A");
  byId("preset-da").disabled=!records.some(r=>r.meta.role==="dA");
  const actualSteps=records.filter(r=>r.meta.role==="dA"&&r.meta.step!=null).map(r=>r.meta.step).sort((a,b)=>String(a).localeCompare(String(b),"en",{numeric:true}));
  const first=actualSteps[0];byId("preset-da-first").disabled=first===undefined;
  byId("preset-da-first").textContent=first===undefined?"dA · 首个 step":"dA · 首个 step "+first;
  for(const k of ["pool","tensors"])byId("tab-"+k).addEventListener("click",()=>changeView(k));
  byId("pool-export").addEventListener("click",()=>{
    if(!latestGroup)return;
    const pack={format:"dsv-distribution-v1",selection:latestGroup.selection,profile:latestGroup.profile,summary:latestGroup.summary};
    const url=URL.createObjectURL(new Blob([JSON.stringify(pack)],{type:"application/json;charset=utf-8"}));
    const a=node("a");a.href=url;a.download="distribution_"+(pack.selection.roles.join("-")||"group")+"_n"+pack.selection.tensor_count+".json";a.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
  });
  byId("query").addEventListener("input",()=>{clearTimeout(searchTimer);searchTimer=setTimeout(refresh,140);});
  changeView("pool",false);
}
function chips(box,entries){
  for(const [title,value] of entries){
    const item=node("div",null,"keymetric");item.append(node("span",title),node("strong",value));box.append(item);
  }
}
function drawGroup(){
  const dest=byId("pool-summary"),hist=byId("pool-hist"),more=byId("pool-metrics"),exp=byId("pool-export");
  releaseChart("group");dest.replaceChildren();hist.replaceChildren();more.replaceChildren();exp.disabled=true;latestGroup=null;
  if(!filtered.length){byId("pool-title").textContent="当前选择";byId("pool-context").textContent="未选中张量。";updateComparisons();return;}
  const sel=selectionInfo(filtered),ctx=contextInfo(sel);
  byId("pool-title").textContent=ctx.shortName;byId("pool-context").textContent=ctx.subtitle;
  let g;try{g=poolDistribution(filtered);}catch(e){dest.append(node("p",e.message,"note"));updateComparisons();return;}
  latestGroup={...g,selection:sel};exp.disabled=!g.summary.n_finite;
  const s=g.summary,approx=g.profile.mode!=="exact",tag=approx?"（近似）":"";
  chips(dest,[["有限元素",count(s.n_finite)],["组内 RMS",num(s.rms)],["|x| 的 P99.9"+tag,num(s.abs_p999)],["Top 0.1% 能量占比"+tag,pct(s.energy_top_0p1pct)]]);
  const meta={group:true,dtype:"",role:sel.roles.join("+"),name:ctx.shortName,groupTitle:ctx.shortName,groupSubtitle:ctx.subtitle,groupDescription:ctx.describe,groupSelection:JSON.stringify(sel),approximate:approx};
  hist.append(rawHistogram({summary:s,meta,histograms:g.histograms},"group"));
  more.append(kv([["总元素",count(s.n_total)],["零值",count(s.n_zero)+" · "+pct(s.n_finite?s.n_zero/s.n_finite:null)],["正 / 负",count(s.n_positive)+" / "+count(s.n_negative)],["NaN / +Inf / −Inf",[s.n_nan,s.n_posinf,s.n_neginf].map(count).join(" / ")]]));
  more.append(table(["最小值","均值","最大值","标准差","|x| > 6×RMS 元素占比"+tag,"|x| > 6×RMS 能量占比"+tag],[[num(s.min),num(s.mean),num(s.max),num(s.std),pct(s.rate_gt_6rms),pct(s.energy_gt_6rms)]]));
  more.append(table(["|x| P50"+tag,"|x| P90"+tag,"|x| P99"+tag,"|x| P99.9"+tag,"|x| P99.99"+tag],[["abs_p50","abs_p90","abs_p99","abs_p999","abs_p9999"].map(k=>num(s[k]))]));
  const note=approx?"所选张量含近似频数。分位数、尾部比例和柱高以代表值估计，均值、RMS、标准差和极值取自逐张量全量统计。":"每个有限元素权重相同。分位数和尾部比例由合并后的实测频数计算，阈值为 6 倍组内 RMS。";
  more.append(node("p",note,"note compact"));updateComparisons();
}

let comparisonRows=[],comparisonFields=[],comparisonPage=0;
const comparisonPageSize=40;
function buildComparisons(){
  const collapse=byId("compare"),fields=byId("compare-fields");
  for(const [key,title] of fieldSpec.filter(f=>f[0]!=="unit")){
    const lab=node("label"),input=node("input");input.type="checkbox";input.value=key;input.checked=key==="role";
    input.addEventListener("change",()=>updateComparisons());lab.append(input,node("span",title));fields.append(lab);
  }
  collapse.addEventListener("toggle",()=>{if(collapse.open)updateComparisons();});
  byId("compare-prev").addEventListener("click",()=>{if(comparisonPage>0){comparisonPage--;drawComparisonTable();}});
  byId("compare-next").addEventListener("click",()=>{if((comparisonPage+1)*comparisonPageSize<comparisonRows.length){comparisonPage++;drawComparisonTable();}});
  byId("compare-export").addEventListener("click",()=>{
    if(!comparisonRows.length)return;
    const names=[...comparisonFields,"n_tensors","n_finite","min","max","mean","std","rms","zero_rate","hits_gt_6rms","rate_gt_6rms","energy_gt_6rms","energy_top_0p1pct","profile_mode"];
    const encode=v=>{
      if(v===null||v===undefined)return "";
      let s=String(v);if(typeof v==="string"&&/^[=+@\-\t\r]/.test(s))s="'"+s;
      return '"'+s.replace(/"/g,'""')+'"';
    };
    const lines=[names.join(","),...comparisonRows.map(({dims,stats})=>names.map(n=>encode(Object.hasOwn(dims,n)?dims[n]:stats[n])).join(","))];
    const blob=new Blob(["\uFEFF"+lines.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"});const url=URL.createObjectURL(blob);
    const a=node("a");a.href=url;a.download="pooled_comparison_"+comparisonFields.join("-")+".csv";a.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
  });
}
function updateComparisons(){
  if(!byId("compare").open)return;
  comparisonRows=[];comparisonPage=0;
  comparisonFields=[...byId("compare-fields").querySelectorAll("input:checked")].map(el=>el.value);
  const msg=byId("compare-note");msg.textContent="";
  if(!comparisonFields.length||!filtered.length){msg.textContent=filtered.length?"选择至少一个分组维度。":"当前无张量。";drawComparisonTable();return;}
  const groups=new Map();
  for(const r of filtered){
    const vals=comparisonFields.map(k=>r.meta[k]??"");
    const id=JSON.stringify(vals);if(!groups.has(id))groups.set(id,{vals,rows:[]});groups.get(id).rows.push(r);
  }
  const ordered=[...groups.values()].sort((a,b)=>{
    for(let i=0;i<a.vals.length;i++){const c=String(a.vals[i]).localeCompare(String(b.vals[i]),"en",{numeric:true});if(c)return c;}return 0;
  });
  try{
    comparisonRows=ordered.map(({vals,rows})=>{
      const {summary}=poolDistribution(rows);return {dims:Object.fromEntries(comparisonFields.map((k,i)=>[k,vals[i]])),stats:summary};
    });
    const approx=comparisonRows.filter(row=>row.stats.profile_mode==="approx").length;
    msg.textContent="当前 "+count(filtered.length)+" 个张量分为 "+count(comparisonRows.length)+" 组。阈值按每组自身的 RMS 计算。"+(approx?"其中 "+count(approx)+" 组使用近似频数。":"");
  }catch(e){msg.textContent=e.message;}
  drawComparisonTable();
}
function drawComparisonTable(){
  const out=byId("compare-table");out.replaceChildren();const n=comparisonRows.length,np=Math.ceil(n/comparisonPageSize);
  byId("compare-export").disabled=!n;byId("compare-prev").disabled=comparisonPage===0;byId("compare-next").disabled=comparisonPage+1>=np;
  byId("compare-page").textContent=n?"第 "+(comparisonPage+1)+" / "+np+" 页（共 "+count(n)+" 组）":"";
  if(!n)return;
  const labels=comparisonFields.map(k=>fieldSpec.find(f=>f[0]===k)[1]);
  const shown=comparisonRows.slice(comparisonPage*comparisonPageSize,(comparisonPage+1)*comparisonPageSize);
  const rows=shown.map(({dims,stats:s})=>[...comparisonFields.map(k=>choiceLabel(String(dims[k]),k)),count(s.n_tensors),count(s.n_finite),num(s.min),num(s.max),num(s.rms),pct(s.zero_rate),pct(s.rate_gt_6rms),pct(s.energy_gt_6rms),pct(s.energy_top_0p1pct),s.profile_mode==="approx"?"近似":"精确"]);
  out.append(table([...labels,"张量数","有限元素","最小值","最大值","RMS","零值率","|x| > 6×RMS 元素占比","|x| > 6×RMS 能量占比","Top 0.1% 能量占比","频数"],rows,"",true));
}
