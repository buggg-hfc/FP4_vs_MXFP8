"""Generate the standalone, offline A/dA outlier report (standard library only)."""
from __future__ import annotations

import json
import math
from pathlib import Path


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported value in report: {type(value).__name__}")


def _json(value):
    # A member name can contain angle brackets or even a literal closing script tag.
    return json.dumps(_plain(value), ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).replace("<", "\\u003c")


def paired_steps(results):
    """Compare adjacent available steps within each unambiguous, layout-matched series."""
    groups = {}
    for result in results:
        m = result["meta"]
        if not m.get("name") or m.get("step") is None or m.get("rank") is None:
            continue
        dims = tuple(m.get("shape") or ())
        identity = (m["name"], m.get("layer"), m.get("key") or "", m["role"],
                    m["rank"], dims, m.get("dtype"), m.get("channel_axis"),
                    m.get("source_dtype"), m.get("conversion"), m.get("quant_axis"),
                    m.get("element_format"), m.get("scale_format"), m.get("scale_layout"),
                    m.get("scale_key"), tuple(m.get("scale_shape") or ()))
        by_step = groups.setdefault(identity, {})
        by_step.setdefault(int(m["step"]), []).append(result)

    rows = []
    for identity, by_step in groups.items():
        (name, layer, key, role, rank, dims, dtype, axis, source_dtype, conversion,
         quant_axis, element_format, scale_format, scale_layout, scale_key, scale_shape) = identity
        steps = sorted(by_step)
        for first, second in zip(steps, steps[1:]):
            if len(by_step[first]) != 1 or len(by_step[second]) != 1:
                continue
            a, b = by_step[first][0], by_step[second][0]
            top_a, top_b = [{int(c["channel"]) for c in r.get("channels", ())
                             if c.get("hits", 0) > 0} for r in (a, b)]
            overlap, union = top_a & top_b, top_a | top_b
            row = dict(rank=rank, layer=layer, name=name, key=key, role=role,
                       shape=list(dims), dtype=dtype, channel_axis=axis,
                       source_dtype=source_dtype, conversion=conversion, quant_axis=quant_axis,
                       element_format=element_format, scale_format=scale_format, scale_layout=scale_layout,
                       scale_key=scale_key, scale_shape=list(scale_shape) or None,
                       step_1=first, step_2=second, n_hot_channels_1=len(top_a),
                       n_hot_channels_2=len(top_b), n_intersection=len(overlap),
                       intersection=sorted(overlap), n_union=len(union),
                       jaccard=len(overlap) / len(union) if union else None)
            for metric in ("rms", "abs_p999", "absmax_over_rms", "rate_gt_6rms",
                           "energy_gt_6rms", "energy_top_0p1pct"):
                row[metric+"_1"] = a["summary"].get(metric)
                row[metric+"_2"] = b["summary"].get(metric)
            rows.append(row)
    return rows


def write_report(path, results, issues=()):
    """Write one UTF-8 HTML. results contain meta, summary, channels, rows, peaks, ccdf."""
    results = list(results)
    path = Path(path)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(_HEAD)
        out.write('{"records":[')
        for index, item in enumerate(results):
            if index:
                out.write(",")
            out.write(_json(item))
        out.write('],"pairs":')
        out.write(_json(paired_steps(results)))
        out.write(',"issues":')
        out.write(_json(list(issues)))
        out.write("}</script>\n")
        assets = Path(__file__).resolve().parent
        out.write(_SCRIPT.replace("/* GROUP_ASSETS */", "\n".join(
            (assets / filename).read_text(encoding="utf-8")
            for filename in ("aggregate_math.js", "aggregate_ui.js"))))


_HEAD = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>A 与 dA 异常值分析</title>
<style>
:root{color-scheme:light;--fg:#172625;--sub:#4e6461;--mut:#68807d;--line:#cfdcda;--bg:#f5f8f7;--blue:#006b64;--orange:#ad531c}
*{box-sizing:border-box}body{margin:0 auto;padding:32px min(4vw,70px) 60px;max-width:1640px;color:var(--fg);background:var(--bg);font:15px/1.58 "Microsoft Yahei UI","Microsoft Yahei",system-ui,sans-serif}
h1,h2,h3,p{margin:0 0 12px}h1{font-size:clamp(26px,4vw,40px);letter-spacing:-.035em}h2{font-size:21px;margin-top:28px}h3{font-size:16px}p.note,small,.muted{color:var(--sub)}.note,small{font-size:13px}.statline{font-variant-numeric:tabular-nums;color:var(--sub)}
.controls{display:flex;align-items:flex-end;flex-wrap:wrap;gap:10px 16px;margin:18px 0 10px}.controls label{font-weight:600;font-size:13px}select,input,button{font:inherit;color:var(--fg)}select,input{height:36px;border:1px solid #aebfbd;border-radius:4px;padding:4px 8px;background:white}label input,label select{display:block;max-width:100%;margin-top:4px}label input{width:260px}
.box,.tablewrap{background:white;border:1px solid var(--line);border-radius:6px}.box{padding:16px 18px;min-width:0}.tablewrap{overflow:auto;max-height:440px}.box .tablewrap{border-radius:3px;max-height:300px}
table{border-collapse:separate;border-spacing:0;width:100%;font-size:13px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:7px 9px;border-bottom:1px solid #e1e8e7;white-space:nowrap}th{background:#edf3f2;color:#28423e;position:sticky;top:0;font-weight:600;z-index:1}.firstleft td:first-child,.firstleft th:first-child{text-align:left}.ranked td:nth-child(1),.ranked th:nth-child(1){white-space:normal;min-width:190px}.ranked tr.active td{background:#e5f3f0}.pick{font:inherit;padding:0;background:transparent;color:var(--blue);border:0;text-decoration:underline;text-underline-offset:3px;text-align:left;cursor:pointer;overflow-wrap:anywhere}
.grid2,.grid3{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;margin:14px 0}.grid3{grid-template-columns:repeat(3,minmax(0,1fr))}.detail-meta{overflow-wrap:anywhere;font-size:13px;color:var(--sub)}.kv{display:flex;flex-wrap:wrap;gap:5px 20px;margin:8px 0;color:var(--sub);font-size:13px}.kv strong{color:var(--fg)}
svg.tail{width:100%;height:auto;max-height:320px;display:block}.legend{display:flex;gap:14px;color:var(--sub);font-size:12px}.legend i{display:inline-block;width:15px;border-top:3px solid;margin:0 5px 3px}.pages{display:flex;gap:12px;align-items:center;margin:8px 0;font-size:13px}.pages button{background:white;border:1px solid var(--line);padding:3px 9px;border-radius:3px;cursor:pointer}.pages button:disabled{opacity:.5;cursor:auto}
details{margin:12px 0}summary{cursor:pointer;color:var(--blue)}ul.errors{font-size:13px;overflow-wrap:anywhere}.block-note{margin:4px 0}.compact{margin-bottom:4px}.none{font-style:italic;color:var(--sub)}.dist{display:grid;grid-template-columns:auto minmax(20px,1fr) auto minmax(20px,1fr) auto;align-items:center;gap:3px 8px;font-size:12px;font-variant-numeric:tabular-nums}.dist .range{text-align:center;color:var(--sub)}.dist .negpct{text-align:right}.dist .track{display:flex;background:#f1f5f4;height:7px}.dist .track.neg{justify-content:flex-end}.dist .track span{height:7px;display:block}.dist .track.neg span{background:#ad531c}.dist .track.pos span{background:#006b64}
.rawhist{margin:14px 0}.histtop{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}.histtools{display:flex;gap:10px;align-items:end;flex-wrap:wrap}.histtools label{font-size:12px;color:var(--sub)}.histtools select,.histtools button{font-size:13px;height:32px}.histtools .export{border:1px solid #abc0bc;border-radius:4px;background:#eff6f3;padding:3px 12px;color:#165d52;cursor:pointer}.histtools .export:disabled{opacity:.55}.histchart{width:100%;margin:12px 0 0}.histchart svg{width:100%;height:auto;display:block}.histstatus{font-size:12px;color:#425e58;background:#f0f5f3;padding:6px 10px;margin:0;border-radius:3px;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
[hidden]{display:none!important}.presets,.scopebar,#filters,.factions,.viewtabs,.poolhead{display:flex;align-items:center;flex-wrap:wrap;gap:8px}.presets{margin:20px 0 10px}.presets>span,.scopequery,.fmenu summary span{font-size:12px;color:var(--sub)}.presets button,.viewtabs button,.download-profile{border:1px solid #b7c9c5;border-radius:5px;background:white;padding:5px 12px;cursor:pointer;font-size:13px}.presets button:disabled,.download-profile:disabled{opacity:.5;cursor:auto}.scopebar{align-items:flex-end;gap:12px}#filters{align-items:flex-end}.fmenu{margin:0;position:relative}.fmenu summary{display:flex;flex-direction:column;align-items:start;list-style:none;min-width:88px;max-width:190px;color:var(--fg);background:white;border:1px solid var(--line);border-radius:5px;padding:4px 24px 4px 9px;position:relative}.fmenu summary::-webkit-details-marker{display:none}.fmenu summary::after{content:"▾";position:absolute;right:8px;bottom:5px;font-size:11px;color:var(--sub)}.fmenu summary strong{font-size:13px;text-overflow:ellipsis;overflow:hidden;white-space:nowrap;max-width:156px}.fpanel{position:absolute;top:100%;left:0;z-index:5;background:white;border:1px solid #a9beb8;box-shadow:0 5px 16px #17302a1f;border-radius:5px;min-width:162px;max-width:min(340px,90vw);padding:8px;margin-top:2px}.factions{border-bottom:1px solid var(--line);padding-bottom:5px}.menuquery{width:100%;margin:0 0 6px}.factions button{border:0;background:transparent;color:var(--blue);cursor:pointer;padding:2px 7px}.foptions{max-height:245px;overflow:auto;padding-top:3px}.foptions label{display:flex;align-items:center;gap:6px;font-size:13px;white-space:normal;overflow-wrap:anywhere;padding:3px}.foptions input{width:15px;height:15px;margin:0;flex:none;accent-color:var(--blue)}.scopequery input{width:220px;max-width:90vw;margin-top:1px}.viewtabs{border-bottom:1px solid var(--line);margin:20px 0 16px;gap:12px}.viewtabs button{border:0;border-radius:0;background:transparent;padding:8px 3px;color:var(--sub);font-size:15px}.viewtabs button[aria-pressed="true"]{color:var(--blue);font-weight:650;box-shadow:inset 0 -3px var(--blue)}.poolhead{justify-content:space-between;margin:16px 0 10px}.poolhead h2{margin:0}.download-profile{background:#0b685e;color:white;border-color:#0b685e}.keymetric{border-left:2px solid #a6c8bd;padding-left:12px;min-width:0}.keymetric span{font-size:12px;color:var(--sub);display:block}.keymetric strong{font-variant-numeric:tabular-nums;font-size:clamp(17px,2vw,24px);overflow-wrap:anywhere}#pool-summary{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;background:white;border:1px solid var(--line);border-radius:5px;padding:14px}#pool-summary:empty{display:none}#pool-summary>p{grid-column:1/-1}#pool-metrics .tablewrap{margin:6px 0}#pool-metrics{margin:6px 0 24px}#pool-metrics p{margin:7px 0}
.comparetools,#compare-fields,#compare-fields label{display:flex;align-items:center;flex-wrap:wrap;gap:10px}.comparetools{justify-content:space-between;margin:10px 0}.comparetools button{border:1px solid var(--line);border-radius:4px;background:#edf4f1;padding:4px 9px;cursor:pointer}.comparetools button:disabled{opacity:.55}#compare-fields label{font-size:13px;gap:4px}#compare-fields input{width:16px;height:16px;margin:0;accent-color:var(--blue)}#compare{margin:12px 0}#compare>summary{font-weight:650}#compare .pages{margin-bottom:0}
@media(max-width:680px){#pool-summary{grid-template-columns:1fr 1fr}#filters,.scopebar{gap:5px}.fmenu summary{min-width:65px}.scopequery input{width:min(100%,300px)}.fpanel{position:relative;z-index:2;margin:3px 0}.fmenu[open]{flex-basis:100%}#filters{width:100%}.presets{margin-top:12px}}
@media(max-width:900px){.grid3{grid-template-columns:1fr}.grid2{grid-template-columns:1fr}}@media print{body{padding:10px}.controls,.pages{display:none}.tablewrap,.box .tablewrap{max-height:none;overflow:visible}.box{break-inside:avoid}}
</style><body><header><h1>A 与 dA 异常值分析</h1><p id="coverage" class="statline"></p></header>
<noscript>请在浏览器中启用 JavaScript，或直接查看同目录的 CSV。</noscript>
<section aria-label="筛选张量"><div class="presets"><span>快捷筛选</span><button id="preset-all">全部</button><button id="preset-a">全部 A</button><button id="preset-da">全部 dA</button><button id="preset-da-first">dA · 首个 step</button></div><div class="scopebar"><div id="filters"></div><label class="scopequery">搜索<input type="search" id="query" placeholder="模块、张量键或文件"></label></div></section>
<nav class="viewtabs" aria-label="分析视图"><button id="tab-pool">合并分布</button><button id="tab-tensors">逐张量</button></nav>
<section id="pool-pane"><div class="poolhead"><div><h2 id="pool-title">当前选择</h2><p id="pool-context" class="note compact"></p></div><button id="pool-export" class="download-profile">导出采样分布 JSON</button></div><div id="pool-summary"></div><div id="pool-hist"></div><div id="pool-metrics"></div>
<details id="compare" class="box"><summary>分组比较</summary><div class="comparetools"><div id="compare-fields" aria-label="分组维度"></div><button id="compare-export" disabled>导出分组 CSV</button></div><p id="compare-note" class="note"></p><div id="compare-table"></div><div class="pages"><button id="compare-prev">上一页</button><span id="compare-page"></span><button id="compare-next">下一页</button></div></details></section>
<section id="tensor-pane" hidden><h2>逐张量比较</h2><div class="controls"><label>降序排列<select id="sort"><option value="energy_top_0p1pct">Top 0.1% 能量占比</option><option value="energy_gt_6rms">6×RMS 尾部能量占比</option><option value="rate_gt_6rms">6×RMS 超阈值率</option><option value="peakratio">绝对峰值 / RMS</option><option value="block_peak50_rate">峰值主导块占比</option></select></label></div>
<div id="role-summary"></div><div id="ranktable"></div><div class="pages"><button type="button" id="prev">上一页</button><span id="page"></span><button type="button" id="next">下一页</button></div>
<section id="detail" aria-live="polite"></section></section><section id="problems"></section>
<script type="application/json" id="dataset">"""

_SCRIPT = r"""<script>
"use strict";
const data=JSON.parse(document.getElementById("dataset").textContent);
const records=data.records;
const byId=(id)=>document.getElementById(id);
function node(tag,content,css){
  const n=document.createElement(tag);
  if(content!==undefined&&content!==null)n.textContent=String(content);
  if(css)n.className=css;
  return n;
}
const finite=(x)=>typeof x==="number"&&Number.isFinite(x);
const count=(x)=>finite(x)?x.toLocaleString("en-US"):"—";
function num(x){
  if(!finite(x))return "—";
  if(x===0)return "0";
  if(Math.abs(x)>=1e6||Math.abs(x)<1e-3)return x.toExponential(3);
  return Number(x.toPrecision(5)).toString();
}
function pct(x){
  if(!finite(x))return "—";
  return num(x*100)+"%";
}
const str=(x)=>x===undefined||x===null||x===""?"—":String(x);
function table(labels,body,kind="",left=false){
  const wrap=node("div",null,"tablewrap");
  const t=node("table",null,kind+(left?" firstleft":""));
  const head=node("thead"), hr=node("tr");
  labels.forEach((s)=>hr.append(node("th",s)));head.append(hr);t.append(head);
  const tb=node("tbody");
  for(const row of body){
    const tr=node("tr");
    row.forEach((v)=>{const c=node("td");if(v instanceof Node)c.append(v);else c.textContent=str(v);tr.append(c);});
    tb.append(tr);
  }
  t.append(tb);wrap.append(t);return wrap;
}
function box(title){const b=node("div",null,"box");b.append(node("h3",title));return b;}
function kv(entries){
  const d=node("div",null,"kv");
  for(const [k,v] of entries){const n=node("span");n.append(document.createTextNode(k+" "),node("strong",v));d.append(n);}
  return d;
}
const unique=(vals)=>[...new Set(vals.filter(x=>x!==null&&x!==undefined&&x!=="").map(String))].sort((a,b)=>a.localeCompare(b,"en",{numeric:true}));
/* GROUP_ASSETS */
const routes={
  stored_BF16:"直接读取 BF16",
  stored_real:"直接读取已存浮点实值",
  MXFP8_to_BF16:"MXFP8 载荷 × 块尺度，再转 BF16"
};
const route=(m)=>routes[m.conversion]||m.conversion||"未记录";
const archiveCount=unique(records.map(r=>r.meta.archive)).length;
byId("coverage").textContent="成功分析 "+count(records.length)+" 个张量，覆盖 "+archiveCount+" 个归档。";
const tally=new Map();
for(const r of records){const label=route(r.meta);tally.set(label,(tally.get(label)||0)+1);}
if(tally.size){byId("coverage").after(kv([...tally].map(([label,n])=>[label,count(n)+" 个张量"])));}

function peakratio(s){return finite(s.rms)&&s.rms>0&&finite(s.absmax)?s.absmax/s.rms:null;}
function metric(s,k){return k==="peakratio"?peakratio(s):s[k];}
function tensorName(r){return r.meta.name||r.meta.key||r.meta.member||"张量";}
const psize=50;let page=0, filtered=[], selected=null;
function refresh(resetPage=true){
  const q=byId("query").value.trim().toLowerCase(), k=byId("sort").value;
  filtered=records.filter((r)=>{
    if(!passesFilters(r))return false;
    return !q||[r.meta.name,r.meta.member,r.meta.archive,r.meta.key].join(" ").toLowerCase().includes(q);
  });
  filtered.sort((a,b)=>{
    const x=metric(a.summary,k),y=metric(b.summary,k);
    if(!finite(x))return finite(y)?1:0;if(!finite(y))return -1;return y-x;
  });
  if(resetPage)page=0;
  if(!filtered.includes(selected))selected=filtered[0]||null;
  if(activeView==="pool")drawGroup();else{drawRoleSummary();drawTable();drawDetail();}
}
function median(vals){
  const v=vals.filter(finite).sort((a,b)=>a-b),l=v.length;
  if(!l)return null;const j=Math.floor(l/2);
  return l%2?v[j]:v[j-1]/2+v[j]/2;
}
function drawRoleSummary(){
  const dest=byId("role-summary");dest.replaceChildren();if(!filtered.length)return;
  const rows=[];
  for(const role of unique(filtered.map(r=>r.meta.role))){
    const vals=filtered.filter(r=>String(r.meta.role)===role).map(r=>r.summary);
    const mid=(field)=>median(vals.map(v=>v[field]));
    const p999=median(vals.map(v=>v.rms>0&&finite(v.abs_p999)?v.abs_p999/v.rms:null));
    rows.push([role,count(vals.length),pct(mid("zero_rate")),num(p999),num(median(vals.map(peakratio))),pct(mid("rate_gt_6rms")),pct(mid("energy_top_0p1pct")),pct(mid("channel_top1pct_hit_share"))]);
  }
  heading(dest,"h3","逐张量中位数");
  dest.append(table(["角色","张量数","零占比","P99.9 / RMS","峰值 / RMS","6×RMS 点占比","Top 0.1% 能量","最热 1% 通道覆盖命中"],rows,"",true));
  heading(dest,"p","每个张量等权。点击下表的名称查看来源、分布和热点。","note");
}
function drawTable(){
  const subset=filtered.slice(page*psize,(page+1)*psize);
  const cells=subset.map((r)=>{
    const m=r.meta,s=r.summary,b=node("button",tensorName(r),"pick");b.type="button";
    b.addEventListener("click",()=>{selected=r;drawTable();drawDetail();byId("detail").scrollIntoView({behavior:"smooth",block:"start"});});
    return [b,m.role,m.step,m.rank,count(s.n_finite),pct(s.energy_top_0p1pct),pct(s.rate_gt_6rms),pct(s.energy_gt_6rms),num(peakratio(s)),pct(s.block_peak50_rate)];
  });
  const output=byId("ranktable");output.replaceChildren();
  if(subset.length){
    const t=table(["张量 / 模块","角色","Step","Rank","有限元素","Top 0.1% 能量","6×RMS 点占比","6×RMS 能量","峰值 / RMS","峰值主导块"],cells,"ranked",true);
    [...t.querySelectorAll("tbody tr")].forEach((tr,i)=>{if(subset[i]===selected)tr.classList.add("active");});output.append(t);
  }else{output.append(node("p","没有符合筛选条件的张量。","none"));}
  const np=Math.ceil(filtered.length/psize);
  byId("page").textContent="共 "+count(filtered.length)+" 项"+(np?" · 第 "+(page+1)+" / "+np+" 页":"");
  byId("prev").disabled=page===0;byId("next").disabled=page+1>=np;
}
function heading(dest,tag,text,css){dest.append(node(tag,text,css));}
const ns="http://www.w3.org/2000/svg";
function svgEl(tag,attrs,text){const e=document.createElementNS(ns,tag);for(const k in attrs)e.setAttribute(k,String(attrs[k]));if(text!==undefined)e.textContent=text;return e;}
function drawCurve(values){
  const b=box("尾部曲线");
  const pts=(values||[]).filter(p=>finite(p.threshold)&&p.threshold>=0).slice().sort((a,b)=>a.threshold-b.threshold);
  const positives=pts.flatMap(p=>[p.rate,p.energy]).filter(x=>finite(x)&&x>0);
  if(!positives.length||pts.length<2){heading(b,"p","当前张量没有可绘制的非零尾部比例。","none");return b;}
  const svg=svgEl("svg",{viewBox:"0 0 620 220",class:"tail",role:"img","aria-label":"尾部点占比与能量占比随 RMS 倍数变化的对数曲线"});b.append(svg);
  const left=65,right=590,top=14,bottom=171;
  const xlo=Math.log1p(pts[0].threshold),xhi=Math.log1p(pts[pts.length-1].threshold),ylo=Math.min(-1,Math.floor(Math.log10(positives.reduce((a,v)=>Math.min(a,v),1))));
  const tx=v=>left+(right-left)*(Math.log1p(v)-xlo)/(xhi-xlo||1);
  const ty=v=>bottom-(bottom-top)*(Math.log10(v)-ylo)/(-ylo);
  function line(x,y,u,v){svg.append(svgEl("line",{x1:x,y1:y,x2:u,y2:v,stroke:"#d4dfdd","stroke-width":1}));}
  function label(x,y,txt,a="middle"){svg.append(svgEl("text",{x,y,"text-anchor":a,"font-size":12,fill:"#516866"},txt));}
  const ystep=Math.ceil(-ylo/4);
  for(let p=0;p>=ylo;p-=ystep){const y=ty(10**p);line(left,y,right,y);label(left-7,y+4,pct(10**p),"end");}
  line(left,bottom,right,bottom);
  let lastX=-Infinity;
  for(let i=0;i<pts.length;i++){const p=pts[i],x=tx(p.threshold);if(x-lastX<42&&i!==pts.length-1)continue;if(i!==pts.length-1&&right-x<38)continue;line(x,bottom,x,bottom+4);label(x,bottom+19,num(p.threshold));lastX=x;}
  label((right+left)/2,211,"阈值 / RMS");
  for(const [field,color] of [["rate","#006b64"],["energy","#ad531c"]]){
    let pathPoints=[];
    for(const p of pts){
      if(finite(p[field])&&p[field]>0){
        const x=tx(p.threshold),y=ty(p[field]);pathPoints.push(x+","+y);
        const c=svgEl("circle",{cx:x,cy:y,r:3,fill:color});c.append(svgEl("title",{},num(p.threshold)+"×RMS · "+pct(p[field])));svg.append(c);
      }
    }
    if(pathPoints.length>1)svg.append(svgEl("polyline",{points:pathPoints.join(" "),stroke:color,fill:"none","stroke-width":2}));
  }
  const legend=node("div",null,"legend");
  for(const [name,color] of [["超阈值元素占比","#006b64"],["超阈值元素能量占比","#ad531c"]]){
    const l=node("span"),i=node("i");i.style.color=color;l.append(i,document.createTextNode(name));legend.append(l);
  }
  b.append(legend);heading(b,"p","纵轴为对数，横轴按 log(1 + RMS 倍数) 展开。曲线连接实测阈值点，零比例见明细表。","note compact");
  return b;
}
const chartObservers=new Map(), chartSettings=new Map();
function releaseChart(scope){
  if(chartObservers.has(scope))chartObservers.get(scope).disconnect();
  chartObservers.delete(scope);
}
const histColors={neg:"#ac6547",pos:"#08776f",cross:"#557a81",zero:"#344744",min:"#974126",mean:"#643f86",max:"#007169"};
const exact=(v)=>finite(v)?String(v):"—";
function countTicks(maximum,logarithmic){
  if(maximum<=1)return [0,1];
  if(logarithmic){
    const high=Math.floor(Math.log10(maximum)), stride=Math.max(1,Math.ceil((high+1)/4));
    const ticks=[0];
    for(let e=0;e<=high;e+=stride)ticks.push(10**e);
    if(maximum>=2*ticks[ticks.length-1])ticks.push(maximum);
    return ticks;
  }
  const raw=maximum/4, base=10**Math.floor(Math.log10(raw));
  const mult=[1,2,5,10].find(x=>x*base>=raw),step=Math.max(1,mult*base),ticks=[];
  for(let v=0;v<=maximum;v+=step)ticks.push(v);
  return ticks;
}
function histChoice(label, options, saved, onChange){
  const wrap=node("label",label),s=node("select");
  for(const [v,t] of options)s.add(new Option(t,v));
  s.value=saved;s.addEventListener("change",()=>onChange(s.value));wrap.append(s);return wrap;
}
function rawHistogram(r,scope="tensor"){
  releaseChart(scope);
  if(!chartSettings.has(scope))chartSettings.set(scope,{range:"full",scale:"log"});
  const settings=chartSettings.get(scope);
  let histRange=settings.range,histScale=settings.scale;
  const meta=r.meta,s=r.summary,card=node("div",null,"box rawhist");
  const dtype=({bfloat16:"BF16",float16:"FP16",float32:"FP32",float64:"FP64"})[meta.dtype]||String(meta.dtype||"");
  const valueName=meta.group?"合并数值":(dtype?dtype+" ":"")+(meta.conversion==="MXFP8_to_BF16"?"反量化数值":"原始数值");
  const top=node("div",null,"histtop"),headingBox=node("div");
  heading(headingBox,"h3",meta.group?"有符号数值直方图":valueName+"分布");
  if(meta.approximate)heading(headingBox,"p","柱高按代表值频数估计。","note compact");
  const tools=node("div",null,"histtools");
  const chart=node("div",null,"histchart"),status=node("p","悬停或用方向键选择区间，可查看边界和元素数。","histstatus");
  const download=node("button","下载 SVG","export");download.type="button";
  tools.append(histChoice("横轴范围",[["full","完整范围"],["core","中心区间（±3 RMS）"]],histRange,(v)=>{histRange=settings.range=v;paint();}),
               histChoice("纵轴刻度",[["log","对数 log(1 + 计数)"],["linear","线性计数"]],histScale,(v)=>{histScale=settings.scale=v;paint();}),download);
  top.append(headingBox,tools);card.append(top,chart,status);
  let currentSvg=null,widthUsed=0;
  download.addEventListener("click",()=>{
    if(!currentSvg)return;
    const serialized=new XMLSerializer().serializeToString(currentSvg);
    const blob=new Blob(['<?xml version="1.0" encoding="UTF-8"?>\n',serialized],{type:"image/svg+xml;charset=utf-8"});
    const link=node("a"),url=URL.createObjectURL(blob);
    const prefix=meta.group?"group_"+(meta.role||"all"):[meta.role,"s"+str(meta.step),"r"+str(meta.rank),"l"+str(meta.layer),meta.key].filter(Boolean).join("_").replace(/[^\p{L}\p{N}_.-]+/gu,"_").slice(0,100);
    link.href=url;link.download=prefix+"_"+histRange+"_"+histScale+"_histogram.svg";link.click();setTimeout(()=>URL.revokeObjectURL(url),3000);
  });
  function paint(){
    chart.replaceChildren();currentSvg=null;download.disabled=true;
    const h=(r.histograms||{})[histRange];
    if(!h||!h.counts.length||h.edges.length!==h.counts.length+1||!finite(h.edges[0])){
      heading(chart,"p","此范围没有可绘制的有限值。","none");status.textContent="有限值数 "+count(s.n_finite);return;
    }
    status.textContent="悬停或用方向键选择区间，可查看边界和元素数。";
    const W=Math.max(310,Math.round(chart.clientWidth||Math.min(1120,(globalThis.innerWidth||1100)*0.87)));
    widthUsed=W;
    const small=W<660,tiny=W<430,l=tiny?42:64,rt=W-(tiny?13:25),yTop=small?134:119,yBottom=yTop+(small?150:174);
    const H=yBottom+(small?100:83);
    const svg=svgEl("svg",{viewBox:"0 0 "+W+" "+H,width:W,height:H,role:"img","font-family":"Microsoft YaHei, Noto Sans CJK SC, sans-serif","aria-label":valueName+"直方图，横轴为数值，纵轴为元素数"});
    currentSvg=svg;download.disabled=false;chart.append(svg);
    const lo=h.edges[0],hi=h.edges[h.edges.length-1],constant=lo===hi,log=histScale==="log",maxCount=Math.max(1,...h.counts);
    const plotW=rt-l,mid=(rt+l)/2;
    const span=hi-lo;
    const fraction=v=>Number.isFinite(span)?(v-lo)/span:(v*.5-lo*.5)/(hi*.5-lo*.5);
    const X=v=>constant?mid:l+fraction(v)*plotW;
    const Y=c=>yBottom-(yBottom-yTop)*(log?Math.log1p(c)/Math.log1p(maxCount):c/maxCount);
    function add(t,attrs,txt){const o=svgEl(t,attrs,txt);svg.append(o);return o;}
    function st(x,y,text,size=12,fill="#35514d",anchor="start",weight=400){
      return add("text",{x,y,"font-size":size,"text-anchor":anchor,fill,"font-weight":weight},text);
    }
    function rule(x,y,u,v,col,extra={}){return add("line",{x1:x,y1:y,x2:u,y2:v,stroke:col,"stroke-width":1,...extra});}
    const ctx=meta.group?meta.groupTitle:[meta.role,"Step "+str(meta.step),"Rank "+str(meta.rank),"Layer "+str(meta.layer)].join("   ·   ");
    const shp=meta.group?meta.groupSubtitle:"Shape ["+(meta.shape||[]).join(", ")+"]",rangeName=histRange==="full"?"完整范围":"中心 ±3 RMS",scaleName=log?"log(1 + 计数)":"线性计数";
    add("title",{},ctx+" · "+shp+(meta.key?" · "+meta.key:"")+" · "+valueName+"直方图 · "+rangeName+" · "+scaleName);
    add("desc",{},(meta.group?meta.groupDescription+"。":"")+(meta.key?"张量键 "+meta.key+"。":"")+"最小值 "+exact(s.min)+"，均值 "+exact(s.mean)+"，最大值 "+exact(s.max)+"。横轴区间左闭右开，末区间含右端。");
    if(meta.group)add("metadata",{},meta.groupSelection);
    add("rect",{width:W,height:H,fill:"white"});
    st(6,18,ctx,small?13:15,"#213e39","start",650);
    const subline=shp+"   ·   "+rangeName;
    const sub=st(6,38,subline,small?11:12);
    const available=W-12;
    if(sub.getComputedTextLength&&sub.getComputedTextLength()>available){
      const limit=Math.max(12,Math.floor(subline.length*(available/sub.getComputedTextLength())*.95));
      sub.textContent=subline.slice(0,limit)+"…";sub.append(svgEl("title",{},subline));
    }
    if(small){
      for(const [i,k,title] of [[0,"min","最小"],[1,"mean","均值"],[2,"max","最大"]])st(6,57+i*15,title+"  "+exact(s[k]),11,histColors[k]);
    }else{
      [["min","最小"],["mean","均值"],["max","最大"]].forEach(([k,t],i)=>st(6+i*(W-18)/3,61,t+"  "+exact(s[k]),W<850?11:13,histColors[k],"start",600));
    }
    st(l,yTop-26,"元素数 · "+scaleName,small?11:12);
    add("rect",{x:l,y:yTop,width:plotW,height:yBottom-yTop,fill:"#f6f9f8"});
    for(const tick of countTicks(maxCount,log)){
      const y=Y(tick);rule(l,y,rt,y,"#d6e3e0");st(l-6,y+3,num(tick),tiny?8:10,"#4e6864","end");
    }
    const bars=[],binText=(i)=>{
      const interval=constant?"{"+exact(lo)+"}":"["+exact(h.edges[i])+", "+exact(h.edges[i+1])+(i===h.counts.length-1?"]":")");
      return interval+"   ·   "+count(h.counts[i])+" 个元素   ·   "+pct(s.n_finite?h.counts[i]/s.n_finite:null);
    };
    h.counts.forEach((n,i)=>{
      const a=h.edges[i],b=h.edges[i+1],x0=constant?mid-Math.min(20,plotW/8):X(a),x1=constant?2*mid-x0:X(b);
      const gap=Math.min(.75,Math.max(0,(x1-x0)*.12));
      const col=b<=0&&a<0?histColors.neg:a>=0&&b>0?histColors.pos:histColors.cross;
      if(n>0)add("rect",{x:x0+gap/2,y:Y(n),width:Math.max(.1,x1-x0-gap),height:yBottom-Y(n),fill:col});
      const hit=add("rect",{x:x0,y:yTop,width:Math.max(.1,x1-x0),height:yBottom-yTop,fill:"transparent",tabindex:i===0?0:-1,role:"img","aria-label":binText(i)});
      hit.append(svgEl("title",{},binText(i)));bars.push(hit);
      const activate=()=>{status.textContent=binText(i);hit.setAttribute("fill","rgba(18,61,58,0.09)");};
      const clear=()=>hit.setAttribute("fill","transparent");
      hit.addEventListener("pointerenter",activate);hit.addEventListener("pointerleave",clear);hit.addEventListener("focus",activate);hit.addEventListener("blur",clear);
      hit.addEventListener("keydown",e=>{
        if(e.key==="ArrowRight"||e.key==="ArrowLeft"){const j=Math.max(0,Math.min(bars.length-1,i+(e.key==="ArrowRight"?1:-1)));e.preventDefault();bars[j].focus();}
      });
    });
    function mark(k,value,level){
      if(!finite(value))return;
      const clipped=value<lo?-1:value>hi?1:0,x=clipped<0?l:clipped>0?rt:X(value),y=yTop-4-level*5, col=histColors[k];
      if(!clipped)rule(x,yTop,x,yBottom,col,{"stroke-dasharray":k==="mean"?"4 3":"2 4","stroke-opacity":.70,"pointer-events":"none"});
      let points=clipped<0?[[x,y],[x+7,y-4],[x+7,y+4]]:clipped>0?[[x,y],[x-7,y-4],[x-7,y+4]]:[[x,y+3],[x-3.5,y-3],[x+3.5,y-3]];
      const m=add("polygon",{points:points.map(p=>p.join(",")).join(" "),fill:col});m.append(svgEl("title",{},({min:"最小值 ",mean:"均值 ",max:"最大值 "})[k]+exact(value)+(clipped?"（在绘制范围外）":"")));
    }
    if(lo<=0&&hi>=0){
      const x=X(0);rule(x,yTop,x,yBottom,histColors.zero,{"stroke-dasharray":"7 3","pointer-events":"none","stroke-opacity":.65});add("circle",{cx:x,cy:yBottom,r:3.5,fill:"white",stroke:histColors.zero,"stroke-width":1.5,"pointer-events":"none"});
      const labelX=x<=rt-18?x+8:x-8;
      const label=st(labelX,yBottom-7,"0",11,histColors.zero,"middle",650);
      label.setAttribute("paint-order","stroke");label.setAttribute("stroke","white");label.setAttribute("stroke-width","2");label.setAttribute("pointer-events","none");
    }
    mark("min",s.min,0);mark("mean",s.mean,1);mark("max",s.max,2);rule(l,yBottom,rt,yBottom,"#859d98",{"pointer-events":"none"});
    if(constant){st(mid,yBottom+17,num(lo),11,"#47615c","middle");}
    else{
      const numTicks=small?2:4;
      const coords=[];
      for(let j=0;j<=numTicks;j++){const f=j/numTicks;const v=j===0?lo:j===numTicks?hi:(1-f)*lo+f*hi;coords.push([X(v),v]);}
      for(const [x,v] of coords){
        const anchor=x<=l+1?"start":x>=rt-1?"end":"middle";
        rule(x,yBottom,x,yBottom+4,"#859d98",{"pointer-events":"none"});st(x,yBottom+17,num(v),tiny?9:11,"#47615c",anchor);
      }
    }
    st(mid,yBottom+39,valueName+(constant?"（单一值）":""),12,"#304c47","middle",600);
    const lowText="左侧范围外 "+count(h.underflow)+" 个",highText="右侧范围外 "+count(h.overflow)+" 个";
    st(6,yBottom+61,lowText+"    ·    "+highText,small?10:12);
    if(small){st(6,yBottom+80,"有限值 "+count(s.n_finite)+" 个    ·    零值 "+count(s.n_zero)+" 个",10);}
    else{st(W-8,yBottom+61,"有限值 "+count(s.n_finite)+" 个   ·   零值 "+count(s.n_zero)+" 个",12,"#35514d","end");}
  }
  paint();
  if(typeof ResizeObserver!=="undefined"){
    const obs=new ResizeObserver(()=>{if(chart.clientWidth>0&&Math.abs(chart.clientWidth-widthUsed)>1)paint();});
    chartObservers.set(scope,obs);obs.observe(chart);
  }
  return card;
}

function signedPlot(r){
  const boxnode=box("有符号数值分布"),hist=r.signed_hist||[];
  if(!hist.length){heading(boxnode,"p","无可用的有符号分箱数据。","none");return boxnode;}
  const negatives=hist.filter(b=>b.side==="negative"),positives=hist.filter(b=>b.side==="positive");
  const zero=hist.find(b=>b.side==="zero");
  boxnode.append(kv([["恰好为零",zero?pct(zero.rate):"—"],["零元素数",zero?count(zero.count):"—"]]));
  const grid=node("div",null,"dist");boxnode.append(grid);
  for(const [t,c] of [["负值占比","negpct"],["",""],["|x| / RMS","range"],["",""],["正值占比",""]])grid.append(node("strong",t,c));
  function bar(bucket,css){
    const t=node("div",null,"track "+css),fill=node("span"),v=bucket&&finite(bucket.rate)?bucket.rate:0;
    fill.style.width=(100*Math.min(1,Math.max(0,v)))+"%";
    if(bucket)t.title="元素数 "+count(bucket.count)+"，占比 "+pct(bucket.rate);
    t.append(fill);return t;
  }
  for(const pos of positives.slice().sort((a,b)=>a.lo-b.lo)){
    const neg=negatives.find(n=>n.lo===pos.lo&&n.hi===pos.hi);
    const range=pos.hi===null?"> "+num(pos.lo):"("+num(pos.lo)+", "+num(pos.hi)+"]";
    grid.append(node("span",neg?pct(neg.rate):"—","negpct"),bar(neg,"neg"),node("span",range,"range"),bar(pos,"pos"),node("span",pct(pos.rate)));
  }
  heading(boxnode,"p","两侧条长均表示占全部有限元素的比例，区间按 |x| 除以本张量 RMS 划分。","note compact");return boxnode;
}
function conditionalRms(s){
  const b=box("含零与非零元素的尾部对照");
  b.append(table(["统计范围","元素数","RMS","超 6×RMS 点占比","超 6×RMS 能量占比"],[
    ["全部有限值",count(s.n_finite),num(s.rms),pct(s.rate_gt_6rms),pct(s.energy_gt_6rms)],
    ["有限非零值",count(s.n_nonzero),num(s.rms_nonzero),pct(s.rate_gt_6rms_nonzero),pct(s.energy_gt_6rms_nonzero)]],"",true));
  heading(b,"p","每行使用自身范围的 RMS 和元素数。大量零值可压低第一行的 RMS。第二行用于判断剔除零值后，剩余梯度内部是否仍存在重尾。两行的能量分母相同，均为所有有限元素的平方和。","note");return b;
}
function addLoc(b,arr,key){
  if(!arr.length){heading(b,"p","没有可列出的坐标。","none");return;}
  b.append(table([key==="row"?"行索引":"通道索引","命中数","占全部命中","局部命中率","绝对峰值"],arr.map(v=>[v[key],count(v.hits),pct(v.share),pct(v.rate),num(v.absmax)])));
}
function addPeers(dest,r){
  const m=r.meta, chosen=data.pairs.filter(p=>
    p.name===m.name&&p.rank===m.rank&&p.role===m.role&&p.dtype===m.dtype&&
    (p.layer??null)===(m.layer??null)&&p.key===(m.key||"")&&
    p.channel_axis===m.channel_axis&&JSON.stringify(p.shape)===JSON.stringify(m.shape)&&
    ["source_dtype","conversion","quant_axis","element_format","scale_format","scale_layout","scale_key"].every(k=>(p[k]??null)===(m[k]??null))&&
    JSON.stringify(p.scale_shape??null)===JSON.stringify(m.scale_shape??null)&&
    [p.step_1,p.step_2].includes(Number(m.step)));
  if(!chosen.length)return;
  heading(dest,"h3","同 rank 跨 step 对照");
  heading(dest,"p","配对同角色、层、逻辑名称、张量键、形状、转换路径、尺度布局与统计通道轴的两个 step。每个 step 的阈值均取自该步自身的 RMS。","note");
  for(const p of chosen){
    const body=[1,2].map(i=>[p["step_"+i],num(p["rms_"+i]),num(p["abs_p999_"+i]),num(p["absmax_over_rms_"+i]),pct(p["energy_top_0p1pct_"+i]),pct(p["rate_gt_6rms_"+i]),pct(p["energy_gt_6rms_"+i]),count(p["n_hot_channels_"+i])]);
    dest.append(table(["Step","RMS","P99.9 (|x|)","峰值 / RMS","Top 0.1% 能量","6×RMS 点占比","6×RMS 能量","入选热点通道数"],body));
    dest.append(kv([["通道交集 / 并集",count(p.n_intersection)+" / "+count(p.n_union)],["Jaccard",pct(p.jaccard)],["共同热点通道",p.intersection.length?p.intersection.join(", "):"无"]]));
  }
  heading(dest,"p","每个 step 只使用已保留且至少命中一次的 Top-K 通道。Jaccard 为两个通道集合的交集数除以并集数，两边均为空时记作缺失。榜单边界附近的并列和名次变化会影响此值。两步重叠只表示这两次观测中通道复现，判断更长训练区间的持续性需要更多 step。","note");
}
function drawDetail(){
  releaseChart("tensor");
  const dest=byId("detail");dest.replaceChildren();const r=selected;if(!r)return;
  const m=r.meta,s=r.summary;
  heading(dest,"h2",tensorName(r));
  heading(dest,"p",[m.role,"Step "+str(m.step),"Rank "+str(m.rank),"shape "+JSON.stringify(m.shape??[]),"统计通道轴 "+str(m.channel_axis)].join(" · "),"detail-meta compact");
  dest.append(kv([["存储 dtype",str(m.source_dtype)],["数值读取方式",route(m)],["统计输入 dtype",str(m.dtype)]]));
  if(m.scale_key!==null&&m.scale_key!==undefined){
    dest.append(kv([["元素编码",str(m.element_format)],["scale 键",m.scale_key||"（根张量）"],["scale dtype",str(m.scale_dtype)],["scale 编码",str(m.scale_format)],["scale 形状",JSON.stringify(m.scale_shape??[])],["scale 布局",str(m.scale_layout)],["源 MX 分组轴",str(m.quant_axis)]]));
  }
  heading(dest,"p",[m.archive,m.member,m.key].filter(v=>v!==undefined&&v!==null&&v!=="").join(" / "),"detail-meta");
  dest.append(kv([["有限 / 全部",count(s.n_finite)+" / "+count(s.n_total)],["零",count(s.n_zero)],["正 / 负",count(s.n_positive)+" / "+count(s.n_negative)],["NaN",count(s.n_nan)],["+Inf / −Inf",count(s.n_posinf)+" / "+count(s.n_neginf)]]));
  dest.append(kv([["最小 / 最大",num(s.min)+" / "+num(s.max)],["均值",num(s.mean)],["标准差",num(s.std)],["RMS",num(s.rms)],["绝对峰值 / RMS",num(peakratio(s))]]));
  dest.append(rawHistogram(r));
  const g=node("div",null,"grid2"),summary=box("绝对值分位数与能量集中度");
  summary.append(table(["P50","P90","P99","P99.9","P99.99","最大值"],[["abs_p50","abs_p90","abs_p99","abs_p999","abs_p9999","absmax"].map(k=>num(s[k]))]));
  summary.append(kv([["Top 1% 能量",pct(s.energy_top_1pct)],["Top 0.1% 能量",pct(s.energy_top_0p1pct)],["Top 0.01% 能量",pct(s.energy_top_0p01pct)]]));
  heading(summary,"h3","32 元素分组");
  summary.append(kv([["纳入 / 完整块数",count(s.block_count)+" / "+count(s.block_full_count)],["峰值占能量 ≥50% 的块",pct(s.block_peak50_rate)],["峰值占能量 ≥90% 的块",pct(s.block_peak90_rate)]]));
  heading(summary,"p","沿统计通道轴连续分组，每块 32 个实值，仅纳入完整、全有限且含非零值的块。一个元素贡献块内至少 50% 的平方和即判为峰值主导块。该指标描述共享尺度可能受到的尖峰影响，实际数值误差仍需量化前后配对测量。","note compact");
  g.append(summary,drawCurve(r.ccdf||[]));dest.append(g);
  const full=node("div",null,"grid2");full.append(signedPlot(r),conditionalRms(s));dest.append(full);
  const ccf=node("details"),ccs=node("summary","查看各 RMS 倍数的尾部明细");ccf.append(ccs);
  ccf.append(table(["阈值 / RMS","点占比","能量占比"],(r.ccdf||[]).map(x=>[num(x.threshold),pct(x.rate),pct(x.energy)])));dest.append(ccf);
  heading(dest,"h3","极端值的位置");heading(dest,"p","以 |x| > 6 × 本张量 RMS 计为命中。占全部命中表示本通道或本行的命中数占张量总命中数的比例，局部命中率以该通道或该行的有限元素数为分母。行索引从 0 开始，由除通道轴外的各维按 C 顺序展平。","note");
  dest.append(kv([["6×RMS 命中总数",count(s.hits_gt_6rms)],["正尾 / 负尾",count(s.positive_hits_gt_6rms)+" / "+count(s.negative_hits_gt_6rms)],["最热 1% 通道覆盖命中",pct(s.channel_top1pct_hit_share)],["最热 1% 行覆盖命中",pct(s.row_top1pct_hit_share)]]));
  const loc=node("div",null,"grid3"),ch=box("通道"),row=box("行"),peak=box("峰值坐标");
  addLoc(ch,r.channels||[],"channel");addLoc(row,r.rows||[],"row");
  if((r.peaks||[]).length)peak.append(table(["行索引","通道索引","原始索引","带符号的原值"],r.peaks.map(x=>[x.row,x.channel,x.index?x.index.join(", "):"—",num(x.value)])));
  else heading(peak,"p","没有可列出的峰值。","none");
  loc.append(ch,row,peak);dest.append(loc);
  const nd=Array.isArray(m.shape)?m.shape.length:0;
  if(nd===4&&(m.channel_axis===3||m.channel_axis===-1)){
    const positions=box("按位置汇总的热点");
    heading(positions,"p","对四维 [batch, position, slot, channel] 视图，position 指第 1 维（从 0 编号）。每个 (batch, position) 汇总第 2 维全部 slot 和最后一维全部通道，以同一个张量级 6×RMS 阈值计数。slot 仅表示轴上的索引。","note");
    positions.append(kv([["至少命中一次的位置数",count(s.n_positions_with_hits)],["最热 1% 位置覆盖命中",pct(s.position_top1pct_hit_share)]]));
    if((r.positions||[]).length)positions.append(table(["Batch","Position","命中数","占全部命中","位置内命中率","绝对峰值"],r.positions.map(v=>[v.batch,v.position,count(v.hits),pct(v.share),pct(v.rate),num(v.absmax)])));
    else heading(positions,"p","没有可列出的命中位置。","none");
    dest.append(positions);
  }
  addPeers(dest,r);
}
byId("sort").addEventListener("change",()=>refresh());
byId("prev").addEventListener("click",()=>{if(page>0){page--;drawTable();}});
byId("next").addEventListener("click",()=>{if((page+1)*psize<filtered.length){page++;drawTable();}});
if(data.issues.length){
 const dest=byId("problems"),d=node("details"),sum=node("summary","处理提示（"+count(data.issues.length)+" 条）");
 d.append(sum);const ul=node("ul",null,"errors");
 for(const e of data.issues){ul.append(node("li",typeof e==="string"?e:[e.archive,e.member,e.key,e.reason].filter(Boolean).join(" · ")));}
 d.append(ul);dest.append(d);
}
setupGroupUI();refresh();
</script></body></html>"""
