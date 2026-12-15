# ruff: noqa: E501
"""Render results/surprisal_sample.json as a self-contained interactive page (docs/surprisal.html)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Where the Bits Go</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Noto+Naskh+Arabic:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{
  color-scheme: light;
  --page:#f9f9f9; --surface:#ffffff; --ink:#191919; --ink2:#666666; --hair:#e7e7e7;
  --ring:rgba(11,11,11,0.10);
  --s100:#cce3fd; --s200:#9dc8f7; --s300:#6aabf1; --s400:#338ced; --s500:#2370cd; --s600:#1757ac; --s700:#0e3d7e;
  --d-blue:#257de0; --d-red:#ec4647; --d-mid:#efefef;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    color-scheme: dark;
    --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --hair:#303030;
    --ring:rgba(255,255,255,0.10); --d-mid:#383838; --d-blue:#338ced; --d-red:#eb6263;
  }
}
:root[data-theme="dark"]{
  color-scheme: dark;
  --page:#0b0b0b; --surface:#191919; --ink:#efefef; --ink2:#9c9c9c; --hair:#303030;
  --ring:rgba(255,255,255,0.10); --d-mid:#383838; --d-blue:#338ced; --d-red:#eb6263;
}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:26px;margin:0 0 4px}
.sub{color:var(--ink2);margin:0 0 20px;max-width:70ch}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 16px}
.controls button{font:inherit;padding:6px 12px;border-radius:999px;border:1px solid var(--ring);background:var(--surface);color:var(--ink);cursor:pointer}
.controls button[aria-pressed="true"]{background:var(--ink);color:var(--surface)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:0 0 18px}
.tile{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:12px 14px}
.tile .k{color:var(--ink2);font-size:13px}
.tile .v{font-size:26px;font-weight:600}
.tile .n{color:var(--ink2);font-size:12px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:12px;padding:16px;margin:0 0 14px}
.card h2{font-size:15px;margin:0 0 8px;display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap}
.card h2 span{color:var(--ink2);font-weight:400}
.urdu{direction:rtl;text-align:right;font-family:"Noto Naskh Arabic",serif;font-size:21px;line-height:2.1;word-wrap:break-word}
.urdu span{border-radius:3px;cursor:default}
.urdu span:hover{outline:2px solid var(--ink)}
.legend{display:flex;align-items:center;gap:8px;color:var(--ink2);font-size:13px;margin:4px 0 16px;flex-wrap:wrap}
.bar{height:10px;width:220px;border-radius:4px;border:1px solid var(--ring)}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--ring);border-radius:8px;padding:8px 10px;font-size:13px;box-shadow:0 4px 16px rgba(0,0,0,.12);display:none;z-index:9;min-width:180px}
#tip b{font-family:"Noto Naskh Arabic",serif;font-size:20px}
#tip table{border-collapse:collapse;margin-top:4px;font-variant-numeric:tabular-nums}
#tip td{padding:1px 6px 1px 0}
.note{color:var(--ink2);font-size:13px}
details{margin-top:14px}
table.data{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
table.data td,table.data th{border-bottom:1px solid var(--hair);padding:3px 8px;text-align:right}
@media (max-width:600px){.urdu{font-size:18px}}
</style>
</head>
<body>
<main>
<h1>Where the bits go</h1>
<p class="sub">The same Urdu passage, coded by four UrduComp models. Each character is shaded by the
exact number of bits the arithmetic coder spends on it (−log₂ p). Light = the model saw it coming; dark = surprise.
Every model first reads the same preceding text of the validation file (the passage is the last lines before the 60 KB mark), so the adaptive models are warmed up fairly.</p>

<div class="tiles" id="tiles"></div>
<div class="controls" role="group" aria-label="Passage" id="sets"></div>
<div class="controls" role="group" aria-label="View" id="views">
  <button data-mode="bits" aria-pressed="true">Bits per character</button>
  <button data-mode="diff" aria-pressed="false">Transformer advantage over n-gram</button>
  <button data-mode="adapt" aria-pressed="false">Gain from extensions</button>
</div>
<div class="legend" id="legend"></div>
<div id="rows"></div>
<p class="note" id="src"></p>
<details><summary>Table view (mean bits per character in this window)</summary><div id="tbl"></div></details>
</main>
<div id="tip" role="tooltip"></div>
<script>
const SETS = __DATA__;
let setKey = Object.keys(SETS)[0];
let DATA = SETS[setKey].data;
const NAMES = {ngram_k5:"Adaptive n-gram (order 5)", transformer_ctx256:"Transformer, ctx 256 (static)", adaptive_ctx256:"Transformer + online learning", mixture_gated_adaptive_ctx256:"Online learning + gated n-gram mixture"};
const ORDER = ["ngram_k5","transformer_ctx256","adaptive_ctx256","mixture_gated_adaptive_ctx256"];
let chars = Array.from(DATA.text);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const SEQ = ["--s100","--s200","--s300","--s400","--s500","--s600","--s700"];
const SEQ_EDGES = [0.5,1,2,3,5,8];  // bits
function seqColor(b){let i=0;while(i<SEQ_EDGES.length&&b>SEQ_EDGES[i])i++;return css(SEQ[i]);}
function mix(a,b,t){const p=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));const x=p(a),y=p(b);
  return "#"+x.map((v,i)=>Math.round(v+(y[i]-v)*t).toString(16).padStart(2,"0")).join("");}
function divColor(d){const t=Math.min(1,Math.abs(d)/4);return mix(css("--d-mid"),d>0?css("--d-blue"):css("--d-red"),t);}
function inkFor(bg){const r=parseInt(bg.slice(1,3),16),g=parseInt(bg.slice(3,5),16),b=parseInt(bg.slice(5,7),16);
  return (0.2126*r+0.7152*g+0.0722*b)>140?"#191919":"#ffffff";}
const mean = a => a.reduce((s,v)=>s+v,0)/a.length;
let mode="bits";
function rowsFor(){
  if(mode==="bits") return ORDER.map(k=>({key:k,title:NAMES[k],vals:DATA.bits[k],color:seqColor,sub:mean(DATA.bits[k]).toFixed(3)+" bits/char"}));
  if(mode==="diff"){const v=DATA.bits.ngram_k5.map((b,i)=>b-DATA.bits.transformer_ctx256[i]);
    return [{key:"diff",title:"n-gram bits − transformer bits",vals:v,color:divColor,sub:"blue = transformer cheaper, red = n-gram cheaper"}];}
  const v=DATA.bits.transformer_ctx256.map((b,i)=>b-DATA.bits.mixture_gated_adaptive_ctx256[i]);
  return [{key:"adapt",title:"static transformer bits − (online learning + gated mixture) bits",vals:v,color:divColor,sub:"blue = extensions saved bits, red = they cost bits"}];
}
function legend(){
  const L=document.getElementById("legend");
  if(mode==="bits"){L.innerHTML=`<span>0 bits</span><div class="bar" style="background:linear-gradient(90deg,${SEQ.map(css).join(",")})"></div><span>8+ bits</span>`;}
  else{L.innerHTML=`<span>${mode==="diff"?"n-gram cheaper":"extensions worse"}</span><div class="bar" style="background:linear-gradient(90deg,${css("--d-red")},${css("--d-mid")},${css("--d-blue")})"></div><span>${mode==="diff"?"transformer cheaper":"extensions better"} (±4 bits)</span>`;}
}
function render(){
  legend();
  const host=document.getElementById("rows");host.innerHTML="";
  for(const r of rowsFor()){
    const card=document.createElement("section");card.className="card";
    card.innerHTML=`<h2>${r.title}<span>${r.sub}</span></h2>`;
    const p=document.createElement("div");p.className="urdu";
    chars.forEach((c,i)=>{
      if(c==="\n"){p.appendChild(document.createElement("br"));return;}
      const s=document.createElement("span");const bg=r.color(r.vals[i]);
      s.textContent=c;s.style.background=bg;s.style.color=inkFor(bg);s.dataset.i=i;p.appendChild(s);});
    card.appendChild(p);host.appendChild(card);
  }
}
function tiles(){
  document.getElementById("src").innerHTML=`Source: <code>${DATA.source}</code>, characters ${DATA.window_start_char.toLocaleString()}–${DATA.window_end_char.toLocaleString()} (validation split; the test split is never used here). Data: <code>${SETS[setKey].file}</code> from <code>scripts/surprisal_map.py</code>.`;
  const m=DATA.mean_bpc;const T=document.getElementById("tiles");
  const bestKey=ORDER.reduce((a,k)=>m[k]<m[a]?k:a,ORDER[1]), best=m[bestKey], ng=m.ngram_k5;
  T.innerHTML=ORDER.map(k=>`<div class="tile"><div class="k">${NAMES[k]}</div><div class="v">${m[k].toFixed(3)}</div><div class="n">bits per character in this window</div></div>`).join("")+
   `<div class="tile"><div class="k">Best here vs n-gram</div><div class="v">${(100*(1-best/ng)).toFixed(1)}%</div><div class="n">${NAMES[bestKey]}</div></div>`;
  document.getElementById("tbl").innerHTML=`<table class="data"><tr><th>Model</th><th>Mean bits/char</th></tr>${ORDER.map(k=>`<tr><td>${NAMES[k]}</td><td>${m[k].toFixed(4)}</td></tr>`).join("")}</table>`;
}
const tip=document.getElementById("tip");
document.addEventListener("mouseover",e=>{const i=e.target.dataset&&e.target.dataset.i;if(i===undefined){tip.style.display="none";return;}
  const c=chars[+i]===" "?"␣":chars[+i];
  tip.innerHTML=`<b>${c}</b> <span class="note">U+${chars[+i].codePointAt(0).toString(16).toUpperCase().padStart(4,"0")}</span><table>${ORDER.map(k=>`<tr><td>${NAMES[k]}</td><td>${DATA.bits[k][+i].toFixed(2)} bits</td></tr>`).join("")}</table>`;
  tip.style.display="block";});
document.addEventListener("mousemove",e=>{tip.style.left=Math.min(e.clientX+14,innerWidth-240)+"px";tip.style.top=(e.clientY+16)+"px";});
document.querySelectorAll("#views button").forEach(b=>b.addEventListener("click",()=>{mode=b.dataset.mode;
  document.querySelectorAll("#views button").forEach(x=>x.setAttribute("aria-pressed",String(x===b)));render();}));
const setsEl=document.getElementById("sets");
setsEl.innerHTML=Object.entries(SETS).map(([k,v])=>`<button data-set="${k}" aria-pressed="${k===setKey}">${v.label}</button>`).join("");
setsEl.querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>{setKey=b.dataset.set;DATA=SETS[setKey].data;chars=Array.from(DATA.text);
  setsEl.querySelectorAll("button").forEach(x=>x.setAttribute("aria-pressed",String(x===b)));tiles();render();}));
matchMedia("(prefers-color-scheme: dark)").addEventListener("change",render);
tiles();render();
</script>
</body>
</html>
"""


def main() -> int:
    """Build docs/surprisal.html from the surprisal JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        nargs="+",
        default=[
            "News passage=results/surprisal_sample.json",
            "Wikipedia passage=results/surprisal_sample_wiki.json",
        ],
        help="label=path pairs",
    )
    parser.add_argument("--out", type=Path, default=Path("docs/surprisal.html"))
    args = parser.parse_args()
    sets = {}
    for i, item in enumerate(args.data):
        label, path = item.split("=", 1)
        if Path(path).is_file():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            sets[f"s{i}"] = {"label": label, "file": path, "data": data}
    html = TEMPLATE.replace("__DATA__", json.dumps(sets, ensure_ascii=False))
    args.out.write_text(html, encoding="utf-8")
    print(f"wrote {args.out} ({len(html):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
