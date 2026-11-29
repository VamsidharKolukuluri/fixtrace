"""A self-contained results page built from committed files: no server-side code, no network.

It shows the systems table and lets you step through any agent run: each search, what came
back, and the final answer next to the true fix.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from . import evals
from .tasks import load_tasks

CLIP = 2500


def collect(root: Path, split: str = "test") -> dict[str, Any]:
    tasks = load_tasks(root / "data" / "tasks" / f"{split}.jsonl")
    summary = json.loads((root / "results" / f"summary-{split}.json").read_text())
    runs: dict[str, dict[str, Any]] = {}
    for run_dir in sorted((root / "data" / "runs").glob(f"*-{split}")):
        if run_dir.name.startswith(("bm25-", "rerank")):
            continue
        name = run_dir.name.removesuffix(f"-{split}")
        runs[name] = {}
        for tid, tr in evals.read_traces(run_dir).items():
            runs[name][tid] = {
                "answer": tr.get("answer"), "failed": tr.get("failed"), "seconds": tr.get("seconds"),
                "cost": tr.get("cost_usd"),
                "turns": [{"text": t.get("text", "")[:600],
                           "calls": [{"name": c["name"], "args": c["args"]} for c in t.get("calls", [])],
                           "results": [r["content"][:CLIP] for r in t.get("results", [])]}
                          for t in tr.get("turns", [])],
            }
    return {
        "split": split, "summary": summary, "runs": runs,
        "tasks": [{"id": t.id, "title": t.title, "created": t.created_at[:10], "gold_pr": t.gold_pr,
                   "gold_release": t.gold_release, "body": t.body[:CLIP]} for t in tasks],
    }


def build(root: Path, split: str = "test", live_snapshot: str | None = None) -> Path:
    """Write the page. `live_snapshot` (a date) turns on the form that posts to /api/trace."""
    data = collect(root, split)
    out = root / "build" / "site"
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data).replace("</", "<\\/")
    live = json.dumps({"snapshot": live_snapshot}) if live_snapshot else "null"
    page = (TEMPLATE.replace("__LIVE__", live).replace("__TITLE__", html.escape("fixtrace results"))
            .replace("__DATA__", payload))
    (out / "index.html").write_text(page)
    return out / "index.html"


TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#fbfaf7;--fg:#1d1c1a;--mut:#6b6860;--line:#e2dfd6;--card:#fff;--ok:#1f7a4d;--no:#b3402e;--acc:#2f5f9e;--code:#f3f1ea}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#17171a;--fg:#e8e6e1;--mut:#9a978f;--line:#2e2e33;--card:#1f1f23;--ok:#5fc08d;--no:#e5806f;--acc:#8fb4e8;--code:#25252a}}
:root[data-theme=dark]{--bg:#17171a;--fg:#e8e6e1;--mut:#9a978f;--line:#2e2e33;--card:#1f1f23;--ok:#5fc08d;--no:#e5806f;--acc:#8fb4e8;--code:#25252a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 60px}h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 10px}
p.sub{color:var(--mut);margin:0 0 16px}table{border-collapse:collapse;width:100%;background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{padding:8px 10px;text-align:right;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}th:first-child,td:first-child{text-align:left}
th{font-size:12px;color:var(--mut);font-weight:600;text-transform:uppercase;letter-spacing:.03em}tr:last-child td{border-bottom:0}
.wrap{overflow-x:auto}.bar{display:inline-block;height:8px;background:var(--acc);border-radius:4px;vertical-align:middle;margin-right:8px}
.grid{display:grid;grid-template-columns:320px 1fr;gap:16px}@media(max-width:800px){.grid{grid-template-columns:1fr}}
.list{background:var(--card);border:1px solid var(--line);border-radius:8px;max-height:640px;overflow:auto}
.item{padding:8px 10px;border-bottom:1px solid var(--line);cursor:pointer;font-size:13px}.item:hover,.item.sel{background:var(--code)}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}.ok{background:var(--ok)}.no{background:var(--no)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:12px}
pre{background:var(--code);padding:10px;border-radius:6px;overflow:auto;font:12px/1.45 ui-monospace,Menlo,monospace;white-space:pre-wrap;word-break:break-word;margin:6px 0 0;max-height:280px}
.tag{display:inline-block;font:12px ui-monospace,Menlo,monospace;background:var(--code);padding:1px 6px;border-radius:4px}
input,textarea{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:6px 8px}
select,button{font:inherit;color:inherit;background:var(--card);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:10px}.mut{color:var(--mut)}.good{color:var(--ok)}.bad{color:var(--no)}
</style></head><body><main>
<div class="row" style="justify-content:space-between"><div><h1>fixtrace</h1>
<p class="sub">Which pull request fixed this bug report? Results on <span id="n"></span> real vLLM reports.</p></div>
<button id="theme" aria-label="Switch theme">Light / dark</button></div>
<section id="live" hidden><h2>Trace a report</h2>
<div class="card"><div class="row"><input id="lt" aria-label="Report title" placeholder="Report title" style="flex:1;min-width:240px">
<label>Filed <input id="ld" type="date"></label>
<label>Model <select id="lm"><option value="claude-haiku-5-5">Haiku 5.5</option><option value="claude-opus-5-5">Opus 5.5</option></select></label></div>
<textarea id="lb" rows="7" aria-label="Report body" placeholder="Paste the bug report body" style="width:100%"></textarea>
<div class="row" style="margin:8px 0 0"><button id="lgo">Find the fix</button><span id="ls" class="mut"></span></div></div>
<div id="lout"></div></section>
<h2>Systems</h2><div class="wrap"><table id="systems"></table></div>
<h2>Paired differences (same reports)</h2><div class="wrap"><table id="pairs"></table></div>
<h2>Step through a run</h2>
<div class="row"><label>Run <select id="run"></select></label><label>Show <select id="filter">
<option value="all">all reports</option><option value="no">wrong only</option><option value="ok">right only</option></select></label></div>
<div class="grid"><div class="list" id="list"></div><div id="detail"></div></div>
</main><script>
const D=__DATA__;const $=id=>document.getElementById(id);
const esc=s=>String(s??"").replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
const pct=x=>x==null?"–":(100*x).toFixed(1)+"%";
$("n").textContent=D.summary.n_tasks;
$("theme").onclick=()=>{const r=document.documentElement;const dark=r.dataset.theme?r.dataset.theme==="dark":matchMedia("(prefers-color-scheme:dark)").matches;r.dataset.theme=dark?"light":"dark"};
const S=D.summary.systems;
$("systems").innerHTML="<tr><th>System</th><th>Accuracy</th><th>95% CI</th><th>Turns</th><th>Tool calls</th><th>Seconds</th><th>Cost (USD)</th></tr>"+
Object.entries(S).sort((a,b)=>b[1].accuracy-a[1].accuracy).map(([k,v])=>`<tr><td>${esc(k)}</td><td><span class="bar" style="width:${Math.round(90*v.accuracy)}px"></span>${pct(v.accuracy)}</td><td>${v.accuracy_ci?pct(v.accuracy_ci[0])+" – "+pct(v.accuracy_ci[1]):"–"}</td><td>${v.mean_turns?.toFixed(1)??"–"}</td><td>${v.mean_tool_calls?.toFixed(1)??"–"}</td><td>${v.mean_seconds?v.mean_seconds.toFixed(1):"–"}</td><td>${v.cost_usd!=null?v.cost_usd.toFixed(2):"–"}</td></tr>`).join("");
$("pairs").innerHTML="<tr><th>A − B</th><th>Difference</th><th>95% CI</th><th>Only A right</th><th>Only B right</th></tr>"+
Object.entries(D.summary.paired).map(([k,v])=>`<tr><td>${esc(k)}</td><td>${(100*v.diff).toFixed(1)} pts</td><td>${(100*v.ci[0]).toFixed(1)} – ${(100*v.ci[1]).toFixed(1)}</td><td>${v.a_only}</td><td>${v.b_only}</td></tr>`).join("");
const runs=Object.keys(D.runs);$("run").innerHTML=runs.map(r=>`<option>${esc(r)}</option>`).join("");
let sel=null;const right=(r,t)=>{const a=D.runs[r][t.id];return a&&a.answer&&a.answer.pr_number===t.gold_pr};
function list(){const r=$("run").value,f=$("filter").value;const ts=D.tasks.filter(t=>D.runs[r][t.id]&&(f==="all"||(f==="ok")===right(r,t)));
$("list").innerHTML=ts.map(t=>`<div class="item${sel===t.id?" sel":""}" data-id="${t.id}"><span class="dot ${right(r,t)?"ok":"no"}"></span>${esc(t.title.slice(0,90))}</div>`).join("")||'<div class="item mut">No reports.</div>';
document.querySelectorAll(".item[data-id]").forEach(e=>e.onclick=()=>{sel=e.dataset.id;list();detail()});if(!sel&&ts[0]){sel=ts[0].id;list();detail()}}
function detail(){const r=$("run").value,t=D.tasks.find(x=>x.id===sel),a=t&&D.runs[r][t.id];if(!a){$("detail").innerHTML="";return}
const ok=right(r,t);let h=`<div class="card"><b>${esc(t.title)}</b><div class="mut">filed ${t.created} · true fix <span class="tag">#${t.gold_pr}</span> · first release ${esc(t.gold_release||"unreleased")}</div>
<div style="margin-top:6px" class="${ok?"good":"bad"}">${ok?"Right":"Wrong"}: answered ${a.answer?(a.answer.pr_number==null?"no fix":"#"+a.answer.pr_number):"nothing"}${a.answer?" ("+esc(a.answer.confidence)+" confidence)":""}${a.failed?" · "+esc(a.failed):""}</div>
${a.answer?`<div class="mut">${esc(a.answer.reason)}</div>`:""}<details><summary class="mut">Report text</summary><pre>${esc(t.body)}</pre></details></div>`;
$("detail").innerHTML=h+turnsHtml(a.turns)}
function turnsHtml(turns){return turns.map((u,i)=>`<div class="card"><div class="mut">Turn ${i+1}</div>${u.text?`<div>${esc(u.text)}</div>`:""}`+u.calls.map((c,j)=>`<div style="margin-top:6px"><span class="tag">${esc(c.name)}</span> <span class="mut">${esc(JSON.stringify(c.args))}</span><pre>${esc(u.results[j]??"")}</pre></div>`).join("")+"</div>").join("")}
$("run").onchange=()=>{sel=null;list()};$("filter").onchange=()=>{sel=null;list()};list();
const LIVE=__LIVE__;
if(LIVE){$("live").hidden=false;$("ld").value=LIVE.snapshot;$("lgo").onclick=async()=>{
const title=$("lt").value.trim(),body=$("lb").value.trim();if(!title&&!body){$("ls").textContent="Enter a title or a body.";return}
$("lgo").disabled=true;$("ls").textContent="Searching the history…";$("lout").innerHTML="";
try{const r=await fetch("api/trace",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({title,body,date:$("ld").value,model:$("lm").value})});
const j=await r.json();if(!r.ok)throw new Error(j.error||r.statusText);const a=j.answer;
$("ls").textContent=`${j.turns.length} turns · ${j.seconds}s · $${(j.cost_usd??0).toFixed(4)}`;
const head=a&&a.pr_number!=null?"Fix: #"+a.pr_number+" "+esc(j.subject||"(not a commit in the indexed history)"):a?"No fix found in the search window":"No answer ("+esc(j.failed||"turn budget reached")+")";
$("lout").innerHTML=`<div class="card"><b>${head}</b>${j.subject?`<div class="mut">first released in ${esc(j.release||"no final release yet")}</div>`:""}${a?`<div class="mut">${esc(a.confidence)} confidence: ${esc(a.reason)}</div>`:""}</div>`+turnsHtml(j.turns)}
catch(e){$("ls").textContent="Failed: "+e.message}finally{$("lgo").disabled=false}}}
</script></body></html>
"""
