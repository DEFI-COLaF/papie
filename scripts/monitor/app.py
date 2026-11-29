#!/usr/bin/env python
"""Tiny local monitor: current epoch + validation accuracy / F1 progression of every run under a Lightning CSV log dir.

    python scripts/monitor/app.py [--logs lightning_logs/latin_morph] [--port 8765]

Open http://127.0.0.1:8765 . Standard library only; reads each run's newest `version_*/metrics.csv`, refreshes every 5 s.
Shows val accuracy (all / known / unknown forms) and macro-F1 per task; dashed lines are the thesis reference scores (REF)."""
import argparse, csv, json, re, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!doctype html><meta charset=utf-8><title>runs</title>
<style>
body{font:14px system-ui,sans-serif;margin:24px;background:#fafafa;color:#222}
h1{font-size:16px;margin:0 0 16px}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:16px}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px}
.top{display:flex;justify-content:space-between;align-items:baseline}.name{font-weight:600}
.ep{font-size:22px;font-variant-numeric:tabular-nums}.tag{font-size:12px;color:#888}
.live{color:#1a7f37}.done{color:#888}svg{width:100%;height:150px;margin-top:8px}
.leg{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;margin-top:6px}.leg b{font-variant-numeric:tabular-nums}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px}
</style><h1>Validation progress <span class=tag id=ts></span>
<label class=tag style="margin-left:12px"><input type=checkbox id=all> show finished runs</label></h1><div class=grid id=g></div>
<script>
const C=['#2563eb','#d97706','#059669','#dc2626','#7c3aed','#0891b2'];
function chart(series){
  const W=400,H=150,l=34,b=18,t=6,r=6;let xs=[],ys=[];
  series.forEach(s=>{s.pts.forEach(p=>{xs.push(p[0]);ys.push(p[1])});if(s.ref!=null)ys.push(s.ref)});
  if(!xs.length)return '<div class=tag>no validation yet</div>';
  const x0=Math.min(...xs),x1=Math.max(...xs,x0+1);let y0=Math.min(...ys),y1=Math.max(...ys);
  y0=Math.floor(y0*50)/50;y1=Math.min(1,Math.ceil(y1*50)/50);if(y1<=y0)y1=y0+.02;
  const X=v=>l+(v-x0)/(x1-x0)*(W-l-r),Y=v=>t+(1-(v-y0)/(y1-y0))*(H-t-b);
  let o='<svg viewBox="0 0 '+W+' '+H+'">';
  for(let i=0;i<=3;i++){const v=y0+(y1-y0)*i/3,y=Y(v);
    o+=`<line x1=${l} x2=${W-r} y1=${y} y2=${y} stroke="#eee"/><text x=${l-4} y=${y+3} font-size=9 text-anchor=end fill="#888">${v.toFixed(3)}</text>`}
  o+=`<text x=${l} y=${H-4} font-size=9 fill="#888">epoch ${x0}</text><text x=${W-r} y=${H-4} font-size=9 text-anchor=end fill="#888">${x1}</text>`;
  series.forEach((s,i)=>{const c=C[i%C.length];
    if(s.ref!=null)o+=`<line x1=${l} x2=${W-r} y1=${Y(s.ref)} y2=${Y(s.ref)} stroke="${c}" stroke-dasharray="4 3" opacity=.7><title>thesis ${s.name}: ${s.ref}</title></line>`;
    o+=`<polyline fill=none stroke="${c}" stroke-width=1.8 points="${s.pts.map(p=>X(p[0])+','+Y(p[1])).join(' ')}"/>`;
    s.pts.forEach((p,j)=>{o+=`<circle cx=${X(p[0])} cy=${Y(p[1])} r=${j==s.pts.length-1?3.5:2.2} fill="${c}"><title>${s.name} epoch ${p[0]}: ${p[1].toFixed(4)}</title></circle>`})});
  return o+'</svg>'}
async function tick(){
  const d=await (await fetch('/api')).json();
  document.getElementById('ts').textContent=new Date().toLocaleTimeString();
  const all=document.getElementById('all').checked;localStorage.setItem('showAll',all?'1':'');
  const shown=d.filter(r=>all||r.live),hidden=d.length-shown.length;
  document.getElementById('g').innerHTML=(shown.length?'':`<div class=tag>no run in progress${hidden?` (${hidden} finished, tick "show finished runs")`:''}</div>`)+shown.map(r=>{
    const leg=r.series.map((s,i)=>`<span><i class=sw style="background:${C[i%C.length]}"></i>${s.name} <b>${s.pts.length?s.pts[s.pts.length-1][1].toFixed(4):'-'}</b>${s.ref!=null?` <span class=tag>(thesis ${s.ref.toFixed(4)})</span>`:''}</span>`).join('');
    return `<div class=card><div class=top><span class=name>${r.name}</span><span class="tag ${r.live?'live':'done'}">${r.live?'running':'idle'}</span></div>
    <div class=ep>epoch ${r.epoch===null?'-':r.epoch}</div>${chart(r.series)}<div class=leg>${leg}${r.f1?'':'<span class=tag>F1 not logged</span>'}</div></div>`}).join('')}
document.getElementById('all').checked=!!localStorage.getItem('showAll');
document.getElementById('all').onchange=tick;tick();setInterval(tick,5000);
</script>"""


# Reference scores of the final LASLA model of the thesis (these-redaction/chap3_lemmatisation.tex, table
# "Résultats du modèle final", test set): accuracy on KNOWN forms, accuracy on UNKNOWN forms. The thesis data is the
# earlier LASLA export (not the clitic-split "enhanced" TSV we train on), and its test set is not our dev set:
# a yardstick, not an exact comparison. No F1 is reported there.
REF = {"lemma": (0.9741, 0.9292), "pos": (0.9649, 0.9245), "Gend": (0.9628, 0.9149), "Numb": (0.9702, 0.9385),
       "Case": (0.9234, 0.8737), "Deg": (0.9807, 0.9396), "Mood_Tense_Voice": (0.9835, 0.9080),
       "Person": (0.9971, 0.9815)}
SUFFIX = [("_accuracy_all", " acc", None), ("_accuracy_known", " known", 0), ("_accuracy_unknown", " unknown", 1),
          ("_f1_all", " f1", None)]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_run(run_dir, tasks=None):
    versions = sorted((p for p in run_dir.glob("version_*") if (p / "metrics.csv").exists()),
                      key=lambda p: int(p.name.split("_")[1]))
    if not versions:
        return None
    f = versions[-1] / "metrics.csv"
    with open(f, newline="") as fh:
        rows = list(csv.DictReader(fh))
    epochs = [num(r.get("epoch")) for r in rows if num(r.get("epoch")) is not None]
    cols = [c for c in (rows[0] if rows else {}) if c.startswith("val_") and any(c.endswith(x[0]) for x in SUFFIX)
            and not c.startswith("val_pos_") and (not tasks or any(c.startswith(f"val_{t}_") for t in tasks))]          # pos = frozen joint head, constant
    series = []
    for c in sorted(cols, key=lambda c: (c.rsplit("_", 2)[0], [x[0] for x in SUFFIX].index(next(x[0] for x in SUFFIX if c.endswith(x[0]))))):
        suf, label, ref_i = next(x for x in SUFFIX if c.endswith(x[0]))
        task = c[4:-len(suf)]
        pts = [(int(num(r["epoch"])), num(r[c])) for r in rows if num(r.get(c)) is not None and num(r.get("epoch")) is not None]
        series.append({"name": task + label, "pts": pts, "ref": REF[task][ref_i] if ref_i is not None and task in REF else None})
    return {"name": run_dir.name.replace("latin_morph_", ""), "epoch": int(max(epochs)) if epochs else None,
            "series": series, "f1": any("f1" in c for c in cols), "live": time.time() - f.stat().st_mtime < 120}


def make_handler(logs, match, tasks):
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api"):
                runs = [r for r in (read_run(d, tasks) for d in sorted(logs.iterdir()) if d.is_dir() and re.search(match, d.name)) if r]
                body, ctype = json.dumps(runs).encode(), "application/json"
            else:
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="lightning_logs/latin_morph")
    ap.add_argument("--match", default="", help="regex on run directory names")
    ap.add_argument("--tasks", nargs="*", default=None, help="only plot these tasks (default: all except frozen pos)")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    logs = Path(a.logs)
    print(f"http://127.0.0.1:{a.port}  (runs under {logs})")
    ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(logs, a.match, a.tasks)).serve_forever()


if __name__ == "__main__":
    main()
