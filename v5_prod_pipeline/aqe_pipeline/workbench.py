"""Triage review workbench for a v5 run (stdlib HTTP, default http://127.0.0.1:8768).

Shows the GT-free review queue first, so a reviewer only opens the boxes that triggered a triage
signal (plus random audit samples). Keys: 1/Space accept, 2 needs-fix, 3 reject, arrows navigate.
Verdicts go to run.sqlite only; ``Export`` writes X-AnyLabeling JSON into <workdir>/export.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import store
from .exporter import export_run
from .report import compute_stats
from .triage import REASON_TEXT

VERDICTS = ("采纳", "需微调", "不采纳", "")

HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>v5 分流验收台</title>
<style>
:root{--bg:#0f131a;--card:#171d27;--bd:#2a3444;--tx:#eef2f7;--mu:#93a1b5;--g:#24d16e;--a:#f0ad2e;--r:#f05252;--ac:#4e8df5}
*{box-sizing:border-box}body{margin:0;font-family:"Segoe UI","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--tx)}
header{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap;padding:10px 16px;background:#141a23;border-bottom:1px solid var(--bd);position:sticky;top:0}
.pill{font-size:12px;padding:3px 9px;border-radius:999px;background:#232c3b;color:#cfe0ff}
.fb,.tb{background:#1d2533;color:var(--mu);border:1px solid var(--bd);border-radius:6px;padding:5px 10px;font-size:12px;cursor:pointer}
.fb.on{background:var(--ac);color:#fff;border-color:var(--ac)}
main{max-width:1380px;margin:12px auto;padding:0 14px 28px}
.meta{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px 14px;margin-bottom:10px;font-size:13px;display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.bd{padding:2px 8px;border-radius:5px;font-size:12px;font-weight:600;background:#243043;color:#d8e6ff}
.bd.flag{background:#452424;color:#ffaaaa}.bd.ok{background:#163826;color:#7ff5b0}.bd.zb{background:#2b2244;color:#d7c2ff}
.viewer{background:var(--card);border:1px solid var(--bd);border-radius:10px;padding:10px;text-align:center}
.vt{background:#1f2736;color:var(--mu);border:1px solid var(--bd);border-radius:6px;padding:4px 12px;font-size:12px;cursor:pointer}
.vt.on{background:#2c3a52;color:#fff;border-color:var(--ac)}
img{max-width:100%;max-height:60vh;border-radius:6px;display:block;margin:8px auto}
.info{display:grid;grid-template-columns:1fr 1fr;gap:10px;text-align:left;font-size:12.5px}
.ib{background:#121720;border:1px solid var(--bd);border-radius:8px;padding:8px 11px;color:#cbd5e1;line-height:1.55}
.ctl{display:flex;gap:12px;justify-content:center;margin-top:12px;flex-wrap:wrap}
.cb{border:none;border-radius:9px;padding:11px 22px;font-size:15px;font-weight:700;cursor:pointer;min-width:160px}
.cb.acc{background:var(--g);color:#072414}.cb.fix{background:var(--a);color:#2b1c03}.cb.rej{background:var(--r);color:#fff}.cb.sel{outline:3px solid #fff}
.nav{display:flex;gap:10px;justify-content:center;align-items:center;margin-top:10px}
input{background:#121720;color:var(--tx);border:1px solid var(--bd);border-radius:6px;padding:6px 10px;font-size:13px;width:340px}
.empty{padding:60px;text-align:center;color:var(--mu)}
</style></head><body>
<header><div><b>v5 端到端流水线 · 分流验收台</b> <span class="pill" id="pill">加载中…</span></div>
<div id="fbar"><button class="fb on" data-f="review">待人工队列</button><button class="fb" data-f="pending">未验收</button>
<button class="fb" data-f="auto">自动通过</button><button class="fb" data-f="all">全部</button></div>
<div><button class="tb" onclick="doExport()">导出 X-AnyLabeling JSON</button></div></header>
<main><div class="meta" id="meta"></div>
<div class="viewer" id="viewer"><div><button class="vt on" data-v="compare" onclick="setV('compare')">对比（无框 | 红=原框/粗框 | 绿=AI）</button>
<button class="vt" data-v="context" onclick="setV('context')">全图定位</button></div>
<img id="img" src="" alt="">
<div class="info" id="info"></div>
<div class="ctl"><button class="cb acc" id="bA" onclick="verdict('采纳')">✓ 采纳 [1/Space]</button>
<button class="cb fix" id="bF" onclick="verdict('需微调')">~ 需微调 [2]</button>
<button class="cb rej" id="bR" onclick="verdict('不采纳')">✗ 不采纳（保留原框）[3]</button></div>
<div class="nav"><button class="tb" onclick="mv(-1)">← 上一个</button><span id="idx" style="color:var(--mu);font-size:13px"></span>
<button class="tb" onclick="mv(1)">下一个 →</button><input id="note" placeholder="可选备注"></div></div></main>
<script>
let items=[],i=0,flt='review',view='compare';
async function load(){const r=await fetch('/api/items?filter='+flt);items=(await r.json()).items||[];if(i>=items.length)i=Math.max(0,items.length-1);render();pill();}
async function pill(){const s=await (await fetch('/api/stats')).json();
document.getElementById('pill').textContent=`框 ${s.boxes_total} · VLM完成 ${s.vlm_boxes_final} · 自动通过 ${s.vlm_auto_accepted} · 待人工 ${s.needs_review} · 已验收 ${s.human_reviewed}`;}
function setV(v){view=v;document.querySelectorAll('.vt').forEach(b=>b.classList.toggle('on',b.dataset.v===v));render();}
function fmt(b){return b?'['+b.map(v=>Math.round(v*10)/10).join(', ')+']':'-';}
function render(){const m=document.getElementById('meta'),vw=document.getElementById('viewer');
if(!items.length){m.innerHTML='<span>当前筛选下没有框</span>';vw.style.display='none';return;}vw.style.display='block';
const c=items[i];const flag=c.needs_review?`<span class="bd flag">⚠ ${c.reason_text.join('；')}</span>`:`<span class="bd ok">✓ ${c.status}</span>`;
m.innerHTML=`<span class="bd ${c.mode==='zero_box'?'zb':''}">${c.mode==='zero_box'?'零框':'粗框精修'}</span><span class="bd">${c.label}</span>${flag}
<span style="color:var(--mu)">${c.image} · ${c.box_id}</span>`;
let p=view==='compare'?c.compare_path:c.context_path;if(!c.final_bbox&&view==='compare')p=c.context_path;
document.getElementById('img').src=p?'/files/'+p+'?t='+Date.now():'';
document.getElementById('info').innerHTML=`<div class="ib"><b>几何：</b>参考框 ${fmt(c.ref_bbox)} → 终框 ${fmt(c.final_bbox)}<br>
与参考框 IoU=${c.iou_with_ref??'-'} · 面积比=${c.area_ratio??'-'} · 中心位移=${c.center_shift_px??'-'}px<br>
<b>L1：</b>${(c.l1_flags||[]).join(', ')||'-'} · <b>护栏：</b>${c.guardrail_note||'-'}</div>
<div class="ib">${c.mode==='zero_box'?`<b>S1：</b>${c.s1_found?'命中':'未找到'}（${c.s1_confidence||'-'}）${c.s1_desc||''}<br>`:''}
<b>R1 ${c.r1_action||'-'}（${c.r1_confidence||'-'}）：</b>${c.r1_reason||'-'}<br><b>R2 ${c.r2_action||'-'}（${c.r2_confidence||'-'}）：</b>${c.r2_reason||'-'}</div>`;
document.getElementById('note').value=c.human_note||'';document.getElementById('idx').textContent=`${i+1} / ${items.length}`;
[['bA','采纳'],['bF','需微调'],['bR','不采纳']].forEach(([id,v])=>document.getElementById(id).classList.toggle('sel',c.human_verdict===v));}
async function verdict(v){if(!items.length)return;const c=items[i];const note=document.getElementById('note').value.trim();
await fetch('/api/verdict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({box_id:c.box_id,verdict:v,note})});
c.human_verdict=v;c.human_note=note;pill();if(i<items.length-1)i++;render();}
function mv(d){if(!items.length)return;i=(i+d+items.length)%items.length;render();}
async function doExport(){const r=await (await fetch('/api/export',{method:'POST'})).json();alert(r.error?('导出失败：'+r.error):`已导出 ${r.json_files} 个 JSON 到 ${r.export_dir}\n待处理清单：${r.review_queue_csv}`);}
document.querySelectorAll('.fb').forEach(b=>b.onclick=()=>{flt=b.dataset.f;i=0;document.querySelectorAll('.fb').forEach(x=>x.classList.toggle('on',x===b));load();});
document.addEventListener('keydown',e=>{if(document.activeElement.tagName==='INPUT'){if(e.key==='Enter')document.activeElement.blur();return;}
if(e.key==='1'||e.key===' '){e.preventDefault();verdict('采纳');}else if(e.key==='2')verdict('需微调');else if(e.key==='3')verdict('不采纳');
else if(e.key==='ArrowRight')mv(1);else if(e.key==='ArrowLeft')mv(-1);});
load();
</script></body></html>"""


@contextmanager
def _db(db_path: Path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def list_items(db_path: Path, flt: str) -> list[dict]:
    with _db(db_path) as conn:
        rows = conn.execute(
            "SELECT b.*, i.rel_path AS image FROM boxes b JOIN images i ON i.image_id = b.image_id"
            " WHERE b.state = 'final' AND b.route != 'protected'"
            " ORDER BY b.needs_review DESC, i.rel_path, b.box_id").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        if flt == "review" and not d["needs_review"]:
            continue
        if flt == "pending" and d["human_verdict"]:
            continue
        if flt == "auto" and d["status"] != "auto_accepted":
            continue
        reasons = store.jl(d["review_reasons_json"], [])
        d.update(
            reasons=reasons, reason_text=[REASON_TEXT.get(x, x) for x in reasons],
            l1_flags=store.jl(d["l1_flags_json"], []), final_bbox=store.jl(d["final_bbox_json"]),
            ref_bbox=store.jl(d["work_bbox_json"]) if d["mode"] == "refine" else store.jl(d["s1_bbox_json"]),
        )
        out.append(d)
    return out


def make_handler(db_path: Path, workdir: Path):
    root = workdir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _json(self, obj, status=HTTPStatus.OK):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif u.path == "/api/items":
                self._json({"items": list_items(db_path, parse_qs(u.query).get("filter", ["review"])[0])})
            elif u.path == "/api/stats":
                with _db(db_path) as conn:
                    self._json(compute_stats(conn))
            elif u.path.startswith("/files/"):
                target = (root / unquote(u.path[len("/files/"):]).lstrip("/")).resolve()
                if root not in target.parents or not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/api/verdict":
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8") or "{}")
                v = str(body.get("verdict", "")).strip()
                if v not in VERDICTS:
                    self._json({"error": "invalid verdict"}, HTTPStatus.BAD_REQUEST)
                    return
                with _db(db_path) as conn:
                    cur = conn.execute("UPDATE boxes SET human_verdict = ?, human_note = ?, updated_at = ? WHERE box_id = ?",
                                       (v, str(body.get("note", "")).strip(), store.now_iso(), str(body.get("box_id", ""))))
                    conn.commit()
                self._json({"ok": cur.rowcount == 1})
            elif u.path == "/api/export":
                try:
                    with _db(db_path) as conn:
                        self._json(export_run(conn, workdir, workdir / "export"))
                except ValueError as exc:
                    self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def serve(workdir: Path, host: str = "127.0.0.1", port: int = 8768):
    db_path = workdir / "run.sqlite"
    if not db_path.is_file():
        raise FileNotFoundError(f"no run database at {db_path}")
    srv = ThreadingHTTPServer((host, port), make_handler(db_path, workdir))
    print(f"v5 review workbench: http://{host}:{port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
