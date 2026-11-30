"""Smart Triage & One-Click Red/Green/GT Acceptance Workbench for v4_multi_dataset_bench (port 8767).

Pure Python stdlib HTTP server. Default view prioritizes flagged high-disagreement / anomaly / non-GT frames
so the reviewer only inspects the small subset that needs attention, while still supporting full 80-frame browsing.
"""

import argparse
import csv
import io
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

V4_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = V4_ROOT / "results" / "bench_log.sqlite"

HTML_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>v4 跨数据集智能抽查验收台 (8767)</title>
<style>
  :root { --bg:#0f131a; --card:#171d27; --border:#2a3444; --text:#eef2f7; --muted:#93a1b5;
          --green:#24d16e; --amber:#f0ad2e; --red:#f05252; --cyan:#2ad4f5; --accent:#4e8df5; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;
         background:var(--bg); color:var(--text); }
  header { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap;
           padding:10px 16px; background:#141a23; border-bottom:1px solid var(--border); position:sticky; top:0; z-index:10; }
  .title { font-weight:700; font-size:15px; display:flex; align-items:center; gap:8px; }
  .pill { font-size:12px; padding:3px 9px; border-radius:999px; background:#232c3b; color:#cfe0ff; }
  .filters { display:flex; gap:6px; flex-wrap:wrap; }
  .fbtn { background:#1d2533; color:var(--muted); border:1px solid var(--border); border-radius:6px;
          padding:5px 10px; font-size:12px; cursor:pointer; }
  .fbtn.active { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:600; }
  .actions-top { display:flex; gap:6px; }
  .tbtn { background:#1f2836; color:var(--text); border:1px solid var(--border); border-radius:6px;
          padding:5px 10px; font-size:12px; cursor:pointer; }
  .tbtn:hover { background:#2a3548; }
  main { max-width:1380px; margin:12px auto; padding:0 14px 28px; }
  .meta-bar { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px;
              background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 14px; margin-bottom:10px; }
  .meta-left { display:flex; align-items:center; gap:8px; flex-wrap:wrap; font-size:13px; }
  .badge { padding:2px 8px; border-radius:5px; font-size:12px; font-weight:600; background:#243043; color:#d8e6ff; }
  .badge.trackB { background:#2b2244; color:#d7c2ff; }
  .badge.flag { background:#452424; color:#ffaaaa; }
  .badge.good { background:#163826; color:#7ff5b0; }
  .badge.gt { background:#143642; color:#8be9fd; }
  .viewer { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px; text-align:center; }
  .view-tabs { display:flex; justify-content:center; gap:8px; margin-bottom:8px; }
  .vtab { background:#1f2736; color:var(--muted); border:1px solid var(--border); border-radius:6px;
          padding:4px 12px; font-size:12px; cursor:pointer; }
  .vtab.active { background:#2c3a52; color:#fff; border-color:var(--accent); }
  .img-wrap img { max-width:100%; max-height:60vh; border-radius:6px; display:block; margin:0 auto; }
  .info-row { display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:10px; text-align:left; font-size:12.5px; }
  .info-box { background:#121720; border:1px solid var(--border); border-radius:8px; padding:8px 11px; color:#cbd5e1; line-height:1.5; }
  .controls { display:flex; align-items:center; justify-content:center; gap:12px; margin-top:12px; flex-wrap:wrap; }
  .cbtn { border:none; border-radius:9px; padding:11px 22px; font-size:15px; font-weight:700; cursor:pointer; min-width:170px;
          display:flex; align-items:center; justify-content:center; gap:8px; transition:transform .08s, opacity .15s; }
  .cbtn:active { transform:scale(0.97); }
  .cbtn.accept { background:var(--green); color:#072414; }
  .cbtn.partial { background:var(--amber); color:#2b1c03; }
  .cbtn.reject { background:var(--red); color:#fff; }
  .cbtn.selected { outline:3px solid #fff; }
  .nav-row { display:flex; align-items:center; justify-content:center; gap:10px; margin-top:10px; }
  .note-inp { background:#121720; color:var(--text); border:1px solid var(--border); border-radius:6px;
              padding:6px 10px; font-size:13px; width:340px; }
  .modal-bg { display:none; position:fixed; inset:0; background:rgba(0,0,0,.72); z-index:50; align-items:center; justify-content:center; }
  .modal { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px 20px; width:min(760px, 94vw); max-height:86vh; overflow:auto; }
  table { width:100%; border-collapse:collapse; font-size:12.5px; margin-top:8px; }
  th, td { border-bottom:1px solid var(--border); padding:6px 8px; text-align:left; }
  th { color:var(--muted); }
  .empty { padding:60px 20px; text-align:center; color:var(--muted); font-size:15px; }
</style>
</head>
<body>
<header>
  <div class="title">
    <span>v4 跨 4 数据集智能抽查验收台</span>
    <span class="pill" id="progPill">加载中...</span>
  </div>
  <div class="filters" id="filterBar">
    <button class="fbtn active" data-f="triage">优先抽查</button>
    <button class="fbtn" data-f="all">全部 (80)</button>
    <button class="fbtn" data-f="pending">未验收</button>
    <button class="fbtn" data-f="track_A">赛道A精修</button>
    <button class="fbtn" data-f="track_B">赛道B零框</button>
    <button class="fbtn" data-f="ds:usc_expanded">USC扩帧</button>
    <button class="fbtn" data-f="ds:dut_anti_uav">DUT-UAV</button>
    <button class="fbtn" data-f="ds:visdrone_det">VisDrone</button>
    <button class="fbtn" data-f="ds:coco_val2017">COCO</button>
    <button class="fbtn" data-f="ds:bdd100k">BDD100K</button>
  </div>
  <div class="actions-top">
    <button class="tbtn" onclick="openStats()">GT客观指标面板</button>
    <button class="tbtn" onclick="window.open('/api/export_accepted_json')">导出JSON</button>
    <button class="tbtn" onclick="window.open('/api/export_csv')">导出CSV</button>
  </div>
</header>
<main>
  <div class="meta-bar" id="metaBar"></div>
  <div class="viewer" id="viewerArea">
    <div class="view-tabs">
      <button class="vtab active" data-v="compare" onclick="setView('compare')">三联对比 (无框 | 红原框 | 绿AI框 + 青GT)</button>
      <button class="vtab" data-v="overlay" onclick="setView('overlay')">红绿青同图叠加</button>
      <button class="vtab" data-v="context" onclick="setView('context')">全图定位</button>
    </div>
    <div class="img-wrap"><img id="mainImg" src="" alt="preview"></div>
    <div class="info-row" id="infoRow"></div>
    <div class="controls">
      <button class="cbtn accept" id="btnAccept" onclick="submitVerdict('采纳')">✓ 采纳绿框 [1 / Space]</button>
      <button class="cbtn partial" id="btnPartial" onclick="submitVerdict('需微调')">~ 需微调 [2]</button>
      <button class="cbtn reject" id="btnReject" onclick="submitVerdict('不采纳')">✗ 不采纳 [3]</button>
    </div>
    <div class="nav-row">
      <button class="tbtn" onclick="move(-1)">← 上一张 [A/←]</button>
      <span id="idxLabel" style="font-size:13px;color:var(--muted)">0 / 0</span>
      <button class="tbtn" onclick="move(1)">下一张 [D/→] →</button>
      <input class="note-inp" id="noteInp" placeholder="可选备注（回车或按键直接保存）">
    </div>
  </div>
</main>
<div class="modal-bg" id="statsModal" onclick="if(event.target===this)this.style.display='none'">
  <div class="modal" id="statsBody"></div>
</div>
<script>
let cases = [], idx = 0, curFilter = 'triage', curView = 'compare';

async function loadCases() {
  const res = await fetch('/api/cases?filter=' + encodeURIComponent(curFilter));
  const data = await res.json();
  cases = data.cases || [];
  if (idx >= cases.length) idx = Math.max(0, cases.length - 1);
  render();
  refreshPill();
}

async function refreshPill() {
  const s = await (await fetch('/api/stats')).json();
  document.getElementById('progPill').textContent =
    `抽查队列 ${s.triage_reviewed}/${s.triage_total} | 总计 ${s.reviewed}/${s.total} | 45 GT均值IoU: ${s.gt_trackA_before}→${s.gt_trackA_after} (${s.gt_trackA_delta})`;
}

function setView(v) {
  curView = v;
  document.querySelectorAll('.vtab').forEach(b => b.classList.toggle('active', b.dataset.v === v));
  render();
}

function render() {
  const meta = document.getElementById('metaBar');
  const viewer = document.getElementById('viewerArea');
  if (!cases.length) {
    meta.innerHTML = '<div class="meta-left">当前筛选条件下没有样本</div>';
    viewer.style.display = 'none';
    return;
  }
  viewer.style.display = 'block';
  const c = cases[idx];
  const gtBadge = c.iou_after !== null
    ? `<span class="badge gt">GT IoU: ${c.iou_before !== null ? c.iou_before.toFixed(3)+' → ' : ''}${c.iou_after.toFixed(3)}${c.delta_iou !== null ? ' ('+(c.delta_iou>=0?'+':'')+c.delta_iou.toFixed(3)+')' : ''}</span>`
    : `<span class="badge">无合成GT · 改框IoU=${c.iou_with_orig !== null ? c.iou_with_orig.toFixed(3) : '-'}</span>`;
  const flagBadge = c.needs_human_review ? `<span class="badge flag">⚠ ${c.triage_reason}</span>` : `<span class="badge good">✓ 自动达标</span>`;
  meta.innerHTML = `
    <div class="meta-left">
      <span class="badge ${c.track==='track_B'?'trackB':''}">${c.track==='track_B'?'赛道B·零框':'赛道A·精修'}</span>
      <span class="badge">${c.dataset}</span>
      <span class="badge">目标: ${c.target_class}</span>
      <span class="badge">${c.defect_type} · ${c.size_bucket}</span>
      ${gtBadge}
      ${flagBadge}
    </div>
    <div style="font-size:12px;color:var(--muted)">${c.frame_id} · ${c.img_width}×${c.img_height} · ${c.scene_meta}</div>
  `;
  const path = curView === 'compare' ? c.compare_path : (curView === 'overlay' ? c.overlay_path : c.context_path);
  document.getElementById('mainImg').src = path ? '/img/' + path + '?t=' + Date.now() : '';
  document.getElementById('infoRow').innerHTML = `
    <div class="info-box">
      <b>几何与护栏：</b> 原框→终框 ΔL=${c.delta_l ?? '-'} / ΔT=${c.delta_t ?? '-'} / ΔR=${c.delta_r ?? '-'} / ΔB=${c.delta_b ?? '-'} px
      | 面积比=${c.area_ratio ?? '-'} | 护栏=${c.guardrail_note || '-'}
      ${c.track==='track_B' ? `<br><b>零框 Stage 1：</b> ${c.zb_found ? '命中' : '拒答'} (S1 IoU=${c.zb_stage1_iou ?? '-'}) · ${c.zb_stage1_desc || ''}` : ''}
    </div>
    <div class="info-box">
      <b>R1 (${c.r1_action || '-'}):</b> ${c.r1_reason || '-'}<br>
      <b>R2 (${c.r2_action || '-'}):</b> ${c.r2_reason || '-'}
    </div>
  `;
  document.getElementById('noteInp').value = c.human_note || '';
  document.getElementById('idxLabel').textContent = `${idx + 1} / ${cases.length}`;
  document.getElementById('btnAccept').classList.toggle('selected', c.human_accept === '采纳');
  document.getElementById('btnPartial').classList.toggle('selected', c.human_accept === '需微调');
  document.getElementById('btnReject').classList.toggle('selected', c.human_accept === '不采纳');
}

async function submitVerdict(verdict) {
  if (!cases.length) return;
  const c = cases[idx];
  const note = document.getElementById('noteInp').value.trim();
  await fetch('/api/accept', {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({case_id: c.case_id, human_accept: verdict, human_note: note})
  });
  c.human_accept = verdict;
  c.human_note = note;
  refreshPill();
  if (idx < cases.length - 1) { idx++; render(); }
  else { render(); }
}

function move(d) {
  if (!cases.length) return;
  idx = (idx + d + cases.length) % cases.length;
  render();
}

async function openStats() {
  const s = await (await fetch('/api/stats')).json();
  let rows = '';
  for (const [ds, st] of Object.entries(s.by_dataset || {})) {
    rows += `<tr><td>${ds}</td><td>${st.n}</td><td>${st.mean_before ?? '-'}</td><td><b>${st.mean_after ?? '-'}</b></td><td>${st.mean_delta ?? '-'}</td><td>${st.iou75 ?? '-'}</td><td>${st.reviewed}/${st.n}</td></tr>`;
  }
  document.getElementById('statsBody').innerHTML = `
    <h3 style="margin:0 0 8px">v4 跨数据集客观 GT 指标与人工抽查汇总</h3>
    <p style="font-size:13px;color:var(--muted);margin:0 0 10px">
      Track A (45 GT帧): IoU <b>${s.gt_trackA_before} → ${s.gt_trackA_after}</b> (Δ=${s.gt_trackA_delta}) |
      Track B 零框 (20帧): 命中 <b>${s.trackB_found}/${s.trackB_total}</b>, GT 15帧均值 IoU <b>${s.gt_trackB_after}</b><br>
      人工已验: ${s.reviewed}/${s.total}（采纳 ${s.accept} · 需微调 ${s.partial} · 不采纳 ${s.reject}）
    </p>
    <table>
      <tr><th>数据集 (Track A)</th><th>帧数</th><th>修前IoU</th><th>修后IoU</th><th>ΔIoU</th><th>IoU≥0.75</th><th>人工已验</th></tr>
      ${rows}
    </table>
    <div style="text-align:right;margin-top:12px"><button class="tbtn" onclick="document.getElementById('statsModal').style.display='none'">关闭</button></div>
  `;
  document.getElementById('statsModal').style.display = 'flex';
}

document.querySelectorAll('.fbtn').forEach(b => b.onclick = () => {
  curFilter = b.dataset.f;
  idx = 0;
  document.querySelectorAll('.fbtn').forEach(x => x.classList.toggle('active', x === b));
  loadCases();
});

document.addEventListener('keydown', e => {
  if (document.activeElement.tagName === 'INPUT') {
    if (e.key === 'Enter') document.activeElement.blur();
    return;
  }
  if (e.key === '1' || e.key === ' ') { e.preventDefault(); submitVerdict('采纳'); }
  else if (e.key === '2') submitVerdict('需微调');
  else if (e.key === '3') submitVerdict('不采纳');
  else if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') move(1);
  else if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') move(-1);
});

loadCases();
</script>
</body>
</html>
"""


@contextmanager
def open_db(db_path: Path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def compute_stats(db_path: Path) -> dict:
    with open_db(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM cases ORDER BY track, dataset, case_id").fetchall()]

    total = len(rows)
    reviewed = sum(1 for r in rows if (r["human_accept"] or "").strip())
    triage_rows = [r for r in rows if r["needs_human_review"]]
    triage_rev = sum(1 for r in triage_rows if (r["human_accept"] or "").strip())

    a_gt = [r for r in rows if r["track"] == "track_A" and r["iou_before"] is not None and r["iou_after"] is not None]
    a_def = [r for r in a_gt if r["defect_type"] != "clean_gt"]
    b_rows = [r for r in rows if r["track"] == "track_B"]
    b_gt = [r for r in b_rows if r["gt_bbox_json"] and r["iou_after"] is not None]

    def avg(vals):
        return round(sum(vals) / len(vals), 4) if vals else None

    mb = avg([r["iou_before"] for r in a_gt])
    ma = avg([r["iou_after"] for r in a_gt])
    md = round(ma - mb, 4) if (mb is not None and ma is not None) else None

    by_dataset = {}
    for ds in sorted({r["dataset"] for r in rows if r["track"] == "track_A"}):
        sub = [r for r in rows if r["track"] == "track_A" and r["dataset"] == ds]
        sub_gt = [r for r in sub if r["iou_before"] is not None and r["iou_after"] is not None]
        sb = avg([r["iou_before"] for r in sub_gt])
        sa = avg([r["iou_after"] for r in sub_gt])
        sd = f"{sa - sb:+.4f}" if (sb is not None and sa is not None) else None
        i75 = f"{sum(1 for r in sub_gt if r['iou_after'] >= 0.75)}/{len(sub_gt)}" if sub_gt else None
        by_dataset[ds] = {
            "n": len(sub),
            "mean_before": sb,
            "mean_after": sa,
            "mean_delta": sd,
            "iou75": i75,
            "reviewed": sum(1 for r in sub if (r["human_accept"] or "").strip()),
        }

    return {
        "total": total,
        "reviewed": reviewed,
        "pending": total - reviewed,
        "triage_total": len(triage_rows),
        "triage_reviewed": triage_rev,
        "accept": sum(1 for r in rows if r["human_accept"] == "采纳"),
        "partial": sum(1 for r in rows if r["human_accept"] == "需微调"),
        "reject": sum(1 for r in rows if r["human_accept"] == "不采纳"),
        "gt_trackA_count": len(a_gt),
        "gt_trackA_defective_count": len(a_def),
        "gt_trackA_before": mb,
        "gt_trackA_after": ma,
        "gt_trackA_delta": f"{md:+.4f}" if md is not None else "-",
        "trackB_total": len(b_rows),
        "trackB_found": sum(1 for r in b_rows if r["zb_found"] == 1),
        "gt_trackB_after": avg([r["iou_after"] for r in b_gt]),
        "by_dataset": by_dataset,
    }


def make_handler(db_path: Path, root_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[v4-workbench] {self.address_string()} - {fmt % args}", flush=True)

        def send_json(self, obj, status=HTTPStatus.OK):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)

            if path == "/":
                raw = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/cases":
                flt = qs.get("filter", ["triage"])[0]
                with open_db(db_path) as conn:
                    rows = [dict(r) for r in conn.execute("SELECT * FROM cases ORDER BY needs_human_review DESC, track, dataset, case_id").fetchall()]
                if flt == "triage":
                    rows = [r for r in rows if r["needs_human_review"]]
                elif flt == "pending":
                    rows = [r for r in rows if not (r["human_accept"] or "").strip()]
                elif flt in ("track_A", "track_B"):
                    rows = [r for r in rows if r["track"] == flt]
                elif flt.startswith("ds:"):
                    ds = flt.split(":", 1)[1]
                    rows = [r for r in rows if r["dataset"] == ds]
                self.send_json({"cases": rows})
                return

            if path == "/api/stats":
                self.send_json(compute_stats(db_path))
                return

            if path == "/api/export_accepted_json":
                with open_db(db_path) as conn:
                    rows = [dict(r) for r in conn.execute("SELECT * FROM cases ORDER BY track, dataset, case_id").fetchall()]
                exported = []
                for r in rows:
                    if r["human_accept"] == "采纳" and r["final_bbox_json"]:
                        exported.append({
                            "case_id": r["case_id"],
                            "track": r["track"],
                            "dataset": r["dataset"],
                            "frame_id": r["frame_id"],
                            "target_class": r["target_class"],
                            "final_bbox_xyxy": json.loads(r["final_bbox_json"]),
                            "iou_after_gt": r["iou_after"],
                        })
                out_p = db_path.parent / "accepted_boxes.json"
                out_p.write_text(json.dumps({"count": len(exported), "boxes": exported}, ensure_ascii=False, indent=2), encoding="utf-8")
                raw = out_p.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="accepted_boxes.json"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/export_csv":
                with open_db(db_path) as conn:
                    rows = [dict(r) for r in conn.execute("SELECT * FROM cases ORDER BY track, dataset, case_id").fetchall()]
                cols = [
                    "case_id", "track", "dataset", "frame_id", "target_class", "defect_type", "size_bucket",
                    "iou_before", "r1_iou_gt", "iou_after", "delta_iou", "center_err_before", "center_err_after",
                    "zb_found", "zb_stage1_iou", "r1_action", "r2_action", "guardrail_note",
                    "needs_human_review", "triage_reason", "human_accept", "human_note",
                ]
                buf = io.StringIO()
                w = csv.DictWriter(buf, fieldnames=cols)
                w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in cols})
                csv_bytes = buf.getvalue().encode("utf-8-sig")
                (db_path.parent / "accept_summary.csv").write_bytes(csv_bytes)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="accept_summary.csv"')
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.end_headers()
                self.wfile.write(csv_bytes)
                return

            if path.startswith("/img/"):
                rel = unquote(path[5:]).lstrip("/")
                target = (root_dir / rel).resolve()
                try:
                    target.relative_to(root_dir.resolve())
                except ValueError:
                    self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
                    return
                if not target.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                    return
                raw = target.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self):
            if urlparse(self.path).path != "/api/accept":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            cid = str(body.get("case_id", "")).strip()
            verdict = str(body.get("human_accept", "")).strip()
            note = str(body.get("human_note", "")).strip()
            if verdict not in ("采纳", "需微调", "不采纳", ""):
                self.send_json({"error": "invalid verdict"}, status=HTTPStatus.BAD_REQUEST)
                return
            now = datetime.now(timezone.utc).isoformat()
            with open_db(db_path) as conn:
                conn.execute(
                    "UPDATE cases SET human_accept = ?, human_note = ?, updated_at = ? WHERE case_id = ?",
                    (verdict, note, now, cid),
                )
                conn.commit()
            self.send_json({"ok": True, "case_id": cid, "human_accept": verdict})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Run v4 smart triage & acceptance workbench.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), make_handler(args.db, V4_ROOT))
    print(f"v4 Smart Triage Workbench running at http://{args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
    print(f"SQLite DB: {args.db}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
