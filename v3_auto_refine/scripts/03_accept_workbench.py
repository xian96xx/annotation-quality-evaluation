"""Minimalist one-click Red-vs-Green box acceptance workbench for v3_auto_refine.

Default URL: http://127.0.0.1:8766 (does not conflict with v2 workbench on 8765).
Pure Python standard library (http.server + sqlite3) with proper connection closing.
"""

import argparse
from contextlib import contextmanager
import csv
import io
import json
import sqlite3
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

V3_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = V3_ROOT / "results" / "accept_log.sqlite"
EXPORT_JSON = V3_ROOT / "results" / "accepted_boxes.json"
EXPORT_CSV = V3_ROOT / "results" / "accept_summary.csv"
DATASET_DIR = V3_ROOT / "dataset"

CSV_FIELDS = [
    "case_id",
    "track",
    "frame_id",
    "bucket",
    "orig_bbox_json",
    "final_bbox_json",
    "zb_found",
    "zb_stage1_iou",
    "r1_action",
    "r2_action",
    "delta_l",
    "delta_t",
    "delta_r",
    "delta_b",
    "area_ratio",
    "iou_with_orig",
    "center_shift_px",
    "guardrail_note",
    "human_accept",
    "human_note",
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>v3 自动精修框 · 红绿一键验收台</title>
<style>
  :root {
    --bg: #0b1120; --panel: #162032; --panel-2: #0f172a; --border: #2b3a55;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --green: #22c55e; --red: #ef4444; --amber: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { display: flex; align-items: center; gap: 8px; padding: 10px 14px; background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0 6px 0 0; font-weight: 600; color: #f8fafc; }
  .pill-group { display: flex; gap: 5px; flex-wrap: wrap; }
  button { background: #26354d; color: var(--text); border: 1px solid #3c4f70; border-radius: 6px; padding: 5px 10px; font-size: 12px; cursor: pointer; }
  button:hover { background: #334866; }
  button.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
  .spacer { flex: 1; }
  .meta-bar { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, input[type="text"] { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 9px; font-size: 13px; }
  main { flex: 1; display: grid; grid-template-columns: 1.55fr 1fr; gap: 12px; padding: 12px; min-height: 0; }
  .left-pane, .right-pane { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; display: flex; flex-direction: column; min-height: 0; }
  .pane-head { display: flex; align-items: center; justify-content: space-between; padding: 8px 12px; border-bottom: 1px solid var(--border); font-size: 13px; gap: 8px; }
  .img-stage { flex: 1; padding: 10px; overflow: auto; display: flex; flex-direction: column; gap: 10px; }
  .img-card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; padding: 8px; }
  .img-card .cap { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; margin-bottom: 6px; }
  .img-card img { width: 100%; height: auto; border-radius: 4px; cursor: zoom-in; display: block; background: #000; }
  .ctx-wrap { max-width: 520px; }
  .right-body { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 10px; }
  .card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; }
  .card h2 { font-size: 13px; margin: 0 0 8px; color: #cbd5e1; display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .b-ok { background: rgba(34,197,94,.2); color: #86efac; border: 1px solid rgba(34,197,94,.45); }
  .b-warn { background: rgba(245,158,11,.2); color: #fde68a; border: 1px solid rgba(245,158,11,.45); }
  .b-bad { background: rgba(239,68,68,.2); color: #fca5a5; border: 1px solid rgba(239,68,68,.45); }
  .b-idle { background: rgba(148,163,184,.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,.3); }
  .dec-stack { display: flex; flex-direction: column; gap: 8px; margin: 8px 0 10px; }
  .dec-btn { display: flex; align-items: center; justify-content: space-between; padding: 12px 14px; border-radius: 8px; font-size: 13px; font-weight: 600; border: 1px solid var(--border); transition: transform .05s, background .15s; }
  .dec-btn:hover { transform: translateY(-1px); }
  .dec-btn .kbd { font-size: 11px; padding: 2px 7px; border-radius: 4px; background: rgba(15,23,42,.8); color: var(--muted); border: 1px solid var(--border); }
  .d-accept { background: rgba(20,83,45,.32); border-color: rgba(34,197,94,.6); color: #86efac; }
  .d-accept:hover { background: rgba(20,83,45,.52); }
  .d-partial { background: rgba(120,53,15,.30); border-color: rgba(245,158,11,.55); color: #fde68a; }
  .d-partial:hover { background: rgba(120,53,15,.48); }
  .d-reject { background: rgba(127,29,29,.28); border-color: rgba(239,68,68,.55); color: #fecaca; }
  .d-reject:hover { background: rgba(127,29,29,.48); }
  .dec-active { box-shadow: 0 0 0 2px var(--accent) inset; }
  .note-row { display: flex; gap: 6px; }
  .note-row input { flex: 1; }
  .kv-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; font-size: 12px; }
  .kv-item { background: #142038; border: 1px solid var(--border); border-radius: 5px; padding: 6px 8px; }
  .kv-item span { display: block; font-size: 11px; color: var(--muted); }
  .kv-item b { font-size: 13px; color: #f8fafc; }
  .log-box { font-size: 12px; line-height: 1.45; color: #cbd5e1; background: #111c33; padding: 8px; border-radius: 5px; border: 1px solid var(--border); margin-top: 6px; }
  .toast { font-size: 12px; color: #86efac; min-height: 18px; margin-top: 6px; }
  .modal { position: fixed; inset: 0; background: rgba(2,6,23,.88); display: none; align-items: center; justify-content: center; z-index: 50; padding: 20px; }
  .modal.open { display: flex; }
  .modal img { max-width: 96vw; max-height: 92vh; object-fit: contain; border-radius: 6px; cursor: zoom-out; }
  .stats-box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; max-width: 720px; width: 100%; max-height: 85vh; overflow: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); }
</style>
</head>
<body>
<header>
  <h1>v3 红绿框一键验收台</h1>
  <div class="pill-group" id="filterBar">
    <button data-filter="all" class="active">全部 (20)</button>
    <button data-filter="unreviewed">仅未验收</button>
    <button data-filter="track_A">赛道 A · 已有框精修</button>
    <button data-filter="track_B">赛道 B · 零框起手</button>
  </div>
  <div class="spacer"></div>
  <div class="meta-bar">
    <span id="progressText">加载中...</span>
    <select id="caseJump"></select>
    <button id="btnStats">实时统计</button>
    <button id="btnExportJson">导出 accepted_boxes.json</button>
    <button id="btnExportCsv">导出 CSV</button>
  </div>
</header>

<main>
  <section class="left-pane">
    <div class="pane-head">
      <strong id="caseTitle">-</strong>
      <div class="pill-group" id="viewBar">
        <button data-view="compare" class="active">三联对比 (无框/红/绿)</button>
        <button data-view="overlay">红绿叠图 + 全局</button>
      </div>
    </div>
    <div id="imgStage" class="img-stage"></div>
  </section>

  <section class="right-pane">
    <div class="pane-head">
      <span>一键验收（红=原框 · 绿=AI精修框）</span>
      <label style="font-size:11px;color:var(--muted);cursor:pointer;">
        <input type="checkbox" id="chkAutoNext" checked> 按键即保存并下一帧
      </label>
    </div>
    <div class="right-body">
      <div class="card">
        <h2><span>当前验收结论</span><span id="curStatusBadge" class="badge b-idle">待验收</span></h2>
        <div class="dec-stack">
          <button type="button" class="dec-btn d-accept" id="btnDec_accept" onclick="decide('采纳')">
            <span>✓ 直接采纳绿框（精度可代替人工拉框）</span><span class="kbd">Space / 1</span>
          </button>
          <button type="button" class="dec-btn d-partial" id="btnDec_partial" onclick="decide('需微调')">
            <span>△ 比原框更好，但仍需微调</span><span class="kbd">2</span>
          </button>
          <button type="button" class="dec-btn d-reject" id="btnDec_reject" onclick="decide('不采纳')">
            <span>✕ 不采纳 / 修坏了（回退原框）</span><span class="kbd">3</span>
          </button>
        </div>
        <div class="note-row">
          <input type="text" id="fNote" placeholder="可选备注（如：上边还差2px，先填再按 1/2/3）">
          <button type="button" id="btnPrev" title="上一帧 (←)">←</button>
          <button type="button" id="btnNext" title="下一帧 (→)">→</button>
        </div>
        <div id="saveToast" class="toast"></div>
      </div>

      <div class="card">
        <h2><span>客观几何变化</span><span id="guardBadge" class="badge b-idle">-</span></h2>
        <div class="kv-grid" id="geoGrid"></div>
      </div>

      <div class="card">
        <h2><span>AI 两轮精修轨迹</span><span id="roundBadges"></span></h2>
        <div id="aiTrace"></div>
      </div>
    </div>
  </section>
</main>

<div id="zoomModal" class="modal"><img id="zoomImg" alt="zoom"></div>
<div id="statsModal" class="modal">
  <div class="stats-box">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <h3 style="margin:0;">v3 实时验收纯计数统计</h3>
      <button id="btnCloseStats">关闭</button>
    </div>
    <div id="statsBody"></div>
  </div>
</div>

<script>
let cases = [];
let idx = 0;
let curFilter = 'all';
let curView = 'compare';
const $ = (id) => document.getElementById(id);

async function loadCases(keepId = null, preferIdx = null) {
  const res = await fetch(`/api/cases?filter=${encodeURIComponent(curFilter)}`);
  const data = await res.json();
  cases = data.cases || [];
  const c = data.counts || {};
  $('progressText').textContent = `已验收 ${c.reviewed || 0}/${c.total || 0}（采纳 ${c.accept || 0} · 微调 ${c.partial || 0} · 回退 ${c.reject || 0}）`;

  const sel = $('caseJump');
  sel.innerHTML = '';
  cases.forEach((item, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    const mark = item.human_accept === '采纳' ? ' ✓' : (item.human_accept === '需微调' ? ' △' : (item.human_accept === '不采纳' ? ' ✕' : ''));
    opt.textContent = `${i + 1}. [${item.track === 'track_A' ? 'A' : 'B'}] ${item.frame_id}${mark}`;
    sel.appendChild(opt);
  });

  if (preferIdx !== null) idx = Math.min(Math.max(0, preferIdx), Math.max(0, cases.length - 1));
  else if (keepId) {
    const f = cases.findIndex(x => x.case_id === keepId);
    idx = f >= 0 ? f : Math.min(idx, Math.max(0, cases.length - 1));
  } else idx = 0;
  render();
}

function fmtDims(jsonStr) {
  if (!jsonStr) return '无';
  try {
    const [x1, y1, x2, y2] = JSON.parse(jsonStr);
    return `${Math.round(x2 - x1)}×${Math.round(y2 - y1)} px`;
  } catch { return '-'; }
}

function render() {
  const stage = $('imgStage');
  if (!cases.length) {
    $('caseTitle').textContent = '当前筛选无样本';
    stage.innerHTML = '<div style="padding:40px;text-align:center;color:var(--muted);">当前筛选下没有待查看样本。</div>';
    return;
  }
  const c = cases[idx];
  $('caseJump').value = String(idx);
  const trackLbl = c.track === 'track_A' ? '赛道 A · 已有框精修' : '赛道 B · 零框起手';
  $('caseTitle').textContent = `[${idx + 1}/${cases.length}] ${c.frame_id} · ${trackLbl}（${c.bucket}）`;

  const compUrl = `/img/${c.compare_path}`;
  const ovUrl = `/img/${c.overlay_path}`;
  const ctxUrl = `/img/${c.context_path}`;

  if (curView === 'compare') {
    stage.innerHTML = `
      <div class="img-card"><div class="cap"><span>三联对比：纯净无框 | 原框(红虚线) | AI 最终精修框(绿实线)</span><span>点击放大</span></div><img src="${compUrl}" onclick="openZoom('${compUrl}')"></div>
      <div class="img-card"><div class="cap"><span>红绿叠加特写（一眼看清四边修正量）</span><span>点击放大</span></div><img src="${ovUrl}" onclick="openZoom('${ovUrl}')"></div>
    `;
  } else {
    stage.innerHTML = `
      <div class="img-card"><div class="cap"><span>红绿叠加特写（红=原框 · 绿=AI精修框）</span><span>点击放大</span></div><img src="${ovUrl}" onclick="openZoom('${ovUrl}')"></div>
      <div class="img-card ctx-wrap"><div class="cap"><span>原图全局定位（红/绿框位置）</span><span>点击放大</span></div><img src="${ctxUrl}" onclick="openZoom('${ctxUrl}')"></div>
    `;
  }

  // Decision badge & button highlight
  const badge = $('curStatusBadge');
  ['btnDec_accept', 'btnDec_partial', 'btnDec_reject'].forEach(id => $(id).classList.remove('dec-active'));
  if (c.human_accept === '采纳') { badge.className = 'badge b-ok'; badge.textContent = '✓ 已采纳绿框'; $('btnDec_accept').classList.add('dec-active'); }
  else if (c.human_accept === '需微调') { badge.className = 'badge b-warn'; badge.textContent = '△ 仍需微调'; $('btnDec_partial').classList.add('dec-active'); }
  else if (c.human_accept === '不采纳') { badge.className = 'badge b-bad'; badge.textContent = '✕ 不采纳回退'; $('btnDec_reject').classList.add('dec-active'); }
  else { badge.className = 'badge b-idle'; badge.textContent = '待验收'; }

  $('fNote').value = c.human_note || '';
  $('saveToast').textContent = c.updated_at ? `上次保存：${c.updated_at}` : '';

  // Objective geometry
  const gb = $('guardBadge');
  const gok = !c.guardrail_note || c.guardrail_note.startsWith('ok');
  gb.className = 'badge ' + (gok ? 'b-ok' : 'b-warn');
  gb.textContent = c.guardrail_note || 'ok';

  const origDim = fmtDims(c.orig_bbox_json);
  const finalDim = fmtDims(c.final_bbox_json);
  const deltaStr = c.delta_l !== null
    ? `L:${c.delta_l > 0 ? '+' : ''}${c.delta_l}  T:${c.delta_t > 0 ? '+' : ''}${c.delta_t}  R:${c.delta_r > 0 ? '+' : ''}${c.delta_r}  B:${c.delta_b > 0 ? '+' : ''}${c.delta_b}`
    : '未出框（拒答）';
  const areaPct = c.area_ratio !== null ? `${Math.round(c.area_ratio * 100)}%` : '-';

  let geoHtml = `
    <div class="kv-item"><span>尺寸变化（原 → 精修）</span><b>${origDim} → ${finalDim}</b></div>
    <div class="kv-item"><span>面积比 / 与原框 IoU</span><b>${areaPct} / ${c.iou_with_orig ?? '-'}</b></div>
    <div class="kv-item" style="grid-column:1/-1;"><span>四边移动量 (px)</span><b>${deltaStr}</b></div>
    <div class="kv-item"><span>中心偏移</span><b>${c.center_shift_px !== null ? c.center_shift_px + ' px' : '-'}</b></div>
    <div class="kv-item"><span>类别分桶</span><b>${c.bucket}</b></div>
  `;
  if (c.track === 'track_B') {
    geoHtml += `<div class="kv-item" style="grid-column:1/-1;"><span>赛道 B 零框 Stage 1 检出</span><b>${c.zb_found ? '已找到 (Stage1 IoU=' + c.zb_stage1_iou + ')' : '未找到（诚实拒答）'}</b></div>`;
  }
  $('geoGrid').innerHTML = geoHtml;

  // AI trace
  $('roundBadges').innerHTML = `<span class="badge b-idle">R1:${c.r1_action || '-'}</span> <span class="badge b-idle">R2:${c.r2_action || '-'}</span>`;
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, ch => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[ch]));
  let trace = '';
  if (c.track === 'track_B') {
    trace += `<div class="log-box"><b>Stage 1（整图零框）：</b>${esc(c.zb_stage1_desc || '-')}</div>`;
  }
  trace += `<div class="log-box"><b>Round 1（${esc(c.r1_action)} · ${esc(c.r1_conf)}）：</b>${esc(c.r1_reason || '-')}</div>`;
  trace += `<div class="log-box"><b>Round 2（${esc(c.r2_action)} · ${esc(c.r2_conf)}）：</b>${esc(c.r2_reason || '-')}</div>`;
  $('aiTrace').innerHTML = trace;
}

async function decide(verdict) {
  if (!cases.length) return;
  const c = cases[idx];
  const autoNext = $('chkAutoNext').checked;
  const nextId = autoNext && idx + 1 < cases.length ? cases[idx + 1].case_id : null;
  const savedIdx = idx;

  const res = await fetch('/api/accept', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ case_id: c.case_id, human_accept: verdict, human_note: $('fNote').value }),
  });
  const out = await res.json();
  if (out.ok) {
    if (autoNext) {
      await loadCases(nextId, nextId ? null : savedIdx);
      $('saveToast').textContent = `已保存「${verdict}」并切下一帧 ✓`;
    } else {
      await loadCases(c.case_id);
      $('saveToast').textContent = `已保存「${verdict}」 ✓`;
    }
  }
}

function openZoom(url) { $('zoomImg').src = url; $('zoomModal').classList.add('open'); }

async function openStats() {
  const res = await fetch('/api/stats');
  const s = await res.json();
  const rows = Object.entries(s.by_bucket || {}).map(([bk, d]) =>
    `<tr><td>${bk}</td><td>${d.total}</td><td>${d.accept}</td><td>${d.partial}</td><td>${d.reject}</td><td>${d.pending}</td></tr>`
  ).join('');
  $('statsBody').innerHTML = `
    <table>
      <tbody>
        <tr><th>总样本数</th><td>${s.total}</td><th>已验收 / 待验收</th><td>${s.reviewed} / ${s.pending}</td></tr>
        <tr><th>✓ 直接采纳绿框</th><td>${s.accept}</td><th>△ 仍需微调</th><td>${s.partial}</td></tr>
        <tr><th>✕ 不采纳回退</th><td>${s.reject}</td><th>赛道 B Stage 1 检出</th><td>${s.trackB_found} / ${s.trackB_total}</td></tr>
      </tbody>
    </table>
    <table>
      <thead><tr><th>样本分桶</th><th>总数</th><th>✓ 采纳</th><th>△ 微调</th><th>✕ 回退</th><th>待验</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
  $('statsModal').classList.add('open');
}

$('filterBar').addEventListener('click', (e) => {
  if (e.target.tagName !== 'BUTTON') return;
  document.querySelectorAll('#filterBar button').forEach(b => b.classList.remove('active'));
  e.target.classList.add('active');
  curFilter = e.target.dataset.filter;
  loadCases();
});
$('viewBar').addEventListener('click', (e) => {
  if (e.target.tagName !== 'BUTTON') return;
  document.querySelectorAll('#viewBar button').forEach(b => b.classList.remove('active'));
  e.target.classList.add('active');
  curView = e.target.dataset.view;
  render();
});
$('caseJump').addEventListener('change', (e) => { idx = Number(e.target.value) || 0; render(); });
$('btnPrev').addEventListener('click', () => { if (idx > 0) { idx--; render(); } });
$('btnNext').addEventListener('click', () => { if (idx < cases.length - 1) { idx++; render(); } });
$('btnStats').addEventListener('click', openStats);
$('btnCloseStats').addEventListener('click', () => $('statsModal').classList.remove('open'));
$('zoomModal').addEventListener('click', () => $('zoomModal').classList.remove('open'));
$('btnExportJson').addEventListener('click', () => { window.location.href = '/api/export_accepted_json'; });
$('btnExportCsv').addEventListener('click', () => { window.location.href = '/api/export_csv'; });

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') { $('zoomModal').classList.remove('open'); $('statsModal').classList.remove('open'); return; }
  const tag = (document.activeElement?.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
  if (e.key === ' ' || e.key === '1') { e.preventDefault(); decide('采纳'); }
  else if (e.key === '2') decide('需微调');
  else if (e.key === '3') decide('不采纳');
  else if (e.key === 'ArrowLeft' && idx > 0) { idx--; render(); }
  else if (e.key === 'ArrowRight' && idx < cases.length - 1) { idx++; render(); }
});

loadCases();
</script>
</body>
</html>
"""


@contextmanager
def get_conn(db_path: Path):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def query_cases(db_path: Path, flt: str) -> dict:
    with get_conn(db_path) as conn:
        all_rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM cases ORDER BY track, bucket, frame_id").fetchall()
        ]
    counts = {
        "total": len(all_rows),
        "reviewed": sum(1 for r in all_rows if r["human_accept"]),
        "accept": sum(1 for r in all_rows if r["human_accept"] == "采纳"),
        "partial": sum(1 for r in all_rows if r["human_accept"] == "需微调"),
        "reject": sum(1 for r in all_rows if r["human_accept"] == "不采纳"),
    }
    filtered = []
    for r in all_rows:
        if flt == "unreviewed" and r["human_accept"]:
            continue
        if flt in ("track_A", "track_B") and r["track"] != flt:
            continue
        filtered.append(r)
    return {"cases": filtered, "counts": counts}


def query_stats(db_path: Path) -> dict:
    with get_conn(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM cases ORDER BY track, bucket").fetchall()]
    by_bucket: dict[str, dict] = {}
    for r in rows:
        bk = f"[{r['track'][-1]}] {r['bucket']}"
        d = by_bucket.setdefault(bk, {"total": 0, "accept": 0, "partial": 0, "reject": 0, "pending": 0})
        d["total"] += 1
        if r["human_accept"] == "采纳":
            d["accept"] += 1
        elif r["human_accept"] == "需微调":
            d["partial"] += 1
        elif r["human_accept"] == "不采纳":
            d["reject"] += 1
        else:
            d["pending"] += 1
    tb = [r for r in rows if r["track"] == "track_B"]
    reviewed = sum(1 for r in rows if r["human_accept"])
    return {
        "total": len(rows),
        "reviewed": reviewed,
        "pending": len(rows) - reviewed,
        "accept": sum(1 for r in rows if r["human_accept"] == "采纳"),
        "partial": sum(1 for r in rows if r["human_accept"] == "需微调"),
        "reject": sum(1 for r in rows if r["human_accept"] == "不采纳"),
        "trackB_total": len(tb),
        "trackB_found": sum(1 for r in tb if r["zb_found"] == 1),
        "by_bucket": by_bucket,
    }


def export_accepted_json_bytes(db_path: Path, out_path: Path) -> bytes:
    """Export human-accepted refined boxes to a brand-new JSON file (never overwrites original annotations)."""
    with get_conn(db_path) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM cases WHERE human_accept = '采纳' AND final_bbox_json != '' ORDER BY case_id"
            ).fetchall()
        ]
    doc = {
        "schema": "v3_auto_refine.accepted_boxes.v1",
        "exported_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "count": len(rows),
        "items": [
            {
                "case_id": r["case_id"],
                "track": r["track"],
                "frame_id": r["frame_id"],
                "bucket": r["bucket"],
                "original_bbox_xyxy": json.loads(r["orig_bbox_json"]),
                "accepted_bbox_xyxy": json.loads(r["final_bbox_json"]),
                "iou_with_orig": r["iou_with_orig"],
                "human_note": r["human_note"],
            }
            for r in rows
        ],
    }
    data = json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return data


def export_csv_bytes(db_path: Path, out_path: Path) -> bytes:
    with get_conn(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM cases ORDER BY track, bucket, frame_id").fetchall()]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    data = buf.getvalue().encode("utf-8-sig")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return data


def make_handler(db_path: Path, export_json: Path, export_csv: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[v3-workbench] {self.address_string()} - {fmt % args}")

        def send_json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/api/cases":
                flt = parse_qs(parsed.query).get("filter", ["all"])[0]
                self.send_json(query_cases(db_path, flt))
                return

            if path == "/api/stats":
                self.send_json(query_stats(db_path))
                return

            if path == "/api/export_accepted_json":
                data = export_accepted_json_bytes(db_path, export_json)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="accepted_boxes.json"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/export_csv":
                data = export_csv_bytes(db_path, export_csv)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="accept_summary.csv"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path.startswith("/img/dataset/"):
                rel = path[len("/img/") :]
                target = (V3_ROOT / rel).resolve()
                if DATASET_DIR.resolve() in target.parents and target.is_file():
                    data = target.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self):
            if urlparse(self.path).path != "/api/accept":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                cid = str(body["case_id"])
                verdict = str(body.get("human_accept", ""))
                note = str(body.get("human_note", ""))
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            with get_conn(db_path) as conn:
                cur = conn.execute(
                    "UPDATE cases SET human_accept = ?, human_note = ?, updated_at = ? WHERE case_id = ?",
                    (verdict, note, now_iso, cid),
                )
                conn.commit()
                if cur.rowcount == 0:
                    self.send_json({"ok": False, "error": "case_id not found"}, HTTPStatus.NOT_FOUND)
                    return
            self.send_json({"ok": True, "case_id": cid, "updated_at": now_iso})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Start v3_auto_refine Red-vs-Green acceptance workbench.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = ap.parse_args()

    if not args.db.exists():
        raise SystemExit(f"Error: SQLite DB not found: {args.db}")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.db, EXPORT_JSON, EXPORT_CSV))
    print(f"v3 Acceptance Workbench running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    print(f"SQLite DB: {args.db}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down v3 workbench...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
