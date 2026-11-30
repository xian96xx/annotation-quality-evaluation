"""Lightweight local Web review workbench for v2 VLM annotation QA.

Pure Python standard library (http.server + sqlite3) with an embedded single-page HTML/JS UI.
Features:
  - Side-by-side / toggled viewing of Full Frame & Crop+Context with click-to-zoom lightbox
  - Automatic VLM error calculation & anti-contradiction consistency validation
  - High-efficiency review hotkeys (1~5 rapid presets, Ctrl+Enter Save & Next, ←/→ navigate)
  - Priority triage filters (unreviewed, Full≠Crop / v1≠VLM disagreements, conflicts, v1 alerts)
  - One-click export of selected_frames.csv & factual pure-count Markdown summary
"""

import argparse
from contextlib import contextmanager
import csv
import importlib.util
import io
import json
import sqlite3
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

V2_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = V2_ROOT / "results" / "review_log.sqlite"
CSV_PATH = V2_ROOT / "dataset" / "selected_frames.csv"
VISUAL_ROOT = V2_ROOT / "dataset" / "visual_inputs"
SUMMARY_SCRIPT = Path(__file__).resolve().parent / "04_export_summary.py"

CSV_FIELDS = [
    "frame_id",
    "image_path",
    "full_frame_path",
    "crop_context_path",
    "v1_rule_alert",
    "v1_rule_detail",
    "scene_type",
    "human_verdict",
    "human_defect_type",
    "vlm_full_error",
    "vlm_crop_error",
    "human_note",
]

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>v2 VLM 标注质检复审台</title>
<style>
  :root {
    --bg: #0f172a; --panel: #1e293b; --panel-2: #0b1220; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8;
    --ok: #22c55e; --bad: #ef4444; --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { display: flex; align-items: center; gap: 8px; padding: 10px 14px; background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  header h1 { font-size: 15px; margin: 0 6px 0 0; font-weight: 600; color: #f8fafc; }
  .pill-group { display: flex; gap: 5px; flex-wrap: wrap; }
  button { background: #334155; color: var(--text); border: 1px solid #475569; border-radius: 6px; padding: 5px 9px; font-size: 12px; cursor: pointer; }
  button:hover { background: #475569; }
  button.active { background: #0284c7; border-color: #38bdf8; color: #fff; }
  button.primary { background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }
  button.primary:hover { background: #1d4ed8; }
  button.success { background: #15803d; border-color: #22c55e; color: #fff; font-weight: 600; }
  button.success:hover { background: #166534; }
  .spacer { flex: 1; }
  .meta-bar { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  select, textarea { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 13px; }
  main { flex: 1; display: grid; grid-template-columns: 1.35fr 1fr; gap: 12px; padding: 12px; min-height: 0; }
  .left-pane, .right-pane { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; display: flex; flex-direction: column; min-height: 0; }
  .pane-head { display: flex; align-items: center; justify-content: space-between; padding: 8px 12px; border-bottom: 1px solid var(--border); font-size: 13px; gap: 8px; }
  .img-stage { flex: 1; padding: 10px; overflow: auto; display: flex; flex-direction: column; gap: 10px; }
  .img-stage.side-by-side { display: grid; grid-template-columns: 1fr 1fr; align-items: start; }
  .img-card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; padding: 8px; display: flex; flex-direction: column; gap: 6px; }
  .img-card .cap { font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; }
  .img-card img { width: 100%; height: auto; border-radius: 4px; cursor: zoom-in; display: block; background: #000; }
  .right-body { flex: 1; overflow-y: auto; padding: 10px 12px; display: flex; flex-direction: column; gap: 10px; }
  .card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; }
  .card h2 { font-size: 13px; margin: 0 0 8px 0; color: #cbd5e1; display: flex; align-items: center; justify-content: space-between; gap: 6px; flex-wrap: wrap; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .b-ok { background: rgba(34,197,94,.2); color: #86efac; border: 1px solid rgba(34,197,94,.4); }
  .b-bad { background: rgba(239,68,68,.2); color: #fca5a5; border: 1px solid rgba(239,68,68,.4); }
  .b-warn { background: rgba(245,158,11,.2); color: #fcd34d; border: 1px solid rgba(245,158,11,.4); }
  .b-idle { background: rgba(148,163,184,.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,.3); }
  .vlm-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .vlm-col { background: #111c33; border: 1px solid var(--border); border-radius: 6px; padding: 8px; font-size: 12px; display: flex; flex-direction: column; gap: 5px; }
  .vlm-col .kv { color: var(--muted); }
  .vlm-col .kv b { color: var(--text); font-weight: 600; }
  .vlm-reason { background: rgba(15,23,42,.7); padding: 6px; border-radius: 4px; line-height: 1.45; white-space: pre-wrap; word-break: break-word; }
  details pre { margin: 6px 0 0; font-size: 11px; white-space: pre-wrap; word-break: break-all; color: #94a3b8; max-height: 140px; overflow: auto; }
  .quick-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }
  .dec-btn { display: flex; align-items: center; justify-content: space-between; padding: 11px 12px; border-radius: 8px; font-size: 13px; font-weight: 600; text-align: left; border: 1px solid var(--border); background: #172033; color: var(--text); transition: transform .05s, border-color .15s, background .15s; }
  .dec-btn:hover { transform: translateY(-1px); background: #1e2d47; }
  .dec-btn .kbd { font-size: 11px; font-weight: 700; padding: 2px 6px; border-radius: 4px; background: rgba(15,23,42,.8); color: var(--muted); border: 1px solid var(--border); }
  .dec-ok { border-color: rgba(34,197,94,.55); color: #86efac; background: rgba(20,83,45,.28); }
  .dec-ok:hover { background: rgba(20,83,45,.48); }
  .dec-bad { border-color: rgba(239,68,68,.45); color: #fecaca; background: rgba(127,29,29,.22); }
  .dec-bad:hover { background: rgba(127,29,29,.42); }
  .dec-agree { grid-column: 1 / -1; border-color: rgba(56,189,248,.6); color: #e0f2fe; background: rgba(2,132,199,.28); justify-content: center; gap: 10px; padding: 12px; }
  .dec-agree:hover { background: rgba(2,132,199,.45); }
  .dec-selected { box-shadow: 0 0 0 2px var(--accent) inset; }
  .current-verdict-bar { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 8px 10px; border-radius: 6px; background: #111c33; border: 1px solid var(--border); font-size: 12px; margin-bottom: 10px; flex-wrap: wrap; }
  .note-row { display: flex; gap: 6px; align-items: center; margin-bottom: 8px; }
  .note-row input { flex: 1; background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px; }
  .adv-details { margin-top: 8px; border-top: 1px dashed var(--border); padding-top: 8px; }
  .adv-details summary { cursor: pointer; font-size: 12px; color: var(--muted); user-select: none; }
  .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }
  .field { display: flex; flex-direction: column; gap: 4px; }
  .field.full { grid-column: 1 / -1; }
  .field label { font-size: 12px; color: var(--muted); }
  .form-actions { display: flex; align-items: center; gap: 6px; margin-top: 10px; flex-wrap: wrap; }
  .toast { font-size: 12px; color: #86efac; }
  .check-box { margin-bottom: 8px; display: flex; flex-direction: column; gap: 5px; }
  .check-item { font-size: 12px; padding: 7px 9px; border-radius: 6px; line-height: 1.4; display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .check-err { background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.45); color: #fecaca; }
  .check-warn { background: rgba(245,158,11,.15); border: 1px solid rgba(245,158,11,.45); color: #fde68a; }
  .check-ok { background: rgba(34,197,94,.12); border: 1px solid rgba(34,197,94,.35); color: #bbf7d0; }
  .modal { position: fixed; inset: 0; background: rgba(2,6,23,.86); display: none; align-items: center; justify-content: center; z-index: 50; padding: 20px; }
  .modal.open { display: flex; }
  .modal img { max-width: 96vw; max-height: 92vh; object-fit: contain; border-radius: 6px; cursor: zoom-out; }
  .stats-box { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 20px; max-width: 780px; width: 100%; max-height: 85vh; overflow: auto; }
  .stats-box h3 { margin: 0 0 10px; font-size: 16px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-bottom: 12px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .empty { padding: 40px; text-align: center; color: var(--muted); }
</style>
</head>
<body>
<header>
  <h1>v2 VLM 质检复审台</h1>
  <div class="pill-group" id="filterBar">
    <button data-filter="all" class="active">全部</button>
    <button data-filter="unreviewed">仅未标注</button>
    <button data-filter="flip">仅 Full≠Crop 翻转</button>
    <button data-filter="disagreement">仅规则/模型分歧</button>
    <button data-filter="conflict">仅存在冲突</button>
    <button data-filter="vlm_error">仅 VLM 判错</button>
    <button data-filter="v1_alert">仅 v1 告警</button>
  </div>
  <div class="spacer"></div>
  <div class="meta-bar">
    <span id="progressText">加载中...</span>
    <select id="frameJump" title="快速跳转"></select>
    <button id="btnStats">汇总统计</button>
    <button id="btnExport">导出 CSV</button>
    <button id="btnReport">导出报告 (.md)</button>
  </div>
</header>

<main>
  <section class="left-pane">
    <div class="pane-head">
      <strong id="frameTitle">-</strong>
      <div class="pill-group" id="viewBar">
        <button data-view="both" class="active">并排查看</button>
        <button data-view="full">仅 Full Frame</button>
        <button data-view="crop">仅 Crop+Context</button>
      </div>
    </div>
    <div id="imgStage" class="img-stage side-by-side"></div>
  </section>

  <section class="right-pane">
    <div class="pane-head">
      <span>一键极速复审</span>
      <span style="color:var(--muted);font-size:11px;">点按钮或按 1~5 / 空格 直接保存并下一帧 · ←/→ 切帧</span>
    </div>
    <div class="right-body" id="rightBody">
      <div class="card">
        <h2>
          <span>你的判定（点一下即保存并自动切下一帧）</span>
          <label style="font-size:11px;color:var(--muted);font-weight:400;display:flex;align-items:center;gap:4px;cursor:pointer;">
            <input type="checkbox" id="chkAutoNext" checked> 点选即保存并下一帧
          </label>
        </h2>

        <div class="current-verdict-bar">
          <span id="currentVerdictSummary">当前状态：尚未标注</span>
          <span id="autoErrSummary" style="color:var(--muted);"></span>
        </div>

        <div id="consistencyBox" class="check-box"></div>

        <div class="quick-grid">
          <button type="button" class="dec-btn dec-agree" id="btnAgreeCrop">
            <span id="agreeCropLabel">⚡ 同意 VLM Crop 结论并下一帧</span>
            <span class="kbd">Space</span>
          </button>
          <button type="button" class="dec-btn dec-ok" id="btnPreset_ok" onclick="quickDecide('ok')">
            <span>✓ 标注合格</span><span class="kbd">1</span>
          </button>
          <button type="button" class="dec-btn dec-bad" id="btnPreset_loose" onclick="quickDecide('loose')">
            <span>✕ 框过宽 / 漏包</span><span class="kbd">2</span>
          </button>
          <button type="button" class="dec-btn dec-bad" id="btnPreset_missed" onclick="quickDecide('missed')">
            <span>✕ 漏标 / 细小目标</span><span class="kbd">3</span>
          </button>
          <button type="button" class="dec-btn dec-bad" id="btnPreset_occlusion" onclick="quickDecide('occlusion')">
            <span>✕ 部分遮挡错标</span><span class="kbd">4</span>
          </button>
          <button type="button" class="dec-btn dec-bad" id="btnPreset_drift" onclick="quickDecide('drift')">
            <span>✕ 位置偏移 / 漂移</span><span class="kbd">5</span>
          </button>
        </div>

        <div class="note-row">
          <input type="text" id="fNote" placeholder="可选备注（绝大多数帧可留空；如需备注请先写再点上方按钮）">
          <button id="btnPrev" type="button" title="上一帧 (←)">←</button>
          <button id="btnNext" type="button" title="下一帧 (→)">→</button>
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;min-height:18px;">
          <span id="saveToast" class="toast"></span>
          <span id="updatedAt" style="font-size:11px;color:var(--muted);"></span>
        </div>

        <details class="adv-details" id="advDetails">
          <summary>展开详细字段微调（误差已自动计算，通常无需手改）</summary>
          <div class="form-grid">
            <div class="field">
              <label for="fScene">场景类型 (scene_type)</label>
              <select id="fScene">
                <option value="">（未选）</option>
                <option value="正常合格">正常合格</option>
                <option value="框过宽">框过宽</option>
                <option value="漏标细小目标">漏标细小目标</option>
                <option value="部分遮挡">部分遮挡</option>
                <option value="跟踪漂移">跟踪漂移</option>
              </select>
            </div>
            <div class="field">
              <label for="fVerdict">人工终审 (human_verdict)</label>
              <select id="fVerdict">
                <option value="">（未判）</option>
                <option value="合格">合格</option>
                <option value="不合格">不合格</option>
              </select>
            </div>
            <div class="field full">
              <label for="fDefect">人工缺陷类型 (human_defect_type)</label>
              <select id="fDefect">
                <option value="">（未选）</option>
                <option value="无缺陷">无缺陷</option>
                <option value="框过宽">框过宽</option>
                <option value="漏标">漏标</option>
                <option value="遮挡错标">遮挡错标</option>
                <option value="偏移漂移">偏移漂移</option>
                <option value="其他">其他</option>
              </select>
            </div>
            <div class="field">
              <label for="fErrFull">Full Frame 误差 (自动)</label>
              <select id="fErrFull">
                <option value="">（未选）</option>
                <option value="一致">一致</option>
                <option value="漏报FN">漏报FN</option>
                <option value="误报FP">误报FP</option>
                <option value="解析失败">解析失败</option>
                <option value="未运行">未运行</option>
              </select>
            </div>
            <div class="field">
              <label for="fErrCrop">Crop+Context 误差 (自动)</label>
              <select id="fErrCrop">
                <option value="">（未选）</option>
                <option value="一致">一致</option>
                <option value="漏报FN">漏报FN</option>
                <option value="误报FP">误报FP</option>
                <option value="解析失败">解析失败</option>
                <option value="未运行">未运行</option>
              </select>
            </div>
          </div>
          <div class="form-actions">
            <button id="btnAutoAlign" type="button">↻ 自动对齐误差</button>
            <button id="btnSave" class="primary" type="button">保存当前修改 (Ctrl+S)</button>
            <button id="btnSaveNext" class="success" type="button">保存并下一帧 (Ctrl+Enter)</button>
          </div>
        </details>
      </div>

      <div class="card">
        <h2><span>VLM 判定参考（Full Frame vs Crop+Context）</span><span id="diffBadge"></span></h2>
        <div class="vlm-grid">
          <div class="vlm-col" id="vlmFullCol"></div>
          <div class="vlm-col" id="vlmCropCol"></div>
        </div>
      </div>

      <div class="card">
        <h2>
          <span>v1 规则与目标尺寸</span>
          <span style="display:flex;gap:6px;align-items:center;">
            <span id="sizeBadge" class="badge b-idle">-</span>
            <span id="v1Badge" class="badge b-idle">-</span>
          </span>
        </h2>
        <div id="v1Detail" style="font-size:12px;color:var(--muted);word-break:break-word;">-</div>
      </div>
    </div>
  </section>
</main>

<div id="zoomModal" class="modal"><img id="zoomImg" alt="zoom"></div>
<div id="statsModal" class="modal">
  <div class="stats-box">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <h3>复审进度与纯计数汇总（实时读取 SQLite）</h3>
      <button id="btnCloseStats">关闭</button>
    </div>
    <div id="statsContent"></div>
  </div>
</div>

<script>
let frames = [];
let currentIdx = 0;
let currentFilter = 'all';
let currentView = 'both';

const $ = (id) => document.getElementById(id);

const HUMAN_TO_VLM_DEFECT = {
  '无缺陷': 'none',
  '框过宽': 'loose_box',
  '漏标': 'missed_target',
  '遮挡错标': 'occlusion_error',
  '偏移漂移': 'offset_drift',
  '其他': 'other',
};

const VLM_TO_PRESET = {
  'none': ['正常合格', '合格', '无缺陷'],
  'loose_box': ['框过宽', '不合格', '框过宽'],
  'missed_target': ['漏标细小目标', '不合格', '漏标'],
  'occlusion_error': ['部分遮挡', '不合格', '遮挡错标'],
  'offset_drift': ['跟踪漂移', '不合格', '偏移漂移'],
  'other': ['', '不合格', '其他'],
};

function expectedVlmError(humanVerdict, run) {
  if (!run) return '未运行';
  if (run.parse_failed) return '解析失败';
  if (!humanVerdict) return '';
  const humanValid = humanVerdict === '合格';
  const vlmValid = Boolean(run.is_valid);
  if (humanValid === vlmValid) return '一致';
  return (!humanValid && vlmValid) ? '漏报FN' : '误报FP';
}

function evaluateConsistency(frameObj, formValues) {
  const errors = [];
  const warnings = [];
  const { scene_type, human_verdict, human_defect_type, vlm_full_error, vlm_crop_error } = formValues;

  if (human_verdict === '合格') {
    if (human_defect_type && human_defect_type !== '无缺陷') {
      errors.push(`终审为「合格」，但缺陷类型选了「${human_defect_type}」（应为「无缺陷」）。`);
    }
    if (scene_type && scene_type !== '正常合格') {
      warnings.push(`终审为「合格」，但场景类型选了「${scene_type}」，请确认是否笔误。`);
    }
  } else if (human_verdict === '不合格') {
    if (human_defect_type === '无缺陷') {
      errors.push('终审为「不合格」，但缺陷类型选了「无缺陷」，请选择具体缺陷类型。');
    }
    if (scene_type === '正常合格') {
      warnings.push('终审为「不合格」，但场景类型选了「正常合格」，请确认是否需调整。');
    }
  }

  if (human_verdict) {
    const expFull = expectedVlmError(human_verdict, frameObj.vlm_full);
    const expCrop = expectedVlmError(human_verdict, frameObj.vlm_crop);
    if (vlm_full_error && expFull && vlm_full_error !== expFull) {
      errors.push(`Full Frame 误差当前为「${vlm_full_error}」，按终审与 VLM 输出核对应为「${expFull}」。`);
    }
    if (vlm_crop_error && expCrop && vlm_crop_error !== expCrop) {
      errors.push(`Crop+Context 误差当前为「${vlm_crop_error}」，按终审与 VLM 输出核对应为「${expCrop}」。`);
    }

    const mappedHuman = HUMAN_TO_VLM_DEFECT[human_defect_type];
    if (human_verdict === '不合格' && mappedHuman) {
      if (frameObj.vlm_full && !frameObj.vlm_full.parse_failed && !frameObj.vlm_full.is_valid && frameObj.vlm_full.defect_type !== mappedHuman) {
        warnings.push(`Full Frame 二分类一致，但缺陷归因不同：人工「${human_defect_type}」 vs VLM「${frameObj.vlm_full.defect_type}」，建议备注说明。`);
      }
      if (frameObj.vlm_crop && !frameObj.vlm_crop.parse_failed && !frameObj.vlm_crop.is_valid && frameObj.vlm_crop.defect_type !== mappedHuman) {
        warnings.push(`Crop+Context 二分类一致，但缺陷归因不同：人工「${human_defect_type}」 vs VLM「${frameObj.vlm_crop.defect_type}」，建议备注说明。`);
      }
    }
  }
  return { errors, warnings };
}

function readFormValues() {
  return {
    scene_type: $('fScene').value,
    human_verdict: $('fVerdict').value,
    human_defect_type: $('fDefect').value,
    vlm_full_error: $('fErrFull').value,
    vlm_crop_error: $('fErrCrop').value,
    human_note: $('fNote').value,
  };
}

function renderConsistencyBanner() {
  const box = $('consistencyBox');
  if (!frames.length) { box.innerHTML = ''; return; }
  const f = frames[currentIdx];
  const vals = readFormValues();
  const { errors, warnings } = evaluateConsistency(f, vals);

  // Update live compact summary strip
  const sumEl = $('currentVerdictSummary');
  const errEl = $('autoErrSummary');
  if (vals.human_verdict) {
    const cls = vals.human_verdict === '合格' ? 'b-ok' : 'b-bad';
    sumEl.innerHTML = `当前已选：<span class="badge ${cls}">${vals.human_verdict}</span> ${vals.human_defect_type || ''}`;
    errEl.textContent = `Full: ${vals.vlm_full_error || '-'} · Crop: ${vals.vlm_crop_error || '-'}`;
  } else {
    sumEl.textContent = '当前状态：尚未标注（直接点下方按钮或按 1~5 / 空格）';
    errEl.textContent = '';
  }

  // Highlight active preset button
  document.querySelectorAll('.quick-grid .dec-btn').forEach(b => b.classList.remove('dec-selected'));
  if (vals.human_verdict === '合格') $('btnPreset_ok')?.classList.add('dec-selected');
  else if (vals.human_defect_type === '框过宽') $('btnPreset_loose')?.classList.add('dec-selected');
  else if (vals.human_defect_type === '漏标') $('btnPreset_missed')?.classList.add('dec-selected');
  else if (vals.human_defect_type === '遮挡错标') $('btnPreset_occlusion')?.classList.add('dec-selected');
  else if (vals.human_defect_type === '偏移漂移') $('btnPreset_drift')?.classList.add('dec-selected');

  if (!errors.length && !warnings.length) {
    box.innerHTML = '';
    return;
  }
  let html = '';
  if (errors.length) {
    html += `<div class="check-item check-err"><span>❌ ${errors.join(' ')}</span><button type="button" class="primary" style="white-space:nowrap;padding:3px 8px;" onclick="fixConflictAndSave()">一键修复并保存</button></div>`;
  }
  warnings.forEach(msg => { html += `<div class="check-item check-warn"><span>⚠️ ${msg}</span></div>`; });
  box.innerHTML = html;
}

async function fixConflictAndSave() {
  autoAlignFields(true);
  await saveCurrent($('chkAutoNext').checked);
}

function autoAlignFields(overwriteDefect = true) {
  if (!frames.length) return;
  const f = frames[currentIdx];
  const verdict = $('fVerdict').value;
  if (verdict === '合格') {
    if (overwriteDefect || !$('fDefect').value || $('fDefect').value !== '无缺陷') $('fDefect').value = '无缺陷';
    if (!$('fScene').value) $('fScene').value = '正常合格';
  } else if (verdict === '不合格') {
    if ($('fDefect').value === '无缺陷') $('fDefect').value = '';
  }
  if (verdict) {
    $('fErrFull').value = expectedVlmError(verdict, f.vlm_full);
    $('fErrCrop').value = expectedVlmError(verdict, f.vlm_crop);
  }
  renderConsistencyBanner();
}

async function quickDecide(kind) {
  if (!frames.length) return;
  const map = {
    ok: ['正常合格', '合格', '无缺陷'],
    loose: ['框过宽', '不合格', '框过宽'],
    missed: ['漏标细小目标', '不合格', '漏标'],
    occlusion: ['部分遮挡', '不合格', '遮挡错标'],
    drift: ['跟踪漂移', '不合格', '偏移漂移'],
  };
  const [sc, vd, df] = map[kind] || ['', '', ''];
  $('fScene').value = sc;
  $('fVerdict').value = vd;
  $('fDefect').value = df;
  autoAlignFields(false);
  if ($('chkAutoNext').checked) {
    await saveCurrent(true);
  } else {
    $('saveToast').textContent = '已选中（勾选自动保存或按 Ctrl+S 保存）';
  }
}

async function agreeCropAndSave() {
  if (!frames.length) return;
  const run = frames[currentIdx].vlm_crop;
  if (!run || run.parse_failed) {
    $('saveToast').textContent = '当前帧无可用 Crop+Context 结论，请手动按 1~5';
    return;
  }
  const key = run.is_valid ? 'none' : (run.defect_type || 'other');
  const [sc, vd, df] = VLM_TO_PRESET[key] || ['', run.is_valid ? '合格' : '不合格', '其他'];
  $('fScene').value = sc;
  $('fVerdict').value = vd;
  $('fDefect').value = df;
  autoAlignFields(false);
  if ($('chkAutoNext').checked) {
    await saveCurrent(true);
  } else {
    $('saveToast').textContent = '已填入 Crop 结论（按 Ctrl+S 保存）';
  }
}

async function loadFrames(keepFrameId = null, preferIndex = null) {
  const res = await fetch(`/api/frames?filter=${encodeURIComponent(currentFilter)}`);
  const data = await res.json();
  frames = data.frames || [];
  const counts = data.counts || {};
  $('progressText').textContent = `已复审 ${counts.reviewed || 0}/${counts.total || 0} · 翻转 ${counts.flip || 0} · 冲突 ${counts.conflict || 0}（显示 ${frames.length}）`;

  const jump = $('frameJump');
  jump.innerHTML = '';
  frames.forEach((f, i) => {
    const opt = document.createElement('option');
    opt.value = i;
    const mark = f.has_conflict ? ' ⚠' : (f.human_verdict ? ' ✓' : (f.has_disagreement ? ' ★' : ''));
    opt.textContent = `${i + 1}. ${f.frame_id}${mark}`;
    jump.appendChild(opt);
  });

  if (preferIndex !== null) {
    currentIdx = Math.min(Math.max(0, preferIndex), Math.max(0, frames.length - 1));
  } else if (keepFrameId) {
    const found = frames.findIndex(f => f.frame_id === keepFrameId);
    currentIdx = found >= 0 ? found : Math.min(currentIdx, Math.max(0, frames.length - 1));
  } else {
    currentIdx = 0;
  }
  renderCurrent();
}

function renderVlmCol(el, title, run) {
  if (!run) {
    el.innerHTML = `<div style="display:flex;justify-content:space-between;align-items:center;"><strong>${title}</strong><span class="badge b-idle">未运行</span></div><div class="kv">尚未执行该模式推理</div>`;
    return;
  }
  let badge = '<span class="badge b-warn">解析失败</span>';
  if (!run.parse_failed) {
    badge = run.is_valid ? '<span class="badge b-ok">合格 (valid)</span>' : '<span class="badge b-bad">不合格 (invalid)</span>';
  }
  const esc = (s) => String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
  const latStr = run.latency_ms ? `${run.latency_ms} ms` : (run.provider || 'local');
  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
      <strong>${title}</strong>${badge}
    </div>
    <div class="kv">模型：<b>${esc(run.model)}</b> (${esc(latStr)})</div>
    <div class="kv">缺陷：<b>${esc(run.defect_type || '-')}</b> · 置信度：<b>${esc(run.confidence || '-')}</b></div>
    <div class="vlm-reason">${esc(run.parse_failed ? (run.error_message || '解析失败') : run.reason)}</div>
    <details><summary style="cursor:pointer;color:var(--muted);">原始响应</summary><pre>${esc(run.raw_response)}</pre></details>
  `;
}

function renderCurrent() {
  const stage = $('imgStage');
  if (!frames.length) {
    $('frameTitle').textContent = '无匹配帧';
    stage.innerHTML = '<div class="empty">当前筛选条件下没有样本。</div>';
    $('consistencyBox').innerHTML = '';
    return;
  }
  const f = frames[currentIdx];
  $('frameJump').value = String(currentIdx);
  $('frameTitle').textContent = `[${currentIdx + 1}/${frames.length}] ${f.frame_id}（序列 ${f.sequence} · 第 ${f.frame_number} 帧）`;

  stage.className = 'img-stage' + (currentView === 'both' ? ' side-by-side' : '');
  const fullName = f.full_frame_path.split('/').pop();
  const cropName = f.crop_context_path.split('/').pop();
  const fullUrl = `/images/full_frame/${encodeURIComponent(fullName)}`;
  const cropUrl = `/images/crop_context/${encodeURIComponent(cropName)}`;

  let html = '';
  if (currentView === 'both' || currentView === 'full') {
    html += `<div class="img-card"><div class="cap"><span>对照组 A · Full Frame</span><span>点击放大</span></div><img src="${fullUrl}" onclick="openZoom('${fullUrl}')" alt="full_frame"></div>`;
  }
  if (currentView === 'both' || currentView === 'crop') {
    html += `<div class="img-card"><div class="cap"><span>实验组 B · Crop+Context (2.5x)</span><span>点击放大</span></div><img src="${cropUrl}" onclick="openZoom('${cropUrl}')" alt="crop_context"></div>`;
  }
  stage.innerHTML = html;

  // Target pixel size badge
  let sizeTxt = '框尺寸未知';
  let sizeClass = 'b-idle';
  try {
    const boxes = JSON.parse(f.boxes_json || '[]');
    if (boxes.length && boxes[0].bbox) {
      const [x1, y1, x2, y2] = boxes[0].bbox;
      const bw = Math.round(x2 - x1), bh = Math.round(y2 - y1);
      const pct = ((bw * bh) / (1920 * 1080) * 100).toFixed(2);
      sizeTxt = `${bw}×${bh} px (${pct}%)`;
      sizeClass = Math.min(bw, bh) < 80 ? 'b-warn' : 'b-idle';
    }
  } catch (_) {}
  $('sizeBadge').className = 'badge ' + sizeClass;
  $('sizeBadge').textContent = sizeTxt;

  const v1b = $('v1Badge');
  v1b.className = 'badge ' + (f.v1_rule_alert ? 'b-bad' : 'b-ok');
  v1b.textContent = f.v1_rule_alert ? 'v1 有告警' : 'v1 无告警';
  $('v1Detail').textContent = f.v1_rule_detail;

  $('diffBadge').innerHTML = f.has_disagreement
    ? `<span class="badge b-warn">★ ${f.disagreement_reason || '存在分歧'}</span>`
    : '<span class="badge b-idle">无明显分歧</span>';

  renderVlmCol($('vlmFullCol'), 'VLM · Full Frame', f.vlm_full);
  renderVlmCol($('vlmCropCol'), 'VLM · Crop+Context', f.vlm_crop);

  // Dynamic label on the Space "Agree with Crop" button so user knows exact verdict before pressing
  const agreeBtn = $('btnAgreeCrop');
  const agreeLbl = $('agreeCropLabel');
  if (f.vlm_crop && !f.vlm_crop.parse_failed) {
    agreeBtn.disabled = false;
    const key = f.vlm_crop.is_valid ? 'none' : (f.vlm_crop.defect_type || 'other');
    const preset = VLM_TO_PRESET[key] || ['', f.vlm_crop.is_valid ? '合格' : '不合格', '其他'];
    agreeLbl.textContent = `⚡ 同意 Crop 结论：${preset[1]}${preset[1] === '不合格' ? '（' + preset[2] + '）' : ''}`;
  } else {
    agreeBtn.disabled = true;
    agreeLbl.textContent = 'Crop 暂无结论，请按 1~5';
  }

  $('fScene').value = f.scene_type || '';
  $('fVerdict').value = f.human_verdict || '';
  $('fDefect').value = f.human_defect_type || '';
  $('fErrFull').value = f.vlm_full_error || '';
  $('fErrCrop').value = f.vlm_crop_error || '';
  $('fNote').value = f.human_note || '';
  $('updatedAt').textContent = f.updated_at ? `上次保存: ${f.updated_at}` : '尚未保存';
  $('saveToast').textContent = '';
  renderConsistencyBanner();
}

async function saveCurrent(advanceNext = false) {
  if (!frames.length) return;
  const f = frames[currentIdx];
  const vals = readFormValues();
  const { errors } = evaluateConsistency(f, vals);
  if (errors.length) {
    const ok = window.confirm(
      '检测到以下字段冲突：\n\n• ' + errors.join('\n• ') +
      '\n\n点击「取消」返回修改（或点“↻ 自动对齐”一键修正）；点击「确定」则按原样强行保存。'
    );
    if (!ok) return;
  }

  const nextId = advanceNext && currentIdx + 1 < frames.length ? frames[currentIdx + 1].frame_id : null;
  const savedIdx = currentIdx;
  const payload = { frame_id: f.frame_id, ...vals };
  const res = await fetch('/api/review', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const out = await res.json();
  if (out.ok) {
    if (advanceNext) {
      if (nextId) {
        await loadFrames(nextId);
      } else {
        await loadFrames(null, savedIdx);
      }
      $('saveToast').textContent = '已保存并切至下一帧 ✓';
    } else {
      await loadFrames(f.frame_id);
      $('saveToast').textContent = '已保存 ✓';
    }
  }
}

function openZoom(url) {
  $('zoomImg').src = url;
  $('zoomModal').classList.add('open');
}

function renderKVTable(title, obj) {
  const entries = Object.entries(obj || {});
  if (!entries.length) return `<h4>${title}</h4><p style="color:var(--muted);font-size:12px;">暂无数据</p>`;
  const rows = entries.map(([k, v]) => `<tr><td>${k || '（空）'}</td><td>${v}</td></tr>`).join('');
  return `<h4>${title}</h4><table><thead><tr><th>类别</th><th>计数</th></tr></thead><tbody>${rows}</tbody></table>`;
}

async function openStats() {
  const res = await fetch('/api/stats');
  const s = await res.json();
  $('statsContent').innerHTML = `
    <table>
      <tbody>
        <tr><th>样本总数</th><td>${s.total_frames}</td><th>已人工复审 / 未复审</th><td>${s.reviewed_count} / ${s.unreviewed_count}</td></tr>
        <tr><th>v1 规则有告警</th><td>${s.v1_alert_count}</td><th>v1 规则无告警</th><td>${s.v1_no_alert_count}</td></tr>
        <tr><th>VLM Full 运行 / 解析失败</th><td>${s.vlm_full.total_runs} / ${s.vlm_full.parse_failed}</td><th>VLM Crop 运行 / 解析失败</th><td>${s.vlm_crop.total_runs} / ${s.vlm_crop.parse_failed}</td></tr>
        <tr><th>优先分歧帧数</th><td>${s.disagreement_count}</td><th>字段逻辑冲突帧数</th><td>${s.conflict_count}</td></tr>
      </tbody>
    </table>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
      <div>${renderKVTable('人工终审 (human_verdict)', s.by_human_verdict)}</div>
      <div>${renderKVTable('场景分布 (scene_type)', s.by_scene_type)}</div>
      <div>${renderKVTable('人工缺陷类型 (human_defect_type)', s.by_human_defect_type)}</div>
      <div>${renderKVTable('Full Frame 归因 (vlm_full_error)', s.vlm_full.by_error_tag)}</div>
      <div>${renderKVTable('Crop+Context 归因 (vlm_crop_error)', s.vlm_crop.by_error_tag)}</div>
    </div>
  `;
  $('statsModal').classList.add('open');
}

$('filterBar').addEventListener('click', (e) => {
  if (e.target.tagName !== 'BUTTON') return;
  document.querySelectorAll('#filterBar button').forEach(b => b.classList.remove('active'));
  e.target.classList.add('active');
  currentFilter = e.target.dataset.filter;
  loadFrames();
});

$('viewBar').addEventListener('click', (e) => {
  if (e.target.tagName !== 'BUTTON') return;
  document.querySelectorAll('#viewBar button').forEach(b => b.classList.remove('active'));
  e.target.classList.add('active');
  currentView = e.target.dataset.view;
  renderCurrent();
});

$('frameJump').addEventListener('change', (e) => {
  currentIdx = Number(e.target.value) || 0;
  renderCurrent();
});

$('fVerdict').addEventListener('change', () => autoAlignFields(true));
['fScene', 'fDefect', 'fErrFull', 'fErrCrop'].forEach(id => $(id).addEventListener('change', renderConsistencyBanner));
$('btnAutoAlign').addEventListener('click', () => autoAlignFields(true));
$('btnAgreeCrop').addEventListener('click', agreeCropAndSave);

$('btnPrev').addEventListener('click', () => { if (currentIdx > 0) { currentIdx--; renderCurrent(); } });
$('btnNext').addEventListener('click', () => { if (currentIdx < frames.length - 1) { currentIdx++; renderCurrent(); } });
$('btnSave').addEventListener('click', () => saveCurrent(false));
$('btnSaveNext').addEventListener('click', () => saveCurrent(true));
$('btnStats').addEventListener('click', openStats);
$('btnCloseStats').addEventListener('click', () => $('statsModal').classList.remove('open'));
$('zoomModal').addEventListener('click', () => $('zoomModal').classList.remove('open'));
$('btnExport').addEventListener('click', () => { window.location.href = '/api/export_csv'; });
$('btnReport').addEventListener('click', () => { window.location.href = '/api/export_summary'; });

document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') {
    e.preventDefault();
    saveCurrent(false);
    return;
  }
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    saveCurrent(true);
    return;
  }
  if (e.key === 'Escape') {
    $('zoomModal').classList.remove('open');
    $('statsModal').classList.remove('open');
    return;
  }
  const tag = (document.activeElement?.tagName || '').toLowerCase();
  if (tag === 'textarea' || tag === 'input' || tag === 'select') return;
  if (e.key === ' ') {
    e.preventDefault();
    agreeCropAndSave();
  }
  else if (e.key === 'ArrowLeft' && currentIdx > 0) { currentIdx--; renderCurrent(); }
  else if (e.key === 'ArrowRight' && currentIdx < frames.length - 1) { currentIdx++; renderCurrent(); }
  else if (e.key === '1') quickDecide('ok');
  else if (e.key === '2') quickDecide('loose');
  else if (e.key === '3') quickDecide('missed');
  else if (e.key === '4') quickDecide('occlusion');
  else if (e.key === '5') quickDecide('drift');
});

loadFrames();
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


def latest_vlm_map(conn: sqlite3.Connection) -> dict[tuple[str, str], dict]:
    rows = conn.execute(
        """
        SELECT v.* FROM vlm_runs v
        INNER JOIN (
            SELECT frame_id, mode, MAX(id) AS max_id
            FROM vlm_runs
            GROUP BY frame_id, mode
        ) latest ON v.id = latest.max_id
        """
    ).fetchall()
    return {(r["frame_id"], r["mode"]): dict(r) for r in rows}


def _expected_vlm_err(human_verdict: str, run: dict | None) -> str:
    if not run:
        return "未运行"
    if run.get("parse_failed"):
        return "解析失败"
    if not human_verdict:
        return ""
    hv = human_verdict == "合格"
    vv = bool(run.get("is_valid"))
    if hv == vv:
        return "一致"
    return "漏报FN" if (not hv and vv) else "误报FP"


def has_row_conflict(row: dict, vlm_full: dict | None, vlm_crop: dict | None) -> bool:
    hv = (row.get("human_verdict") or "").strip()
    hd = (row.get("human_defect_type") or "").strip()
    if not hv:
        return False
    if hv == "合格" and hd and hd != "无缺陷":
        return True
    if hv == "不合格" and hd == "无缺陷":
        return True
    ef = (row.get("vlm_full_error") or "").strip()
    ec = (row.get("vlm_crop_error") or "").strip()
    exp_f = _expected_vlm_err(hv, vlm_full)
    exp_c = _expected_vlm_err(hv, vlm_crop)
    if ef and exp_f and ef != exp_f:
        return True
    if ec and exp_c and ec != exp_c:
        return True
    return False


def detect_disagreement(row: dict, vf: dict | None, vc: dict | None) -> tuple[bool, str]:
    """Return (is_flip, reason_summary). Highlights verdict flips and v1 vs VLM splits."""
    reasons = []
    is_flip = False
    if vf and vc and not vf.get("parse_failed") and not vc.get("parse_failed"):
        if vf["is_valid"] != vc["is_valid"]:
            is_flip = True
            reasons.append("Full≠Crop判定翻转")
        elif vf["defect_type"] != vc["defect_type"]:
            is_flip = True
            reasons.append("Full≠Crop缺陷分歧")
    ref = vc or vf
    if ref and not ref.get("parse_failed"):
        if not row["v1_rule_alert"] and ref["is_valid"] == 0:
            reasons.append("v1无告警/VLM报缺陷")
        elif row["v1_rule_alert"] and ref["is_valid"] == 1:
            reasons.append("v1有告警/VLM判合格")
    return is_flip, " · ".join(reasons)


def query_frames(db_path: Path, flt: str) -> dict:
    with get_conn(db_path) as conn:
        all_rows = [dict(r) for r in conn.execute("SELECT * FROM frames ORDER BY frame_id").fetchall()]
        vlm_map = latest_vlm_map(conn)

    total = len(all_rows)
    reviewed = sum(1 for r in all_rows if (r.get("human_verdict") or "").strip())
    v1_alert = sum(1 for r in all_rows if r["v1_rule_alert"])

    err_tags = {"漏报FN", "误报FP", "解析失败"}
    vlm_err_count = 0
    conflict_count = 0
    disagreement_count = 0
    flip_count = 0

    filtered = []
    for r in all_rows:
        vf = vlm_map.get((r["frame_id"], "full_frame"))
        vc = vlm_map.get((r["frame_id"], "crop_context"))
        is_conflict = has_row_conflict(r, vf, vc)
        is_flip, dis_reason = detect_disagreement(r, vf, vc)
        has_dis = bool(dis_reason)
        if is_conflict:
            conflict_count += 1
        if is_flip:
            flip_count += 1
        if has_dis:
            disagreement_count += 1
        is_vlm_err = r.get("vlm_full_error") in err_tags or r.get("vlm_crop_error") in err_tags
        if is_vlm_err:
            vlm_err_count += 1

        if flt == "unreviewed" and (r.get("human_verdict") or "").strip():
            continue
        if flt == "v1_alert" and not r["v1_rule_alert"]:
            continue
        if flt == "vlm_error" and not is_vlm_err:
            continue
        if flt == "conflict" and not is_conflict:
            continue
        if flt == "flip" and not is_flip:
            continue
        if flt == "disagreement" and not has_dis:
            continue

        r["vlm_full"] = vf
        r["vlm_crop"] = vc
        r["has_conflict"] = is_conflict
        r["is_flip"] = is_flip
        r["has_disagreement"] = has_dis
        r["disagreement_reason"] = dis_reason
        filtered.append(r)

    return {
        "frames": filtered,
        "counts": {
            "total": total,
            "reviewed": reviewed,
            "v1_alert": v1_alert,
            "vlm_error": vlm_err_count,
            "conflict": conflict_count,
            "flip": flip_count,
            "disagreement": disagreement_count,
        },
    }


def query_stats(db_path: Path) -> dict:
    def count_by(rows, key):
        acc: dict[str, int] = {}
        for r in rows:
            val = (r.get(key) or "").strip()
            if val:
                acc[val] = acc.get(val, 0) + 1
        return acc

    with get_conn(db_path) as conn:
        frames = [dict(r) for r in conn.execute("SELECT * FROM frames").fetchall()]
        vlm_map = latest_vlm_map(conn)

    def mode_stats(mode: str, err_col: str) -> dict:
        runs = [v for (_fid, m), v in vlm_map.items() if m == mode]
        latencies = [r["latency_ms"] for r in runs if r.get("latency_ms")]
        return {
            "total_runs": len(runs),
            "parse_failed": sum(1 for r in runs if r["parse_failed"]),
            "is_valid_true": sum(1 for r in runs if not r["parse_failed"] and r["is_valid"] == 1),
            "is_valid_false": sum(1 for r in runs if not r["parse_failed"] and r["is_valid"] == 0),
            "by_defect_type": count_by(runs, "defect_type"),
            "by_confidence": count_by(runs, "confidence"),
            "by_error_tag": count_by(frames, err_col),
            "avg_latency_ms": round(sum(latencies) / len(latencies)) if latencies else 0,
        }

    reviewed = sum(1 for r in frames if (r.get("human_verdict") or "").strip())
    v1_alert = sum(1 for r in frames if r["v1_rule_alert"])
    conflict_count = sum(
        1
        for r in frames
        if has_row_conflict(
            r,
            vlm_map.get((r["frame_id"], "full_frame")),
            vlm_map.get((r["frame_id"], "crop_context")),
        )
    )
    disagreement_count = sum(
        1
        for r in frames
        if detect_disagreement(
            r,
            vlm_map.get((r["frame_id"], "full_frame")),
            vlm_map.get((r["frame_id"], "crop_context")),
        )[1]
    )
    return {
        "total_frames": len(frames),
        "reviewed_count": reviewed,
        "unreviewed_count": len(frames) - reviewed,
        "v1_alert_count": v1_alert,
        "v1_no_alert_count": len(frames) - v1_alert,
        "conflict_count": conflict_count,
        "disagreement_count": disagreement_count,
        "by_human_verdict": count_by(frames, "human_verdict"),
        "by_scene_type": count_by(frames, "scene_type"),
        "by_human_defect_type": count_by(frames, "human_defect_type"),
        "vlm_full": mode_stats("full_frame", "vlm_full_error"),
        "vlm_crop": mode_stats("crop_context", "vlm_crop_error"),
    }


def export_csv_bytes(db_path: Path, csv_path: Path) -> bytes:
    with get_conn(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM frames ORDER BY frame_id").fetchall()]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    writer.writeheader()
    for r in rows:
        writer.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    data = buf.getvalue().encode("utf-8-sig")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(data)
    return data


def export_summary_bytes(db_path: Path) -> bytes:
    spec = importlib.util.spec_from_file_location("v2_summary_mod", SUMMARY_SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    md = mod.build_summary_markdown(db_path)
    out_file = db_path.parent / "summary_snapshot.md"
    out_file.write_text(md, encoding="utf-8")
    return md.encode("utf-8")


def make_handler(db_path: Path, csv_path: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[workbench] {self.address_string()} - {fmt % args}")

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

            if path == "/api/frames":
                qs = parse_qs(parsed.query)
                flt = qs.get("filter", ["all"])[0]
                self.send_json(query_frames(db_path, flt))
                return

            if path == "/api/stats":
                self.send_json(query_stats(db_path))
                return

            if path == "/api/export_csv":
                data = export_csv_bytes(db_path, csv_path)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="selected_frames.csv"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/api/export_summary":
                data = export_summary_bytes(db_path)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="summary_snapshot.md"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path.startswith("/images/"):
                parts = path.strip("/").split("/")
                if len(parts) == 3 and parts[1] in ("full_frame", "crop_context"):
                    safe_name = Path(parts[2]).name
                    img_file = VISUAL_ROOT / parts[1] / safe_name
                    if img_file.is_file():
                        data = img_file.read_bytes()
                        ctype = "image/png" if img_file.suffix.lower() == ".png" else "image/jpeg"
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                self.send_error(HTTPStatus.NOT_FOUND, "Image not found")
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path != "/api/review":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return

            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                frame_id = str(body["frame_id"])
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                return

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            with get_conn(db_path) as conn:
                cur = conn.execute(
                    """
                    UPDATE frames SET
                        scene_type = ?,
                        human_verdict = ?,
                        human_defect_type = ?,
                        vlm_full_error = ?,
                        vlm_crop_error = ?,
                        human_note = ?,
                        updated_at = ?
                    WHERE frame_id = ?
                    """,
                    (
                        str(body.get("scene_type", "")),
                        str(body.get("human_verdict", "")),
                        str(body.get("human_defect_type", "")),
                        str(body.get("vlm_full_error", "")),
                        str(body.get("vlm_crop_error", "")),
                        str(body.get("human_note", "")),
                        now_iso,
                        frame_id,
                    ),
                )
                conn.commit()
                if cur.rowcount == 0:
                    self.send_json({"ok": False, "error": "frame_id not found"}, HTTPStatus.NOT_FOUND)
                    return

            self.send_json({"ok": True, "frame_id": frame_id, "updated_at": now_iso})

    return Handler


def main():
    ap = argparse.ArgumentParser(description="Start local Web review workbench for v2_vlm_judge.")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to review_log.sqlite")
    args = ap.parse_args()

    if not args.db.exists():
        raise SystemExit(f"Error: SQLite database not found: {args.db}\nPlease run 01_prepare_inputs.py first.")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(args.db, CSV_PATH))
    print(f"Review Workbench running at http://{args.host}:{args.port}  (Ctrl+C to stop)")
    print(f"SQLite DB: {args.db}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down workbench...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
