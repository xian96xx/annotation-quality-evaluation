"""Blind local Human GT Workbench for bench40 (http://127.0.0.1:8769)."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from typing import Any
from urllib.parse import urlparse

MODULE_ROOT = Path(__file__).resolve().parents[1]

LABELS = {
    "good_box": {"valid": True, "zh": "1 好框 (good_box)"},
    "bad_box": {"valid": False, "zh": "2 坏框/漂移/切边/误检 (bad_box)"},
    "true_empty": {"valid": True, "zh": "3 真空帧 (true_empty)"},
    "missed_target": {"valid": False, "zh": "4 空帧漏标 (missed_target)"},
    "unrecognizable": {"valid": None, "zh": "5 无法辨认 (unrecognizable)"},
}


def load_human_gt(gt_path: Path) -> dict[str, dict[str, Any]]:
    if not gt_path.exists():
        return {}
    return json.loads(gt_path.read_text(encoding="utf-8"))


def save_human_gt(gt_path: Path, data: dict[str, dict[str, Any]]) -> None:
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    gt_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>v11 PanoUAV-V1 盲审真值复核台 (bench40)</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #10141c; color: #e6ecf5; }
  header { display: flex; justify-content: space-between; align-items: center; padding: 10px 18px; background: #18202c; border-bottom: 1px solid #2b3648; }
  .badge { padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #263245; color: #8ad8ff; }
  .badge.empty { background: #4a3514; color: #ffd066; }
  main { display: grid; grid-template-columns: 1fr 340px; gap: 16px; padding: 14px 18px; height: calc(100vh - 58px); box-sizing: border-box; }
  .viewer { display: flex; flex-direction: column; align-items: center; justify-content: flex-start; overflow: auto; background: #141a24; border: 1px solid #2b3648; border-radius: 8px; padding: 10px; }
  .viewer img { max-width: 100%; height: auto; cursor: zoom-in; border-radius: 4px; }
  .viewer img.zoomed { max-width: none; width: 140%; cursor: zoom-out; }
  .sidebar { display: flex; flex-direction: column; gap: 10px; background: #18202c; border: 1px solid #2b3648; border-radius: 8px; padding: 14px; overflow: auto; }
  button { cursor: pointer; border: 1px solid #38465d; background: #222d3f; color: #e6ecf5; border-radius: 6px; padding: 10px 12px; font-size: 14px; text-align: left; }
  button:hover { background: #2c3b54; }
  button.active-good { background: #174d36; border-color: #2ecc71; }
  button.active-bad { background: #5a1d24; border-color: #ff6b6b; }
  button.active-unk { background: #474122; border-color: #f1c40f; }
  .nav { display: flex; gap: 8px; }
  .nav button { flex: 1; text-align: center; }
  textarea { width: 100%; box-sizing: border-box; background: #10141c; color: #e6ecf5; border: 1px solid #38465d; border-radius: 6px; padding: 8px; min-height: 60px; font-family: inherit; }
  .meta { font-size: 13px; color: #9eb0c9; line-height: 1.5; }
  .progress { font-size: 14px; font-weight: 600; color: #7ae582; }
</style>
</head>
<body>
<header>
  <div>
    <strong>v11 PanoUAV 盲审真值复核台</strong>
    <span id="hdrMode" class="badge">BOXED</span>
    <span id="hdrSample" class="meta" style="margin-left:10px;"></span>
  </div>
  <div style="display:flex; gap:10px; align-items:center;">
    <label style="font-size:13px;"><input type="checkbox" id="onlyUnlabeled" /> 仅看未标注</label>
    <span id="progressText" class="progress">0 / 0</span>
  </div>
</header>
<main>
  <div class="viewer">
    <img id="qaImg" alt="QA View" onclick="this.classList.toggle('zoomed')" />
  </div>
  <div class="sidebar">
    <div class="meta">
      严格盲审模式：不展示分层标签、跟踪分数、SAM 3 或 VLM 意见。<br/>
      请结合左上 <b>PVR 关键帧锚点</b>、右上 <b>CTM 2×2 历史轨迹</b>与中左 <b>当前无框图</b> 判断中右候选是否准确。
    </div>
    <div id="currentBadge" class="meta">当前标注：未标注</div>
    <button id="btn_good_box" onclick="submitLabel('good_box')">1 — 好框（贴合且目标一致）</button>
    <button id="btn_bad_box" onclick="submitLabel('bad_box')">2 — 坏框（漂移/过宽/切边/背景误检）</button>
    <button id="btn_true_empty" onclick="submitLabel('true_empty')">3 — 真空帧（EMPTY 且确实无目标）</button>
    <button id="btn_missed_target" onclick="submitLabel('missed_target')">4 — 空帧漏标（EMPTY 但目标仍在）</button>
    <button id="btn_unrecognizable" onclick="submitLabel('unrecognizable')">5 — 无法辨认（极端暗光/模糊）</button>
    <label class="meta">备注（可选）：</label>
    <textarea id="noteInput" placeholder="如：红框漂移到路面箭头；或仅剩桨叶微光"></textarea>
    <div class="nav">
      <button onclick="move(-1)">← 上一帧</button>
      <button onclick="move(1)">下一帧 →</button>
    </div>
    <div class="meta">快捷键：<code>1~5</code> 保存并自动跳下一帧；<code>← / →</code> 切帧；点击图片可放大。</div>
  </div>
</main>
<script>
let items = [];
let gt = {};
let cur = 0;

function visibleIndices() {
  const only = document.getElementById('onlyUnlabeled').checked;
  const out = [];
  for (let i = 0; i < items.length; i++) {
    if (!only || !gt[items[i].sample_id]) out.push(i);
  }
  return out.length ? out : items.map((_, i) => i);
}

function render() {
  if (!items.length) return;
  const item = items[cur];
  const rec = gt[item.sample_id];
  const doneCount = Object.keys(gt).length;
  document.getElementById('progressText').textContent = `已标 ${doneCount} / ${items.length}（当前第 ${cur + 1} 帧）`;
  document.getElementById('hdrSample').textContent = item.sample_id;
  const modeEl = document.getElementById('hdrMode');
  modeEl.textContent = item.candidate_mode === 'empty' ? 'EMPTY (NO BOX)' : 'BOXED';
  modeEl.className = item.candidate_mode === 'empty' ? 'badge empty' : 'badge';

  const img = document.getElementById('qaImg');
  img.src = `/api/image/${encodeURIComponent(item.sample_id)}?t=${Date.now()}`;

  document.getElementById('noteInput').value = rec ? (rec.note || '') : '';
  document.getElementById('currentBadge').textContent = rec ? `当前标注：${rec.label}` : '当前标注：未标注';

  const labelKeys = ['good_box', 'bad_box', 'true_empty', 'missed_target', 'unrecognizable'];
  for (const k of labelKeys) {
    const b = document.getElementById('btn_' + k);
    b.className = '';
    if (rec && rec.label === k) {
      b.className = (k === 'good_box' || k === 'true_empty') ? 'active-good' : (k === 'unrecognizable' ? 'active-unk' : 'active-bad');
    }
  }
}

function move(delta) {
  const vis = visibleIndices();
  let pos = vis.indexOf(cur);
  if (pos === -1) pos = 0;
  else pos = (pos + delta + vis.length) % vis.length;
  cur = vis[pos];
  render();
}

async function submitLabel(label) {
  const item = items[cur];
  const note = document.getElementById('noteInput').value.trim();
  const resp = await fetch('/api/save', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({sample_id: item.sample_id, label, note})
  });
  const data = await resp.json();
  gt[item.sample_id] = data.record;
  move(1);
}

document.addEventListener('keydown', (e) => {
  if (document.activeElement === document.getElementById('noteInput')) return;
  if (e.key === '1') submitLabel('good_box');
  else if (e.key === '2') submitLabel('bad_box');
  else if (e.key === '3') submitLabel('true_empty');
  else if (e.key === '4') submitLabel('missed_target');
  else if (e.key === '5') submitLabel('unrecognizable');
  else if (e.key === 'ArrowLeft') move(-1);
  else if (e.key === 'ArrowRight') move(1);
});

document.getElementById('onlyUnlabeled').addEventListener('change', () => {
  const vis = visibleIndices();
  cur = vis[0];
  render();
});

(async function init() {
  const resp = await fetch('/api/state');
  const data = await resp.json();
  items = data.items;
  gt = data.gt;
  const firstTodo = items.findIndex(it => !gt[it.sample_id]);
  cur = firstTodo >= 0 ? firstTodo : 0;
  render();
})();
</script>
</body>
</html>
"""


def make_handler(queue_items: list[dict[str, Any]], gt_path: Path):
    item_map = {it["sample_id"]: it for it in queue_items}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = _HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/api/state":
                gt = load_human_gt(gt_path)
                slim_items = [
                    {"sample_id": it["sample_id"], "candidate_mode": it["candidate_mode"]}
                    for it in queue_items
                ]
                self._send_json(200, {"items": slim_items, "gt": gt})
                return
            if parsed.path.startswith("/api/image/"):
                sid = parsed.path[len("/api/image/") :]
                it = item_map.get(sid)
                if not it or not Path(it["image_path"]).exists():
                    self.send_error(404)
                    return
                img_bytes = Path(it["image_path"]).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.end_headers()
                self.wfile.write(img_bytes)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/api/save":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            sid = str(payload["sample_id"])
            label = str(payload["label"])
            if sid not in item_map or label not in LABELS:
                self._send_json(400, {"error": "Invalid sample_id or label"})
                return
            gt = load_human_gt(gt_path)
            rec = {
                "sample_id": sid,
                "label": label,
                "human_valid": LABELS[label]["valid"],
                "note": str(payload.get("note", "")).strip(),
            }
            gt[sid] = rec
            save_human_gt(gt_path, gt)
            self._send_json(200, {"ok": True, "record": rec})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch blind Human GT Workbench on 127.0.0.1:8769.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8769)
    args = parser.parse_args()

    out_dir = MODULE_ROOT / "results" / "bench40"
    q_path = out_dir / "queue" / "blind_queue_pvr_ctm_gts.json"
    if not q_path.exists():
        raise FileNotFoundError(f"Missing {q_path}; run 04_build_v11_bench40.py first.")

    queue_items = json.loads(q_path.read_text(encoding="utf-8"))
    gt_path = out_dir / "human_gt.json"
    server = ThreadingHTTPServer((args.host, args.port), make_handler(queue_items, gt_path))
    print(f"Human GT Workbench running at http://{args.host}:{args.port} (saving -> {gt_path})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
