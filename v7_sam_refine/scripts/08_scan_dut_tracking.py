"""Round 5 data scan: metadata of the DUT Anti-UAV *tracking* config (video sequences with per-frame GT).

Source: HF datasets-server rows of aegean-ai/dut-anti-uav, config "tracking", split "test" (24,804 frames;
dataset card licence tag: Apache-2.0). Each row: video_id, frame_index, width, height, bbox = [x, y, w, h].
Only metadata is kept (no images are downloaded here). Pages are cached under data/dut_tracking/raw/ so the
scan can resume after HTTP 429 / TLS drops. Writes data/dut_tracking/meta.json and prints per-video size stats.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

V7 = Path(__file__).resolve().parent.parent
OUT = V7 / "data" / "dut_tracking"
ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=aegean-ai%2Fdut-anti-uav"
            "&config=tracking&split=test&offset={o}&length=100")
UA = {"User-Agent": "aqe-v7-drone/0.1"}
TOTAL = 24804


def get_json(url: str, cache: Path, tries: int = 8):
    if cache.is_file():
        return json.loads(cache.read_text(encoding="utf-8"))
    for k in range(1, tries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.8)
            return data
        except OSError as exc:
            if k == tries:
                raise
            ra = getattr(exc, "headers", None) and exc.headers.get("Retry-After")
            wait = float(ra) if ra and str(ra).isdigit() else min(120.0, 10.0 * 2 ** (k - 1))
            print(f"  rows request failed ({type(exc).__name__}); retry in {wait:.0f}s", flush=True)
            time.sleep(wait)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    frames = []
    for offset in range(0, TOTAL, 100):
        page = get_json(ROWS_URL.format(o=offset), OUT / "raw" / f"rows_{offset:05d}.json")
        for rw in page.get("rows", []):
            r = rw["row"]
            frames.append({"row": int(rw["row_idx"]), "video": r["video_id"], "frame": int(r["frame_index"]),
                           "w": int(r["width"]), "h": int(r["height"]), "bbox": [float(v) for v in r["bbox"]]})
        if offset % 2000 == 0:
            print(f"  scanned {offset + 100}/{TOTAL}", flush=True)
    frames.sort(key=lambda f: f["row"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meta.json").write_text(json.dumps(frames), encoding="utf-8")

    by_video: dict[str, list] = {}
    for f in frames:
        by_video.setdefault(f["video"], []).append(f)
    print(f"{len(frames)} frames, {len(by_video)} videos")
    print("video    frames  size        empty  short_med  short_p10  short_p90  tiny(12-34)  <12")
    for v, fs in sorted(by_video.items()):
        shorts = [min(f["bbox"][2], f["bbox"][3]) for f in fs if f["bbox"][2] > 0 and f["bbox"][3] > 0]
        empty = len(fs) - len(shorts)
        q = statistics.quantiles(shorts, n=10) if len(shorts) >= 10 else [0] * 9
        tiny = sum(1 for s in shorts if 12 <= s < 35)
        sub = sum(1 for s in shorts if s < 12)
        sizes = sorted({(f["w"], f["h"]) for f in fs})
        print(f"{v:8} {len(fs):6}  {str(sizes[0]) if len(sizes) == 1 else 'mixed':11} {empty:5}  "
              f"{statistics.median(shorts) if shorts else 0:9.1f}  {q[0]:9.1f}  {q[-1]:9.1f}  {tiny:11}  {sub:3}")


if __name__ == "__main__":
    main()
