"""Descriptive failure analysis (not pre-registered): does each answerer read the 0-100 ruler correctly?

    D:\\dev\\python\\python.exe -I v8_local_vlm/scripts/04_coord_bias.py <model-tag> [<model-tag> ...]

For the scored items (non-tiny refine items with identical requests) where the answerer chose "refine", the R1 box
and the GT box are both expressed in the ruler frame of the R1 view (crop -> 0..100). An answerer that reads the
ruler well gives slope ~1 and intercept ~0 when its centres / sizes are regressed on the GT ones. Claude is the
reference. Writes results/coord_bias.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lvlm_common import SETS, TINY_PX, V8, gt_path, mean, ro, short_side  # noqa: E402


def to_ruler(b, crop):
    w, h = crop[2] - crop[0], crop[3] - crop[1]
    return [(b[0] - crop[0]) / w * 100, (b[1] - crop[1]) / h * 100, (b[2] - crop[0]) / w * 100, (b[3] - crop[1]) / h * 100]


def fit(xs, ys):
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else float("nan")
    return slope, my - slope * mx, mean(abs(y - x) for x, y in zip(xs, ys))


def rows_for(tag: str):
    out = []
    for name in SETS:
        gt = json.loads(gt_path(name).read_text(encoding="utf-8"))
        conn = ro(V8 / "runs" / f"{name}__{tag}" / "run.sqlite")
        try:
            rows = conn.execute("SELECT b.mode, b.r1_action, b.r1_bbox_json, b.crop_box_json, i.rel_path FROM boxes b "
                                "JOIN images i ON i.image_id = b.image_id WHERE b.route = 'vlm'").fetchall()
        finally:
            conn.close()
        for r in rows:
            g = gt.get(Path(r["rel_path"]).name)
            if not g or r["mode"] != "refine" or r["r1_action"] != "refine" or short_side(g["gt_bbox"]) < TINY_PX:
                continue
            crop = json.loads(r["crop_box_json"])
            out.append((to_ruler(json.loads(r["r1_bbox_json"]), crop), to_ruler(g["gt_bbox"], crop)))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    tags = ["claude_e1"] + sys.argv[1:]
    L = ["# 失败原因分析：各作答者读 0–100 标尺准不准（描述性，非预注册）", "",
         "范围：参与打分的非超小 refine 题里，作答者自己判了 refine 的题。框和真值都换算到 R1 请求图的标尺坐标（0–100）。",
         "斜率 ≈ 1、截距 ≈ 0 表示读得准；斜率远小于 1 表示答案向某个固定位置收缩，基本不随目标位置变化。", "",
         "| 作答 | n | 中心 x 斜率 / 截距 / 平均误差 | 中心 y 斜率 / 截距 / 平均误差 | 宽度 斜率 / 平均误差 | 高度 斜率 / 平均误差 |",
         "|---|---:|---|---|---|---|"]
    for tag in tags:
        pairs = rows_for(tag)
        cx = fit([(g[0] + g[2]) / 2 for _, g in pairs], [(b[0] + b[2]) / 2 for b, _ in pairs])
        cy = fit([(g[1] + g[3]) / 2 for _, g in pairs], [(b[1] + b[3]) / 2 for b, _ in pairs])
        w = fit([g[2] - g[0] for _, g in pairs], [b[2] - b[0] for b, _ in pairs])
        h = fit([g[3] - g[1] for _, g in pairs], [b[3] - b[1] for b, _ in pairs])
        name = "Claude" if tag == "claude_e1" else tag
        L.append(f"| {name} | {len(pairs)} | {cx[0]:.2f} / {cx[1]:+.1f} / {cx[2]:.1f} | {cy[0]:.2f} / {cy[1]:+.1f} / {cy[2]:.1f} | "
                 f"{w[0]:.2f} / {w[2]:.1f} | {h[0]:.2f} / {h[2]:.1f} |")
    (V8 / "results" / "coord_bias.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
