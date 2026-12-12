"""Track D3b: boxless independent localization cross-check (Qwen4 native 0-1000) on v10 fresh1 & fresh2.

D3 showed anchoring: shown the SAM 3 box as a red dashed rectangle, Qwen4 mostly repeats it. Here Qwen4 sees a
*clean* 512x512 1.6x crop centred on the proposed box (no box drawn) and must find the `{label}` nearest to the
image centre on its own. agree = IoU(Qwen4 box, proposed box) routes v10 auto-passed items to review.
Pre-registration (rule, thresholds, primary config, prompt): ../PREREG_track_d3b.md.

    python -I v10_triage/scripts/07_qwen4_boxless_crosscheck.py              # Basalt on 127.0.0.1:8080 (no proxy)
    python -I v10_triage/scripts/07_qwen4_boxless_crosscheck.py --report-only  # rebuild the report from the cache

Needs the local question sets (v10_triage/data/<set>/, not in Git) and results/sam3_outputs_<set>.json.
Cache: v10_triage/runs/qwen4_boxless_<set>_<effort>.jsonl (append-only, keyed by image + prompt + view hash).
Outputs: results/track_d3b_boxless_crosscheck.{csv,md}.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

V10 = Path(__file__).resolve().parent.parent
REPO = V10.parent

sys.path.insert(0, str(V10 / "scripts"))
sys.path.insert(0, str(REPO / "v5_prod_pipeline"))

from triage_rule import FROZEN, decide  # noqa: E402  (also puts v8 / v9 scripts on the path)
from lvlm_common import iou, mean  # noqa: E402
from aqe_pipeline import geometry as geo  # noqa: E402
from aqe_pipeline import native  # noqa: E402
from aqe_pipeline import providers as pv  # noqa: E402
from aqe_pipeline import render  # noqa: E402
from aqe_pipeline.engine import parse_json_obj  # noqa: E402

SETS = ("fresh1", "fresh2")
TILE = 512
BAD_IOU = 0.75
GROSS_IOU = 0.50
THRESHOLDS = (0.65, 0.70, 0.75, 0.80, 0.85)
CROWDED_AGREE = 0.85
PRIMARY = {"t": 0.75, "crowded": True}  # frozen in PREREG_track_d3b.md
PASS_BAD_RATE = 0.05
PASS_FRESH1_REVIEW = 0.30


def build_boxless_prompt(label: str) -> str:
    """Frozen with PREREG_track_d3b.md (tests lock the text)."""
    return (
        f"You are inspecting a single 512x512 image crop. No box is drawn on it.\n"
        f"Target class: `{label}`\n\n"
        f"Task:\n"
        f"1. Find the `{label}` object whose center is closest to the image center (500, 500) in 0-1000 normalized "
        f"image coordinates. Ignore other objects.\n"
        f"2. If such a `{label}` is visible, output its tight bounding box `bbox_2d` in standard 0-1000 normalized "
        f"image coordinates [x1, y1, x2, y2] (0 is the top/left edge and 1000 is the bottom/right edge of this "
        f"512x512 image). If none is visible, set `found` to false and `bbox_2d` to null.\n"
        f"3. Set `crowded` to true if another `{label}` object is also visible in this image, else false.\n\n"
        f"Output strictly ONE valid JSON object with no extra text:\n"
        f"{{\"found\": true | false, \"bbox_2d\": [x1, y1, x2, y2] | null, \"crowded\": true | false, "
        f"\"confidence\": \"high\" | \"medium\" | \"low\", \"reason\": \"brief explanation\"}}"
    )


def render_clean_crop(im, crop) -> bytes:
    from PIL import Image

    tile = im.crop(tuple(crop)).resize((TILE, TILE), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    tile.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def parse_boxless(raw_text: str, crop, img_w: int, img_h: int) -> dict[str, Any]:
    """{'found', 'box' (full-image px or None), 'crowded', 'note'} from a raw answer."""
    obj, err = parse_json_obj(native.strip_think(raw_text))
    if obj is None:
        return {"found": False, "box": None, "crowded": False, "note": f"parse_error({err})"}
    crowded = obj.get("crowded") is True
    if obj.get("found") is not True:
        return {"found": False, "box": None, "crowded": crowded, "note": "not_found"}
    b100 = geo.validate_box_1000(obj.get("bbox_2d"))
    if b100 is None:
        return {"found": False, "box": None, "crowded": crowded, "note": "invalid_bbox_2d"}
    return {"found": True, "box": geo.bbox_100_to_px(b100, crop, img_w, img_h), "crowded": crowded, "note": "ok"}


def collect_rows(set_name: str, sam3_items: list[dict], gt: dict, confirm_map: dict) -> list[dict]:
    """All items with the frozen v10 round-1 decision (parity-checked against confirm_<set>.csv)."""
    rows = []
    for it in sam3_items:
        g = gt[it["image"]]
        d, prop = decide(it["instances"], it["coarse"], t_keep=FROZEN["t_keep"], t_low=FROZEN["t_low"],
                         ambiguous_to_review=FROZEN["ambiguous_to_review"], tau=FROZEN["tau"])
        if it["image"] in confirm_map:
            c = confirm_map[it["image"]]
            want = c.get("decision_r1") or c["decision"]  # fresh2 stores round 1 as decision_r1
            if want != d:
                raise AssertionError(f"parity mismatch on {set_name}/{it['image']}: {d} != {want}")
        gb = [float(v) for v in g["gt_bbox"]]
        rows.append({"set": set_name, "image": it["image"], "case": g["case"], "defect": g["defect_type"],
                     "label": it["label"], "gt_bbox": gb, "v10_decision": d, "proposed_box": [float(v) for v in prop],
                     "iou_proposed": iou(prop, gb), "qwen4_found": None, "qwen4_box": None, "qwen4_crowded": None,
                     "qwen4_note": "", "agree": None, "iou_qwen4": None, "seconds": 0.0})
    return rows


def cross_check(rows: list[dict], img_dir: Path, provider, cache_path: Path, log=print) -> None:
    """Fills the Qwen4 fields of every auto-passed row (cache first, then the provider)."""
    cached: dict[str, dict] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["key"]] = rec
    auto = [r for r in rows if r["v10_decision"] != "REVIEW"]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as fh:
        for i, r in enumerate(auto, 1):
            im = render.load_image(img_dir / r["image"])
            w, h = im.size
            crop = geo.compute_square_crop(r["proposed_box"], w, h)
            view = render_clean_crop(im, crop)
            prompt = build_boxless_prompt(r["label"])
            key = hashlib.sha256(json.dumps([r["image"], provider.cache_id, prompt,
                                             hashlib.sha256(view).hexdigest()]).encode("utf-8")).hexdigest()
            if key in cached:
                raw, sec = cached[key]["raw_text"], float(cached[key]["seconds"])
            else:
                res = pv.call_with_retries(provider, prompt, view, "D3B")
                raw, sec = res.text, res.latency_ms / 1000.0
                rec = {"key": key, "image": r["image"], "seconds": round(sec, 3), "usage": res.usage, "raw_text": raw}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            p = parse_boxless(raw, crop, w, h)
            r.update(qwen4_found=p["found"], qwen4_box=p["box"], qwen4_crowded=p["crowded"], qwen4_note=p["note"],
                     agree=iou(p["box"], r["proposed_box"]) if p["box"] else 0.0,
                     iou_qwen4=iou(p["box"], r["gt_bbox"]) if p["box"] else 0.0, seconds=round(sec, 2))
            if i % 20 == 0 or i == len(auto):
                log(f"  [{r['set']} {i}/{len(auto)}] {r['image']}: agree={r['agree']:.3f} "
                    f"iou_prop={r['iou_proposed']:.3f} iou_q4={r['iou_qwen4']:.3f} crowded={r['qwen4_crowded']}")


def routed(r: dict, t: float | None, crowded_rule: bool) -> str:
    """REVIEW or AUTO for one row under a configuration; t=None is the v10 baseline."""
    if r["v10_decision"] == "REVIEW":
        return "REVIEW"
    if t is None:
        return "AUTO"
    a = r["agree"] or 0.0
    if not r["qwen4_found"] or a < t:
        return "REVIEW"
    if crowded_rule and r["qwen4_crowded"] and a < CROWDED_AGREE:
        return "REVIEW"
    return "AUTO"


def mean_box(a, b) -> list[float]:
    return [round((x + y) / 2.0, 1) for x, y in zip(a, b)]


def final_box(r: dict, replace: str) -> list[float]:
    if replace == "qwen4" and r["qwen4_box"]:
        return r["qwen4_box"]
    if replace == "mean" and r["qwen4_box"]:
        return mean_box(r["proposed_box"], r["qwen4_box"])
    return r["proposed_box"]


def evaluate(rows: list[dict], t: float | None, crowded_rule: bool, replace: str = "none") -> dict:
    auto = [r for r in rows if routed(r, t, crowded_rule) == "AUTO"]
    ious = [iou(final_box(r, replace), r["gt_bbox"]) for r in auto]
    crowded = [(r, x) for r, x in zip(auto, ious) if r["case"] == "crowded"]
    n = len(rows)
    return {"n": n, "review": n - len(auto), "review_rate": (n - len(auto)) / n if n else 0.0, "auto": len(auto),
            "auto_bad": sum(x < BAD_IOU for x in ious), "auto_bad_rate": (sum(x < BAD_IOU for x in ious) / len(auto)) if auto else 0.0,
            "auto_gross": sum(x < GROSS_IOU for x in ious), "crowded_auto": len(crowded),
            "crowded_bad": sum(x < BAD_IOU for _, x in crowded), "auto_mean_iou": mean(ious) if ious else 0.0}


def configs() -> list[tuple[str, float | None, bool]]:
    out = [("v10 基线（无交叉核对）", None, False)]
    for t in THRESHOLDS:
        out.append((f"agree < {t:.2f} → 送人工", t, False))
        out.append((f"agree < {t:.2f} + crowded&agree<{CROWDED_AGREE:.2f} → 送人工", t, True))
    return out


def verdict(by_set: dict[str, list[dict]]) -> tuple[bool, dict]:
    ms = {s: evaluate(rows, PRIMARY["t"], PRIMARY["crowded"]) for s, rows in by_set.items()}
    ok = all(m["auto_bad_rate"] < PASS_BAD_RATE for m in ms.values())
    if "fresh1" in ms:
        ok = ok and ms["fresh1"]["review_rate"] <= PASS_FRESH1_REVIEW
    return ok, ms


def write_outputs(all_rows: list[dict], out_dir: Path, model: str, effort: str) -> str:
    fields = ["set", "image", "case", "defect", "label", "v10_decision", "iou_proposed", "qwen4_found", "qwen4_crowded",
              "qwen4_note", "agree", "iou_qwen4", "seconds", "proposed_box", "qwen4_box", "gt_bbox"]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "track_d3b_boxless_crosscheck.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: (json.dumps(r[k]) if isinstance(r[k], list) else r[k]) for k in fields})

    by_set = {s: [r for r in all_rows if r["set"] == s] for s in SETS if any(r["set"] == s for r in all_rows)}
    ok, prim = verdict(by_set)
    L = [
        "# Track D3b：无框独立定位交叉核对（Qwen4 原生 0–1000，v10 fresh1 & fresh2）",
        "",
        f"配置：`{model}`（`reasoning_effort={effort}`）。对 v10 第一轮自动放行项（`KEEP` / `REPLACE`），以建议框为中心裁 1.6× "
        f"正方形、缩放到 512×512，**不画任何框**，让 Qwen4 独立找离中心最近的目标；`agree = IoU(Qwen4 框, 建议框)`。"
        "预注册见 [`../PREREG_track_d3b.md`](../PREREG_track_d3b.md)；D3（带红框）见 "
        "[`track_d3_sam3_qwen4_crosscheck.md`](track_d3_sam3_qwen4_crosscheck.md)。",
        "",
        f"## 预注册判定（主配置 `t = {PRIMARY['t']:.2f} + crowded`）",
        "",
    ]
    for s, m in prim.items():
        L.append(f"- {s}：送人工 {m['review_rate']:.1%}（{m['review']}/{m['n']}），自动放行坏框 "
                 f"**{m['auto_bad_rate']:.1%}**（{m['auto_bad']}/{m['auto']}），大错 {m['auto_gross']}")
    L += ["", f"- 判定（两集坏框率均 < {PASS_BAD_RATE:.0%}，且 fresh1 送人工 ≤ {PASS_FRESH1_REVIEW:.0%}）："
          f"**{'PASS' if ok else 'FAIL'}**", ""]

    for s, sub in by_set.items():
        auto = [r for r in sub if r["v10_decision"] != "REVIEW"]
        nf = sum(not r["qwen4_found"] for r in auto)
        L += [
            f"## {s}（n = {len(sub)}，v10 自动放行 {len(auto)}）",
            "",
            f"- 自动放行项上：建议框均值 IoU **{mean([r['iou_proposed'] for r in auto]):.4f}**，Qwen4 独立框均值 IoU "
            f"**{mean([r['iou_qwen4'] for r in auto]):.4f}**；Qwen4 没找到 / 无效 {nf} 个，回答 crowded "
            f"{sum(bool(r['qwen4_crowded']) for r in auto)} 个；耗时均值 {mean([r['seconds'] for r in auto]):.2f} s/帧。",
            "",
            "| 规则 | 送人工 | 自动放行 | 自动放行坏框（IoU<0.75） | 大错（<0.50） | 拥挤场景坏框 | 自动放行均值 IoU |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for title, t, cr in configs():
            m = evaluate(sub, t, cr)
            star = " **（主）**" if (t == PRIMARY["t"] and cr == PRIMARY["crowded"]) else ""
            L.append(f"| {title}{star} | {m['review_rate']:.1%} ({m['review']}/{m['n']}) | {m['auto']} | "
                     f"**{m['auto_bad_rate']:.1%}** ({m['auto_bad']}/{m['auto']}) | {m['auto_gross']} | "
                     f"{m['crowded_bad']}/{m['crowded_auto']} | {m['auto_mean_iou']:.3f} |")
        L += ["", f"### {s} 探索性消融：一致时改用 Qwen4 框 / 均值框（不参与判定）", "",
              "| 规则 | 终框 | 自动放行坏框 | 自动放行均值 IoU |", "|---|---|---:|---:|"]
        for t in THRESHOLDS:
            for rep, name in (("none", "建议框"), ("qwen4", "Qwen4 框"), ("mean", "均值框")):
                m = evaluate(sub, t, True, rep)
                L.append(f"| agree < {t:.2f} + crowded | {name} | {m['auto_bad_rate']:.1%} ({m['auto_bad']}/{m['auto']}) | "
                         f"{m['auto_mean_iou']:.3f} |")
        L.append("")
    L += ["## 局限", "",
          "- fresh1 / fresh2 已在 v10 两轮与 D3 中用过，本结果不是未见过新题上的独立确认。",
          "- fresh2 只有 44 题且以拥挤场景为主，比例估计的置信区间很宽。", ""]
    md = "\n".join(L) + "\n"
    (out_dir / "track_d3b_boxless_crosscheck.md").write_text(md, encoding="utf-8")
    return md


def load_set(set_name: str):
    sam3 = json.loads((V10 / "results" / f"sam3_outputs_{set_name}.json").read_text(encoding="utf-8"))["items"]
    gt = json.loads((V10 / "data" / set_name / "_eval" / "gt_key.json").read_text(encoding="utf-8"))
    confirm: dict[str, dict] = {}
    p = V10 / "results" / f"confirm_{set_name}.csv"
    if p.is_file():
        with p.open(encoding="utf-8-sig", newline="") as f:
            confirm = {r["image"]: r for r in csv.DictReader(f)}
    return sam3, gt, confirm, V10 / "data" / set_name / "input" / "images"


class CacheOnly(pv.BaseProvider):
    """--report-only: every answer must already be in the cache. Same cache id as the live provider."""

    name = "openai"

    def __init__(self, model: str, reasoning_effort: str):
        super().__init__(model)
        self.reasoning_effort = reasoning_effort

    @property
    def cache_id(self) -> str:
        return pv.OpenAICompatProvider(self.model, "", reasoning_effort=self.reasoning_effort).cache_id

    def complete(self, prompt, image_bytes, stage="", mime="image/jpeg"):
        raise pv.ProviderError("--report-only: answer missing from the cache")


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--reasoning-effort", default="none")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)

    if a.report_only:
        provider = CacheOnly(a.model, a.reasoning_effort)
    else:
        provider = pv.OpenAICompatProvider(a.model, os.environ.get("OPENAI_API_KEY", "not-needed"), a.base_url,
                                           a.timeout, json_mode=False, reasoning_effort=a.reasoning_effort,
                                           max_tokens=a.max_tokens)
    all_rows: list[dict] = []
    for s in [x.strip() for x in a.sets.split(",") if x.strip()]:
        sam3, gt, confirm, img_dir = load_set(s)
        rows = collect_rows(s, sam3, gt, confirm)
        auto = sum(r["v10_decision"] != "REVIEW" for r in rows)
        print(f"[{s}] total={len(rows)}, v10 auto-passed={auto} -> boxless Qwen4 cross-check", flush=True)
        cross_check(rows, img_dir, provider, V10 / "runs" / f"qwen4_boxless_{s}_{a.reasoning_effort}.jsonl")
        all_rows += rows
    print(write_outputs(all_rows, V10 / "results", a.model, a.reasoning_effort), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
