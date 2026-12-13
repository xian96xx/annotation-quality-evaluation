"""GT-free triage: decide which finished boxes a human must look at.

Production has no ground truth, so every signal here uses only the model outputs, the original
annotations of the same image / sequence and geometry. v4 located three real failure modes; the
signals map to them as routing (not fixing):

* <35 px targets (v3/v4 lower bound)                   -> ``tiny_target``
* crowded same-class instance jumps (VD_0000291 type)  -> ``center_left_reference`` / ``matches_other_instance``
                                                          / ``duplicate_of_other_box``
* model instability / format problems                  -> ``guardrail_fallback`` / ``parse_error`` /
                                                          ``low_confidence`` / ``r2_large_change``
* zero-box misses                                      -> ``zero_box_not_found``
* sequence consistency (v1 jump rule on final boxes)   -> ``temporal_jump``
* deterministic v1 errors                              -> ``p0_invalid_geometry`` / ``out_of_bounds_clamped``
* random audit of auto-accepted boxes (v2 suggested >=15%) -> ``audit_sample``

Thresholds are configuration, not measured optima; see PIPELINE_REPORT.md for the small-sample check.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import geometry as geo
from .rules import V1_JUMP_FRACTION, temporal_jump_flags

REASON_TEXT = {
    "p0_invalid_geometry": "P0 原框几何无效（无法精修）",
    "out_of_bounds_clamped": "原框越界（已裁剪后精修）",
    "guardrail_fallback": "几何护栏回退",
    "parse_error": "模型输出无法解析",
    "zero_box_not_found": "零框未找到/拒答",
    "tiny_target": "超小目标（短边<35px）",
    "low_confidence": "模型低置信",
    "center_left_reference": "终框中心跑出参考框（疑似跳到相邻实例）",
    "large_change": "改框幅度过大（与参考框 IoU<0.30）",
    "r2_large_change": "两轮结果不一致（R1→R2 IoU<0.80）",
    "matches_other_instance": "终框更像同图另一个同类框（疑似实例跳变）",
    "duplicate_of_other_box": "与同图另一终框几乎重合（疑似两框锁到同一目标）",
    "temporal_jump": "时序跳变（v1 中心跳变规则）",
    "audit_sample": "随机抽检",
    "sam_disagree": "SAM 边界与大模型框不一致（一致度 IoU<0.85）",
    "sam3_not_found": "SAM 3 没找到与原框重叠的同类实例",
    "sam3_low_agreement": "SAM 3 的框和原框差得太远（一致度 IoU<0.30），可能挑错了目标",
    "sam3_ambiguous": "有多个同类候选，分不清是哪一个",
    "yolo_not_found": "YOLO 没检出与原框重叠的目标",
    "yolo_low_agreement": "YOLO 的框和原框差得太远（一致度 IoU<0.30），可能挑错了目标",
    "yolo_ambiguous": "YOLO 检出多个重叠候选，分不清是哪一个",
}


@dataclass
class TriageConfig:
    tiny_px: float = geo.TINY_SHORT_SIDE_PX
    review_confidence: str = "low"  # "low" flags low only; "medium" flags medium and low
    large_change_iou: float = 0.30
    r2_change_iou: float = 0.80
    other_instance_min_iou: float = 0.30
    duplicate_iou: float = 0.70
    jump_fraction: float = V1_JUMP_FRACTION
    audit_rate: float = 0.15
    seed: int = 20261130
    sam_agreement: float = 0.85  # pre-registered in v7_sam_refine/PLAN.md


def _conf_flag(conf: str, level: str) -> bool:
    conf = (conf or "").strip().lower()
    return conf == "low" or (level == "medium" and conf == "medium")


def audit_pick(box_id: str, seed: int, rate: float) -> bool:
    if rate <= 0:
        return False
    h = hashlib.sha256(f"{seed}|{box_id}".encode("utf-8")).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF < rate


def box_signals(b: dict, cfg: TriageConfig) -> list[str]:
    """Signals computable from a single finished box. ``b`` is a dict with decoded JSON fields."""
    reasons: list[str] = []
    if b["route"] == "p0":
        return ["p0_invalid_geometry"]
    if b["route"] in ("protected", "rule_pass"):
        return reasons
    if "out_of_bounds" in b["l1_flags"]:
        reasons.append("out_of_bounds_clamped")
    note = b.get("guardrail_note") or ""
    if "guardrail_fallback" in note:
        reasons.append("guardrail_fallback")
    if "parse_error" in note:
        reasons.append("parse_error")
    final = b.get("final_bbox")
    ref = b.get("ref_bbox")
    if b["mode"] == "zero_box" and not final:
        reasons.append("zero_box_not_found")
        return reasons
    sam = b.get("sam") or {}
    # keyframe calibration (v7 round 5, A1) was confirmed for precision only: it must not lift a box out of the
    # tiny-target review, so the size check uses the box before calibration
    size_ref = (sam.get("keyframe_calib") or {}).get("sam_box_before") or final or ref
    if size_ref and geo.short_side(size_ref) < cfg.tiny_px:
        reasons.append("tiny_target")
    if any(_conf_flag(b.get(k, ""), cfg.review_confidence) for k in ("s1_confidence", "r1_confidence", "r2_confidence")):
        reasons.append("low_confidence")
    if sam.get("geometry") in ("sam3", "yolo"):
        # --geometry sam3 / yolo: the v10-shaped rule replaces the VLM / SAM 2.1 checks below (center_left_reference, large_change,
        # r2_large_change, sam_disagree); generic checks (tiny, out of bounds, neighbours, temporal, audit) still apply
        if sam.get("decision") == "REVIEW" and sam.get("review_reason") in REASON_TEXT:
            reasons.append(sam["review_reason"])
        return reasons
    if final and ref:
        if not geo.point_in_box(geo.center(final), ref):
            reasons.append("center_left_reference")
        elif b["mode"] == "refine" and geo.box_iou(final, ref) < cfg.large_change_iou:
            reasons.append("large_change")
    r1 = b.get("r1_bbox")
    vlm_final = b.get("vlm_bbox") or final  # R2 result before optional SAM snapping
    if vlm_final and r1 and b.get("r2_action") == "adjust" and geo.box_iou(r1, vlm_final) < cfg.r2_change_iou:
        reasons.append("r2_large_change")
    if sam and sam.get("agreement", 0.0) < cfg.sam_agreement:  # v7: A >= 0.85 pool had 0-1 bad boxes
        reasons.append("sam_disagree")
    return reasons


def neighbor_signals(image_boxes: list[dict], cfg: TriageConfig) -> dict[str, list[str]]:
    """Same-image checks for crowded same-class scenes (uses other annotations as context)."""
    out: dict[str, list[str]] = {}
    for b in image_boxes:
        final = b.get("final_bbox")
        if not final or b["route"] in ("protected", "p0", "rule_pass"):
            continue
        own_ref = b.get("ref_bbox")
        own_iou = geo.box_iou(final, own_ref) if own_ref else 0.0
        for o in image_boxes:
            if o["box_id"] == b["box_id"] or o["label"] != b["label"]:
                continue
            o_ref = o.get("orig_bbox") if o["mode"] == "refine" else None
            if o_ref and geo.is_finite_box(o_ref) and o_ref[2] > o_ref[0] and o_ref[3] > o_ref[1]:
                iou_other = geo.box_iou(final, o_ref)
                if iou_other >= cfg.other_instance_min_iou and iou_other > own_iou:
                    out.setdefault(b["box_id"], []).append("matches_other_instance")
            o_final = o.get("final_bbox")
            if o_final and o["route"] not in ("protected",) and geo.box_iou(final, o_final) >= cfg.duplicate_iou:
                out.setdefault(b["box_id"], []).append("duplicate_of_other_box")
    return {k: sorted(set(v)) for k, v in out.items()}


def temporal_signals(all_boxes: list[dict], cfg: TriageConfig) -> dict[str, list[str]]:
    """v1 jump rule on final boxes of each track (only tracks with one box per frame)."""
    tracks: dict[str, list[dict]] = {}
    for b in all_boxes:
        if b.get("track_key") and b.get("frame_index") is not None:
            tracks.setdefault(b["track_key"], []).append(b)
    out: dict[str, list[str]] = {}
    for items in tracks.values():
        frames = [it["frame_index"] for it in items]
        if len(items) < 2 or len(frames) != len(set(frames)):
            continue  # ambiguous association (several same-label boxes per frame without group_id)
        items.sort(key=lambda it: it["frame_index"])
        seq = [(it["box_id"], it["frame_index"], it.get("final_bbox"), it["img_width"], it["img_height"]) for it in items]
        for bid in temporal_jump_flags(seq, cfg.jump_fraction):
            out.setdefault(bid, []).append("temporal_jump")
    return out


def triage_all(boxes: list[dict], cfg: TriageConfig) -> dict[str, tuple[int, list[str], str]]:
    """Return {box_id: (needs_review, reasons, status)} for finished boxes."""
    by_image: dict[str, list[dict]] = {}
    for b in boxes:
        by_image.setdefault(b["image_id"], []).append(b)
    neigh: dict[str, list[str]] = {}
    for items in by_image.values():
        neigh.update(neighbor_signals(items, cfg))
    temp = temporal_signals(boxes, cfg)

    result = {}
    for b in boxes:
        if b["route"] == "protected":
            result[b["box_id"]] = (0, [], "protected")
            continue
        reasons = box_signals(b, cfg) + neigh.get(b["box_id"], []) + temp.get(b["box_id"], [])
        reasons = list(dict.fromkeys(reasons))
        if b["route"] == "p0":
            status = "p0_invalid"
        elif b["route"] == "rule_pass":
            status = "rule_pass_unrefined"
        elif reasons:
            status = "needs_review"
        else:
            status = "auto_accepted"
        if not reasons and b["route"] in ("vlm", "rule_pass") and audit_pick(b["box_id"], cfg.seed, cfg.audit_rate):
            reasons = ["audit_sample"]
            status = "audit_sample"
        result[b["box_id"]] = (1 if reasons else 0, reasons, status)
    return result
