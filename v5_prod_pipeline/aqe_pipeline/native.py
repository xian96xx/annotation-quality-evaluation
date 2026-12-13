"""Qwen-native protocol (``--protocol qwen_native``): single clean views + 0..1000 ``bbox_2d`` answers.

Validated in v8_local_vlm Track D on Basalt Qwen4-35B-A3B with thinking off (``reasoning_effort="none"``):

* R1 refine (06_run_basalt_native_r1.py, 98 items): mean IoU 0.8692; with the D1 keep-good-box guardrail
  ``IoU(original, model box) >= 0.80 -> keep the original`` 0.8794 (Claude R1 ruler 0.8560).
* zero box S1 full frame -> R1 1.6x crop (07_run_track_d_zerobox.py, 8 non-tiny drone items): mean IoU 0.8814.

The prompt texts below are copied verbatim from those scripts (tests assert equality), so a production run asks
exactly what was measured. The three ruler prompt files in ``prompts/`` are untouched: this protocol keeps its
prompts in code because they carry the candidate box coordinates inline.

Box flow: ``refine``: r1 -> final ; ``zero_box``: s1 -> r1 -> final (no R2 round: it was not part of Track D).
"""

from __future__ import annotations

import re

from . import geometry as geo

PROTOCOLS = ("ruler", "qwen_native")
DEFAULT_KEEP_GUARDRAIL_IOU = 0.80  # v8 Track D1, T = 0.80
DEFAULT_REASONING_EFFORT = "none"  # v8 Track D0: "high" is ~6x slower and less accurate
DEFAULT_MAX_TOKENS = 1024          # what 06 / 07 sent
NATIVE_PROMPT_FILES = {"S1": "native:S1", "R1": "native:R1"}  # pseudo prompt-file ids stored with each call

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def strip_think(text: str) -> str:
    """Drop ``<think>...</think>`` blocks some servers return even with thinking off."""
    return _THINK_RE.sub("", text or "").strip()


def build_r1_prompt(label: str, cand_1000: list[int]) -> str:
    """Verbatim ``build_native_prompt`` of v8_local_vlm/scripts/06_run_basalt_native_r1.py."""
    return (
        f"You are an annotation quality refinement reviewer inspecting a single 512x512 cropped image.\n"
        f"Target class: `{label}`\n"
        f"Current candidate box (1px red dashed rectangle) in 0-1000 normalized image coordinates [x1, y1, x2, y2]: {cand_1000}\n\n"
        f"Task:\n"
        f"1. Locate the exact `{label}` object indicated by the red dashed candidate box (ignore background or other nearby instances).\n"
        f"2. Decide whether the red dashed box already tightly encloses the visible target (\"keep\") or has clipping, loose margins, or offset drift and needs refinement (\"refine\").\n"
        f"3. If \"refine\", output the tight bounding box `bbox_2d` in standard 0-1000 normalized image coordinates [x1, y1, x2, y2] "
        f"(where 0 is top/left edge and 1000 is bottom/right edge of this 512x512 image). "
        f"If \"keep\", set `bbox_2d` to {cand_1000}.\n\n"
        f"Output strictly ONE valid JSON object with no extra text:\n"
        f"{{\"action\": \"keep\" | \"refine\", \"bbox_2d\": [x1, y1, x2, y2], \"confidence\": \"high\" | \"medium\" | \"low\", \"reason\": \"brief explanation\"}}"
    )


def build_s1_prompt(label: str) -> str:
    """Verbatim ``build_s1_prompt`` of v8_local_vlm/scripts/07_run_track_d_zerobox.py."""
    return (
        f"You are inspecting a full-frame image to locate any `{label}` object.\n"
        f"Task:\n"
        f"1. Determine whether `{label}` is visible anywhere in the image (`found`: true or false).\n"
        f"2. If found, output its bounding box `bbox_2d` in standard 0-1000 normalized image coordinates "
        f"[x1, y1, x2, y2] (where 0 is top/left edge and 1000 is bottom/right edge).\n"
        f"3. If not found, set `bbox_2d` to null.\n\n"
        f"Output strictly ONE valid JSON object with no extra text:\n"
        f"{{\"found\": true | false, \"bbox_2d\": [x1, y1, x2, y2] | null, "
        f"\"confidence\": \"high\" | \"medium\" | \"low\", \"reason\": \"brief explanation\"}}"
    )


def candidate_1000(box_px, crop_box) -> list[int]:
    """Candidate box in 0..1000 of the crop, rounded the way 06 / 07 did."""
    return [int(round(v * 10.0)) for v in geo.bbox_px_to_100(box_px, crop_box)]


def validate_answer(stage: str, obj) -> str | None:
    """Schema check for imported local-client answers of this protocol. Returns an error or None."""
    if not isinstance(obj, dict):
        return "answer must be a JSON object"
    conf = obj.get("confidence")
    if conf is not None and str(conf).lower() not in ("high", "medium", "low"):
        return "confidence must be one of ('high', 'medium', 'low')"
    if stage == "S1":
        if not isinstance(obj.get("found"), bool):
            return "'found' must be true/false"
        if obj["found"] and geo.validate_box_1000(obj.get("bbox_2d")) is None:
            return "'bbox_2d' must be [x1,y1,x2,y2] with 0<=x1<x2<=1000, 0<=y1<y2<=1000"
    elif stage == "R1":
        act = str(obj.get("action", "")).lower()
        if act not in ("keep", "refine"):
            return "'action' must be keep or refine"
        if act == "refine" and geo.validate_box_1000(obj.get("bbox_2d")) is None:
            return "'bbox_2d' must be a legal 0~1000 box"
    else:
        return f"stage {stage} is not part of the qwen_native protocol"
    return None


def interpret_r1(obj, err: str, crop, img_w: int, img_h: int, fallback, keep_guardrail_iou: float, apply_guardrail: bool):
    """(action, box, note) for a native R1 answer; mirrors 06 plus the D1 keep-good-box guardrail.

    ``apply_guardrail`` is True for refine boxes (D1 was measured there). Zero-box R1 refines a box the model made
    itself in S1, which D2 measured without the guardrail, so it is left off there.
    """
    if obj is None:
        return "keep", list(fallback), f"parse_error({err})"
    action = str(obj.get("action", "keep")).strip().lower()
    if action not in ("keep", "refine"):
        return "keep", list(fallback), f"parse_error(invalid action {action!r})"
    if action == "keep":
        return "keep", list(fallback), "ok(keep)"
    b100 = geo.validate_box_1000(obj.get("bbox_2d"))
    if b100 is None:
        return "refine", list(fallback), "guardrail_fallback:invalid_bbox_2d"
    box, note = geo.validate_and_map_box(b100, crop, img_w, img_h, fallback)
    if note == "ok" and apply_guardrail and keep_guardrail_iou > 0:
        agree = geo.box_iou(fallback, box)
        if agree >= keep_guardrail_iou:
            return "keep", list(fallback), f"ok(guardrail_keep:iou={agree:.4f}>={keep_guardrail_iou:.2f})"
    return "refine", box, note


def interpret_s1(obj, img_w: int, img_h: int):
    """(found, box_px or None, note) for a native S1 answer; mirrors 07."""
    if obj is None:
        return False, None, None
    found = bool(obj.get("found"))
    b100 = geo.validate_box_1000(obj.get("bbox_2d")) if found else None
    if not found:
        return False, None, "abstained(not_found)"
    if b100 is None:
        return False, None, "guardrail_fallback:invalid_bbox_2d"
    return True, geo.bbox_100_to_px(b100, [0, 0, img_w, img_h], img_w, img_h), "ok"
