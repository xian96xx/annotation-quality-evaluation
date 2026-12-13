"""Resumable stage engine: ingest -> L1 rules -> S1/R1/R2 VLM stages -> finalize -> triage.

Every VLM request is keyed by sha256(stage, provider, model, prompt, rendered view). Answers are
cached in SQLite, so a rerun never re-bills a finished call and an interrupted run continues where
it stopped. API providers run all ready requests concurrently (thread pool + shared rate limiter);
``local_client`` uses the same path but parks requests as *pending* and exports them to an
anonymized queue for an external multimodal client.

Box state machine::

    refine  : r1 -> r2 -> final                 (protected / p0 / rule_pass go straight to final)
    zero_box: s1 -> r1 -> r2 -> final           (s1 abstain -> final without box)

With ``geometry="sam3"`` no VLM stage runs: sam3_stage() takes r1 / s1 boxes straight to final (SAM 3 + v10 rule);
``geometry="yolo"`` does the same with a trained YOLO detector (yolo_stage(), yolo_geometry.py).

With ``protocol="qwen_native"`` (native.py) the VLM sees single clean views and answers 0..1000 ``bbox_2d``; there
is no R2 round (refine: r1 -> final ; zero_box: s1 -> r1 -> final) and refine boxes pass the D1 keep-good-box
guardrail (IoU(original, model box) >= keep_guardrail_iou -> keep the original).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from . import geometry as geo
from . import io_formats as iof
from . import native, render, store
from .providers import BaseProvider, RateLimiter, call_with_retries
from .rules import V1_JUMP_FRACTION, l1_box_flags, temporal_jump_flags
from .triage import TriageConfig, triage_all

V5_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = V5_ROOT / "prompts"
PROMPT_FILES = {
    "S1": "zero_box_multiclass_prompt.md",
    "R1": "refine_round1_multiclass_prompt.md",
    "R2": "refine_round2_multiclass_prompt.md",
}
STATE_TO_STAGE = {"s1": "S1", "r1": "R1", "r2": "R2"}
CONFIDENCES = ("high", "medium", "low")


@dataclass
class RunConfig:
    workdir: Path
    inputs: list[str] = field(default_factory=list)
    tasks_csv: str | None = None
    zero_box_classes: list[str] = field(default_factory=list)
    video_every: int | None = None
    video_fps: float | None = None
    video_max_frames: int | None = None
    route: str = "all"  # "all": every valid box -> VLM ; "flagged": only boxes with L1 tags
    sequence: bool = False  # treat each image folder as ordered video frames (videos always are)
    workers: int = 4
    rpm: float = 0.0
    max_attempts: int = 4
    seed: int = 20261130
    triage: TriageConfig = field(default_factory=TriageConfig)
    sam_env: str | None = None  # optional SAM 2.1 snapping: env dir created by v7_sam_refine/env/setup_sam_env.py
    sam_device: str = "auto"
    # v7 round-5 rule A1 (optional): tiny snapped boxes take the SAM -> human offsets measured on the nearest
    # protected (aqe_skip) keyframes of the same track, at most keyframe_max_gap frames before / after
    sam_keyframe_calib: bool = False
    keyframe_max_gap: int = 16
    # geometry "sam3" (no LLM): SAM 3 text-prompted instances + the v10 triage rule, see sam3_geometry.py
    geometry: str = "vlm"
    sam3_env: str | None = None
    sam3_model: str = "facebook/sam3"
    # geometry "yolo" (no LLM): a trained YOLO detector + the same rule shape, see yolo_geometry.py
    yolo_env: str | None = None
    yolo_weights: str | None = None
    yolo_conf: float = 0.25
    yolo_imgsz: int = 448
    yolo_crop_mode: str = "local_crop"
    # VLM answer protocol: "ruler" (v4 0~100 ruler pair, R1 + R2) or "qwen_native" (native.py)
    protocol: str = "ruler"
    keep_guardrail_iou: float | None = None  # None -> 0.80 for qwen_native, 0.0 (off) for ruler

    @property
    def guardrail_iou(self) -> float:
        if self.keep_guardrail_iou is not None:
            return float(self.keep_guardrail_iou)
        return native.DEFAULT_KEEP_GUARDRAIL_IOU if self.protocol == "qwen_native" else 0.0

    @property
    def db_path(self) -> Path:
        return self.workdir / "run.sqlite"


@dataclass
class Request:
    key: str
    box_id: str
    stage: str
    label: str
    prompt: str
    prompt_file: str
    view_path: Path
    image_bytes: bytes


def build_prompt(stage: str, label: str) -> str:
    base = (PROMPTS_DIR / PROMPT_FILES[stage]).read_text(encoding="utf-8")
    return base.rstrip() + f"\n\n## 本次任务\n- target_class: `{label}`\n- 只输出一个 JSON 对象，不要输出其它文字。\n"


def parse_json_obj(raw_text: str):
    """Same tolerant parser as v4 (fenced code block or first {...} span)."""
    if not raw_text or not raw_text.strip():
        return None, "empty response"
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    cand = fence.group(1) if fence else cleaned
    if not cand.startswith("{"):
        s, e = cand.find("{"), cand.rfind("}")
        if s != -1 and e > s:
            cand = cand[s: e + 1]
    try:
        obj = json.loads(cand)
    except json.JSONDecodeError as exc:
        return None, f"JSON decode error: {exc}"
    return (obj, "") if isinstance(obj, dict) else (None, "JSON is not an object")


def validate_answer(stage: str, obj) -> str | None:
    """Strict schema check used when importing local-client answers. Returns an error or None."""
    if not isinstance(obj, dict):
        return "answer must be a JSON object"
    conf = obj.get("confidence")
    if conf is not None and str(conf).lower() not in CONFIDENCES:
        return f"confidence must be one of {CONFIDENCES}"
    if stage == "S1":
        if not isinstance(obj.get("found"), bool):
            return "'found' must be true/false"
        if obj["found"] and geo.validate_ruler_box(obj.get("coarse_box_100")) is None:
            return "'coarse_box_100' must be [x1,y1,x2,y2] with 0<=x1<x2<=100, 0<=y1<y2<=100"
    elif stage == "R1":
        act = str(obj.get("action", "")).lower()
        if act not in ("keep", "refine"):
            return "'action' must be keep or refine"
        if act == "refine" and geo.validate_ruler_box(obj.get("refined_box_100")) is None:
            return "'refined_box_100' must be a legal 0~100 box"
    elif stage == "R2":
        act = str(obj.get("action", "")).lower()
        if act not in ("pass", "adjust"):
            return "'action' must be pass or adjust"
        if act == "adjust" and geo.validate_ruler_box(obj.get("final_box_100")) is None:
            return "'final_box_100' must be a legal 0~100 box"
    else:
        return f"unknown stage {stage}"
    return None


def box_dict(row) -> dict:
    d = dict(row)
    d["orig_bbox"] = store.jl(row["orig_bbox_json"])
    d["work_bbox"] = store.jl(row["work_bbox_json"])
    d["s1_bbox"] = store.jl(row["s1_bbox_json"])
    d["r1_bbox"] = store.jl(row["r1_bbox_json"])
    d["final_bbox"] = store.jl(row["final_bbox_json"])
    d["l1_flags"] = store.jl(row["l1_flags_json"], [])
    d["review_reasons"] = store.jl(row["review_reasons_json"], [])
    d["ref_bbox"] = d["work_bbox"] if row["mode"] == "refine" else d["s1_bbox"]
    d["vlm_bbox"] = store.jl(row["vlm_bbox_json"])
    d["sam"] = store.jl(row["sam_json"], {})
    return d


class Pipeline:
    def __init__(self, cfg: RunConfig, provider: BaseProvider, log=print):
        self.cfg = cfg
        self.provider = provider
        self.log = log
        self.conn = store.connect(cfg.db_path)
        self.failed_this_run: set[str] = set()
        self._img_cache: dict[str, Image.Image] = {}

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ ingest
    def ingest(self) -> dict:
        if store.get_meta(self.conn, "ingested"):
            return {"new_images": 0, "new_boxes": 0}
        cfg = self.cfg
        workdir = cfg.workdir.resolve()
        img_rows: list[dict] = []
        for idx_in, inp in enumerate(cfg.inputs):
            images, videos = iof.discover([Path(inp)])
            for img_p, r in images:
                if workdir == img_p or workdir in img_p.parents:
                    continue  # never ingest the run's own views / frames / review images
                rel = img_p.relative_to(r).as_posix()
                seq = f"in{idx_in}/{Path(rel).parent.as_posix()}" if cfg.sequence else ""
                img_rows.append({"image_id": f"in{idx_in}/{rel}", "path": img_p, "root": r, "rel": rel,
                                 "sequence_id": seq, "origin": "image"})
            for vid in videos:
                if workdir in vid.parents:
                    continue
                vhash = hashlib.sha1(str(vid).encode("utf-8")).hexdigest()[:6]
                fdir = workdir / "frames" / f"{vid.stem}_{vhash}"
                frames = iof.extract_video_frames(vid, fdir, cfg.video_every, cfg.video_fps, cfg.video_max_frames)
                self.log(f"[ingest] video {vid.name}: {len(frames)} frames -> {fdir}")
                for fp, fidx in frames:
                    img_rows.append({"image_id": f"video:{vid.stem}_{vhash}/{fp.name}", "path": fp, "root": fdir.parent,
                                     "rel": f"{fdir.name}/{fp.name}", "sequence_id": f"video:{vid.stem}_{vhash}",
                                     "origin": "video", "frame_index": fidx})
        # frame order inside each folder sequence
        seq_counter: dict[str, int] = {}
        for r in img_rows:
            if r["origin"] == "image":
                r["frame_index"] = seq_counter.get(r["sequence_id"], 0)
                seq_counter[r["sequence_id"]] = r["frame_index"] + 1

        tasks = iof.read_tasks_csv(Path(cfg.tasks_csv)) if cfg.tasks_csv else []
        by_rel = {}
        by_name: dict[str, list[dict]] = {}
        for r in img_rows:
            by_rel[r["rel"]] = r
            by_name.setdefault(Path(r["rel"]).name, []).append(r)
        task_map: dict[str, list[dict]] = {}
        for t in tasks:
            key = Path(t["image"]).as_posix()
            hit = by_rel.get(key) or (by_name.get(Path(key).name, [None])[0] if len(by_name.get(Path(key).name, [])) == 1 else None)
            if hit is None:
                raise ValueError(f"tasks CSV image not found or ambiguous among inputs: {t['image']}")
            task_map.setdefault(hit["image_id"], []).append(t)

        n_boxes = 0
        used_stems: set[str] = set()
        for r in img_rows:
            with Image.open(r["path"]) as im:
                w, h = ImageOps.exif_transpose(im).size
            sidecar = iof.sidecar_json_path(r["path"]) if r["origin"] == "image" else None
            doc = iof.load_labelme_json(sidecar) if sidecar else None
            self.conn.execute(
                "INSERT OR IGNORE INTO images(image_id, path, input_root, rel_path, width, height, sequence_id,"
                " frame_index, source_json_path, origin) VALUES(?,?,?,?,?,?,?,?,?,?)",
                (r["image_id"], str(r["path"]), str(r["root"]), r["rel"], w, h, r["sequence_id"], r["frame_index"],
                 str(sidecar) if doc is not None else "", r["origin"]))
            entries = []
            if doc:
                for si, shp in enumerate(doc.get("shapes", [])):
                    rect = iof.rect_from_shape(shp)
                    if rect is None:
                        continue
                    entries.append({"shape_index": si, "label": str(shp.get("label", "object")), "bbox": rect,
                                    "group_id": shp.get("group_id"), "protected": iof.shape_is_protected(shp)})
            zero_labels = []
            for t in task_map.get(r["image_id"], []):
                if t["bbox"] is not None:
                    entries.append({"shape_index": None, "label": t["label"], "bbox": t["bbox"],
                                    "group_id": t["track_id"] or None, "protected": False})
                else:
                    zero_labels.append(t["label"])
            if not entries and not zero_labels and cfg.zero_box_classes:
                zero_labels = list(cfg.zero_box_classes)
            for k, e in enumerate(entries):
                box_id = f"{r['image_id']}#{e['shape_index'] if e['shape_index'] is not None else f'csv{k}'}"
                self._insert_box(box_id, r, e["label"], "refine", e, used_stems)
                n_boxes += 1
            for lab in dict.fromkeys(zero_labels):
                box_id = f"{r['image_id']}#zb:{lab}"
                self._insert_box(box_id, r, lab, "zero_box", None, used_stems)
                n_boxes += 1
        self._route_new_boxes()
        store.set_meta(self.conn, "ingested", True)
        self.conn.commit()
        self.log(f"[ingest] images={len(img_rows)} boxes={n_boxes} (tasks rows={len(tasks)})")
        return {"new_images": len(img_rows), "new_boxes": n_boxes}

    def _insert_box(self, box_id, img_row, label, mode, entry, used_stems):
        stem = "b" + hashlib.sha1(box_id.encode("utf-8")).hexdigest()[:12]
        while stem in used_stems:
            stem = "b" + hashlib.sha1((stem + box_id).encode("utf-8")).hexdigest()[:12]
        used_stems.add(stem)
        gid = entry.get("group_id") if entry else None
        track_key = ""  # independent images: no temporal association
        if img_row["sequence_id"]:
            track_key = f"{img_row['sequence_id']}|{label}" + (f"|{gid}" if gid not in (None, "") else "")
        self.conn.execute(
            "INSERT OR IGNORE INTO boxes(box_id, file_stem, image_id, shape_index, label, track_key, mode, protected,"
            " orig_bbox_json, state) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (box_id, stem, img_row["image_id"], entry["shape_index"] if entry else None, label, track_key, mode,
             1 if (entry and entry["protected"]) else 0, json.dumps(entry["bbox"]) if entry else "", "new"))

    def _route_new_boxes(self):
        cfg = self.cfg
        rows = self.conn.execute(
            "SELECT b.*, i.width AS img_width, i.height AS img_height, i.frame_index FROM boxes b"
            " JOIN images i ON i.image_id = b.image_id WHERE b.state = 'new'").fetchall()
        flags: dict[str, list[str]] = {}
        tracks: dict[str, list] = {}
        for r in rows:
            if r["mode"] != "refine":
                continue
            ob = json.loads(r["orig_bbox_json"])
            flags[r["box_id"]] = l1_box_flags(ob, r["img_width"], r["img_height"], cfg.triage.tiny_px)
            if r["track_key"]:
                tracks.setdefault(r["track_key"], []).append(r)
        for items in tracks.values():  # v1 temporal jump rule on the *original* boxes
            frames = [it["frame_index"] for it in items]
            if len(items) < 2 or len(frames) != len(set(frames)):
                continue
            items = sorted(items, key=lambda it: it["frame_index"])
            seq = []
            for it in items:
                ob = json.loads(it["orig_bbox_json"])
                ok = "invalid_geometry" not in flags[it["box_id"]]
                seq.append((it["box_id"], it["frame_index"], ob if ok else None, it["img_width"], it["img_height"]))
            for bid in temporal_jump_flags(seq, cfg.triage.jump_fraction):
                flags[bid].append("large_jump")
        for r in rows:
            bid = r["box_id"]
            if r["mode"] == "zero_box":
                store.update_box(self.conn, bid, route="vlm", state="s1", l1_flags_json="[]")
                continue
            f = flags[bid]
            ob = json.loads(r["orig_bbox_json"])
            if r["protected"]:
                store.update_box(self.conn, bid, route="protected", state="final", l1_flags_json=json.dumps(f),
                                 work_bbox_json=json.dumps(ob), final_bbox_json=json.dumps(ob))
            elif "invalid_geometry" in f:
                store.update_box(self.conn, bid, route="p0", state="final", l1_flags_json=json.dumps(f))
            else:
                work = geo.clamp_xyxy(ob, r["img_width"], r["img_height"]) if "out_of_bounds" in f else [round(float(v), 1) for v in ob]
                if cfg.route == "flagged" and not f:
                    store.update_box(self.conn, bid, route="rule_pass", state="final", l1_flags_json="[]",
                                     work_bbox_json=json.dumps(work), final_bbox_json=json.dumps(work))
                else:
                    store.update_box(self.conn, bid, route="vlm", state="r1", l1_flags_json=json.dumps(f),
                                     work_bbox_json=json.dumps(work))

    # ------------------------------------------------------------------ stages
    def _image(self, row) -> Image.Image:
        p = row["img_path"]
        if p not in self._img_cache:
            if len(self._img_cache) > 8:
                self._img_cache.clear()
            self._img_cache[p] = render.load_image(Path(p))
        return self._img_cache[p]

    def _build_request(self, row) -> Request:
        stage = STATE_TO_STAGE[row["state"]]
        if self.cfg.protocol == "qwen_native":
            return self._build_native_request(row, stage)
        label = row["label"]
        view_path = self.cfg.workdir / "views" / stage / f"{row['file_stem']}.jpg"
        if not view_path.is_file():
            img = self._image(row)
            w, h = row["img_width"], row["img_height"]
            if stage == "S1":
                view = render.render_fullframe_ruler(img, label)
            elif stage == "R1":
                ref = json.loads(row["work_bbox_json"] if row["mode"] == "refine" else row["s1_bbox_json"])
                crop = geo.compute_square_crop(ref, w, h)
                store.update_box(self.conn, row["box_id"], crop_box_json=json.dumps(crop))
                left = "Left: Clean 1.6x" if row["mode"] == "refine" else "Left: Clean 1.6x (Stage 1)"
                view = render.render_ruler_pair(img, crop, ref, "red_dashed", label, left)
            else:
                crop = json.loads(row["crop_box_json"])
                view = render.render_ruler_pair(img, crop, json.loads(row["r1_bbox_json"]), "green_solid", label)
            view_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = view_path.with_suffix(".tmp.jpg")
            view.save(tmp, quality=92)
            tmp.replace(view_path)
        elif stage == "R1" and not row["crop_box_json"]:
            ref = json.loads(row["work_bbox_json"] if row["mode"] == "refine" else row["s1_bbox_json"])
            store.update_box(self.conn, row["box_id"],
                             crop_box_json=json.dumps(geo.compute_square_crop(ref, row["img_width"], row["img_height"])))
        image_bytes = view_path.read_bytes()
        prompt = build_prompt(stage, label)
        key = hashlib.sha256(json.dumps([
            stage, self.provider.cache_id, hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            hashlib.sha256(image_bytes).hexdigest()]).encode("utf-8")).hexdigest()
        return Request(key, row["box_id"], stage, label, prompt, PROMPT_FILES[stage], view_path, image_bytes)

    def _build_native_request(self, row, stage: str) -> Request:
        """qwen_native views (views_native/<stage>/): S1 clean full frame, R1 clean 1.6x crop + red dashed box."""
        if stage not in native.NATIVE_PROMPT_FILES:
            raise ValueError(f"stage {stage} is not part of the qwen_native protocol (box {row['box_id']})")
        label = row["label"]
        view_path = self.cfg.workdir / "views_native" / stage / f"{row['file_stem']}.jpg"
        w, h = row["img_width"], row["img_height"]
        if stage == "S1":
            prompt = native.build_s1_prompt(label)
            view = None if view_path.is_file() else render.render_native_fullframe(self._image(row))
        else:
            ref = json.loads(row["work_bbox_json"] if row["mode"] == "refine" else row["s1_bbox_json"])
            crop = json.loads(row["crop_box_json"]) if row["crop_box_json"] else geo.compute_square_crop(ref, w, h)
            if not row["crop_box_json"]:
                store.update_box(self.conn, row["box_id"], crop_box_json=json.dumps(crop))
            prompt = native.build_r1_prompt(label, native.candidate_1000(ref, crop))
            view = None if view_path.is_file() else render.render_native_crop(self._image(row), crop, ref)
        if view is not None:
            view_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = view_path.with_suffix(".tmp.jpg")
            view.save(tmp, format="JPEG", quality=92)
            tmp.replace(view_path)
        image_bytes = view_path.read_bytes()
        key = hashlib.sha256(json.dumps([
            stage, self.provider.cache_id, hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            hashlib.sha256(image_bytes).hexdigest()]).encode("utf-8")).hexdigest()
        return Request(key, row["box_id"], stage, label, prompt, native.NATIVE_PROMPT_FILES[stage], view_path, image_bytes)

    def _execute(self, reqs: list[Request], limiter: RateLimiter):
        results: dict[str, str] = {}
        todo: list[Request] = []
        for r in reqs:
            row = store.get_call(self.conn, r.key)
            if row is not None and row["status"] == "done":
                results[r.key] = row["response_text"]
            elif (warm := self._from_warm(r)) is not None:
                results[r.key] = warm
            elif r.key not in self.failed_this_run:
                todo.append(r)
        if not todo:
            return results, [], []
        if self.provider.is_external_queue:
            for r in todo:
                store.upsert_call(self.conn, r.key, box_id=r.box_id, stage=r.stage, provider=self.provider.cache_id,
                                  view_path=str(r.view_path), prompt_file=r.prompt_file, status="pending")
            self.conn.commit()
            return results, todo, []
        errors = []
        self.log(f"[vlm] {len(todo)} calls -> {self.provider.cache_id} (workers={self.cfg.workers}, rpm={self.cfg.rpm or 'unlimited'})")
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.workers)) as ex:
            futs = {ex.submit(call_with_retries, self.provider, r.prompt, r.image_bytes, r.stage, limiter,
                              self.cfg.max_attempts): r for r in todo}
            for n, fut in enumerate(as_completed(futs), 1):
                r = futs[fut]
                try:
                    res = fut.result()
                    store.upsert_call(self.conn, r.key, box_id=r.box_id, stage=r.stage, provider=self.provider.cache_id,
                                      view_path=str(r.view_path), prompt_file=r.prompt_file, status="done",
                                      response_text=res.text, usage_json=json.dumps(res.usage),
                                      latency_ms=res.latency_ms, attempts=res.attempts, error="")
                    results[r.key] = res.text
                except Exception as exc:  # recorded, retried on the next run
                    store.upsert_call(self.conn, r.key, box_id=r.box_id, stage=r.stage, provider=self.provider.cache_id,
                                      view_path=str(r.view_path), prompt_file=r.prompt_file, status="error",
                                      error=str(exc)[:500])
                    self.failed_this_run.add(r.key)
                    errors.append((r, str(exc)))
                self.conn.commit()  # keep every finished answer even if the run is interrupted mid-batch
                if n % 20 == 0 or n == len(todo):
                    self.log(f"[vlm] {n}/{len(todo)} done ({len(errors)} errors)")
        self.conn.commit()
        return results, [], errors

    def _apply_native(self, row, stage: str, text: str):
        obj, err = parse_json_obj(native.strip_think(text))
        bid = row["box_id"]
        w, h = row["img_width"], row["img_height"]
        conf = str((obj or {}).get("confidence", "") or "").strip().lower()
        reason = str((obj or {}).get("reason", "") or "").strip()
        if stage == "S1":
            found, box, note = native.interpret_s1(obj, w, h)
            if found:
                store.update_box(self.conn, bid, s1_found=1, s1_bbox_json=json.dumps(box), s1_confidence=conf,
                                 s1_desc=reason, state="r1")
            else:
                store.update_box(self.conn, bid, s1_found=0, s1_confidence=conf, s1_desc=reason,
                                 guardrail_note=note or f"parse_error({err})", final_bbox_json="", state="final")
            return
        crop = json.loads(row["crop_box_json"])
        fallback = json.loads(row["work_bbox_json"] if row["mode"] == "refine" else row["s1_bbox_json"])
        action, r1, note = native.interpret_r1(obj, err, crop, w, h, fallback, self.cfg.guardrail_iou,
                                               apply_guardrail=row["mode"] == "refine")
        store.update_box(self.conn, bid, r1_action=action, r1_bbox_json=json.dumps(r1), r1_confidence=conf,
                         r1_reason=reason, guardrail_note=note, r2_action="skipped(native)",
                         final_bbox_json=json.dumps(r1), state="final")

    def _apply(self, row, stage: str, text: str):
        if self.cfg.protocol == "qwen_native":
            return self._apply_native(row, stage, text)
        obj, err = parse_json_obj(text)
        bid = row["box_id"]
        w, h = row["img_width"], row["img_height"]
        conf = str((obj or {}).get("confidence", "") or "").strip().lower()
        reason = str((obj or {}).get("reason", "") or "").strip()
        if stage == "S1":
            found = bool(obj.get("found")) if obj else False
            vals = geo.validate_ruler_box(obj.get("coarse_box_100")) if (obj and found) else None
            desc = str((obj or {}).get("object_desc", "") or reason)
            if found and vals:
                s1 = geo.bbox_100_to_px(vals, [0, 0, w, h], w, h)
                store.update_box(self.conn, bid, s1_found=1, s1_bbox_json=json.dumps(s1), s1_confidence=conf,
                                 s1_desc=desc, state="r1")
            else:
                note = (f"parse_error({err})" if obj is None
                        else ("abstained(not_found)" if not found else "guardrail_fallback:invalid_coarse_box"))
                store.update_box(self.conn, bid, s1_found=0, s1_confidence=conf, s1_desc=desc, guardrail_note=note,
                                 final_bbox_json="", state="final")
            return
        crop = json.loads(row["crop_box_json"]) if row["crop_box_json"] else None
        if stage == "R1":
            fallback = json.loads(row["work_bbox_json"] if row["mode"] == "refine" else row["s1_bbox_json"])
            if obj is None:
                action, r1, note = "keep", fallback, f"parse_error({err})"
            else:
                action = str(obj.get("action", "keep")).strip().lower()
                if action == "keep":
                    r1, note = fallback, "ok(keep)"
                else:
                    r1, note = geo.validate_and_map_box(obj.get("refined_box_100"), crop, w, h, fallback)
            if self.cfg.sam_env:  # v7 confirmed configuration E1: R1 -> SAM, R2 skipped
                store.update_box(self.conn, bid, r1_action=action, r1_bbox_json=json.dumps(r1), r1_confidence=conf,
                                 r1_reason=reason, guardrail_note=note, r2_action="skipped(sam)",
                                 final_bbox_json=json.dumps(r1), state="final")
            else:
                store.update_box(self.conn, bid, r1_action=action, r1_bbox_json=json.dumps(r1), r1_confidence=conf,
                                 r1_reason=reason, guardrail_note=note, state="r2")
            return
        r1 = json.loads(row["r1_bbox_json"])
        note = row["guardrail_note"] or "ok"
        if obj is None:
            action, final = "pass", r1
            note = f"{note};r2:parse_error({err})"
        else:
            action = str(obj.get("action", "pass")).strip().lower()
            if action == "adjust":
                final, g2 = geo.validate_and_map_box(obj.get("final_box_100"), crop, w, h, r1)
                note = f"{note};r2:{g2}"
            else:
                final = r1
        store.update_box(self.conn, bid, r2_action=action, r2_edges_json=json.dumps((obj or {}).get("edges", {}), ensure_ascii=False),
                         r2_confidence=conf, r2_reason=reason, final_bbox_json=json.dumps(final), guardrail_note=note,
                         state="final")

    def advance(self) -> dict:
        limiter = RateLimiter(self.cfg.rpm)
        pending: dict[str, Request] = {}
        errors: list = []
        passes = 0
        while True:
            rows = self.conn.execute(
                "SELECT b.*, i.path AS img_path, i.width AS img_width, i.height AS img_height FROM boxes b"
                " JOIN images i ON i.image_id = b.image_id WHERE b.state IN ('s1','r1','r2') ORDER BY b.box_id").fetchall()
            if not rows:
                break
            reqs = [self._build_request(r) for r in rows]
            self.conn.commit()
            rows = {r["box_id"]: r for r in self.conn.execute(
                "SELECT b.*, i.path AS img_path, i.width AS img_width, i.height AS img_height FROM boxes b"
                " JOIN images i ON i.image_id = b.image_id WHERE b.state IN ('s1','r1','r2')").fetchall()}
            results, pend, errs = self._execute(reqs, limiter)
            errors.extend(errs)
            changed = 0
            for rq in reqs:
                if rq.key in results:
                    self._apply(rows[rq.box_id], rq.stage, results[rq.key])
                    changed += 1
                    pending.pop(rq.box_id, None)
            for rq in pend:
                pending[rq.box_id] = rq
            self.conn.commit()
            passes += 1
            if changed == 0:
                break
        return {"pending": list(pending.values()), "errors": errors, "passes": passes}

    # ------------------------------------------------------------------ finalize & triage
    def finalize(self) -> dict:
        rows = self.conn.execute(
            "SELECT b.*, i.path AS img_path, i.width AS img_width, i.height AS img_height, i.frame_index"
            " FROM boxes b JOIN images i ON i.image_id = b.image_id WHERE b.state = 'final'").fetchall()
        boxes = []
        for r in rows:
            d = box_dict(r)
            d["img_width"], d["img_height"], d["frame_index"] = r["img_width"], r["img_height"], r["frame_index"]
            boxes.append(d)
            final, ref = d["final_bbox"], d["ref_bbox"]
            metrics = {}
            if final and ref:
                metrics = {"iou_with_ref": geo.box_iou(final, ref),
                           "area_ratio": round(geo.area(final) / max(1.0, geo.area(ref)), 4),
                           "center_shift_px": geo.center_distance(final, ref)}
            cmp_p = self.cfg.workdir / "review" / "compare" / f"{r['file_stem']}.jpg"
            ctx_p = self.cfg.workdir / "review" / "context" / f"{r['file_stem']}.jpg"
            if r["route"] != "protected" and not cmp_p.is_file():
                render.render_review_images(self._image(r), d["orig_bbox"] if r["mode"] == "refine" and r["route"] != "p0" else ref,
                                            final, cmp_p, ctx_p, r["label"],
                                            "Red=Original" if r["mode"] == "refine" else "Red=Stage-1 coarse")
            store.update_box(self.conn, r["box_id"], **metrics,
                             compare_path=cmp_p.relative_to(self.cfg.workdir).as_posix() if cmp_p.is_file() else "",
                             context_path=ctx_p.relative_to(self.cfg.workdir).as_posix() if ctx_p.is_file() else "")
        verdicts = triage_all(boxes, self.cfg.triage)
        for bid, (flag, reasons, status) in verdicts.items():
            store.update_box(self.conn, bid, needs_review=flag, review_reasons_json=json.dumps(reasons), status=status)
        self.conn.commit()
        return {"final": len(boxes), "needs_review": sum(v[0] for v in verdicts.values())}

    # ------------------------------------------------------------------ local client queue
    # ------------------------------------------------------------------ optional SAM 2.1 snapping
    def sam_stage(self, snapper) -> dict:
        """v7 rule E1 (confirmed on held-out set 3): SAM 2.1 runs on every finished VLM box (prompt = VLM box);
        only boxes the VLM itself changed in R1 (``r1_action == refine``) take the guarded SAM box
        (IoU >= 0.70); boxes the VLM kept stay untouched. The agreement IoU(SAM, VLM) feeds triage."""
        from .sam_snap import KEYFRAME_MIN_IOU, apply_keyframe_offsets, guarded, keyframe_offsets

        rows = self.conn.execute(
            "SELECT b.box_id, b.final_bbox_json, b.r1_action, b.track_key, i.path, i.frame_index, i.width, i.height"
            " FROM boxes b JOIN images i ON i.image_id = b.image_id"
            " WHERE b.state = 'final' AND b.route = 'vlm' AND b.final_bbox_json != '' AND b.sam_json = ''"
            " ORDER BY b.box_id").fetchall()
        if not rows:
            return {"snapped": 0, "accepted": 0, "keyframe_calibrated": 0}
        reqs = [{"id": r["box_id"], "image": r["path"], "prompt": json.loads(r["final_bbox_json"])} for r in rows]
        eligible = {r["box_id"]: r["r1_action"] == "refine" for r in rows}
        kf_for = self._keyframes_for(rows, eligible) if self.cfg.sam_keyframe_calib else {}
        kf_reqs = {f"kf:{k['box_id']}": {"id": f"kf:{k['box_id']}", "image": k["path"], "prompt": json.loads(k["final_bbox_json"])}
                   for ks in kf_for.values() for k in ks}
        self.log(f"[sam] {len(reqs)} box(es) -> SAM 2.1 ({snapper.device}); {sum(eligible.values())} eligible for snapping"
                 + (f"; {len(kf_for)} tiny box(es) with {len(kf_reqs)} keyframe(s) for calibration" if kf_for else ""))
        res = snapper.snap(reqs + list(kf_reqs.values()), self.cfg.workdir / "sam")
        accepted = calibrated = 0
        for rq, r in zip(reqs, rows):
            out = res.get(rq["id"])
            if out is None:
                continue
            snapped, acc, agree = guarded(rq["prompt"], out.get("sam_box"))
            use = acc and eligible[rq["id"]]
            accepted += int(use)
            final, calib = (snapped if use else rq["prompt"]), None
            if use and rq["id"] in kf_for:  # v7 round-5 rule A1
                offs, used = [], []
                for k in kf_for[rq["id"]]:
                    human = json.loads(k["final_bbox_json"])
                    kb = (res.get(f"kf:{k['box_id']}") or {}).get("sam_box")
                    if kb and geo.box_iou(kb, human) >= KEYFRAME_MIN_IOU:
                        offs.append(keyframe_offsets(human, kb))
                        used.append(k["box_id"])
                if offs:
                    mo = [sum(o[i] for o in offs) / len(offs) for i in range(4)]
                    final = geo.clamp_xyxy(apply_keyframe_offsets(snapped, mo), r["width"], r["height"])
                    calib = {"keyframes": used, "offsets": [round(v, 4) for v in mo], "sam_box_before": snapped}
                    calibrated += 1
            sam_info = {"sam_box": out.get("sam_box"), "score": out.get("score"), "agreement": round(agree, 4),
                        "eligible": eligible[rq["id"]], "accepted": use, "device": snapper.meta.get("device", "")}
            if calib:
                sam_info["keyframe_calib"] = calib
            store.update_box(self.conn, rq["id"], vlm_bbox_json=json.dumps(rq["prompt"]),
                             final_bbox_json=json.dumps(final), sam_json=json.dumps(sam_info))
            cmp_p = self.cfg.workdir / "review" / "compare" / f"{self._stem(rq['id'])}.jpg"
            if cmp_p.is_file():
                cmp_p.unlink()  # re-render with the snapped box
        self.conn.commit()
        self.log(f"[sam] accepted {accepted}/{len(reqs)} (guard IoU >= 0.70), device={snapper.meta.get('device')}"
                 + (f"; keyframe-calibrated {calibrated}" if self.cfg.sam_keyframe_calib else ""))
        return {"snapped": len(reqs), "accepted": accepted, "keyframe_calibrated": calibrated}

    def sam3_stage(self, runner) -> dict:
        """Geometry without an LLM (``--geometry sam3``): SAM 3 text-prompted instances + the v10 triage rule
        (sam3_geometry.py). Takes VLM-routed refine boxes (state r1) and zero-box tasks (state s1) to final."""
        from .sam3_geometry import decide_refine, decide_zero_box

        rows = self.conn.execute(
            "SELECT b.*, i.path AS img_path FROM boxes b JOIN images i ON i.image_id = b.image_id"
            " WHERE b.route = 'vlm' AND b.state IN ('s1', 'r1') ORDER BY b.box_id").fetchall()
        if not rows:
            return {}
        reqs = [{"id": r["box_id"], "image": r["img_path"], "label": r["label"],
                 "coarse": json.loads(r["work_bbox_json"]) if r["mode"] == "refine" else None} for r in rows]
        self.log(f"[sam3] {len(reqs)} box(es) -> SAM 3 ({runner.model}, device {runner.device})")
        res = runner.run(reqs, self.cfg.workdir / "sam3")
        counts: dict[str, int] = {}
        for rq, r in zip(reqs, rows):
            out = res.get(rq["id"])
            if out is None:
                continue  # left unfinished: the next run asks SAM 3 again
            inst = out.get("instances", [])
            if r["mode"] == "refine":
                d, box, info = decide_refine(inst, rq["coarse"])
                fields = {"r1_action": {"KEEP": "keep", "REPLACE": "refine"}.get(d, "review"),
                          "r1_bbox_json": json.dumps(box), "final_bbox_json": json.dumps(box)}
            else:
                d, box, info = decide_zero_box(inst)
                fields = {"s1_found": 1 if box else 0, "s1_bbox_json": json.dumps(box) if box else "",
                          "r1_action": "found" if d == "FOUND" else "review",
                          "r1_bbox_json": json.dumps(box) if box else "", "final_bbox_json": json.dumps(box) if box else ""}
            sam_info = {"geometry": "sam3", "decision": d, **info, "device": runner.meta.get("device", "")}
            store.update_box(self.conn, r["box_id"], **fields, r2_action="skipped(sam3)", guardrail_note=f"sam3:{d.lower()}",
                             sam_json=json.dumps(sam_info), state="final")
            counts[d] = counts.get(d, 0) + 1
        self.conn.commit()
        self.log(f"[sam3] decisions {counts}; device={runner.meta.get('device')}, {runner.meta.get('seconds')} s")
        return counts

    def yolo_stage(self, runner) -> dict:
        """Geometry without an LLM (``--geometry yolo``): a trained YOLO detector + the KEEP / REPLACE / REVIEW rule
        of yolo_geometry.py. Takes VLM-routed refine boxes (state r1) and zero-box tasks (state s1) to final."""
        from .yolo_geometry import decide_refine, decide_zero_box

        rows = self.conn.execute(
            "SELECT b.*, i.path AS img_path FROM boxes b JOIN images i ON i.image_id = b.image_id"
            " WHERE b.route = 'vlm' AND b.state IN ('s1', 'r1') ORDER BY b.box_id").fetchall()
        if not rows:
            return {}
        reqs = [{"id": r["box_id"], "image": r["img_path"], "label": r["label"],
                 "coarse": json.loads(r["work_bbox_json"]) if r["mode"] == "refine" else None} for r in rows]
        self.log(f"[yolo] {len(reqs)} box(es) -> YOLO ({Path(runner.weights).name}, {runner.crop_mode}, "
                 f"imgsz {runner.imgsz}, device {runner.device})")
        res = runner.run(reqs, self.cfg.workdir / "yolo")
        counts: dict[str, int] = {}
        for rq, r in zip(reqs, rows):
            out = res.get(rq["id"])
            if out is None:
                continue  # left unfinished: the next run asks the detector again
            inst = out.get("instances", [])
            if r["mode"] == "refine":
                d, box, info = decide_refine(inst, rq["coarse"], runner.conf)
                fields = {"r1_action": {"KEEP": "keep", "REPLACE": "refine"}.get(d, "review"),
                          "r1_bbox_json": json.dumps(box), "final_bbox_json": json.dumps(box)}
            else:
                d, box, info = decide_zero_box(inst, runner.conf)
                fields = {"s1_found": 1 if box else 0, "s1_bbox_json": json.dumps(box) if box else "",
                          "r1_action": "found" if d == "FOUND" else "review",
                          "r1_bbox_json": json.dumps(box) if box else "", "final_bbox_json": json.dumps(box) if box else ""}
            info = {**info, "crop_box": out.get("crop_box")}
            geo_info = {"geometry": "yolo", "decision": d, **info, "device": runner.meta.get("device", "")}
            store.update_box(self.conn, r["box_id"], **fields, r2_action="skipped(yolo)", guardrail_note=f"yolo:{d.lower()}",
                             sam_json=json.dumps(geo_info), state="final")
            counts[d] = counts.get(d, 0) + 1
        self.conn.commit()
        self.log(f"[yolo] decisions {counts}; device={runner.meta.get('device')}, {runner.meta.get('seconds')} s")
        return counts

    def _keyframes_for(self, rows, eligible) -> dict[str, list]:
        """Nearest protected keyframe before and after (same track, <= keyframe_max_gap frames) for each tiny
        box that is eligible for snapping. Only sequences have track keys, so independent images never match."""
        by_track: dict[str, list] = {}
        for k in self.conn.execute(
                "SELECT b.box_id, b.track_key, b.final_bbox_json, i.path, i.frame_index FROM boxes b"
                " JOIN images i ON i.image_id = b.image_id"
                " WHERE b.route = 'protected' AND b.track_key != '' AND b.final_bbox_json != ''"):
            by_track.setdefault(k["track_key"], []).append(k)
        gap, out = self.cfg.keyframe_max_gap, {}
        for r in rows:
            if not (eligible[r["box_id"]] and r["track_key"] in by_track
                    and geo.short_side(json.loads(r["final_bbox_json"])) < self.cfg.triage.tiny_px):
                continue
            f = r["frame_index"]
            before = [k for k in by_track[r["track_key"]] if 0 < f - k["frame_index"] <= gap]
            after = [k for k in by_track[r["track_key"]] if 0 < k["frame_index"] - f <= gap]
            picked = ([max(before, key=lambda k: k["frame_index"])] if before else []) + \
                     ([min(after, key=lambda k: k["frame_index"])] if after else [])
            if picked:
                out[r["box_id"]] = picked
        return out

    def _stem(self, box_id: str) -> str:
        return self.conn.execute("SELECT file_stem FROM boxes WHERE box_id = ?", (box_id,)).fetchone()[0]

    def export_queue(self, pending: list[Request]) -> Path | None:
        if not pending:
            return None
        rnd = int(store.get_meta(self.conn, "queue_round", 0)) + 1
        qdir = self.cfg.workdir / "queue" / f"round_{rnd:03d}"
        (qdir / "prompts").mkdir(parents=True, exist_ok=True)
        items = sorted(pending, key=lambda r: r.key)
        random.Random(self.cfg.seed + rnd).shuffle(items)
        manifest = {}
        native_q = self.cfg.protocol == "qwen_native"
        for i, rq in enumerate(items, 1):
            alias = f"r{rnd:03d}_q{i:03d}"
            shutil.copyfile(rq.view_path, qdir / f"{alias}.jpg")
            self.conn.execute("INSERT OR REPLACE INTO queue_items(alias, round_name, request_key, stage) VALUES(?,?,?,?)",
                              (alias, qdir.name, rq.key, rq.stage))
            if native_q:  # the native prompt carries the candidate box, so every request has its own prompt text
                (qdir / "prompts" / f"{alias}.txt").write_text(rq.prompt, encoding="utf-8")
                pfile = f"prompts/{alias}.txt"
            else:
                pfile = f"prompts/{rq.prompt_file}"
            manifest[alias] = {"image": f"{alias}.jpg", "stage": rq.stage, "target_class": rq.label,
                               "prompt_file": pfile}
        if not native_q:
            for fname in PROMPT_FILES.values():
                shutil.copyfile(PROMPTS_DIR / fname, qdir / "prompts" / fname)
        (qdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (qdir / "answers_template.json").write_text(json.dumps({a: None for a in manifest}, indent=2), encoding="utf-8")
        (qdir / "README.txt").write_text(
            "Local-client queue. For every alias in manifest.json: open <alias>.jpg, follow prompts/<prompt_file>\n"
            "for its stage (S1 zero-box locate / R1 ruler refine / R2 verify) and target_class, then write the JSON\n"
            "object into answers.json as {\"<alias>\": {...}}. Import with:\n"
            "  python v5_prod_pipeline/aqe.py import --workdir <workdir> --answers <this folder>/answers.json\n",
            encoding="utf-8")
        store.set_meta(self.conn, "queue_round", rnd)
        self.conn.commit()
        return qdir

    def warm_cache_from(self, other_db: Path) -> int:
        """Use finished VLM answers of another run as a read-only secondary cache. Keys are content hashes
        of (stage, provider, prompt, rendered view), so only byte-identical requests can match; an answer
        is copied into this run only when a request actually uses it. Returns the answers available."""
        other = Path(other_db).resolve()
        if not other.is_file():
            raise FileNotFoundError(f"warm-cache database not found: {other}")
        src = sqlite3.connect(f"{other.as_uri()}?mode=ro", uri=True)  # read-only: never touch the other run
        src.row_factory = sqlite3.Row
        try:
            self._warm = {r["request_key"]: dict(r) for r in
                          src.execute("SELECT * FROM vlm_calls WHERE status = 'done'").fetchall()}
        finally:
            src.close()
        return len(self._warm)

    def _from_warm(self, req: "Request") -> str | None:
        r = getattr(self, "_warm", {}).get(req.key)
        if r is None:
            return None
        store.upsert_call(self.conn, req.key, box_id=req.box_id, stage=req.stage, provider=r["provider"],
                          view_path=str(req.view_path), prompt_file=r["prompt_file"], status="done",
                          response_text=r["response_text"], usage_json=r["usage_json"], latency_ms=r["latency_ms"],
                          attempts=0, error="")
        return r["response_text"]

    def import_answers(self, answers: dict) -> dict:
        ok, bad, unknown = 0, [], []
        for alias, obj in answers.items():
            row = self.conn.execute("SELECT * FROM queue_items WHERE alias = ?", (alias,)).fetchone()
            if row is None:
                unknown.append(alias)
                continue
            if obj is None:
                continue
            if isinstance(obj, str):
                parsed, err = parse_json_obj(obj)
                if parsed is None:
                    bad.append((alias, err))
                    continue
                obj = parsed
            protocol = (store.get_meta(self.conn, "config") or {}).get("protocol", "ruler")
            err = native.validate_answer(row["stage"], obj) if protocol == "qwen_native" else validate_answer(row["stage"], obj)
            if err:
                bad.append((alias, err))
                continue
            extra = {} if store.get_call(self.conn, row["request_key"]) else {"box_id": "", "stage": row["stage"]}
            store.upsert_call(self.conn, row["request_key"], status="done", error="",
                              response_text=json.dumps(obj, ensure_ascii=False), **extra)
            ok += 1
        self.conn.commit()
        return {"imported": ok, "invalid": bad, "unknown_alias": unknown}
