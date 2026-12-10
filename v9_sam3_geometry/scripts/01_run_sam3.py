"""Run SAM 3 (text prompt = the box's class label) on every VLM-routed box of the v8 exam. No GT is read here.

    <sam3-env>\\Scripts\\python.exe v9_sam3_geometry/scripts/01_run_sam3.py
    ... 01_run_sam3.py --images a.jpg b.jpg --label "traffic light" --out <file>     (smoke test on other images)
    ... 01_run_sam3.py --input-dir <set>/input/images --set-name <name> --out <file>  (a question folder, e.g. v10)

Items come from the original Claude runs (<module>/runs/<set>_r1): image, label, mode and the coarse box
(refine items: the injected coarse box; zero-box items: none). Every instance with score >= --keep (default 0.05)
is stored as {box: [x1, y1, x2, y2] in pixels, score}; selection with the pre-registered threshold happens in
02_eval.py. Weights: Hugging Face facebook/sam3 (gated, SAM License); set HF_HUB_CACHE to keep them off C:.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

V9 = Path(__file__).resolve().parent.parent
REPO = V9.parent
sys.path.insert(0, str(REPO / "v8_local_vlm" / "scripts"))
from lvlm_common import SETS, claude_run, ro  # noqa: E402


def exam_items():
    for name in SETS:
        conn = ro(claude_run(name) / "run.sqlite")
        try:
            rows = conn.execute("SELECT b.box_id, b.mode, b.label, b.work_bbox_json, i.path, i.rel_path FROM boxes b "
                                "JOIN images i ON i.image_id = b.image_id WHERE b.route = 'vlm' ORDER BY b.box_id").fetchall()
        finally:
            conn.close()
        for r in rows:
            yield {"set": name, "box_id": r["box_id"], "image": Path(r["rel_path"]).name, "path": r["path"],
                   "label": r["label"], "mode": r["mode"],
                   "coarse": json.loads(r["work_bbox_json"]) if r["mode"] == "refine" else None}


def folder_items(input_dir: Path, set_name: str):
    """X-AnyLabeling question folder: one target shape per image (protected neighbours carry flags.aqe_skip).
    Reads only the coarse box and the label, never ground truth."""
    for jp in sorted(Path(input_dir).glob("*.json")):
        doc = json.loads(jp.read_text(encoding="utf-8"))
        tgt = [s for s in doc["shapes"] if not (s.get("flags") or {}).get("aqe_skip")]
        if len(tgt) != 1:
            raise ValueError(f"{jp.name}: expected one target shape, found {len(tgt)}")
        xs = [p[0] for p in tgt[0]["points"]]
        ys = [p[1] for p in tgt[0]["points"]]
        img = jp.with_name(doc.get("imagePath") or jp.with_suffix(".jpg").name)
        yield {"set": set_name, "box_id": jp.stem, "image": img.name, "path": str(img), "label": tgt[0]["label"],
               "mode": "refine", "coarse": [min(xs), min(ys), max(xs), max(ys)]}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/sam3")
    ap.add_argument("--keep", type=float, default=0.05, help="store instances with score >= this")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--images", nargs="*", help="smoke test: these image files instead of the exam")
    ap.add_argument("--label", default=None, help="text prompt for --images")
    ap.add_argument("--input-dir", default=None, help="question folder (X-AnyLabeling JSON + images) instead of the exam")
    ap.add_argument("--set-name", default="folder", help="set name recorded for --input-dir items")
    ap.add_argument("--out", default=str(V9 / "results" / "sam3_outputs.json"))
    args = ap.parse_args()

    import torch
    import transformers
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    t0 = time.time()
    model = Sam3Model.from_pretrained(args.model, dtype=dtype).to(dev).eval()
    proc = Sam3Processor.from_pretrained(args.model)
    load_s = time.time() - t0
    if args.images:
        todo = [{"set": "smoke", "box_id": Path(p).stem, "image": Path(p).name, "path": p, "label": args.label,
                 "mode": "smoke", "coarse": None} for p in args.images]
    elif args.input_dir:
        todo = list(folder_items(Path(args.input_dir), args.set_name))
    else:
        todo = list(exam_items())
    if args.limit:
        todo = todo[: args.limit]

    out = []
    for n, it in enumerate(todo, 1):
        img = Image.open(it["path"]).convert("RGB")
        t1 = time.time()
        inputs = proc(images=img, text=it["label"], return_tensors="pt").to(dev)
        for k, v in list(inputs.items()):
            if hasattr(v, "is_floating_point") and v.is_floating_point():
                inputs[k] = v.to(dtype)
        with torch.inference_mode():
            outputs = model(**inputs)
        res = proc.post_process_instance_segmentation(outputs, threshold=args.keep, mask_threshold=0.5,
                                                      target_sizes=[[img.height, img.width]])[0]
        if dev == "cuda":
            torch.cuda.synchronize()
        inst = [{"box": [round(float(v), 1) for v in b], "score": round(float(s), 4)}
                for b, s in zip(res["boxes"].float().cpu().tolist(), res["scores"].float().cpu().tolist())]
        inst.sort(key=lambda d: -d["score"])
        out.append({**{k: it[k] for k in ("set", "box_id", "image", "label", "mode", "coarse")},
                    "instances": inst, "seconds": round(time.time() - t1, 3)})
        print(f"[{n}/{len(todo)}] {it['set']} {it['image']} '{it['label']}': {len(inst)} instance(s), "
              f"top {inst[0]['score'] if inst else '-'} in {out[-1]['seconds']:.2f}s", flush=True)

    meta = {"model": args.model, "device": dev, "dtype": str(dtype), "keep": args.keep, "load_s": round(load_s, 1),
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "", "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == "cuda" else None}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"meta": meta, "items": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("meta:", json.dumps(meta, ensure_ascii=False))
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
