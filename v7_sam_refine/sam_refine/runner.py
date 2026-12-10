"""SAM 2.1 box-prompt runner (needs the isolated env from env/setup_sam_env.py: torch + sam2).

One image embedding per image, several box prompts per image. Device "auto" picks CUDA when the
installed torch build sees a GPU (e.g. the laptop RTX 4060), otherwise CPU.
"""

from __future__ import annotations

import time

import numpy as np

from .postprocess import mask_to_box

CONFIG = "configs/sam2.1/sam2.1_hiera_t.yaml"


class SamBoxRefiner:
    def __init__(self, checkpoint: str, config: str = CONFIG, device: str = "auto"):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.gpu_name = torch.cuda.get_device_name(0) if device == "cuda" else ""
        t0 = time.perf_counter()
        self.model = build_sam2(config, checkpoint, device=device)
        self.predictor = SAM2ImagePredictor(self.model)
        self.load_s = round(time.perf_counter() - t0, 2)

    def _sync(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def refine_image(self, rgb: np.ndarray, boxes: dict[str, list[float]], multimask: bool = False) -> dict:
        """rgb: HxWx3 uint8. boxes: {name: [x1,y1,x2,y2]} -> {name: {...}} plus timing.

        The single-mask result ("sam_box", multimask_output=False) is always produced and unchanged.
        With ``multimask=True`` a second call with multimask_output=True adds "multi": the box, score and
        area of each of SAM's 3 candidate masks (same post-processing), used by round-4 rules X2/X3.
        """
        out = {}
        with self.torch.inference_mode():
            t0 = time.perf_counter()
            self.predictor.set_image(rgb)
            self._sync()
            t_embed = time.perf_counter() - t0
            for name, box in boxes.items():
                t1 = time.perf_counter()
                prompt = np.asarray(box, dtype=np.float32)[None, :]
                masks, scores, _ = self.predictor.predict(box=prompt, multimask_output=False)
                self._sync()
                mask = np.asarray(masks[0]) > 0
                sam_box, stats = mask_to_box(mask)
                out[name] = {"prompt": [float(v) for v in box], "sam_box": sam_box, "score": round(float(scores[0]), 4),
                             **stats, "predict_ms": round((time.perf_counter() - t1) * 1000, 1)}
                if multimask:
                    mm, ms, _ = self.predictor.predict(box=prompt, multimask_output=True)
                    multi = []
                    for m, s in zip(mm, ms):
                        b, st = mask_to_box(np.asarray(m) > 0)
                        multi.append({"box": b, "score": round(float(s), 4), "area": st["area"]})
                    out[name]["multi"] = multi
        out["_timing"] = {"embed_ms": round(t_embed * 1000, 1)}
        return out

    def refine_window(self, rgb: np.ndarray, window, boxes: dict[str, list[float]]) -> dict:
        """Round 5: SAM on the square crop ``window`` (see zoom.py) instead of the whole image.

        Same single-mask call and post-processing as ``refine_image``; prompts and outputs are in full-image
        coordinates. Adds ``touches_border`` (mask reaches the crop edge) per prompt.
        """
        from .zoom import from_window, to_window, touches_border

        x0, y0, x1, y1 = (int(v) for v in window)
        crop = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        out = {}
        with self.torch.inference_mode():
            t0 = time.perf_counter()
            self.predictor.set_image(crop)
            self._sync()
            t_embed = time.perf_counter() - t0
            for name, box in boxes.items():
                t1 = time.perf_counter()
                prompt = np.asarray(to_window(box, window), dtype=np.float32)[None, :]
                masks, scores, _ = self.predictor.predict(box=prompt, multimask_output=False)
                self._sync()
                local, stats = mask_to_box(np.asarray(masks[0]) > 0)
                out[name] = {"prompt": [float(v) for v in box], "sam_box": from_window(local, window),
                             "score": round(float(scores[0]), 4), **stats,
                             "touches_border": touches_border(local, window),
                             "predict_ms": round((time.perf_counter() - t1) * 1000, 1)}
        out["_timing"] = {"embed_ms": round(t_embed * 1000, 1), "window": [x0, y0, x1, y1]}
        return out
