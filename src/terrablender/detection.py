"""Finds street objects in photographs and orthophotos with local open-vocabulary detectors.

The detector is chosen per placement plan. Results are cached per image in the project, so compiling a plan
again only looks at new images. PyTorch and Transformers are optional, as for the façade segmentation.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

import numpy as np

from .project import write_json
from .segmentation import REFINER, TILE_PX, Unavailable, installed, load_model, suppress_boxes, tiles

DETECTORS = {
    "standard": {"id": "IDEA-Research/grounding-dino-base", "name": "Grounding DINO base", "licence": "Apache-2.0",
                 "note": "0.9 GB download, about 3 GB VRAM"},
    "large": {"id": "openmmlab-community/mm_grounding_dino_large_all", "name": "MM Grounding DINO large",
              "licence": "Apache-2.0", "note": "1.4 GB download, about 6 GB VRAM, finds more"},
}
CACHE_VERSION = 1
KEEP_SCORE = 0.22           # everything above is cached; the plan applies its own threshold


class Detector:
    """One detector on one device; inference is serialised."""

    def __init__(self, key: str, device: str, cache_dir: Path, progress=lambda message: None):
        ok, reason = installed()
        if not ok:
            raise Unavailable(reason)
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch, self.key, self.device, self.cache_dir = torch, key, device, str(cache_dir)
        self.lock, self.refiner = threading.Lock(), None
        self.processor, self.model = load_model(AutoProcessor, AutoModelForZeroShotObjectDetection, DETECTORS[key]["id"],
                                                self.cache_dir, device, progress)

    def autocast(self):
        import contextlib

        return self.torch.autocast("cuda", dtype=self.torch.float16) if self.device.startswith("cuda") \
            else contextlib.nullcontext()

    def find(self, rgb: np.ndarray, prompt: str, classify, check_cancel=lambda: None, tile: int = TILE_PX) -> list[dict]:
        """Objects as {category, box, score} in pixels. ``classify`` maps a detected phrase to a category."""
        from PIL import Image

        height, width = rgb.shape[:2]
        found = []
        for x0, y0, x1, y1 in tiles(width, height, tile):
            check_cancel()
            image = Image.fromarray(np.ascontiguousarray(rgb[y0:y1, x0:x1]))
            with self.lock, self.torch.inference_mode(), self.autocast():
                inputs = self.processor(images=[image], text=[prompt], return_tensors="pt").to(self.device)
                result = self.processor.post_process_grounded_object_detection(
                    self.model(**inputs), inputs.input_ids, threshold=KEEP_SCORE, text_threshold=KEEP_SCORE,
                    target_sizes=[(y1 - y0, x1 - x0)])[0]
            labels = result["text_labels"] if "text_labels" in result else result["labels"]
            for box, score, label in zip(result["boxes"].float().tolist(), result["scores"].float().tolist(), labels):
                category = classify(str(label))
                a, b, c, d = box
                cut = (a < 3 and x0 > 0) or (b < 3 and y0 > 0) or (c > x1 - x0 - 3 and x1 < width) or \
                    (d > y1 - y0 - 3 and y1 < height)
                if category and not cut and c - a > 2 and d - b > 2:
                    found.append({"category": category, "box": [round(a + x0, 1), round(b + y0, 1), round(c + x0, 1),
                                                                round(d + y0, 1)], "score": round(score, 4)})
        return suppress_boxes(found, 0.5)

    def masks(self, rgb: np.ndarray, boxes: list) -> list[np.ndarray]:
        """The outline of the object in each box as a boolean image, from SAM 2."""
        from PIL import Image
        from transformers import Sam2Model, Sam2Processor

        result = []
        with self.lock:
            if self.refiner is None:
                self.refiner_processor, self.refiner = load_model(Sam2Processor, Sam2Model, REFINER["id"], self.cache_dir,
                                                                  self.device, lambda message: None)
            image = Image.fromarray(np.ascontiguousarray(rgb))
            for start in range(0, len(boxes), 32):
                with self.torch.inference_mode(), self.autocast():
                    inputs = self.refiner_processor(images=image, input_boxes=[boxes[start:start + 32]],
                                                    return_tensors="pt").to(self.device)
                    outputs = self.refiner(**inputs, multimask_output=False)
                    masks = self.refiner_processor.post_process_masks(outputs.pred_masks.float().cpu(),
                                                                      inputs["original_sizes"].cpu())[0]
                result += [mask.astype(bool) for mask in masks[:, 0].numpy()]
        return result

    def angles(self, rgb: np.ndarray, boxes: list) -> list:
        """The long axis of the object in each box, as (angle in pixel space, length, width), or None: the
        smallest rectangle around the object's outline."""
        import cv2

        result = []
        for mask in self.masks(rgb, boxes) if boxes else []:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                result.append(None)
                continue
            corners = cv2.boxPoints(cv2.minAreaRect(max(contours, key=cv2.contourArea)))
            long, short = sorted((corners[1] - corners[0], corners[2] - corners[1]), key=lambda side: -np.hypot(*side))
            result.append((float(np.arctan2(long[1], long[0])), float(np.hypot(*long)), float(np.hypot(*short))))
        return result


def cached(directory: Path, detector: str, name: str, prompt: str, compute) -> list[dict]:
    """The detections of one image from the project's cache, computed when missing."""
    key = hashlib.sha256(json.dumps([CACHE_VERSION, DETECTORS[detector]["id"], name, prompt]).encode()).hexdigest()[:32]
    path = directory / f"{key}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["found"]
    except (OSError, ValueError, KeyError):
        pass
    found = compute()
    directory.mkdir(parents=True, exist_ok=True)
    write_json(path, {"image": name, "detector": DETECTORS[detector]["id"], "prompt": prompt, "found": found})
    return found


_DETECTORS: dict = {}
_GUARD = threading.Lock()


def detector(key: str, device: str, cache_dir: Path, progress) -> Detector:
    with _GUARD:
        identity = key, device, str(cache_dir)
        if identity not in _DETECTORS:
            _DETECTORS[identity] = Detector(key, device, cache_dir, progress)
        return _DETECTORS[identity]


def release() -> None:
    """Free the detectors' memory after a plan has been compiled."""
    with _GUARD:
        if _DETECTORS:
            _DETECTORS.clear()
            import gc

            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def devices(setting: str, project_devices=()) -> list[str]:
    """All devices to use at once: the project's GPUs, one named device, or the CPU."""
    import torch

    available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if setting == "cpu" or not available:
        return ["cpu"]
    if setting.startswith("cuda:"):
        return [setting if int(setting.split(":")[1]) < available else "cuda:0"]
    return [f"cuda:{index}" for index in ([int(i) for i in project_devices if 0 <= int(i) < available] or range(available))]
