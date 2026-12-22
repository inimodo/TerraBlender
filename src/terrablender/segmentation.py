"""AI segmentation of windows and doors in rectified façade images.

A text-prompted open-vocabulary detector (Grounding DINO) proposes window and door boxes. SAM 2 then
segments each box, so the outline follows the actual opening, and boxes that do not contain a
compact opening (statues in niches, signs, reflections) can be rejected by their fill. Both models
are openly licensed (Apache 2.0) and run locally through PyTorch and Hugging Face Transformers, on a
CUDA device when one is available and on the CPU otherwise. Model weights are downloaded once into
the project's cache and reused afterwards, also without network access.

This module only depends on NumPy at import time: PyTorch and Transformers are optional and are
loaded when a segmenter is first used.
"""

from __future__ import annotations

import importlib.util
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DETECTOR = {"id": "IDEA-Research/grounding-dino-base", "name": "Grounding DINO (base)", "licence": "Apache-2.0"}
REFINER = {"id": "facebook/sam2.1-hiera-small", "name": "SAM 2.1 (small)", "licence": "Apache-2.0"}
PROMPT = "window. door."
BALCONY_PROMPT = "window. door. balcony."
DOWNLOAD_GB = 1.1
TILE_PX = 800                   # the detector's native input size
TILE_OVERLAP = 0.3
DEVICES = {"auto": "Automatic · selected GPUs, else CPU", "cpu": "CPU only",
           "cuda:0": "GPU 0", "cuda:1": "GPU 1"}
INSTALL_HINT = ("Install the optional AI packages: pip install \"terrablender[ai]\" "
                "(for NVIDIA GPUs, install PyTorch with CUDA from pytorch.org first).")


class Unavailable(RuntimeError):
    """PyTorch or Transformers is missing, or the models cannot be loaded."""


@dataclass
class Candidate:
    """One proposed opening in texture pixels (x right, y down, row 0 at the façade top)."""
    label: str                  # "window" or "door"
    box: tuple                  # x0, y0, x1, y1 (exclusive)
    score: float                # detector confidence
    fill: float = 1.0           # mask area / box area after SAM 2, 1 without refinement
    refined: bool = False


def installed() -> tuple[bool, str]:
    """Whether the optional AI packages are importable, without importing them (fast, safe in the UI)."""
    missing = [name for name in ("torch", "transformers") if importlib.util.find_spec(name) is None]
    if missing:
        return False, f"{' and '.join(missing)} not installed. {INSTALL_HINT}"
    return True, ""


def resolve_device(setting: str, project_devices=(), counter=[0]) -> str:
    """Torch device for a setting: "cpu", "cuda:N", or "auto" (the project's GPUs in turn, else CPU)."""
    import torch

    available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if setting == "cpu" or not available:
        return "cpu"
    if setting.startswith("cuda:"):
        index = int(setting.split(":", 1)[1])
        return f"cuda:{index}" if index < available else "cpu"
    choices = [int(index) for index in project_devices if 0 <= int(index) < available] or list(range(available))
    counter[0] += 1
    return f"cuda:{choices[counter[0] % len(choices)]}"


def tiles(width: int, height: int, size: int = TILE_PX, overlap: float = TILE_OVERLAP):
    """Overlapping windows (x0, y0, x1, y1) that cover an image at the detector's native scale."""
    def starts(length):
        if length <= size * 1.25:
            return [0], length
        step = int(size * (1 - overlap))
        values = list(range(0, length - size, step)) + [length - size]
        return sorted(set(values)), size
    xs, w = starts(width)
    ys, h = starts(height)
    return [(x, y, min(width, x + w), min(height, y + h)) for y in ys for x in xs]


def box_iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def merge(candidates: list[Candidate], iou: float = 0.5) -> list[Candidate]:
    """Non-maximum suppression across tiles and across window and door labels; drop window and door
    boxes that enclose several others. Balconies are merged among themselves only: a balcony box
    legitimately surrounds the doors and windows behind it."""
    balconies = [item for item in candidates if item.label == "balcony"]
    if balconies:
        others = [item for item in candidates if item.label != "balcony"]
        return merge(others, iou) + suppress(balconies, iou)
    kept = suppress(candidates, iou)
    return group_free(kept)


def suppress(candidates: list[Candidate], iou: float) -> list[Candidate]:
    kept = []
    for candidate in sorted(candidates, key=lambda item: -item.score):
        if all(box_iou(candidate.box, other.box) < iou for other in kept):
            kept.append(candidate)
    return kept


def suppress_boxes(found: list[dict], iou: float) -> list[dict]:
    """The strongest of overlapping {box, score, …} records."""
    kept = []
    for item in sorted(found, key=lambda item: -item["score"]):
        if all(box_iou(item["box"], other["box"]) < iou for other in kept):
            kept.append(item)
    return kept


def group_free(kept: list[Candidate]) -> list[Candidate]:
    def centre(item):
        return (item.box[0] + item.box[2]) / 2, (item.box[1] + item.box[3]) / 2

    def inside(point, outer):
        return outer[0] <= point[0] <= outer[2] and outer[1] <= point[1] <= outer[3]

    # A box around a group of windows (a whole bay or shop front) is not an opening itself.
    return [item for item in kept
            if sum(inside(centre(other), item.box) for other in kept if other is not item) < 2]


def load_model(processor_class, model_class, model_id, cache_dir, device, progress):
    """Processor and model from the project's cache; downloaded once when missing."""
    try:
        processor = processor_class.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        model = model_class.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
    except OSError:
        progress(f"Downloading {model_id} into the project cache (first use)")
        try:
            processor = processor_class.from_pretrained(model_id, cache_dir=cache_dir)
            model = model_class.from_pretrained(model_id, cache_dir=cache_dir)
        except OSError as error:
            raise Unavailable(f"Could not download {model_id}: {error}") from error
    return processor, model.to(device).eval()


class Segmenter:
    """Grounding DINO and SAM 2 on one device. Thread-safe: inference is serialised per device."""

    def __init__(self, device: str, cache_dir: Path, refine: bool = True, progress=lambda message: None):
        ok, reason = installed()
        if not ok:
            raise Unavailable(reason)
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device
        self.lock = threading.Lock()
        self.cache_dir = str(cache_dir)
        self.detector_processor, self.detector = self.load(
            AutoProcessor, AutoModelForZeroShotObjectDetection, DETECTOR["id"], progress)
        self.refiner = None
        if refine:
            from transformers import Sam2Model, Sam2Processor

            self.refiner_processor, self.refiner = self.load(Sam2Processor, Sam2Model, REFINER["id"], progress)

    def load(self, processor_class, model_class, model_id, progress):
        return load_model(processor_class, model_class, model_id, self.cache_dir, self.device, progress)

    def autocast(self):
        if self.device.startswith("cuda"):
            return self.torch.autocast("cuda", dtype=self.torch.float16)
        import contextlib
        return contextlib.nullcontext()

    def detect(self, rgb: np.ndarray, threshold: float = 0.27, batch: int = 4, prompt: str = PROMPT) -> list[Candidate]:
        """Window and door boxes in an RGB image, detected per tile at native scale and merged."""
        from PIL import Image

        height, width = rgb.shape[:2]
        windows = tiles(width, height)
        found = []
        with self.lock, self.torch.inference_mode(), self.autocast():
            for start in range(0, len(windows), batch):
                group = windows[start:start + batch]
                images = [Image.fromarray(np.ascontiguousarray(rgb[y0:y1, x0:x1])) for x0, y0, x1, y1 in group]
                inputs = self.detector_processor(images=images, text=[prompt] * len(images),
                                                 return_tensors="pt", padding=True).to(self.device)
                outputs = self.detector(**inputs)
                results = self.detector_processor.post_process_grounded_object_detection(
                    outputs, inputs.input_ids, threshold=threshold, text_threshold=threshold,
                    target_sizes=[image.size[::-1] for image in images])
                for (x0, y0, x1, y1), result in zip(group, results):
                    labels = result["text_labels"] if "text_labels" in result else result["labels"]
                    for box, score, label in zip(result["boxes"].float().tolist(), result["scores"].float().tolist(),
                                                 labels):
                        bx0, by0, bx1, by1 = box
                        # Boxes cut by an inner tile border are found whole in the overlapping tile.
                        margin = 3
                        if (bx0 < margin and x0 > 0) or (by0 < margin and y0 > 0) or \
                                (bx1 > x1 - x0 - margin and x1 < width) or (by1 > y1 - y0 - margin and y1 < height):
                            continue
                        label = str(label)
                        kind = "balcony" if "balcon" in label else "door" if "door" in label else "window"
                        found.append(Candidate(kind, (int(round(bx0 + x0)), int(round(by0 + y0)),
                                                      int(round(bx1 + x0)), int(round(by1 + y0))), float(score)))
        return merge(found)

    def refine(self, rgb: np.ndarray, candidates: list[Candidate], batch: int = 32) -> list[Candidate]:
        """Tighten each box to the SAM 2 mask of its opening and record how much of the box it fills."""
        # Balconies are not compact openings: their box (railing and slab) is used as detected.
        kept = [item for item in candidates if item.label == "balcony"]
        candidates = [item for item in candidates if item.label != "balcony"]
        if self.refiner is None or not candidates:
            return candidates + kept
        from PIL import Image

        image = Image.fromarray(np.ascontiguousarray(rgb))
        refined = []
        with self.lock, self.torch.inference_mode(), self.autocast():
            for start in range(0, len(candidates), batch):
                group = candidates[start:start + batch]
                inputs = self.refiner_processor(images=image, input_boxes=[[list(item.box) for item in group]],
                                                return_tensors="pt").to(self.device)
                outputs = self.refiner(**inputs, multimask_output=False)
                masks = self.refiner_processor.post_process_masks(outputs.pred_masks.float().cpu(),
                                                                  inputs["original_sizes"].cpu())[0]
                for item, mask in zip(group, masks[:, 0].numpy()):
                    refined.append(tighten(item, mask))
        return refined + kept


def tighten(candidate: Candidate, mask: np.ndarray) -> Candidate:
    """The candidate with its box shrunk to the mask's extent inside the box and the mask's fill."""
    x0, y0, x1, y1 = candidate.box
    inside = mask[max(0, y0):y1, max(0, x0):x1]
    if inside.size == 0 or not inside.any():
        return Candidate(candidate.label, candidate.box, candidate.score, 0.0, True)
    # Ignore thin mask spurs: a column or row belongs to the opening when it is mostly masked.
    columns = np.nonzero(inside.mean(axis=0) > 0.35)[0]
    rows = np.nonzero(inside.mean(axis=1) > 0.35)[0]
    if not len(columns) or not len(rows):
        return Candidate(candidate.label, candidate.box, candidate.score, float(inside.mean()), True)
    box = (x0 + int(columns[0]), y0 + int(rows[0]), x0 + int(columns[-1]) + 1, y0 + int(rows[-1]) + 1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    original = (x1 - x0) * (y1 - y0)
    if area < 0.5 * original:
        box = candidate.box     # SAM picked a part (a pane, a shutter): keep the detector's outline
    fill = float(inside.sum()) / max(1, original)
    return Candidate(candidate.label, box, candidate.score, round(fill, 3), True)


_SEGMENTERS: dict = {}
_GUARD = threading.Lock()


def segmenter(device: str, cache_dir: Path, refine: bool = True, progress=lambda message: None) -> Segmenter:
    """A shared segmenter per device and cache, loaded on first use and kept for the worker's lifetime."""
    key = (device, str(cache_dir), refine)
    with _GUARD:
        if key not in _SEGMENTERS:
            _SEGMENTERS[key] = Segmenter(device, Path(cache_dir), refine, progress)
        return _SEGMENTERS[key]


def model_record(refine: bool, device: str, prompt: str = PROMPT) -> dict:
    models = [DETECTOR] + ([REFINER] if refine else [])
    return {"models": [dict(model) for model in models], "device": device, "prompt": prompt}
