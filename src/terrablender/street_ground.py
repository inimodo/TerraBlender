"""Which pavement is it? Read from street photos.

From the air, paving slabs, asphalt and concrete look alike. Street photos show them from two metres away. The ground in
front of each camera is turned into a top-down picture of known size, and an image-text model names its surface. Many
photos vote on every street, on the pavements and on each mapped path or square. The clearest patches are kept: the
material generator uses them to give a material the look it has in this place.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image, ImageOps

from . import models
from .facades import camera_for, measured_tilt
from .project import Project, write_json
from .street_imagery import merge_catalogues, photo_positions

MODEL_ID = "google/siglip2-base-patch16-256"
CACHE_VERSION = 1
PATCH_M, PATCH_PX = 2.4, 384
DISTANCES = (3.2, 5.4)
BEARINGS = 12                       # patches around a panorama
MAX_PHOTOS = 400
PATTERNS = {"blocks": ("pavement of many small rectangular paving blocks, each as small as a brick", "small interlocking concrete pavers"),
            "slabs": ("pavement of medium square concrete slabs", "a grid of square paving tiles"),
            "plates": ("pavement of a few very large smooth concrete plates with long joints", "huge stone slabs")}
NAMES = {
    "asphalt": ("smooth grey asphalt road surface", "asphalt pavement seen from above", "tarmac"),
    "paving": ("square concrete paving slabs sidewalk", "paving stones with joints seen from above", "sidewalk tiles"),
    "sett": ("cobblestone street of small stone setts", "granite cobbles seen from above"),
    "concrete": ("large smooth cast concrete slab ground", "plain concrete floor"),
    "gravel": ("gravel path with small stones", "compacted gravel ground"),
    "ballast": ("railway track ballast of crushed stones",),
    "sand": ("sand ground",),
    "soil": ("bare earth ground", "dirt and mud"),
    "grass": ("green grass lawn from above", "grass on the ground"),
    "planting": ("ground cover plants and bushes", "flower bed with mulch"),
    # Things that are not ground; such patches do not vote.
    "-": ("a car", "a bicycle or motorcycle helmet close to the camera", "a person", "a wall of a building", "blurred image",
          "a car hood", "legs and shoes", "a metal grate or manhole cover", "white painted road marking", "a bench or railing"),
}


def ready() -> tuple[bool, str]:
    missing = [name for name in ("torch", "transformers") if importlib.util.find_spec(name) is None]
    return (False, f"{', '.join(missing)} not installed. Run start.bat to complete the setup.") if missing else (True, "")


def patch(rgb: np.ndarray, camera, ground_z: float, x: float, y: float, heading: float):
    """The ground around a point as a square top-down picture, its upper edge away from the camera; None when out of view."""
    steps = (np.arange(PATCH_PX) + 0.5) / PATCH_PX * PATCH_M - PATCH_M / 2
    right, ahead = np.meshgrid(steps, -steps)
    points = np.stack([x + right * np.cos(heading) + ahead * np.sin(heading), y - right * np.sin(heading) + ahead * np.cos(heading),
                       np.full_like(right, ground_z)], axis=-1)
    px, py, valid = camera.project(points)
    if not valid.all():
        return None
    if camera.projection == "equirectangular" and px.max() - px.min() > camera.width / 2:
        px = np.where(px < camera.width / 2, px + camera.width, px)
        rgb = np.concatenate([rgb, rgb[:, :camera.width // 2]], axis=1)
    return cv2.remap(rgb, px.astype(np.float32), py.astype(np.float32), cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


def sharpness(image: np.ndarray) -> float:
    return float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_32F).std())


class Namer:
    def __init__(self, device: str, progress):
        import torch
        from transformers import AutoModel, AutoProcessor

        folder = str(models.fetch(MODEL_ID, progress))
        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(folder)
        self.model = AutoModel.from_pretrained(folder, dtype=torch.float16 if device != "cpu" else torch.float32).to(device).eval()
        self.names, self.patterns = self.read(NAMES), self.read(PATTERNS)

    def read(self, groups: dict):
        """Keys and text features of a set of descriptions."""
        texts = [f"this is a photo of {text}." for group in groups.values() for text in group]
        with self.torch.inference_mode():
            inputs = self.processor(text=texts, padding="max_length", max_length=64, return_tensors="pt").to(self.device)
            return [key for key, group in groups.items() for _ in group], self.features(self.model.get_text_features(**inputs))

    def features(self, output):
        output = getattr(output, "pooler_output", output)
        return output.float() / output.float().norm(dim=-1, keepdim=True)

    def __call__(self, pictures: list[np.ndarray], words=None) -> list[tuple[str, float]]:
        keys, features = words or self.names
        result = []
        for start in range(0, len(pictures), 32):
            with self.torch.inference_mode():
                inputs = self.processor(images=[Image.fromarray(item) for item in pictures[start:start + 32]], return_tensors="pt").to(self.device)
                if self.device != "cpu":
                    inputs["pixel_values"] = inputs["pixel_values"].half()
                likeness = self.features(self.model.get_image_features(**inputs)) @ features.T
                shares = (likeness * self.model.logit_scale.exp().float()).softmax(-1).cpu().numpy()
            for row in shares:
                total = {}
                for key, share in zip(keys, row):
                    total[key] = total.get(key, 0.0) + float(share)
                best = max(total, key=total.get)
                result.append((best, total[best]))
        return result


def place_of(plan, x: float, y: float, trees: dict):
    """The mapped feature a photographed patch lies on: a road, path or square id, "sidewalk" or None."""
    point = shapely.Point(x, y)
    if "features" not in trees:
        trees["features"] = [item for item in plan.zones if item[0] in {"road", "path", "plaza", "parking"} and item[3] != "junctions"]
        trees["tree"] = shapely.STRtree([item[1] for item in trees["features"]]) if trees["features"] else None
    if trees["tree"] is None:
        return None
    hits = [trees["features"][i] for i in trees["tree"].query(point, predicate="within")]
    for zone in ("road", "path", "plaza", "parking"):
        for item in hits:
            # Photo positions are metres off, so only patches well inside a feature speak for it.
            if item[0] == zone and point.distance(item[1].boundary) > (1.3 if zone == "road" else 0.3):
                return item[3]
    if plan.roads is not None and 1.0 < point.distance(plan.roads) < 5 and not hits:
        return "sidewalk"
    return None


def look(project: Project, grid, plan, options: dict, check_cancel, progress) -> dict:
    """{"votes": material by feature id, "patches": best pictures by material, "note", "photos"}."""
    from .segmentation import resolve_device

    street = project.state("street_imagery") or {}
    empty = {"votes": {}, "patches": {}, "forms": {}, "photos": 0}
    if not street.get("catalogues"):
        return {**empty, "note": "No street photos in the project"}
    ok, reason = ready()
    if not ok:
        return {**empty, "note": reason}
    pictures = [photo for photo in merge_catalogues(project, street["catalogues"])
                if photo.get("image") and project.file(photo["image"]).is_file()]
    if len(pictures) > MAX_PHOTOS:
        pictures = pictures[::len(pictures) // MAX_PHOTOS + 1]
    positions = photo_positions(pictures, project.settings(), grid)
    folder = project.file("cache/ground/patches")
    folder.mkdir(parents=True, exist_ok=True)
    namer, trees, found, used = None, {}, [], 0
    device = resolve_device(options.get("device", "auto"), project.settings().get("cuda_devices", []))
    for number, (photo, position) in enumerate(zip(pictures, positions)):
        check_cancel()
        progress(f"Looking at the pavement in street photo {number + 1:,} of {len(pictures):,}")
        path = project.file(photo["image"])
        ground_z = float(position[2]) if np.isfinite(position[2]) else 0.0
        with Image.open(path) as image:
            size = ImageOps.exif_transpose(image).size
        camera = camera_for(photo, position[:2], ground_z, size)
        if camera is None:
            continue
        tilt = measured_tilt(path, camera, project.file("cache/camera_poses"))
        if tilt:
            camera = replace(camera, pitch=tilt[0], roll=tilt[1])
        key = hashlib.sha256(json.dumps([CACHE_VERSION, MODEL_ID, path.name, camera.pose()]).encode()).hexdigest()[:24]
        note = folder / f"{key}.json"
        try:
            entries = json.loads(note.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entries, cut = [], []
            with Image.open(path) as image:
                rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            turns = np.arange(BEARINGS) * 2 * np.pi / BEARINGS if camera.projection == "equirectangular" else (0.0,)
            for turn in turns:
                for distance in DISTANCES:
                    heading = camera.heading + turn
                    x, y = camera.x + np.sin(heading) * distance, camera.y + np.cos(heading) * distance
                    square = patch(rgb, camera, ground_z, x, y, heading)
                    if square is not None:
                        cut.append(square)
                        entries.append({"x": round(float(x), 2), "y": round(float(y), 2), "sharp": round(sharpness(square), 2), "distance": distance})
            if cut:
                if namer is None:
                    try:
                        namer = Namer(device, progress)
                    except models.Unavailable as error:
                        return {**empty, "note": str(error)}
                for index, (entry, square, (name, share)) in enumerate(zip(entries, cut, namer(cut))):
                    entry.update(surface=name, share=round(share, 4))
                    if name != "-" and share > 0.6 and entry["distance"] == DISTANCES[0]:
                        entry["file"] = f"{key}-{index}.jpg"
                        Image.fromarray(square).save(folder / entry["file"], quality=92)
            write_json(note, entries)
        used += bool(entries)
        found += [{**entry, "place": place_of(plan, entry["x"], entry["y"], trees)} for entry in entries]
    result = summarise(found)
    result["forms"] = paving_form(project, result["patches"].get("paving", []), lambda: namer or Namer(device, progress))
    return {**result, "photos": used, "note": f"{used:,} street photos read"}


def paving_form(project: Project, patches: list[str], namer) -> dict:
    """{"paving": pattern} as most of the clearest patches show it."""
    if len(patches) < 2:
        return {}
    note = project.file(f"cache/ground/patches/form-{hashlib.sha256(json.dumps([CACHE_VERSION, PATTERNS, patches]).encode()).hexdigest()[:24]}.json")
    if not note.is_file():
        pictures = []
        for name in patches:
            with Image.open(patch_file(project, name)) as image:
                pictures.append(np.asarray(image.convert("RGB")))
        model = namer()
        votes = {}
        for key, share in model(pictures, model.patterns):
            votes[key] = votes.get(key, 0.0) + share
        write_json(note, votes)
    votes = json.loads(note.read_text(encoding="utf-8"))
    best = max(votes, key=votes.get)
    return {"paving": best} if votes[best] > 0.5 * sum(votes.values()) else {}


def summarise(found: list[dict]) -> dict:
    """The surface most patches of a place show, when they agree well enough."""
    tally, patches = {}, {}
    for entry in found:
        if entry["surface"] == "-" or entry["share"] < 0.45:
            continue
        if entry["place"]:
            votes = tally.setdefault(entry["place"], {})
            votes[entry["surface"]] = votes.get(entry["surface"], 0.0) + entry["share"]
        if entry.get("file"):
            patches.setdefault(entry["surface"], []).append((entry["share"] * min(entry["sharp"], 40), entry["file"]))
    votes, counts = {}, {}
    hard = {"asphalt", "paving", "sett", "concrete", "gravel"}
    for place, options in tally.items():
        best = max(options, key=options.get)
        total = sum(options.values())
        counts[place] = {key: round(value, 1) for key, value in options.items()}
        if total >= 2.5 and options[best] >= 0.6 * total and best in hard:
            votes[place] = best
    return {"votes": votes, "counts": counts, "patches": {key: [name for _, name in sorted(items, reverse=True)[:6]] for key, items in patches.items()}}


def patch_file(project: Project, name: str) -> Path:
    return project.file(f"cache/ground/patches/{name}")
