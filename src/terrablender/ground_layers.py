"""Layered ground textures of a terrain chunk: which material is where, and the baked picture of the result.

Every chunk gets weight masks for at most ``MAX_LAYERS`` materials and a tint that carries the colour differences seen
in the orthophoto. Blender, the output view and ``bake`` combine them with the same rule: where two materials meet, the
one that stands out higher wins, so grass grows over the edge of a slab instead of fading into it.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .ground import KEYS, Frame, Ground, linear, to_srgb
from .ground_layouts import MATERIALS

MAX_LAYERS = 8
MASK_M, MAX_MASK_PX, TINT_M, MAX_TINT_PX = 0.1, 2048, 0.5, 512
MASK_BUDGET = 400e6                      # mask pixels of the whole terrain, so that a graphics card can hold them
HEIGHT_SHARE, BLEND = 0.35, 0.18         # influence of the relief on the border and the width of the transition
TINT_RANGE = 2.0                         # 8-bit values 0–255 stand for factors 0–2
SIMILAR = {"meadow": "grass", "grass": "meadow", "planting": "meadow", "forest_floor": "soil", "field": "soil", "soil": "gravel",
           "sand": "gravel", "ballast": "gravel", "gravel": "paving", "concrete": "paving", "paving": "concrete", "sett": "paving",
           "asphalt": "concrete", "rock": "gravel", "sport": "asphalt", "water": "asphalt", "kerb": "concrete"}


def resample(image: np.ndarray, frame: Frame, bounds, width: int, height: int, interpolation=cv2.INTER_LINEAR) -> np.ndarray:
    """Part of a raster of ``frame`` resampled to an image over ``bounds``."""
    west, south, east, north = bounds
    sx, sy = (east - west) / width / frame.dx, (north - south) / height / frame.dy
    matrix = np.array([[sx, 0, (west - frame.west) / frame.dx + sx / 2 - 0.5], [0, sy, (frame.north - north) / frame.dy + sy / 2 - 0.5]])
    return cv2.warpAffine(image, matrix, (width, height), flags=interpolation | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def chosen_layers(labels: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The materials of a chunk, most common first, and the labels with rare ones replaced by similar materials."""
    shares = np.bincount(labels.ravel(), minlength=len(KEYS)) / labels.size
    order = [int(i) for i in np.argsort(-shares) if shares[i] > 0]
    kept = [i for i in order if shares[i] > 0.0002][:MAX_LAYERS] or order[:1]
    table = np.arange(len(KEYS))
    for i in order:
        if i in kept:
            continue
        key = KEYS[i]
        for _ in range(len(SIMILAR)):
            key = SIMILAR.get(key, "gravel")
            if KEYS.index(key) in kept:
                break
        table[i] = KEYS.index(key) if KEYS.index(key) in kept else kept[0]
    return [KEYS[i] for i in kept], table[labels].astype(np.uint8)


def mask_size(ground: Ground) -> float:
    """Metres per mask pixel: 10 cm, coarser when the ground raster is coarse or the terrain is large."""
    frame = ground.frame
    return max(MASK_M, frame.cell / 2, ((frame.east - frame.west) * (frame.north - frame.south) / MASK_BUDGET) ** 0.5)


def chunk_layers(ground: Ground, bounds, mask_m: float = MASK_M) -> dict:
    """{"keys", "weights" (rows, columns, layers) uint8, "tint" uint8} of the area ``bounds``."""
    west, south, east, north = bounds
    width, height = (int(np.clip(round(side / mask_m), 16, MAX_MASK_PX)) for side in (east - west, north - south))
    margin = 1.5
    wide = (west - margin, south - margin, east + margin, north + margin)
    frame = ground.frame
    c0, c1 = (int(np.clip(round((x - frame.west) / frame.dx), 0, frame.columns)) for x in (wide[0], wide[2]))
    r0, r1 = (int(np.clip(round((frame.north - y) / frame.dy), 0, frame.rows)) for y in (wide[3], wide[1]))
    labels = ground.labels[r0:max(r1, r0 + 1), c0:max(c1, c0 + 1)]
    part = frame.window(r0, max(r1, r0 + 1), c0, max(c1, c0 + 1))
    keys, labels = chosen_layers(labels)
    weights = np.empty((height, width, len(keys)), np.float32)
    for layer, key in enumerate(keys):
        mask = (labels == KEYS.index(key)).astype(np.float32)
        sigma = max(0.55, (0.1 + 0.6 * MATERIALS[key].soft_m) / part.cell)
        weights[..., layer] = resample(cv2.GaussianBlur(mask, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE), part, bounds, width, height)
    weights /= np.maximum(weights.sum(axis=2, keepdims=True), 1e-6)
    size = tuple(int(np.clip(round(side / max(TINT_M, ground.tint_frame.cell)), 4, MAX_TINT_PX)) for side in (east - west, north - south))
    tint = np.dstack([resample(ground.tint[..., c], ground.tint_frame, bounds, *size) for c in range(3)])
    return {"keys": keys, "weights": np.round(weights * 255).astype(np.uint8), "tint": np.round(np.clip(tint / TINT_RANGE, 0, 1) * 255).astype(np.uint8)}


def save_layers(folder: Path, layers: dict) -> dict:
    """Write the masks (four materials per image) and the tint; returns file names for ``grid.json``."""
    names, weights = [], layers["weights"]
    for start in range(0, weights.shape[2], 4):
        four = np.zeros((*weights.shape[:2], 4), np.uint8)
        four[..., :min(4, weights.shape[2] - start)] = weights[..., start:start + 4]
        names.append(f"mask-{start // 4}.png")
        Image.fromarray(four).save(folder / names[-1], compress_level=3)
    Image.fromarray(layers["tint"]).save(folder / "tint.png", compress_level=3)
    return {"keys": layers["keys"], "masks": names, "tint": "tint.png"}


def blend_weights(weights: np.ndarray, heights: np.ndarray) -> np.ndarray:
    """The shared rule of Blender, the output view and the baked picture."""
    score = np.where(weights > 0.004, weights + HEIGHT_SHARE * (heights - 0.5) * np.minimum(1, weights * 8), -1)
    share = np.maximum(score - (score.max(axis=2, keepdims=True) - BLEND), 0)
    return share / share.sum(axis=2, keepdims=True)


def bake(layers: dict, maps: dict, bounds, pixels: int) -> np.ndarray:
    """The chunk's ground colour as one picture. ``maps``: colour and height of each material."""
    west, south, east, north = bounds
    longest = max(east - west, north - south)
    width, height = max(16, round(pixels * (east - west) / longest)), max(16, round(pixels * (north - south) / longest))
    cell = (east - west) / width
    weights = np.dstack([cv2.resize(layers["weights"][..., i], (width, height), interpolation=cv2.INTER_AREA)
                         for i in range(len(layers["keys"]))]).astype(np.float32) / 255
    x, y = west + (np.arange(width) + 0.5) * cell, north - (np.arange(height) + 0.5) * (north - south) / height
    colours, heights = [], []
    for key in layers["keys"]:
        tile, material = maps[key], MATERIALS[key]
        side = max(4, min(tile["albedo"].shape[0], round(material.tile_m / cell)))
        size = tile["albedo"].shape[0]
        # Whole repetitions are averaged when a pixel is larger than the material's details.
        albedo = cv2.resize(linear(tile["albedo"]), (side, side), interpolation=cv2.INTER_AREA) if side < size else linear(tile["albedo"])
        relief = cv2.resize(tile["height"], (side, side), interpolation=cv2.INTER_AREA) if side < size else tile["height"]
        column = np.floor((x / material.tile_m % 1) * side).astype(int) % side
        row = np.floor((-y / material.tile_m % 1) * side).astype(int) % side
        colours.append(albedo[row[:, None], column[None]])
        heights.append(relief[row[:, None], column[None]])
    share = blend_weights(weights, np.stack(heights, axis=2))
    colour = sum(c * share[..., i:i + 1] for i, c in enumerate(colours))
    tint = cv2.resize(layers["tint"], (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 * TINT_RANGE
    return np.dstack([np.round(to_srgb(colour * tint) * 255).astype(np.uint8), np.full((height, width), 255, np.uint8)])
