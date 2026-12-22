"""Tileable ground materials computed from their real construction: slab sizes, joint widths, stone sizes.

Every layout repeats without a seam and has the correct scale. They are used in two ways: as the drawing that the image
model turns into a photographic material, and on their own when no model is available.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np


@dataclass(frozen=True)
class Material:
    label: str
    tile_m: float               # size of one repetition
    color: str                  # typical colour under neutral light (sRGB)
    roughness: float
    relief_m: float             # height between the lowest and highest point
    layout: str
    prompt: str                 # what the image model should make of the layout
    soft_m: float = 0.0         # width of the transition into natural neighbours
    natural: bool = False
    options: tuple = ()


MATERIALS = {
    "asphalt": Material("Asphalt", 4.0, "#5f6061", 0.88, 0.004, "asphalt",
                        "smooth fine-grained dark grey street asphalt with tiny light mineral grains, evenly worn, without cracks, stains or leaves"),
    "paving": Material("Concrete paving", 2.4, "#9b9890", 0.82, 0.006, "slabs",
                       "sidewalk of square grey concrete paving slabs with narrow sand joints, clean, evenly weathered, no stains, no moss",
                       options=(("size", 0.4), ("joint", 0.006), ("bond", 0.0))),
    "sett": Material("Stone setts", 2.0, "#827d76", 0.75, 0.018, "setts",
                     "old cobblestone street of small hand-cut granite setts in rows, worn smooth tops, sand in the joints"),
    "concrete": Material("Concrete", 5.0, "#a5a29b", 0.8, 0.003, "slabs",
                         "large cast concrete ground plates with thin expansion joints, faint stains",
                         options=(("size", 2.5), ("joint", 0.012), ("bond", 0.0))),
    "gravel": Material("Fine gravel", 2.0, "#a69a86", 0.95, 0.012, "stones",
                       "compacted fine beige gravel path, loose tiny grit and stone dust", 0.25, True,
                       (("size", 0.02), ("layers", 1.8), ("floor", 0.95))),
    "ballast": Material("Track ballast", 2.0, "#857d74", 0.95, 0.05, "stones",
                        "railway track ballast, a loose heap of coarse angular crushed grey granite stones lying on top of each other, slightly rusty brown dust", 0.2, True,
                        (("size", 0.055), ("layers", 5.0), ("floor", 0.7))),
    "sand": Material("Sand", 2.0, "#cdb78f", 0.97, 0.015, "ground", "fine light play sand with soft footprints and ripples", 0.3, True),
    "soil": Material("Bare soil", 2.5, "#7a6148", 0.97, 0.03, "ground", "dry bare brown earth with small stones and crumbs", 0.4, True),
    "grass": Material("Lawn", 2.0, "#5d7a37", 0.95, 0.035, "grass",
                      "short mown lawn, dense very fine natural green grass blades, no clover, no flowers", 0.25, True),
    "meadow": Material("Wild meadow", 3.0, "#6f7a3f", 0.96, 0.09, "grass",
                       "wild meadow with longer uneven green and dry yellow grass, small weeds and herbs", 0.5, True,
                       (("length", 2.2),)),
    "forest_floor": Material("Forest floor", 3.0, "#5e4d36", 0.97, 0.05, "litter",
                             "woodland floor with brown fallen leaves, small twigs, moss and dark humus", 0.6, True),
    "planting": Material("Planting bed", 2.5, "#4f5a34", 0.96, 0.08, "litter",
                         "planting bed with low green ground cover plants and dark bark mulch between them", 0.15, True),
    "field": Material("Field", 4.0, "#86704e", 0.97, 0.08, "furrows", "ploughed farmland soil with parallel furrows and earth clods", 0.4, True),
    "rock": Material("Rock", 5.0, "#86817a", 0.9, 0.25, "ground", "natural weathered grey rock surface, evenly structured", 0.4, True),
    "water": Material("Water", 6.0, "#3d5a5c", 0.06, 0.02, "water", "calm dark clear water with very gentle ripples", 0.1, True),
    "sport": Material("Sports surface", 3.0, "#8f8f8f", 0.9, 0.002, "asphalt",
                      "smooth fine-grained rubber sports court surface, uniform neutral grey"),
    "kerb": Material("Kerb stone", 2.0, "#a29f99", 0.7, 0.004, "kerb", "light grey granite kerb stones, finely textured"),
}


def rgb(color: str) -> np.ndarray:
    return np.array(list(bytes.fromhex(color[1:])), np.float32) / 255


def noise(rng, size: int, low: float, high: float, stretch=(1.0, 1.0)) -> np.ndarray:
    """Periodic noise with waves between ``low`` and ``high`` repetitions per tile; zero mean, unit deviation."""
    fy, fx = np.meshgrid(np.fft.fftfreq(size) * size * stretch[1], np.fft.rfftfreq(size) * size * stretch[0], indexing="ij")
    radius = np.hypot(fx, fy)
    band = np.where(radius > 0, np.exp(-(np.log(np.maximum(radius, 1e-6) / np.sqrt(low * high)) / (0.5 * np.log(high / low) + 0.2)) ** 2), 0)
    field = np.fft.irfft2(np.fft.rfft2(rng.standard_normal((size, size))) * band / np.maximum(radius, 1) ** 0.5, s=(size, size))
    return ((field - field.mean()) / max(field.std(), 1e-9)).astype(np.float32)


def blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that wraps around the borders."""
    pad = int(3 * sigma) + 2
    wide = np.pad(image, ((pad, pad), (pad, pad)) + ((0, 0),) * (image.ndim - 2), mode="wrap")
    return cv2.GaussianBlur(wide, (0, 0), sigma)[pad:-pad, pad:-pad]


def cells(rng, size: int, count: int, jitter: float = 0.9):
    """Periodic Voronoi cells: (index, distance to the border in pixels, distance to the centre in pixels)."""
    step = size / count
    grid = np.stack(np.meshgrid(np.arange(count), np.arange(count)), axis=-1).reshape(-1, 2)
    points = (grid + 0.5 + (rng.random((count * count, 2)) - 0.5) * jitter) * step
    shifts = np.array([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)]) * size
    everywhere = (points[None] + shifts[:, None]).reshape(-1, 2)
    owner = np.tile(np.arange(count * count), 9)
    near = ((everywhere > -2 * step) & (everywhere < size + 2 * step)).all(axis=1)
    from scipy.spatial import cKDTree

    yy, xx = np.mgrid[0:size, 0:size]
    pixels = np.stack([xx + 0.5, yy + 0.5], axis=-1).reshape(-1, 2)
    points, owner = everywhere[near], owner[near]
    distance, index = cKDTree(points).query(pixels, k=2, workers=-1)
    a, b = points[index[:, 0]], points[index[:, 1]]
    border = ((b - pixels) ** 2 - (a - pixels) ** 2).sum(axis=1) / (2 * np.maximum(np.linalg.norm(b - a, axis=1), 1e-6))
    return owner[index[:, 0]].reshape(size, size), border.reshape(size, size).astype(np.float32), \
        distance[:, 0].reshape(size, size).astype(np.float32)


def shades(rng, count: int, spread: float) -> np.ndarray:
    return np.clip(1 + rng.standard_normal(count).astype(np.float32) * spread, 0.5, 1.5)


def layout_asphalt(rng, size, material):
    index, border, _ = cells(rng, size, max(8, round(material.tile_m / 0.016)), 1.0)
    stones = np.clip(border / (size / material.tile_m * 0.005), 0, 1)
    tone = shades(rng, int(index.max()) + 1, 0.13)[index]
    height = 0.45 + 0.3 * stones * (0.6 + 0.4 * (tone > 1)) + 0.06 * noise(rng, size, 2, 12)
    tint = 1 + (tone - 1) * 0.8 * stones - 0.10 * (1 - stones) + 0.035 * noise(rng, size, 1.5, 8) + 0.03 * noise(rng, size, 60, 300)
    return height, tint[..., None] * np.ones(3), 0.03 * noise(rng, size, 2, 10)


def joints(size, columns, rows, joint_px, bond):
    """Slab index and distance to the closest joint in pixels for a slab pattern, optionally offset per row."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    row = np.floor(yy / size * rows)
    x = xx / size * columns + bond * (row % 2)
    column = np.floor(x) % columns
    dx = np.abs(x - np.round(x)) * size / columns
    v = yy / size * rows
    dy = np.abs(v - np.round(v)) * size / rows
    return (row * columns + column).astype(int), np.minimum(dx, dy) - joint_px / 2


def slab_surface(rng, size, index, edge, material, spread, bevel_px):
    count = int(index.max()) + 1
    inside = np.clip(edge / max(bevel_px, 1), 0, 1)
    inside = inside * inside * (3 - 2 * inside)
    level, tone = rng.random(count).astype(np.float32)[index], shades(rng, count, spread)[index]
    grain = noise(rng, size, 80, 400)
    height = 0.15 + inside * (0.62 + 0.1 * level) + 0.035 * grain * inside + 0.05 * noise(rng, size, 6, 40) * (1 - inside)
    tint = np.where(edge > 0, tone, 0.55) + 0.035 * grain + 0.04 * noise(rng, size, 3, 14)
    stain = np.clip(1 - edge / (bevel_px * 6), 0, 1) * 0.10
    return height, (tint - stain)[..., None] * np.ones(3), 0.05 * (1 - inside)


def layout_slabs(rng, size, material):
    options = dict(material.options)
    scale = size / material.tile_m
    count = max(1, round(material.tile_m / options["size"]))
    index, edge = joints(size, count, count, max(options["joint"] * scale, 1.6), options["bond"])
    return slab_surface(rng, size, index, edge, material, 0.055, 0.006 * scale)


def layout_setts(rng, size, material):
    """Rows of hand-cut stones: every row has stones of slightly different width, and all edges are uneven."""
    rows = max(4, round(material.tile_m / 0.105))
    scale = size / material.tile_m
    wobble_x, wobble_y = (0.007 * scale * noise(rng, size, 5, 22) for _ in range(2))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    x, y = (xx + wobble_x) % size, (yy + wobble_y) % size
    row = np.minimum((y / size * rows).astype(int), rows - 1)
    per_row = max(4, round(material.tile_m / 0.12))
    index, edge = np.zeros((size, size), int), np.zeros((size, size), np.float32)
    for r in range(rows):
        widths = np.clip(1 + rng.standard_normal(per_row) * 0.16, 0.65, 1.4)
        cuts = np.concatenate([[0], np.cumsum(widths) / widths.sum()]) * size
        here = row == r
        position = (x[here] - (r % 2) * size / per_row / 2 - rng.random() * size / per_row * 0.3) % size
        stone = np.clip(np.searchsorted(cuts, position, side="right") - 1, 0, per_row - 1)
        index[here] = r * per_row + stone
        edge[here] = np.minimum(position - cuts[stone], cuts[stone + 1] - position)
    v = y / size * rows
    edge = np.minimum(edge, np.abs(v - np.round(v)) * size / rows) - 0.004 * scale
    dome = np.clip(edge / (0.028 * scale), 0, 1) ** 0.5
    count = int(index.max()) + 1
    tone = shades(rng, count, 0.09)[index]
    warm = (rng.standard_normal(count) * 0.012).astype(np.float32)[index]
    height = 0.12 + 0.72 * dome + 0.1 * rng.random(count).astype(np.float32)[index] * dome + 0.03 * noise(rng, size, 60, 300)
    tint = np.where(edge > 0, tone * (0.86 + 0.14 * dome), 0.62) + 0.06 * noise(rng, size, 60, 300)
    return height, np.stack([tint * (1 + warm), tint, tint * (1 - warm)], axis=-1), 0.12 * (1 - dome) - 0.02


def layout_stones(rng, size, material):
    """A heap of loose, broken stones: many small convex shapes lying on and partly under each other."""
    options = dict(material.options)
    scale = size / material.tile_m
    count = int(options["layers"] * (material.tile_m / options["size"]) ** 2)
    radius = np.clip(options["size"] / 2 * scale * np.exp(rng.normal(0, 0.28, count)), 1.6, size / 6)
    height = np.zeros((size, size), np.float32)
    tone = np.full((size, size), options["floor"], np.float32) + 0.05 * noise(rng, size, 40, 300)
    warm = np.zeros((size, size), np.float32)
    shade, tint = shades(rng, count, 0.10), rng.standard_normal(count) * 0.015
    centres, level = rng.random((count, 2)) * size, rng.random(count) * 0.5
    for i in np.argsort(level):
        reach = int(np.ceil(radius[i] * 1.5)) + 1
        cy, cx = centres[i]
        rows, columns = np.arange(int(cy) - reach, int(cy) + reach + 1), np.arange(int(cx) - reach, int(cx) + reach + 1)
        y, x = (rows - cy)[:, None], (columns - cx)[None]
        sides = rng.integers(5, 9)
        angles = np.sort(rng.random(sides)) * 0.5 + np.arange(sides) * 2 * np.pi / sides + rng.random() * 6.28
        offsets = radius[i] * rng.uniform(0.75, 1.15, sides)
        # The distance to the closest edge gives broken, flat-topped stones with bevelled sides.
        inside = np.min([offsets[k] - x * np.cos(angles[k]) - y * np.sin(angles[k]) for k in range(sides)], axis=0) / radius[i]
        lean = (x * rng.normal(0, 0.16) + y * rng.normal(0, 0.16)) / radius[i]
        top = level[i] + np.minimum(inside * 1.4, 0.42 + lean) * (0.35 + 0.5 * radius[i] / radius.max())
        window = np.ix_(rows % size, columns % size)
        above = (inside > 0) & (top > height[window])
        for image, value in ((height, top), (tone, np.full_like(top, shade[i] + 0.12 * lean)), (warm, np.full_like(top, tint[i]))):
            image[window] = np.where(above, value, image[window])
    grain = noise(rng, size, 60, 300)
    hollow = np.clip((blur(height, radius.mean() * 0.8) - height) * 1.1, 0, 0.32)
    level = tone + 0.03 * grain - hollow
    return height + 0.012 * grain, np.dstack([level + warm, level, level - warm]), 0.05 * hollow


def layout_ground(rng, size, material):
    hills, crumbs, grain = noise(rng, size, 1.5, 7), noise(rng, size, 12, 60), noise(rng, size, 80, 400)
    height = 0.5 + 0.16 * hills + 0.09 * crumbs + 0.03 * grain
    tint = 1 + 0.06 * hills + 0.07 * crumbs + 0.06 * grain
    return height, tint[..., None] * np.array([1.0, 1.0, 1.0]), np.zeros((size, size), np.float32)


def layout_grass(rng, size, material):
    """Tens of thousands of blades drawn from dark to light, wrapped around the borders."""
    length = dict(material.options).get("length", 1.0) * size / material.tile_m * 0.045
    base = noise(rng, size, 2, 9)
    height = np.full((size, size), 0.18, np.float32) + 0.03 * noise(rng, size, 20, 100)
    color = np.ones((size, size, 3), np.float32) * 0.42
    amount = int(26 * (size / max(length, 2)) ** 2)
    layers = 14
    for layer in range(layers):
        depth = layer / (layers - 1)
        n = amount // layers
        x, y = rng.random(n) * size, rng.random(n) * size
        angle, reach = rng.random(n) * 2 * np.pi, length * (0.5 + rng.random(n))
        dx, dy = np.cos(angle) * reach, np.sin(angle) * reach
        patch = base[y.astype(int) % size, x.astype(int) % size]
        dry = rng.random(n) < (0.05 if length < size / material.tile_m * 0.06 else 0.16)
        tone = (0.55 + 0.6 * depth) * (1 + 0.12 * rng.standard_normal(n)) * (1 + 0.07 * patch)
        level = 0.2 + 0.7 * depth
        lines = np.stack([np.column_stack([x, y]), np.column_stack([x + dx * 0.55, y + dy * 0.55 + 0.1 * reach]),
                          np.column_stack([x + dx, y + dy])], axis=1)
        for sx in (-size, 0, size):
            for sy in (-size, 0, size):
                moved = lines + (sx, sy)
                seen = ((moved > -length) & (moved < size + length)).all(axis=(1, 2)) if sx or sy else np.ones(n, bool)
                if sx or sy:
                    seen &= ((moved < length * 2) | (moved > size - length * 2)).any(axis=(1, 2))
                for i in np.flatnonzero(seen):
                    pts = np.round(moved[i] * 8).astype(np.int32)[None]
                    shade = (tone[i] * (1.35 if dry[i] else 1.0), tone[i] * (1.12 if dry[i] else 1.0), tone[i] * 0.95)
                    cv2.polylines(color, pts, False, shade, 1 if length < 40 else 2, cv2.LINE_AA, 3)
                    cv2.polylines(height, pts, False, float(level), 1 if length < 40 else 2, cv2.LINE_AA, 3)
    return np.clip(height, 0, 1), color / color.mean(), np.zeros((size, size), np.float32)


def layout_litter(rng, size, material):
    """Leaves and chips lying on top of each other."""
    height = 0.2 + 0.05 * noise(rng, size, 4, 30)
    color = np.ones((size, size, 3), np.float32) * 0.5 + 0.05 * noise(rng, size, 30, 200)[..., None]
    scale = size / material.tile_m
    amount = int((material.tile_m / 0.05) ** 2 * 1.8)
    for i in range(amount):
        x, y, a = rng.random() * size, rng.random() * size, rng.random() * 360
        long = (0.02 + 0.03 * rng.random()) * scale
        axes = max(1, int(long)), max(1, int(long * (0.3 + 0.35 * rng.random())))
        tone = 0.6 + 0.75 * rng.random()
        shade = (tone * (0.9 + 0.35 * rng.random()), tone, tone * (0.65 + 0.3 * rng.random()))
        level = 0.25 + 0.65 * i / amount
        for sx in ((0, size) if x < 2 * long else (0, -size) if x > size - 2 * long else (0,)):
            for sy in ((0, size) if y < 2 * long else (0, -size) if y > size - 2 * long else (0,)):
                centre = int((x + sx) * 8), int((y + sy) * 8)
                cv2.ellipse(color, centre, (axes[0] * 8, axes[1] * 8), a, 0, 360, shade, -1, cv2.LINE_AA, 3)
                cv2.ellipse(height, centre, (axes[0] * 8, axes[1] * 8), a, 0, 360, float(level), -1, cv2.LINE_AA, 3)
    color = color * (1 + 0.05 * noise(rng, size, 80, 400))[..., None]
    return np.clip(height, 0, 1), color / color.mean(), np.zeros((size, size), np.float32)


def layout_furrows(rng, size, material):
    yy, _ = np.mgrid[0:size, 0:size]
    rows = max(2, round(material.tile_m / 0.4))
    wave = 0.5 + 0.5 * np.sin(2 * np.pi * (yy / size * rows) + 0.35 * noise(rng, size, 2, 10))
    clods = noise(rng, size, 20, 120)
    height = 0.15 + 0.55 * wave + 0.08 * clods
    return height, (0.86 + 0.2 * wave + 0.08 * clods)[..., None] * np.ones(3), np.zeros((size, size), np.float32)


def layout_water(rng, size, material):
    height = 0.5 + 0.12 * noise(rng, size, 4, 18) + 0.05 * noise(rng, size, 18, 60)
    return height, (1 + 0.04 * noise(rng, size, 1.5, 6))[..., None] * np.ones(3), np.zeros((size, size), np.float32)


def layout_kerb(rng, size, material):
    """Stones of one metre, seen from above; the joints run across both directions of the kerb."""
    scale = size / material.tile_m
    index, edge = joints(size, 2, 2, max(0.006 * scale, 1.6), 0.0)
    height, tint, rough = slab_surface(rng, size, index, edge, material, 0.05, 0.005 * scale)
    return height, tint * (1 + 0.07 * noise(rng, size, 120, 450))[..., None], rough


def normals(height: np.ndarray, relief_m: float, tile_m: float) -> np.ndarray:
    """Unit normals (x east, y north, z up) of a tileable height image; row 0 is the northern edge."""
    size = height.shape[0]
    slope = relief_m * size / (2 * tile_m)
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * slope
    dy = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * slope
    result = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
    return (result / np.linalg.norm(result, axis=-1, keepdims=True)).astype(np.float32)


FORMATS = {     # Laying patterns that street photos can tell apart
    "blocks": ("Small paving blocks", {"size": 0.2, "joint": 0.004, "bond": 0.5},
               "sidewalk of small 20 cm grey concrete paving blocks laid in offset rows with narrow sand joints, clean, evenly weathered, no stains, no moss"),
    "slabs": ("Square slabs", {"size": 0.4, "joint": 0.006, "bond": 0.0}, None),
    "plates": ("Large plates", {"size": 0.8, "joint": 0.008, "bond": 0.0},
               "plaza of large 80 cm smooth grey concrete plates with narrow joints, clean, evenly weathered, no stains"),
}


def layout(key: str, size: int, seed: int = 0, form: str | None = None) -> dict:
    """{"albedo": sRGB 0–1, "height": 0–1, "roughness": 0–1} of a material, computed without a model."""
    material = MATERIALS[key]
    if form:
        material = replace(material, options=tuple(FORMATS[form][1].items()))
    rng = np.random.default_rng([seed, *key.encode()])
    height, tint, rough = globals()[f"layout_{material.layout}"](rng, size, material)
    albedo = np.clip(tint.astype(np.float32) * rgb(material.color), 0.01, 0.95)
    low, high = np.percentile(height, [0.5, 99.5])
    return {"albedo": albedo, "height": np.clip((height - low) / max(high - low, 1e-6), 0, 1).astype(np.float32),
            "roughness": np.clip(material.roughness + rough, 0.03, 1).astype(np.float32)}


def lit(maps: dict, relief_m: float, tile_m: float, strength: float = 0.35) -> np.ndarray:
    """The layout under soft light, so that its relief is visible in a plain picture."""
    normal = normals(maps["height"], relief_m, tile_m)
    light = np.array([-0.45, 0.45, 0.77], np.float32)
    shade = 1 + strength * ((normal @ light) / light[2] - 1)
    hollow = 1 - 0.35 * np.clip(blur(maps["height"], 6) - maps["height"], 0, 1)
    return np.clip(maps["albedo"] * (shade * hollow)[..., None], 0, 1)
