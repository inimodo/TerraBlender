"""The terrain tool: turns the project's elevation data into a chunked, game-ready terrain.

The imported rasters stay untouched and visible in the source view. This module samples them on a regular
lattice that covers the project area exactly, closes gaps, smooths noise, levels roads along their mapped centre
lines, closes the gaps under building walls and writes equally sized chunks that share their edge vertices.
Everything that differs from the measured heights is counted in the terrain's report.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import shapely
from PIL import Image
from pyproj import Transformer
from shapely.geometry import shape

from . import ground_layers, ground_materials, ground_mesh, street_ground
from .geo import Region, WGS84, polygons
from .heights import building_shift
from .map_data import AREAS, densified, load_map, map_key, on_ground
from .ground_layouts import MATERIALS
from .ground import picture, plan_ground, understand
from .orthophoto import chunk_photo, photo_sources
from .project import Project, write_json
from .system import memory
from .providers import structure_of
from .terrain import elevation_at, heights_at, load_grid, source_lists

SPACINGS = (0.5, 1.0, 2.0, 5.0, 10.0)
CHUNKS = (64, 128, 256, 512, 1024)
SMOOTHING = {"none": ("None · measured heights", 0.0), "light": ("Light · removes noise", 1.5),
             "medium": ("Medium", 3.5), "strong": ("Strong · soft hills", 8.0)}
AREA_MODES = {"project": "Project area", "all": "All elevation data"}
SURFACES = {"ground": "AI ground materials", "orthophoto": "Orthophoto", "map": "Painted from map data", "none": "Plain material"}
PADS = {"close": "Close gaps under walls", "flat": "Level the ground under buildings", "none": "Leave the ground as it is"}
TERRAIN_DEFAULTS = {"area": "project", "spacing": 1.0, "chunk": 128, "smoothing": "light", "roads": True,
                    "buildings": "close", "surface": "ground", "texture_px": 1024, "kerbs": True, "material_px": 1024,
                    "engine": "ai", "street_photos": True, "device": "auto"}
ENGINES = {"ai": "AI models", "layout": "Computed (no AI)"}
TEXTURE_SIZES = (512, 1024, 2048, 4096)
MAX_VERTICES = 8_000_000
MAX_CHUNKS = 1024
# Kerbs, rails and markings of a larger area would need more geometry than the rest of the scene together.
STREET_KM2 = 30.0
COARSE_CELL_M = 0.45                    # larger ground cells no longer show paths and kerbs sharply
PREVIEW_PX = 512
SCALE_RANGE = 0.01, 1000.0

PAINT = {"ground": "#8b8672", "road": "#4b4d50", "path": "#a29a8b", "rail": "#6d6459", "parking": "#5d6064",
         "plaza": "#b0a898", "green": "#6d8a4c", "forest": "#4d6b3c", "sport": "#8a9a55", "water": "#3f6d8c",
         "roadway": "#4b4d50"}


def terrain_options(project: Project, changes: dict | None = None) -> dict:
    options = {**TERRAIN_DEFAULTS, **project.settings().get("terrain_tool", {}), **(changes or {})}
    options = {key: options[key] for key in TERRAIN_DEFAULTS}
    options["spacing"] = float(options["spacing"])
    options["chunk"] = int(options["chunk"])
    options["texture_px"] = int(options["texture_px"])
    options["material_px"] = int(options["material_px"])
    if not 0.1 <= options["spacing"] <= 100 or not 8 <= options["chunk"] <= 8192:
        raise ValueError("Choose a sample spacing of 0.1 to 100 m and chunks of 8 to 8,192 m.")
    for key, allowed in (("smoothing", SMOOTHING), ("area", AREA_MODES), ("surface", SURFACES), ("buildings", PADS), ("engine", ENGINES),
                         ("material_px", ground_materials.SIZES)):
        if options[key] not in allowed:
            raise ValueError(f"Unknown terrain option {options[key]!r}.")
    return options


def game_scale(settings: dict) -> float:
    """X of the project's 1:X scale: how many real metres one game metre stands for."""
    try:
        value = float(settings.get("game_scale") or 1.0)
    except (TypeError, ValueError):
        return 1.0
    return value if math.isfinite(value) and SCALE_RANGE[0] <= value <= SCALE_RANGE[1] else 1.0


def scale_text(value: float) -> str:
    return f"1:{value:g}"


def region_bounds(settings: dict):
    """The project area's bounding box in project-local metres, or None."""
    if not settings.get("region") or not settings.get("crs"):
        return None
    to_local = Transformer.from_crs(WGS84, settings["crs"], always_xy=True)
    origin_x, origin_y, _ = settings["origin"]
    boxes = []
    for part in Region(*settings["region"]).parts():
        west, south, east, north = to_local.transform_bounds(*part.values(), densify_pts=21)
        boxes.append((west - origin_x, south - origin_y, east - origin_x, north - origin_y))
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def terrain_bounds(settings: dict, tiles: list[dict], mode: str):
    """The area to generate: (bounds, note)."""
    data = None
    if tiles:
        data = (min(t["bounds"][0] for t in tiles), min(t["bounds"][1] for t in tiles),
                max(t["bounds"][2] for t in tiles), max(t["bounds"][3] for t in tiles))
    area = region_bounds(settings)
    if mode == "project" and area:
        if data is None:
            return area, "No elevation data: flat terrain"
        overlap = max(area[0], data[0]), max(area[1], data[1]), min(area[2], data[2]), min(area[3], data[3])
        if overlap[2] - overlap[0] > 1 and overlap[3] - overlap[1] > 1:
            covered = (overlap[2] - overlap[0]) * (overlap[3] - overlap[1])
            whole = (area[2] - area[0]) * (area[3] - area[1])
            return overlap, "" if covered > 0.98 * whole else "Limited to the part of the project area with data"
        raise ValueError("The elevation data does not cover the project area. Download elevation for the area, or "
                         "generate the terrain for all elevation data.")
    if data is None:
        raise ValueError("Choose a project area or import elevation data first.")
    return data, "" if mode == "all" else "No project area chosen: all data used"


def layout(bounds, options: dict) -> dict:
    """Equal chunks that cover the bounds exactly, with a sample spacing close to the requested one."""
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    spacing = options["spacing"]
    reduced = False
    while (width / spacing + 1) * (height / spacing + 1) > MAX_VERTICES:
        spacing *= 1.25
        reduced = True
    chunk = max(float(options["chunk"]), 2 * spacing)
    while max(1, round(width / chunk)) * max(1, round(height / chunk)) > MAX_CHUNKS:
        chunk *= 2
    columns, rows = max(1, round(width / chunk)), max(1, round(height / chunk))
    cells_x = max(1, round(width / columns / spacing))
    cells_y = max(1, round(height / rows / spacing))
    return {"columns": columns, "rows": rows, "cells_x": cells_x, "cells_y": cells_y,
            "dx": width / columns / cells_x, "dy": height / rows / cells_y,
            "chunk_x": width / columns, "chunk_y": height / rows, "width": width, "height": height,
            "vertices": (columns * (cells_x + 1)) * (rows * (cells_y + 1)), "reduced": reduced}


def describe_layout(plan: dict) -> str:
    vertices = plan["vertices"]
    amount = f"{vertices / 1e6:.1f} M" if vertices >= 1e6 else f"{vertices / 1e3:.0f} K"
    return (f"{plan['columns'] * plan['rows']:,} chunks of {plan['chunk_x']:.0f} × {plan['chunk_y']:.0f} m · "
            f"{max(plan['dx'], plan['dy']):.2g} m spacing · {amount} vertices")


def fill_gaps(heights: np.ndarray) -> np.ndarray:
    """Missing samples interpolated from their surroundings, coarse to fine."""
    missing = ~np.isfinite(heights)
    if not missing.any():
        return heights
    if missing.all():
        return np.zeros_like(heights)
    values, weights = np.where(missing, 0, heights).astype(np.float32), (~missing).astype(np.float32)
    levels = [(values, weights)]
    while max(values.shape) > 2 and (weights <= 0).any():
        size = max(1, (values.shape[1] + 1) // 2), max(1, (values.shape[0] + 1) // 2)
        total = cv2.resize(values * weights, size, interpolation=cv2.INTER_AREA)
        weight = cv2.resize(weights, size, interpolation=cv2.INTER_AREA)
        values, weights = np.where(weight > 0, total / np.maximum(weight, 1e-9), 0).astype(np.float32), \
            (weight > 0).astype(np.float32)
        levels.append((values, weights))
    filled = levels[-1][0]
    for values, weights in reversed(levels[:-1]):
        coarse = cv2.resize(filled, values.shape[::-1], interpolation=cv2.INTER_LINEAR)
        filled = np.where(weights > 0, values, coarse)
    # Soften the filled samples only: the measured ones stay as they are.
    soft = cv2.GaussianBlur(filled.astype(np.float32), (0, 0), 3)
    return np.where(missing, soft, heights).astype(np.float32)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / np.maximum(edge1 - edge0, 1e-6), 0, 1)
    return t * t * (3 - 2 * t)


class Lattice:
    """Vertex heights of the whole terrain; row 0 is the northern edge."""

    def __init__(self, bounds, plan: dict):
        self.west, self.south, self.east, self.north = bounds
        self.plan = plan
        self.xs = np.linspace(self.west, self.east, plan["columns"] * plan["cells_x"] + 1)
        self.ys = np.linspace(self.north, self.south, plan["rows"] * plan["cells_y"] + 1)
        self.dx, self.dy = plan["dx"], plan["dy"]
        self.heights = np.zeros((len(self.ys), len(self.xs)), np.float32)

    def sample(self, grid, spacing, check_cancel):
        """Heights from the measured grid. When the lattice is coarser than the data, each vertex takes the
        mean of the samples around it instead of a single one."""
        factor = int(np.clip(round(max(self.dx, self.dy) / spacing), 1, 4)) if spacing else 1
        offsets = (np.arange(factor) + 0.5) / factor - 0.5
        block = max(1, 4_000_000 // (len(self.xs) * factor * factor))
        for start in range(0, len(self.ys), block):
            check_cancel()
            rows = self.ys[start:start + block]
            total, count = 0.0, 0
            for oy in offsets:
                for ox in offsets:
                    values = heights_at(np.clip(self.xs + ox * self.dx, self.west, self.east)[None, :],
                                        np.clip(rows + oy * self.dy, self.south, self.north)[:, None], grid)
                    good = np.isfinite(values)
                    total = total + np.where(good, values, 0)
                    count = count + good
            with np.errstate(invalid="ignore", divide="ignore"):
                self.heights[start:start + block] = np.where(count > 0, total / np.maximum(count, 1), np.nan)

    def pixel(self, x, y):
        return (np.asarray(x) - self.west) / self.dx, (self.north - np.asarray(y)) / self.dy

    def smooth(self, sigma_m: float):
        if sigma_m > 0:
            self.heights = cv2.GaussianBlur(self.heights, (0, 0), sigmaX=max(sigma_m / self.dx, 1e-3),
                                            sigmaY=max(sigma_m / self.dy, 1e-3), borderType=cv2.BORDER_REPLICATE)

    def nearest(self, seeds: np.ndarray):
        """For every vertex the distance in metres to the closest seed and that seed's flat index."""
        source = np.where(seeds, 0, 255).astype(np.uint8)
        distance, labels = cv2.distanceTransformWithLabels(source, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lookup = np.zeros(int(labels.max()) + 1, np.int64)
        lookup[labels[seeds]] = np.flatnonzero(seeds)
        return distance * (self.dx + self.dy) / 2, lookup[labels]

    def level_roads(self, roads: list[dict]) -> int:
        """Level the ground across each road at its smoothed centre height, blending into the terrain."""
        shape_ = self.heights.shape
        total = np.zeros(shape_[0] * shape_[1])
        count = np.zeros(shape_[0] * shape_[1])
        classes = {}        # half width in steps of 0.5 m → lattice points on such roads
        step = min(self.dx, self.dy) * 0.7
        used = 0
        for road in roads:
            xy = densified(road["xy"], step)
            col, row = self.pixel(xy[:, 0], xy[:, 1])
            inside = (col >= 0) & (col <= shape_[1] - 1) & (row >= 0) & (row <= shape_[0] - 1)
            if inside.sum() < 2:
                continue
            col, row = col[inside], row[inside]
            heights = cv2.remap(self.heights, col.astype(np.float32)[None], row.astype(np.float32)[None],
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] if len(col) < 32000 else \
                self.heights[row.round().astype(int), col.round().astype(int)]
            sigma = 12.0 / step
            # Ends keep their height, so consecutive road pieces meet.
            soft = cv2.GaussianBlur(heights[None], (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)[0]
            along = np.minimum(np.arange(len(heights)), np.arange(len(heights))[::-1]) / (2 * sigma)
            soft = heights + (soft - heights) * np.clip(along, 0, 1)
            index = row.round().astype(int) * shape_[1] + col.round().astype(int)
            # Where roads meet, the wider one sets the height.
            importance = (road["width"] / 3) ** 2
            np.add.at(total, index, soft * importance)
            np.add.at(count, index, importance)
            classes.setdefault(round(road["width"]) / 2, []).append(index)
            used += 1
        if not used:
            return 0
        # Heights of the centre lines spread sideways as a weighted mean, so they change smoothly between roads.
        mean = float(self.heights.mean())
        spread = [np.zeros(shape_, np.float32), np.zeros(shape_, np.float32)]
        for sigma_m, share in ((1.5, 1.0), (4.0, 0.03), (12.0, 0.001)):
            for number, values in enumerate((total - mean * count, count)):
                spread[number] += share * cv2.GaussianBlur(values.reshape(shape_).astype(np.float32), (0, 0), sigmaX=sigma_m / self.dx,
                                                           sigmaY=sigma_m / self.dy, borderType=cv2.BORDER_CONSTANT)
        target = np.where(spread[1] > 1e-9, spread[0] / np.maximum(spread[1], 1e-9) + mean, self.heights)
        weight = np.zeros(shape_, np.float32)
        for half, indices in classes.items():
            seeds = np.zeros(shape_[0] * shape_[1], bool)
            seeds[np.concatenate(indices)] = True
            distance, _ = self.nearest(seeds.reshape(shape_))
            width = half + 0.5
            weight = np.maximum(weight, 1 - smoothstep(width, width + max(4.0, width), distance))
        self.heights = (self.heights + (target - self.heights) * weight).astype(np.float32)
        return used

    def level_water(self, areas) -> int:
        """Still water gets one height: the lower part of the measured shore heights."""
        used = 0
        for polygon in areas:
            mask, window = self.mask(polygon)
            if mask is None or not mask.any():
                continue
            values = self.heights[window]
            if np.percentile(values[mask], 90) - np.percentile(values[mask], 10) > 3:
                continue        # A river or a mapping error: it does not have one level.
            values[mask] = np.percentile(values[mask], 15)
            used += 1
        return used

    def mask(self, polygon, margin=0):
        """Vertices inside a polygon: (mask, window) with window as slices into the lattice."""
        west, south, east, north = polygon.bounds
        (c0, r0), (c1, r1) = self.pixel(west, north), self.pixel(east, south)
        c0, r0 = max(0, int(c0) - margin), max(0, int(r0) - margin)
        c1, r1 = min(self.heights.shape[1], int(c1) + 2 + margin), min(self.heights.shape[0], int(r1) + 2 + margin)
        if c1 <= c0 or r1 <= r0:
            return None, None
        mask = np.zeros((r1 - r0, c1 - c0), np.uint8)
        for part in polygons(polygon):
            rings = []
            for ring in (part.exterior, *part.interiors):
                xy = np.asarray(ring.coords)[:, :2]
                col, row = self.pixel(xy[:, 0], xy[:, 1])
                rings.append(np.round(np.column_stack([col - c0, row - r0]) * 16).astype(np.int32))
            cv2.fillPoly(mask, rings, 1, shift=4)
        return mask.astype(bool), (slice(r0, r1), slice(c0, c1))

    def level_buildings(self, buildings, mode: str) -> int:
        """Raise (or fully level) the ground around walls whose base lies above the terrain."""
        base = np.full(self.heights.shape, np.nan, np.float32)
        used = 0
        for polygon, height in buildings:
            mask, window = self.mask(polygon.buffer(0.75 * max(self.dx, self.dy)), 1)
            if mask is None or not mask.any():
                continue
            values = base[window]
            values[mask] = np.fmin(values[mask], height)
            used += 1
        seeds = np.isfinite(base)
        if not used or not seeds.any():
            return 0
        distance, nearest = self.nearest(seeds)
        target = base.ravel()[nearest] - 0.03       # The floor stays just above the ground.
        change = target - self.heights
        if mode == "close":
            change = np.maximum(change, 0)
        reach = np.maximum(2.0, 1.5 * np.abs(change))
        self.heights = (self.heights + change * (1 - smoothstep(0, reach, distance))).astype(np.float32)
        return used

    def normals(self) -> np.ndarray:
        dz_dy, dz_dx = np.gradient(self.heights.astype(np.float64), -self.dy, self.dx)
        result = np.stack([-dz_dx, -dz_dy, np.ones_like(dz_dx)], axis=-1)
        return (result / np.linalg.norm(result, axis=-1, keepdims=True)).astype(np.float32)


def building_bases(project: Project, grid, bounds) -> list:
    """Footprint and base height of every building in the area, as the house tool places them."""
    result = []
    for row in project.buildings_near(bounds, columns="b.footprint, b.surfaces, b.properties"):
        if structure_of(row["properties"]) in {"bridge", "tunnel"}:
            continue
        footprint = shape(json.loads(row["footprint"]))
        if row["surfaces"]:
            shift, _ = building_shift(row, grid)
            surfaces = json.loads(row["surfaces"])
            height = min(point[2] for surface in surfaces for ring in surface["rings"] for point in ring) + shift
        else:
            sample = footprint.representative_point()
            height = elevation_at(sample.x, sample.y, grid)
        if height is not None:
            result.append((footprint, height))
    return result


class Painter:
    """Ground colours drawn from OpenStreetMap areas and roads."""

    def __init__(self, data):
        order = ("green", "forest", "sport", "parking", "plaza", "water", "roadway")
        self.items = [(area["polygon"], PAINT[area["category"]]) for category in order for area in data.areas
                      if area["category"] == category]
        for category in ("path", "rail", "road"):
            for line in data.lines:
                if line["category"] == category and on_ground(line["tags"]):
                    strip = shapely.linestrings(line["xy"]).buffer(line["width"] / 2, cap_style="round", quad_segs=3)
                    self.items.append((strip, PAINT[category]))
        self.tree = shapely.STRtree([item[0] for item in self.items]) if self.items else None

    def paint(self, bounds, pixels: int) -> np.ndarray:
        west, south, east, north = bounds
        size = max(east - west, north - south)
        width, height = max(16, round(pixels * (east - west) / size)), max(16, round(pixels * (north - south) / size))
        image = np.zeros((height, width, 3), np.uint8)
        image[:] = tuple(bytes.fromhex(PAINT["ground"][1:]))
        area = shapely.box(*bounds)
        for index in sorted(self.tree.query(area, predicate="intersects").tolist()) if self.tree else []:
            polygon, color = self.items[index]
            clipped = shapely.make_valid(polygon.intersection(area.buffer(5)))
            for part in shapely.get_parts(clipped):
                if part.geom_type != "Polygon":
                    continue
                rings = [np.round((np.asarray(ring.coords)[:, :2] - (west, north)) * (width / (east - west),
                                                                                    -height / (north - south)) * 16)
                         .astype(np.int32) for ring in (part.exterior, *part.interiors)]
                cv2.fillPoly(image, rings, tuple(bytes.fromhex(color[1:])), lineType=cv2.LINE_AA, shift=4)
        return np.dstack([image, np.full((height, width), 255, np.uint8)])


def ground_surface(project: Project, raw, data, bounds, options: dict, check_cancel, progress) -> dict:
    """What the ground is made of and the materials for it: see ``ground``, ``street_ground`` and ``ground_materials``."""
    seen = {"votes": {}, "patches": {}, "note": ""}
    progress("Reading the map and the buildings")
    plan = plan_ground(project, data, bounds)
    if options["street_photos"]:
        progress("Looking at the pavement in the street photos")
        seen = street_ground.look(project, raw, plan, options, check_cancel, progress)
        plan.vote(seen["votes"])
    ground = understand(project, raw, data, bounds, {"device": options["device"]}, check_cancel, progress, seen["votes"], plan)
    ground.report["street_photos"] = seen["note"]
    keys = [key for key in ground.report["materials"]]
    if options["kerbs"] and ground.plan.kerbed is not None and "kerb" not in keys:
        keys.append("kerb")
    ground_materials.adopt_own_files(project, keys, progress)
    known, wanted = ground_materials.materials(project), {}
    for key in keys:
        form = ground_materials.pattern(project, key, seen.get("forms", {}))
        if key not in known or ground_materials.outdated(project, known[key], options, form):
            photo = next((path for name in seen["patches"].get(key, []) if (path := street_ground.patch_file(project, name)).is_file()), None)
            wanted[key] = {"color": ground.colors.get(key), "photo": photo, "form": form}
    if wanted:
        # Each finished set is stored right away, so a cancelled job does not paint the same materials again.
        ground_materials.create(project, wanted, options, check_cancel, progress)
        known = ground_materials.materials(project)
    ground.report["created"] = sorted(wanted)
    return {"ground": ground, "materials": {key: known[key] for key in keys if key in known}}


def generate(project: Project, directory: Path, options: dict, check_cancel, progress) -> dict:
    """Write the chunks into ``directory``; returns the geometry for Blender and a report."""
    settings = project.settings()
    if not settings.get("crs"):
        raise ValueError("Choose a project area or import data first.")
    raw = load_grid(project)
    tiles = [tile for tile in (raw or {}).get("tiles", []) if tile["has_elevation"]]
    bounds, area_note = terrain_bounds(settings, tiles, options["area"])
    plan = layout(bounds, options)
    notes = [area_note] if area_note else []
    if plan["reduced"]:
        notes.append(f"Spacing raised to {max(plan['dx'], plan['dy']):.2g} m to stay below {MAX_VERTICES / 1e6:.0f} M vertices")
    lattice = Lattice(bounds, plan)
    data = load_map(project)
    filled = 0.0
    if tiles:
        progress("Sampling the elevation data")
        lattice.sample({"tiles": tiles}, min(min(tile["spacing"]) for tile in tiles if tile.get("spacing")), check_cancel)
        missing = ~np.isfinite(lattice.heights)
        filled = float(missing.mean())
        if filled:
            progress("Filling gaps in the elevation data")
            lattice.heights = fill_gaps(lattice.heights)
        if options["smoothing"] != "none":
            progress("Smoothing the terrain")
            lattice.smooth(SMOOTHING[options["smoothing"]][1])
        check_cancel()
        waters = 0
        if data.areas:
            waters = lattice.level_water([area["polygon"] for area in data.areas if area["category"] == "water"])
        roads = 0
        if options["roads"]:
            progress("Levelling roads")
            roads = lattice.level_roads(data.ground_roads())
            if not data.lines:
                notes.append("No road data: download OpenStreetMap map data to level roads")
        check_cancel()
        buildings = 0
        if options["buildings"] != "none":
            progress("Fitting the ground to the buildings")
            buildings = lattice.level_buildings(building_bases(project, raw, bounds), options["buildings"])
    else:
        roads = buildings = waters = 0
        if not area_note:
            notes.append("Flat terrain: no elevation data")
    if filled:
        notes.append(f"{filled:.1%} of the area had no elevation data and was interpolated")
    normals = lattice.normals()
    size_km2 = plan["width"] * plan["height"] / 1e6
    kerbs = options["kerbs"] and size_km2 <= STREET_KM2
    surface, streets, pieces, tracks, marks, marks_tree, maps = None, None, {}, None, [], None, {}
    if options["surface"] == "ground":
        surface = ground_surface(project, raw, data, bounds, {**options, "kerbs": kerbs}, check_cancel, progress)
        maps = {key: ground_materials.load_maps(project, record) for key, record in surface["materials"].items()}
        street_plan = surface["ground"].plan
        remarks = [surface["ground"].report.get("land_cover", {}).get("note")]
        remarks += [item.get("note") and f"Computed materials instead of AI: {item['note']}" for item in surface["materials"].values()]
        notes += list(dict.fromkeys(remark for remark in remarks if remark))
        cell = surface["ground"].report["cell_m"]
        if cell > COARSE_CELL_M:
            notes.append(f"Large area: the ground materials have a resolution of {cell:.1f} m. A smaller project area gives sharper borders")
        if "orthophoto" not in surface["ground"].report["sources"]:
            notes.append("No orthophoto in the project: the ground follows the map data")
    else:
        street_plan = plan_ground(project, data, bounds)
    if options["kerbs"] and not kerbs:
        notes.append(f"No kerbs, rails and markings: they are built for areas up to {STREET_KM2:.0f} km², this one has {size_km2:,.0f} km²")
    elif kerbs:
        progress("Cutting kerbs into the terrain")
        streets = ground_mesh.Streets.of(street_plan)
        pieces = streets.divide(bounds, plan["columns"], plan["rows"]) if streets else {}
        marks = ground_mesh.marking_shapes(data, street_plan, streets)
        marks_tree = shapely.STRtree(marks) if marks else None
        tracks = ground_mesh.Tracks(street_plan)
    photos = photo_sources(project, settings) if options["surface"] == "orthophoto" else []
    if options["surface"] == "orthophoto" and not photos:
        notes.append("No orthophoto in the project: plain material used")
    painter = Painter(data) if options["surface"] == "map" else None
    if painter and not painter.items:
        notes.append("No map data in the project: plain material used")
        painter = None
    mask_m = ground_layers.mask_size(surface["ground"]) if surface else 0
    grids, chunks = [], []
    nx, ny = plan["cells_x"], plan["cells_y"]
    count = plan["columns"] * plan["rows"]
    source = "Elevation raster, processed by the terrain tool" if tiles else "Flat plane (no elevation data)"
    terrain_sources = source_lists((project.state("terrain") or {"sources": {}})["sources"])

    def write_chunk(position):
        row, column = position
        check_cancel()
        window = slice(row * ny, (row + 1) * ny + 1), slice(column * nx, (column + 1) * nx + 1)
        xs, ys, heights = lattice.xs[window[1]], lattice.ys[window[0]], lattice.heights[window]
        local = [float(xs[0]), float(ys[-1]), float(xs[-1]), float(ys[0])]
        name = f"chunk-{column:02d}-{row:02d}"
        folder = directory / name
        folder.mkdir(exist_ok=True)
        builder = ground_mesh.Builder()
        shaped = ground_mesh.Surface(xs, ys, heights, normals[window])
        heights = ground_mesh.ground_faces(builder, xs, ys, shaped, pieces.get((column, row)))
        if tracks:
            top = ground_mesh.Surface(xs, ys, heights, normals[window])
            tracks.build(builder, local, top.z)
            ground_mesh.marking_faces(builder, marks, marks_tree, local, top.z)
        np.save(folder / "elevation.npy", heights)
        np.savez(folder / "terrain.npz", **builder.arrays())
        layers = ground_layers.chunk_layers(surface["ground"], local, mask_m) if surface else None
        texture = ground_layers.bake(layers, maps, local, options["texture_px"]) if layers else chunk_photo(photos, settings, local, options["texture_px"]) if photos else \
            painter.paint(local, options["texture_px"]) if painter else None
        files = {}
        if texture is not None:
            Image.fromarray(texture).save(folder / "surface.png", compress_level=3)
            files = {"texture": f"{name}/surface.png"}
            if max(texture.shape[:2]) > PREVIEW_PX:
                small = Image.fromarray(texture)
                small.thumbnail((PREVIEW_PX, PREVIEW_PX), Image.Resampling.LANCZOS)
                small.save(folder / "preview.png")
                files["preview_texture"] = f"{name}/preview.png"
        if layers:
            files["layers"] = ground_layers.save_layers(folder, layers)
            files["layers"].update(tint=f"{name}/tint.png", masks=[f"{name}/{mask}" for mask in files["layers"]["masks"]])
        grid = {"bounds": local, "elevation": f"{name}/elevation.npy", "mesh": f"{name}/terrain.npz",
                "sampling": "vertex", "has_elevation": True, "measured": bool(tiles),
                "spacing": [plan["dx"], plan["dy"]], "texture": None, **files}
        chunk = {"name": f"Terrain {column:02d}-{row:02d}" if count > 1 else "Terrain",
                 "mesh": str(folder / "terrain.npz"), "origin": [local[0], local[1], 0.0],
                 "texture": str(folder / "surface.png") if texture is not None else None,
                 "bounds": local, "layers": {**files["layers"], "tint": str(directory / files["layers"]["tint"]),
                                             "masks": [str(directory / mask) for mask in files["layers"]["masks"]]}
                 if layers else None,
                 "sources": terrain_sources,
                 "spacing": [plan["dx"], plan["dy"]], "elevation_source": source}
        return grid, chunk
    # Every chunk stands alone, and nearly all the work happens outside Python's lock.
    workers = int(np.clip((memory() or (0, 4e9))[1] / 1e9, 1, min(8, os.cpu_count() or 1)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        positions = [(row, column) for row in range(plan["rows"]) for column in range(plan["columns"])]
        futures = [pool.submit(write_chunk, position) for position in positions]
        try:
            for number, future in enumerate(futures):
                if number % 4 == 0:
                    progress(f"Writing chunk {number + 1} of {count}")
                grid, chunk = future.result()
                grids.append(grid)
                chunks.append(chunk)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
    materials = {key: {"tile_m": record["tile_m"], "relief_m": record["relief_m"], "size": record["size"], "path": record["path"]}
                 for key, record in surface["materials"].items()} if surface else {}
    write_json(directory / "grid.json", {"version": 2, "tiles": grids, "materials": materials})
    low, high = float(lattice.heights.min()), float(lattice.heights.max())
    write_heightmap(directory, lattice, low, high)
    report = {"layout": describe_layout(plan), "chunks": count, "columns": plan["columns"], "rows": plan["rows"],
              "chunk_m": [plan["chunk_x"], plan["chunk_y"]], "spacing_m": [plan["dx"], plan["dy"]],
              "bounds": list(map(float, bounds)), "height_range": [low, high], "interpolated_share": filled,
              "roads_levelled": roads, "buildings_fitted": buildings, "waters_levelled": waters, "notes": notes,
              "kerb_m": ground_mesh.KERB_M if streets else 0, "markings": len(marks)}
    if surface:
        report["ground"] = surface["ground"].report
        report["materials"] = surface["materials"]
        Image.fromarray(picture(surface["ground"])).save(directory / "ground.png")
    write_json(directory / "report.json", report)
    return {"tiles": chunks, "report": report, "materials": {key: {**item, "path": str(project.file(item["path"])), "label": MATERIALS[key].label,
                                                                   "natural": MATERIALS[key].natural} for key, item in materials.items()}}


def write_heightmap(directory: Path, lattice: Lattice, low: float, high: float) -> None:
    """The whole terrain as a 16-bit greyscale image, which game engines import directly."""
    span = max(high - low, 1e-6)
    Image.fromarray(np.round((lattice.heights - low) / span * 65535).astype(np.uint16)).save(directory / "heightmap.png")
    write_json(directory / "heightmap.json", {
        "minimum_m": low, "maximum_m": high, "spacing_m": [lattice.dx, lattice.dy],
        "size_m": [lattice.east - lattice.west, lattice.north - lattice.south],
        "note": "Real metres. Divide by X for the project's 1:X scale. Row 0 is the northern edge."})


def signature(project: Project, options: dict) -> str:
    """Changes when the inputs of the terrain change, so the tool can say that it is out of date."""
    settings = project.settings()
    terrain = project.state("terrain") or {}
    with project.connect() as connection:
        buildings = connection.execute("SELECT COUNT(*), COALESCE(MAX(rowid), 0) FROM buildings").fetchone()
    parts = [{key: value for key, value in options.items() if key != "device"}, source_lists(terrain.get("sources", {})), terrain.get("path"), settings.get("region")]
    parts.append(map_key(project) if options["roads"] or options["kerbs"] or options["surface"] in {"map", "ground"} else None)
    parts.append(list(buildings) if options["buildings"] != "none" else None)
    if options["surface"] == "ground":
        parts.append(settings.get("ground_materials"))
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


assert set(AREAS) <= set(PAINT)     # Every mapped area category has a ground colour.
